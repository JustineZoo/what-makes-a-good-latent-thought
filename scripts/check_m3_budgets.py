"""Read final M3 training counters and launch transcripts. No tensor loading or scheduler calls."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import pickletools
import re
import struct
import zipfile

from scripts import replay_panel as panel, review_metrics as metrics, current_runs as run
from scripts.current_runs import require

RECORD = Path("configs/m3_budgets.json")
ADAPTERS = ("cot", "nocot")


def checkpoint_ops(raw):
    """Expand only scalar memo references from these PyTorch protocol-2 files."""
    memo, ops = {}, []
    for op, arg, _ in pickletools.genops(raw):
        if op.name in ("BINPUT", "LONG_BINPUT"):
            memo[arg] = ops[-1]
        elif op.name in ("BINGET", "LONG_BINGET"):
            ops.append(memo[arg])
        else:
            ops.append((op.name, arg))
    require(ops[0] == ("PROTO", 2), "unexpected archive protocol")
    return ops


def optimizer_keys(ops):
    start = ops.index(("BINUNICODE", "optimizer"))
    end = ops.index(("BINUNICODE", "param_groups"), start)
    keys = []
    for i in range(start, end):
        if ops[i] != ("BINUNICODE", "step"):
            continue
        # Each Adam step is a separate scalar float32 storage with offset zero.
        require(ops[i+1:i+6] == [("GLOBAL", "torch._utils _rebuild_tensor_v2"), ("MARK", None),
                ("MARK", None), ("BINUNICODE", "storage"), ("GLOBAL", "torch FloatStorage")] and
                ops[i+8:i+14] == [("BININT1", 1), ("TUPLE", None), ("BINPERSID", None),
                                   ("BININT1", 0), ("EMPTY_TUPLE", None), ("EMPTY_TUPLE", None)],
                "unrecognized optimizer step tensor")
        keys.append(ops[i+6][1])
    count = sum(pair == ("BINUNICODE", "exp_avg") for pair in ops[start:end])
    require(count == len(set(keys)) == len(keys) and count > 0, "incomplete Adam state")
    return keys


def inspect_resume(path, final, epochs, budget):
    with zipfile.ZipFile(path) as z:
        p, = [k for k in z.namelist() if k.endswith("/data.pkl")]
        require(z.getinfo(p).file_size < 2**20, "oversized metadata")
        prefix = p[:-len("data.pkl")]
        require(z.read(prefix + "byteorder") == b"little", "wrong byte order")
        ops = checkpoint_ops(z.read(p))
        require([ops[i] for i in (3, 5, 7, 9)] == [("BINUNICODE", k) for k in
                ("epoch", "update_step", "tokens_seen", "state_dict")], "unexpected resume layout")
        epoch, nominal, tokens = (ops[i][1] for i in (4, 6, 8))
        require((epoch, nominal) == (epochs, budget) and (tokens > 0 if final is None else tokens >= 0), f"short training record {path}")
        keys = optimizer_keys(ops)
        counters = set()
        for k in keys:
            entry = z.getinfo(prefix + "data/" + k)
            require(entry.file_size == 4, "invalid scalar size")
            value, = struct.unpack("<f", z.read(entry))
            require(value.is_integer() and 0 < value <= nominal, "invalid Adam step")
            counters.add(int(value))
        require(len(counters) == 1, f"divergent counters {path}: {counters}")
        if final:
            # Compare stored directory entries only. No full-file integrity claim.
            with zipfile.ZipFile(final) as f:
                tensors = [i for i in f.infolist() if "/data/" in i.filename]
                require(len(tensors) == len(keys), f"check trainable parameter count {path}")
                for entry in tensors:
                    previous = z.getinfo(prefix + "data/" + entry.filename.split("/")[-1])
                    require((entry.file_size, entry.CRC) == (previous.file_size, previous.CRC),
                            f"different final archive entry {final}")
    return dict(adam=counters.pop(), counters=len(keys), raw_progress=tokens)


def paths():
    for task in panel.PANELS:
        for family in panel.families(task):
            first = panel.inputs(task, family)[0]
            directory = first.parents[1] if family in ADAPTERS else first.parent
            yield task, family, directory, None if family in ADAPTERS else first


def resumes(root):
    results = {}
    for task, family, directory, final in paths():
        epochs, budget = (10, 15070) if task.startswith("gsm8k") else (15, 540)
        results[directory.name] = inspect_resume(root / directory / "resume_latest.pt",
                                                 root / final if final else None, epochs, budget)
    return results


def source():
    return metrics.source_pin(["scripts/check_m3_budgets.py", "scripts/replay_panel.py", panel.MANIFEST,
                               "scripts/current_runs.py", "scripts/review_metrics.py", "configs/replay_metadata.json",
                               "configs/metric_sources.sha256", "dlm/train/resume_utils.py",
                               *[f"dlm/train/train_{k}.py" for k in ("llm_baseline", "phase2_colar",
                                                                       "phase2_token_mtp", "colar_codec_gen")]])


def check_progress(stdout, stderr, directory, seed, micro, start, total):
    math = total == 15070
    per_epoch = 1507 if math else 36
    if math:
        require(f"(seed={seed})" in stdout and f"Out: {directory} | MicroBS={micro} " in stdout, "bad math run")
    else:
        require(f"SEED={seed} EPOCHS=15 OUT={directory} " in stdout, "bad logic run")
    require((f"micro_bs={micro} grad_accum={256//micro} effective_bs=256 total_updates={total} " in stdout
             or (f"Updates={total} " in stdout and (f"Micro={micro} | Eff=256 " in stdout
                                                     or f"Micro-Batch={micro} | Eff-Batch=256 " in stdout))),
            f"unconfirmed batch {directory}")
    resumed = re.findall(r"Restored (\S+) -> continuing at epoch (\d+) \(update_step=(\d+)\)", stdout)
    expected = [(f"{directory}/resume_latest.pt", str(start//per_epoch + 1), str(start))] if start else []
    require(resumed == expected, f"wrong resume boundary {directory}")
    updates = [(int(i), int(n)) for i, n in re.findall(r"\bupdate\s+(\d+)/(\d+)", stdout)]
    require(updates and not re.search(r"Traceback|out of memory|loss=\s*(nan|inf)", stdout+stderr, re.I),
            f"failed training log {directory}")
    timed_out = "DUE TO TIME LIMIT" in stderr
    stops = re.findall(r"reached after epoch (\d+); exiting 0", stdout)
    require(("CANCELLED" in stderr) == timed_out and len(stops) <= 1 and not (timed_out and stops),
            "unrecognized stop")
    last = updates[-1][0]
    if timed_out:
        # The last printed update is a lower bound. The next log must prove the restart.
        end = last//per_epoch * per_epoch
    else:
        end = int(stops[0])*per_epoch if stops else total
    require(start < end <= total and (not timed_out or end < total), "invalid boundary")
    points = ([1] if start == 0 else []) + list(range(50*(start//50+1), (last if timed_out else end)+1, 50))
    require(updates == [(i, total) for i in points], f"missing progress {directory}")
    return end, (last if timed_out else None)


def baseline(obj, directory, first, last, seed, family, math, counter):
    mode = "no_cot" if family == "nocot" else "cot"
    ds, rows, nval, ntest, total = ("gsm8k", 385620, 500, 1319, 15070) if math else ("prontoqa", 9000, 200, 800, 540)
    require(obj.get("dataset") == ds or (math and seed == 0 and "dataset" not in obj), "wrong baseline dataset")
    require(f"train_rows={rows} " in first and f"mode={mode} device=cuda amp=torch.float16" in first
            and f"saved final adapter -> {directory}/ckpt_final" in last, "missing baseline execution evidence")
    expected = dict(mode=mode, seed=seed, effective_batch_size=256, total_updates=total, lr=1e-4,
                    lora_r=128, lora_alpha=32, tokens_seen=counter["raw_progress"])
    require(all(obj[k] == v for k, v in expected.items()) and obj["tokens_seen"] > 0, "wrong adapter budget")
    require(f"Updates: {total} | Batch Size: 256 | Tokens Seen: {obj['tokens_seen']:,}" in last and
            "LoRA: r=128, alpha=32 | LR: 0.0001" in last, "inconsistent adapter summary")
    for key, label, n in (("validation", "Validation", nval), ("test", "Official Test", ntest)):
        rate = obj[key]["answer_accuracy"]
        require(obj[key]["n"] == n and abs(rate*n-round(rate*n)) < 1e-8 and
                f"{label} (n={n}): Answer Acc = {rate*100:.2f}%" in last, "inconsistent baseline accuracy")


def refresh(summary, name, logs):
    if name == "m3_mtp_c5_10ep_s0":
        job = "1106480"
        out = logs(job)[0]
        require(f"[eval-only] Loaded outputs/{name}/mtp_final.pt " in out and summary in out, "missing MTP rescore")
        return job
    route = name.startswith("m3_route_b_")
    job = "1109078" if route else "1109079"
    kind = "stage2" if route else "colar"
    line, = [s for s in logs(job)[0].splitlines() if s.startswith(f"[{kind} {name}] GSM8K")]
    scores = []
    for split in ("GSM8K Test", "SVAMP", "GSM-Hard", "MultiArith"):
        value, = re.findall(rf"(?m)^{split}[^\n:]*:\s*([\d.]+)%", summary)
        scores.append(value)
    label = "GSM8K E2E" if route else "GSM8K"
    require(f"{label}={scores[0]}%" in line and f"OOD=({'/'.join(scores[1:])})" in line,
            f"unmatched re-evaluation {name}")
    return job


def evidence(root, chains, counters):
    files, transcripts, retries, refreshes = {}, {}, {}, {}

    def read(path):
        files[str(path.relative_to(root))] = run.sha_file(path)
        return path.read_text()

    def logs(job):
        if job not in transcripts:
            require(re.fullmatch(r"1\d{6}", job), "invalid producer")
            out, = (root / "logs").glob(f"*_{job}.out")
            transcripts[job] = read(out), read(out.with_suffix(".err"))
            require("Traceback" not in transcripts[job][1], f"traceback {job}")
        return transcripts[job]

    require(chains.keys() == counters.keys() == {d.name for _, _, d, _ in paths()}, "incomplete M3 coverage")
    jobs = [job for chain in chains.values() for job in chain]
    require(len(set(jobs)) == len(jobs), "duplicate slice")
    for task, family, d, _ in paths():
        chain = chains[d.name]
        math = task.startswith("gsm8k")
        seed = int(task[-1])
        micro = 4 if math or family in ADAPTERS else 2
        total = 15070 if math else 540
        boundary = 0
        for job in chain:
            out, err = logs(job)
            boundary, lost = check_progress(out, err, d, seed, micro, boundary, total)
            if lost is not None:
                retries[job] = dict(run=d.name, last_printed=lost, restart=boundary)
        require(boundary == total and lost is None, f"unfinished chain {d}")
        summary = read(root / d / "summary.txt").strip()
        require(summary, "empty summary")
        if family in ADAPTERS:
            mode = "no_cot" if family == "nocot" else "cot"
            require(all(f"mode={mode} device=cuda amp=torch.float16" in logs(job)[0] for job in chain),
                    f"changed adapter mode or dtype {d}")
            baseline(json.loads(read(root / d / "metrics.json")), d, logs(chain[0])[0],
                     out, seed, family, math, counters[d.name])
        if summary not in out:
            refreshes[d.name] = refresh(summary, d.name, logs)
    return dict(source=source(), transcripts=metrics.digest(files), chains=chains, counters=counters,
                timeouts=retries, updated_summaries=refreshes)


def check(root, *, read_steps):
    saved = run.read(RECORD)
    raw = resumes(root) if read_steps else saved["counters"]
    require(evidence(root, saved["chains"], raw) == saved, "changed M3 training evidence")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("."))
    cli.add_argument("--read-steps", action="store_true", help="Also read all saved Adam scalar tensors")
    args = cli.parse_args()
    check(args.root, read_steps=args.read_steps)
    print("M3 transcripts matched. " + ("Resume counters matched." if args.read_steps else
                                      "Resume counters were not re-read."))
