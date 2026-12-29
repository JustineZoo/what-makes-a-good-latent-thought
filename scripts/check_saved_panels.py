"""Offline input, arithmetic and producer checks for historical Tables 8 and 8e."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

from dlm.data.ood_math import load_ood_math_split_with_meta
from dlm.data.prosqa import load_prosqa_split
from scripts import current_runs as run, regrade_records as grade, review_metrics as metrics
from scripts.current_runs import require

RECORD = Path("configs/saved_panels.json")
DATA = Path("outputs/v100_audit_20261226/data_cache/gsm_symbolic/main/test.jsonl")
RED = Path("outputs/causal_audit/redundancy_step2")
GROUPS = ("gsm8k_route_b", "gsm8k_colar_ca", "gsm8k_colar_c5", "prosqa_route_b", "prosqa_colar_ca")
ARM_JOBS = ("1145198", "1145280", "1145559", "1148980", "1150940")


def source():
    return metrics.source_pin([Path("scripts/check_saved_panels.py"), "scripts/regrade_records.py",
                               "scripts/current_runs.py", "configs/metric_sources.sha256", grade.RECORDS,
                               "configs/offline_review.json", "dlm/data/ood_math.py", "dlm/data/prosqa.py",
                               "dlm/data/gsm8k_aug.py", "dlm/eval/gsm8k_metrics.py", "scripts/review_metrics.py"])


def groups(meta):
    require(len(meta) == len({(m["original_id"], m["instance"]) for m in meta}) == 5000,
            "incomplete template grid")
    result = {}
    for key, n in (("original_id", 100), ("instance", 50)):
        by = defaultdict(list)
        for i, m in enumerate(meta):
            require(m[key] is not None and m["orig_idx"] == i, "invalid template metadata")
            by[m[key]].append(i)
        require(len(by) == n and all(len(idx)*n == 5000 for idx in by.values()), "wrong group sizes")
        result[key] = list(by.values())
    return result


def check_stats(rates, saved):
    expected = dict(mean=statistics.mean(rates), std_ddof0=statistics.pstdev(rates),
                    std_ddof1=statistics.stdev(rates))
    require(all(math.isclose(saved[k], x, abs_tol=1e-12, rel_tol=1e-12) for k, x in expected.items()),
            "wrong mean or spread")


def symbolic(path, logs, records):
    merged = run.read(path(Path("outputs") / grade.SYMBOLIC))
    dataset = path(DATA)
    digest = run.sha_file(dataset)
    require(merged["data_sha256"] == digest, "wrong symbolic input")
    examples, meta = load_ood_math_split_with_meta("gsm_symbolic", local_path=str(dataset))
    indices = groups(meta)
    pairs = [(x.question, x.answer) for x in examples]
    require(grade.pair_digest(pairs) == grade.ORDER["symbolic"], "wrong question or gold order")
    duplicate = defaultdict(list)
    for i, (question, _) in enumerate(pairs):
        duplicate[question].append(i)
    repeated = [idx for idx in duplicate.values() if len(idx) > 1]
    require(all(len({pairs[i][1] for i in idx}) == 1 for idx in repeated), "conflicting duplicate gold")
    runs, producers = {}, set()
    for name, entry in merged["runs"].items():
        if not name.startswith("m3_") or "_10ep_s" not in name or "codi" in name:
            continue
        job = entry["job_id"]
        producers.add(job)
        pred = Path(entry["preds_path"])
        require(pred.parent.name == name and pred.name == "preds_gsm_symbolic.jsonl" and
                Path(entry["metrics_path"]) == pred.with_name("metrics_gsm_symbolic.json"), "wrong shard")
        info = run.read(path(Path(entry["metrics_path"])))
        require((info["slurm_job_id"], info["name"], info["data_sha256"], info["n_evaluated"],
                 info["dtype"], info["batch_size"]) == (job, name, digest, 5000, "torch.float16", 32)
                and "V100" in info["gpu_name"], "wrong symbolic header")
        record = records[str(pred.relative_to("outputs"))]
        rows = [json.loads(line) for line in path(pred).read_bytes().splitlines()]
        require(len(rows) == 5000 and [(r["question"], str(r["gold"])) for r in rows] == pairs,
                f"changed split {name}")
        flags = [r["answer_correct"] for r in rows]
        require(all(type(b) is bool for b in flags) and not record["flips"] and
                sum(flags) == record["correct"] == entry["correct"] and
                sum(flags)/5000 == info["answer_accuracy"] == entry["acc"], "wrong symbolic accuracy")
        for label, key in (("per_template", "original_id"), ("per_instance", "instance")):
            rates = [sum(flags[i] for i in idx)/len(idx) for idx in indices[key]]
            stats = info["group_stats"][label]
            require(stats["group_key"] == key and stats["n_groups"] == len(rates), "wrong grouping")
            check_stats(rates, stats)
        out, err = logs(job)
        require("Traceback" not in err and f"loaded=5000 sha={digest}" in out and
                f"gsm_symbolic_path='{DATA}'" in out and f"out_dir='{pred.parents[1]}'" in out and
                out.count(f"START {name} ") == 1 and out.count(f"DONE {name}: acc={entry['acc']*100:.2f}%") == 1,
                f"unconfirmed direct evaluation {name}")
        runs[name] = record
    require(len(runs) == 21, "incomplete symbolic panel")
    families = sorted({k.rsplit("_s", 1)[0] for k in runs})
    require(len(families) == 7, "mixed model families")
    for family in families:
        rates = [runs[f"{family}_s{s}"]["correct"]/5000 for s in range(3)]
        check_stats(rates, merged["aggregates_3seed"][family]["acc"])
    return dict(repeated=repeated, families=families, jobs=sorted(producers),
                current_parsed=sum(r["parsed"] for r in runs.values()),
                previous_parsed=sum(r["old_parsed"] for r in runs.values()))


def variance(trajectories, lengths, saved):
    """Compute both main effects and the interaction directly on the balanced tensor."""
    import torch
    require(len(trajectories) == len(lengths) and all(z.ndim == 2 and z.shape[0] == n
            for z, n in zip(trajectories, lengths)), "trajectory misalignment")
    exact = [z for z in trajectories if len(z) == 6]
    require(len(exact) == saved["n_examples"] > 1 and saved["n_pairs"] == 6 * len(exact),
            "wrong six-slot subset")
    x = torch.stack(exact).double()
    x -= x.mean(dim=(0, 1), keepdim=True)
    time = x.mean(dim=0, keepdim=True)
    instance = x.mean(dim=1, keepdim=True)
    def energy(a):
        return a.square().sum(dim=-1).mean().item()
    total = energy(x)
    require(math.isfinite(total) and total > 0, "degenerate trajectories")
    for key, part in (("time", time), ("inst", instance), ("resid", x-time-instance)):
        require(math.isclose(energy(part)/total, saved["share_" + key], rel_tol=1e-10, abs_tol=1e-12),
                f"wrong variance share {key}")
    return len(exact)


def check_base(rows, expected, arms):
    require(len(rows) == len(arms) == len(expected), "short baseline")
    for i, (r, (question, answer), arm) in enumerate(zip(rows, expected, arms)):
        sha = hashlib.sha256(" ".join(question.split()).encode()).hexdigest()
        require((r["idx"], r["question_sha256"], r["gold_ans"]) == (i, sha, answer),
                f"baseline question or answer mismatch {i}")
        require((r["idx"], r["pred_raw"], r["pred_ans"], r["gold_ans"], r["correct"], r["n_latent_pred"]) ==
                (arm["idx"], arm["pred_raw"], arm["pred_ans"], arm["gold_ans"], arm["correct"], arm["n_latent_base"]),
                f"unpaired intervention baseline {i}")


def redundancy(path, logs, records):
    import torch
    math_file = path(Path("outputs/causal_audit/gsm8k_route_b_cache_test.jsonl"))
    pairs = [(r["question"], r["gold_answer"]) for r in map(json.loads, math_file.read_bytes().splitlines())]
    require(grade.pair_digest(pairs) == grade.ORDER["test"], "wrong math questions")
    logic = path(Path("data/prosqa/prosqa_test.json"))
    require(run.sha_file(logic) == run.read(Path("configs/offline_review.json"))["evidence"]["datasets"]
            ["prosqa"]["files"]["test"], "wrong logic dataset")
    gold = dict(gsm8k=[(q, a.replace(",", "")) for q, a in pairs],
                prosqa=[(x.question, x.answer.strip().rstrip(".").lower())
                        for x in load_prosqa_split("test", local_path=str(logic))])
    results = {}
    for group in GROUPS:
        ds, model = group.split("_", 1)
        for seed in range(3):
            key = f"{group}_s{seed}"
            tag = f"{ds}:{model}:s{seed}"
            def artifact(directory, suffix):
                return path(RED / directory / (key + suffix))
            rows = list(map(json.loads, artifact("baseline", "_test.jsonl").read_bytes().splitlines()))
            base = list(map(json.loads, artifact("all_slot", "_baseline.jsonl").read_bytes().splitlines()))
            check_base(rows, gold[ds], base)
            meta = run.read(artifact("baseline", "_meta.json"))
            decomp = run.read(artifact("var_decomp", ".json"))
            with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
                data = torch.load(artifact("baseline", "_test.pt"), map_location="cpu", weights_only=True)
            for info in (data, meta, decomp):
                require((info["dataset"], info["model"], info["seed"]) == (ds, model, seed), "wrong producer")
                require("A100" in info["env"]["gpu_name"] and info["env"]["dtype"] == "torch.bfloat16",
                        "unexpected device or precision")
            cache_job = meta["env"]["slurm_job_id"]
            var_job = decomp["env"]["slurm_job_id"]
            part = decomp["views"]["hook_space"]["slices"]["balanced_L6_exact"]
            n = variance(data["z_trajs"], [r["n_latent_pred"] for r in rows], part)
            require(data["env"]["slurm_job_id"] == cache_job and f"[done:stats_cache:{tag}]" in logs(cache_job)[0]
                    and f"[done:var_decomp:{tag}] L6(n={n})" in logs(var_job)[0], "missing producer")
            if seed:
                failure = "gsm8k:codi:s2" if ds == "gsm8k" else "prosqa:colar_ca:s2"
                require(f"RuntimeError: Smoke gate FAILED for {failure}:" in logs(cache_job)[1]
                        and f"[resume:stats_cache] SKIP {tag} " in logs(var_job)[0], "unknown cache reuse")
            smoke = var_job if seed else cache_job
            require(f"[done:smoke:{tag}] PASS=True " in logs(smoke)[0], "missing follow-up smoke")
            jobs = []
            for arm in grade.ARMS:
                rel = str((RED / "all_slot" / f"{key}_{arm}.jsonl").relative_to("outputs"))
                rate = records[rel]["saved"]/len(rows)
                pattern = rf"(?m)^\s*\[all_slot:{tag}\] {arm}\s+acc=\s*{re.escape(f'{rate*100:.2f}')}%"
                hits = [job for job in ARM_JOBS for _ in re.finditer(pattern, logs(job)[0])]
                require(len(hits) == 1, f"missing or ambiguous direct producer {tag} {arm}")
                jobs.extend(hits)
            results[key] = dict(cache=cache_job, variance=var_job, six=n, rows=len(rows), arms=jobs)
    return results


def collect(root, records):
    files, transcripts = {}, {}
    def path(rel):
        require(not rel.is_absolute() and ".." not in rel.parts, "unexpected file")
        files[str(rel)] = run.sha_file(root / rel)
        return root / rel

    def logs(job):
        if job not in transcripts:
            require(re.fullmatch(r"1\d{6}", job), "bad job ID")
            out, = (root / "logs").glob(f"*_{job}.out")
            transcripts[job] = tuple(path(out.with_suffix(ext).relative_to(root)).read_text()
                                     for ext in (".out", ".err"))
            stdout, stderr = transcripts[job]
            require(f"JobID={job} " in stdout and ("Traceback" in stderr) == (job in {"1145621", "1145622"}),
                    f"unexpected transcript {job}")
        return transcripts[job]
    sym = symbolic(path, logs, records)
    red = redundancy(path, logs, records)
    return dict(source=source(), inputs=metrics.digest(files), symbolic=sym, arm_order=list(grade.ARMS),
                redundancy=red)


def check(root, records):
    require(collect(root, records) == run.read(RECORD), "changed panel evidence")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--candidate", action="store_true", help="Print proposal only")
    args = parser.parse_args()
    rows = grade.reviewed()
    require(grade.build(args.root / "outputs") == rows, "prediction review drift")
    if args.candidate:
        print(json.dumps(collect(args.root, rows), indent=2))
    else:
        check(args.root, rows)
        print("Saved panel calculations and inputs matched. Execution and scheduler state unverified.")
