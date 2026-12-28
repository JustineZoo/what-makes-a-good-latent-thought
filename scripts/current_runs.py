"""Fixed recipes for the versioned M3 queue. Hash checked before any model import."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

WRAPPER = "run_current.sbatch"
MODEL = "/mnt/beegfs/bulk/mirror/jsz45/colar/models/llms/Llama-3.2-1B-Instruct"
MODULES = "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"
TASKS = ("timing", "replay") + tuple(
    f"{stage}-{s}" for s in range(3) for stage in [*(f"epoch{e}" for e in range(1, 11)), "probe"]
)


def fingerprint(root=Path(".")):
    # Include indirect loaders and graders, regardless of Python's import cache.
    modules = ("current_runs", "replay_matched", "bench_m3_bs1_matched", "bench_m3_logic_bs1_matched",
               "eval_verifier_risk_coverage")
    paths = sorted([*root.glob("dlm/**/*.py"), *(root / "scripts" / f"{m}.py" for m in modules), root / WRAPPER])
    digest = hashlib.sha256()
    for p in paths:
        digest.update(p.relative_to(root).as_posix().encode() + b"\0" + hashlib.sha256(p.read_bytes()).digest())
    return digest.hexdigest()


def predecessor(task):
    if task in ("timing", "replay"):
        return None
    stage, seed = task.split("-")
    n = 11 if stage == "probe" else int(stage[5:])
    return f"epoch{n-1}-{seed}" if n > 1 else None


def resources(task):
    if task.startswith("probe"):
        return "3g.40gb", 4
    return "a100", {"timing": 3, "replay": 5}.get(task, 16 if task.startswith("epoch10-") else 14)


def directory(task):
    if task in ("timing", "replay"):
        return Path(f"outputs/review_v2_{task}")
    return Path("outputs/m3_gsm8k_codi_faithful_k6_10ep_v2_s" + task[-1])


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_dir(d, sha):
    if not d.exists():
        return
    require((d / "implementation.sha256").read_text().strip() == sha, f"stale implementation in {d}")
    if (d / "resume_latest.pt").exists() or (d / "codi_protocol.txt").exists():
        require((d / "codi_protocol.txt").read_text().strip() == "v2", f"historical protocol in {d}")


def train_args(task):
    seed = task[-1]
    return ["--recipe", "faithful", "--protocol", "v2", "--dataset", "gsm8k", "--model-name", MODEL,
            "--seed", seed, "--out-dir", str(directory(task)), "--epochs", "10", "--n-latents", "6",
            "--kd-weight", "20", "--lr", "8e-4", "--target-modules", MODULES, "--batch-size", "128",
            "--micro-batch-size", "8", "--eval-batch-size", "32", "--resume", "--no-grad-ckpt",
            "--one-epoch-slice", "--max-run-minutes", str(resources(task)[1] * 60 - 60)]


def validate_final(cfg, seed):
    for k, v in dict(recipe="faithful", protocol="v2", dataset="gsm8k", seed=seed, epochs=10,
                     target_modules=MODULES, batch_size=128, micro_batch_size=8, eval_batch_size=32,
                     lr=8e-4, kd_weight=20, n_latents=6, model_name=MODEL).items():
        require(cfg.get(k) == v, f"wrong final checkpoint {k}={cfg.get(k)}")


def read(p):
    return json.loads(p.read_text())


def main(task, sha):
    require(task in TASKS and sha == fingerprint(), "unrecognized task or implementation drift")
    import torch
    from dlm.data.prontoqa_nl import assert_disjoint_splits, load_prontoqa_nl_split

    gpu = torch.cuda.get_device_name()
    require("A100" in gpu and torch.cuda.is_bf16_supported(), "A100 BF16 required")
    if resources(task)[0] == "a100":
        require(torch.cuda.get_device_properties(0).total_memory > 70 * 2**30, "full 80GB A100 required")
    print(f"IMPLEMENTATION {task} {sha} gpu={gpu} dtype=BF16 job={os.environ['SLURM_JOB_ID']}", flush=True)
    d = directory(task)
    require(str(d.resolve()).startswith("/mnt/beegfs/"), "BeeGFS destination required")
    prev = predecessor(task)
    if prev:
        check_dir(d, sha)
        receipt = read(d / f"{prev}.json")
        require(receipt["implementation"] == sha and receipt["task"] == prev, "predecessor mismatch")
    else:
        d.mkdir(exist_ok=False)
        (d / "implementation.sha256").write_text(sha + "\n")

    if task == "timing":
        require(read(Path("outputs/prontoqa_shortcut_audit.json"))["shortcut_free"] is True, "shortcut gate")
        splits = {k: load_prontoqa_nl_split(k, local_path=f"data/prontoqa/prontoqa_{k}.json")
                  for k in ("train", "valid", "test")}
        assert_disjoint_splits(splits)
        require(list(map(len, splits.values())) == [9000, 200, 800], "wrong ProntoQA split")
        cmd = ["scripts.bench_m3_logic_bs1_matched", "--dataset", "prontoqa", "--prefix", "m3_prontoqa_v2",
               "--model-name", MODEL, "--exclude-codi", "--require-a100-bf16", "--n-samples", "200",
               "--seeds", "0", "1", "2", "--out-json", str(d / "timing_panel.json"), "--out-txt", str(d / "timing.txt")]
    elif task == "replay":
        cmd = ["scripts.replay_matched", str(d)]
    elif task.startswith("epoch"):
        if prev:
            resume = d / "resume_latest.pt"
            require(sha_file(resume) == receipt["checkpoint"], "changed resume file")
            os.link(resume, d / f"{prev}.pt")
        cmd = ["dlm.train.train_codi", *train_args(task)]
    else:
        require(sha_file(d / "codi_final.pt") == receipt["checkpoint"], "changed final file")
        require(not (d / "codi_probe_4l.pt").exists(), "cached probe prohibited")
        cmd = ["dlm.eval.eval_codi_probe", "--model-name", MODEL, "--run-dirs", str(d),
               "--probe-steps", "20000", "--batch-size", "16", "--max-cot-len", "192", "--eos-fixed"]
    print("ARGV", json.dumps(cmd), flush=True)
    subprocess.run([sys.executable, "-m", *cmd], check=True)
    result = dict(implementation=sha, task=task, argv=cmd, job=os.environ["SLURM_JOB_ID"])
    if task.startswith("epoch"):
        n = int(task.split("-")[0][5:])
        path = d / ("codi_final.pt" if n == 10 else "resume_latest.pt")
        state = torch.load(path, map_location="cpu", weights_only=False)
        if n == 10:
            validate_final(state["cfg"], int(task[-1]))
            require((d / "summary.txt").is_file() and read(d / "metrics_gsm8k.json")["n"] == 1319, "partial test")
            require(read(d / "efficiency_bs1.json")["n_samples"] == 200, "partial efficiency")
            ood = read(d / "metrics_ood.json")
            require([ood[k]["n"] for k in ("svamp", "gsm_hard", "multiarith")] == [300, 1319, 180], "partial OOD")
        else:
            require(state["epoch"] == n, "wrong epoch")
        require(state.get("update_step", state.get("step")) == n * 2999, "unexpected optimizer step count")
        result["checkpoint"] = sha_file(path)
    elif task.startswith("probe"):
        p = read(d / "probe_decomposition_eos_fixed.json")
        require(p["n_examples"] == 1319 and p["eos_stop"] is True, "partial probe")
    elif task == "timing":
        panel = read(d / "timing_panel.json")["per_seed"]
        require(len(panel) == 7 and all(set(r) == {"s0", "s1", "s2"} and
                all(m["n_samples"] == 200 for m in r.values()) for r in panel.values()), "partial timing")
    result["artifacts"] = {p.name: sha_file(p) for p in d.iterdir()
                           if p.is_file() and p.suffix in (".json", ".jsonl", ".txt")}
    require(sha == fingerprint(), "source changed during job, review before resuming")
    with (d / f"{task}.json").open("x") as f:
        json.dump(result, f, indent=2)
    print("COMPLETE", task, sha, flush=True)


def sha_file(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


if __name__ == "__main__":
    main(*sys.argv[1:])
