"""Fresh full-split answer evaluation of frozen M3 weights. No training or resume."""
from __future__ import annotations

import gc
import hashlib
import json
import os
from pathlib import Path
import sys

if __package__:
    from . import current_runs as run
else:
    import current_runs as run

WRAPPER = "run_replay_panel.sbatch"
MANIFEST = Path("configs/replay_inputs.sha256")
PANELS = tuple(f"{ds}-{s}" for ds in ("gsm8k", "prontoqa") for s in range(3))
TIMING = ("timing-gsm8k", "timing-prontoqa")
TASKS = PANELS + TIMING
SIZES = {"gsm8k": 1319, "svamp": 300, "gsm_hard": 1319, "multiarith": 180, "prontoqa": 800}
COMMON = ("cot", "nocot", "mtp_c5", "colar_ca_b12_4", "colar7")
REPLAY = ("route_b", "colar7", "nocot")


def fingerprint():
    digest = hashlib.sha256(run.fingerprint().encode())
    for p in (Path(WRAPPER), Path(__file__), MANIFEST):
        digest.update(bytes.fromhex(run.sha_file(p)))
    return digest.hexdigest()


def directory(task):
    run.require(task in TASKS, "unknown evaluation")
    return Path("outputs") / f"review_full_{task}"


def hours(task):
    return 7 if task.startswith("gsm8k") else 3


def families(task):
    run.require(task in PANELS, "unknown evaluation")
    return COMMON + (("route_b", "colar7_c4") if task.startswith("gsm8k") else ("rb_gen", "rap_gen"))


def splits(task, family):
    if task.startswith("prontoqa"):
        return ("prontoqa",)
    # current/replay already owns the three GSM8K seed-zero comparisons.
    skip = task == "gsm8k-0" and family in REPLAY
    return (() if skip else ("gsm8k",)) + ("svamp", "gsm_hard", "multiarith")


def inputs(task, family):
    run.require(family in families(task), "unknown family")
    seed = task[-1]
    math = task.startswith("gsm8k")
    prefix = f"m3_{family}_10ep" if math else f"m3_prontoqa_v2_{family}_15ep"
    root = Path("outputs") / f"{prefix}_s{seed}"
    if family in ("cot", "nocot"):
        return [root / "ckpt_final" / name for name in ("adapter_config.json", "adapter_model.safetensors")]
    if family in ("route_b", "rap_gen", "rb_gen"):
        codec = "m2_compute_aware_b12_4" if math else f"m3_prontoqa_v2_{family[:-3]}codec_15ep"
        d = Path("outputs") / f"{codec}_s{seed}"
        return [root / "colar_codec_gen_final.pt", d / "codec_final.pt", d / "codec_metrics.json"]
    return [root / ("mtp_final.pt" if family == "mtp_c5" else "colar_final.pt")]


def input_hashes():
    pairs = [row.split("  ", 1) for row in MANIFEST.read_text().splitlines()]
    paths = {str(p) for t in PANELS for f in families(t) for p in inputs(t, f)}
    run.require(len(pairs) == len(paths) and {p for _, p in pairs} == paths, "missing or duplicate input")
    return {p: digest for digest, p in pairs}


def dataset(task):
    from dlm.data.gsm8k_aug import load_gsm8k_aug_splits
    from dlm.data.ood_math import load_ood_math_split
    from dlm.data.prontoqa_nl import (assert_disjoint_splits, audit_prontoqa_nl_shortcuts,
                                      load_prontoqa_nl_split)
    if task.startswith("gsm8k"):
        data = load_gsm8k_aug_splits(mode="cot", seed=int(task[-1]))
        assert_disjoint_splits(data)
        tests = {"gsm8k": data["test"], **{k: load_ood_math_split(k) for k in ("svamp", "gsm_hard", "multiarith")}}
    else:
        data = {k: load_prontoqa_nl_split(k, local_path=f"data/prontoqa/prontoqa_{k}.json")
                for k in ("train", "valid", "test")}
        assert_disjoint_splits(data)
        run.require([len(v) for v in data.values()] == [9000, 200, 800], "wrong logic splits")
        run.require(audit_prontoqa_nl_shortcuts(data["test"])["shortcut_free"] is True, "shortcut gate")
        tests = {"prontoqa": data["test"]}
    for key, examples in tests.items():
        run.require(len(examples) == SIZES[key], f"incomplete {key}")
    return tests


def validate_predictions(rows, metrics, examples):
    run.require(len(rows) == len(examples) == metrics["n"] > 0, "partial evaluation")
    for i, (p, ex) in enumerate(zip(rows, examples)):
        run.require((p["idx"], p["question"], p["gold"]) == (i, ex.question, ex.answer)
                    and type(p["answer_correct"]) is bool, "prediction mismatch")
    correct = sum(p["answer_correct"] for p in rows)
    run.require(correct / len(rows) == metrics["answer_accuracy"], "accuracy mismatch")


def latent_limit(cfg):
    limit = cfg.get("max_n_latent_forward")
    if limit is None:
        return 96 if cfg.get("dataset") == "gsm8k_nl" else 64
    run.require(type(limit) is int and limit > 0, "invalid generation limit")
    return limit


def load(task, family, device, dtype):
    import torch
    from dlm.train.train_phase2_token_mtp import build_token_mtp_model
    from scripts.eval_verifier_risk_coverage import load_route_b_model
    from dlm.train.train_phase2_colar import build_colar_model, evaluate_phase2_colar
    from dlm.train.train_phase2_token_mtp import evaluate_phase2_token_mtp
    from dlm.train.train_colar_codec_gen import evaluate_codec_colar_gen
    from dlm.train.train_llm_baseline import evaluate_split

    path, *extra = inputs(task, family)
    if family in ("cot", "nocot"):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel
        cfg = run.read(path)
        run.require(cfg["r"] == 128 and cfg["lora_alpha"] == 32 and
                    set(cfg["target_modules"]) == set(run.MODULES.split(",")), "wrong adapter")
        tok = AutoTokenizer.from_pretrained(run.MODEL)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(run.MODEL, dtype=dtype),
                                          str(path.parent)).to(device)
        return model, evaluate_split, dict(tokenizer=tok, device=device, amp_dtype=dtype, grad_ckpt=False,
                                           max_new_tokens=160 if family == "cot" else 32)
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    cfg = ck["cfg"]
    dataset_name = cfg.get("dataset")
    if dataset_name is None and (task, family) == ("gsm8k-0", "mtp_c5"):
        # The pre-dataset-flag MTP checkpoint is bound to the final GSM8K run by digest.
        run.require(run.sha_file(path) == "acca88ebb870d8ae70f266515d5e7602c29b07581e550e98d95c8312010ec6fe",
                    "unidentified MTP checkpoint")
        dataset_name = "gsm8k"
    run.require(cfg["seed"] == int(task[-1]) and dataset_name == task.split("-")[0]
                and cfg["epochs"] == (10 if dataset_name == "gsm8k" else 15)
                and cfg["lora_r"] == 128 and cfg["lora_alpha"] == 32
                and set(cfg["target_modules"].split(",")) == set(run.MODULES.split(",")), "wrong checkpoint")
    if extra:
        gate = run.read(extra[1])
        run.require(Path(cfg["codec_ckpt"]).resolve() == extra[0].resolve() and gate["gate_passed"] is True
                    and gate["dev_ceiling"]["step_exact_accuracy"] >= .95, "wrong codec or gate")
        model, _ = load_route_b_model(path.parent, run.MODEL, device, dtype)
        evaluate = evaluate_codec_colar_gen
        options = dict(max_n_latent_forward=int(cfg["max_n_latent_forward"]))
    elif family == "mtp_c5":
        model = build_token_mtp_model(run.MODEL, int(cfg["c"]), int(cfg.get("mtp_hidden", 1024)),
                                      cfg["lora_r"], cfg["lora_alpha"], dtype, device,
                                      gradient_checkpointing=False, target_modules=cfg["target_modules"].split(","))
        model.load_state_dict(ck["state_dict"], strict=False)
        evaluate = evaluate_phase2_token_mtp
        options = dict(max_n_mtp_forward=64)
    else:
        model = build_colar_model(
            model_name=run.MODEL, system=cfg["system"], c=cfg["c"], c_prime=cfg["c_prime"],
            K=cfg["K"], refine_steps=cfg["refine_steps"], lora_r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"],
            base_dtype=dtype, device=device, gradient_checkpointing=False,
            target_modules=cfg["target_modules"].split(","), identical_tokens=cfg.get("identical_tokens", False),
            chunk_strategy=cfg.get("chunk_strategy"), c_expr=cfg.get("c_expr", 12), c_res=cfg.get("c_res", 4),
            max_cot_len=cfg["max_cot_len"])
        model.load_state_dict(ck["state_dict"], strict=False)
        cap = latent_limit(cfg)
        evaluate = evaluate_phase2_colar
        options = dict(max_n_latent_forward=cap)
    saved = ck["state_dict"]
    params = dict(model.named_parameters())
    run.require(set(saved) <= params.keys() and all(name in saved for name, p in params.items() if p.requires_grad),
                "unmatched trainable parameters")
    return model, evaluate, dict(options, max_new_tokens=24)


def benchmark(task, out, hashes, device, dtype):
    import torch
    from dlm.eval.eval_phase2_suite import benchmark_bs1_latency
    from scripts.bench_m3_bs1_matched import _bench_baseline_bs1
    ds = task.split("-")[1]
    examples = dataset(ds + "-0")[ds][:200]
    records = {}
    for family in families(ds + "-0"):
        records[family] = {}
        for seed in range(3):
            name = f"{ds}-{seed}"
            paths = inputs(name, family)
            for p in paths:
                run.require(run.sha_file(p) == hashes[str(p)], f"checkpoint drift {p}")
            torch.manual_seed(seed)
            if family in ("cot", "nocot"):
                mode = "cot" if family == "cot" else "no_cot"
                record = _bench_baseline_bs1(paths[0].parents[1], mode, examples, run.MODEL, device, dtype)
            else:
                model, _, opts = load(name, family, device, dtype)
                record = benchmark_bs1_latency(model, examples, is_mtp=family == "mtp_c5",
                                               max_n_latent_forward=opts.get("max_n_latent_forward", 64))
                del model
                gc.collect()
                torch.cuda.empty_cache()
            run.require(record["n_samples"] == 200, "short panel")
            records[family][f"s{seed}"] = record
            print(name, family, record)
    (out / "timing_panel.json").write_text(json.dumps({"per_seed": records}, allow_nan=False))


def main(task, sha):
    run.require(task in TASKS and fingerprint() == sha, "implementation drift")
    import torch
    gpu = torch.cuda.get_device_name()
    run.require("A100" in gpu and torch.cuda.is_bf16_supported()
                and torch.cuda.get_device_properties(0).total_memory > 70 * 2**30, "full A100 BF16 required")
    job = os.environ["SLURM_JOB_ID"]
    out = directory(task)
    run.require(str(out.resolve()).startswith("/mnt/beegfs/"), "BeeGFS required")
    out.mkdir(exist_ok=False)
    (out / "implementation.sha256").write_text(sha + "\n")
    print(f"IMPLEMENTATION {task} {sha} gpu={gpu} dtype=BF16 job={job}")
    print(f"Namespace(task={task!r}, batch_size=1, model_name={run.MODEL!r})")
    hashes = input_hashes()
    device, dtype = torch.device("cuda"), torch.bfloat16
    if task in TIMING:
        benchmark(task, out, hashes, device, dtype)
    else:
        evaluate_all(task, out, hashes, device, dtype)
    run.require(sha == fingerprint(), "source changed during evaluation")
    with (out / f"{task}.json").open("x") as f:
        json.dump(dict(implementation=sha, task=task, job=job, gpu=gpu, batch_size=1,
                       artifacts={p.name: run.sha_file(p) for p in out.glob("*.json*") if p.name != f"{task}.json"}), f)
    print("COMPLETE", task, sha)


def evaluate_all(task, out, hashes, device, dtype):
    import torch
    from dlm.train.train_llm_codec import evaluate_chunk_local_ceiling
    tests = dataset(task)
    for family in families(task):
        for p in inputs(task, family):
            run.require(run.sha_file(p) == hashes[str(p)], f"checkpoint drift {p}")
        torch.manual_seed(int(task[-1]))
        model, evaluate, opts = load(task, family, device, dtype)
        for name in splits(task, family):
            examples = tests[name]
            prefix = out / f"{family}_{name}"
            raw = prefix.with_suffix(".jsonl")
            print(f"{family} {name} n={len(examples)} bs=1 {evaluate.__name__} {raw}")
            opts_this = dict(opts)
            if family in ("route_b", "rap_gen", "rb_gen") and name in ("gsm8k", "prontoqa"):
                opts_this["eval_teacher_forced"] = True
            metrics = evaluate(model, examples=examples, batch_size=1, save_preds_path=str(raw), **opts_this)
            if opts_this.get("eval_teacher_forced"):
                metrics["ceiling"] = evaluate_chunk_local_ceiling(
                    model.codec, model.codec_tokenizer, examples, device, 1, dtype)
            validate_predictions([json.loads(row) for row in raw.read_text().splitlines()], metrics, examples)
            prefix.with_suffix(".json").write_text(json.dumps(metrics, allow_nan=False))
        del model, opts, opts_this
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main(*sys.argv[1:])
