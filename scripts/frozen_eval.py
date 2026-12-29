"""Inference-only replays for earlier tables. No optimizer, training fallback or resume."""
from __future__ import annotations

import gc
import hashlib
import json
import os
from pathlib import Path
import sys

from scripts import current_runs as run, replay_panel as panel, result_evidence as ev, regrade_records as grade

WRAPPER = "run_frozen_eval.sbatch"
MANIFEST = Path("configs/frozen_inputs.sha256")
PROBE = "unified"
TASKS = (PROBE, "m1-0", "residual-0") + tuple(f"{g}-{i}" for g in ("c1", "m2") for i in range(3))
SPLITS = ("validation", "gsm8k", "svamp", "multiarith", "gsm_hard")
FACTORS = (1, 2, 3, 5)
BASE = Path(run.MODEL).parents[2]


def resources(task):
    return ("v100", 3) if task == PROBE else ("a100", 3 if task == "m1-0" else 5)


def fingerprint():
    digest = hashlib.sha256(panel.fingerprint().encode())
    for p in (Path(WRAPPER), Path(__file__), Path(ev.__file__), Path(grade.__file__),
              Path("scripts/run_unified_colar_probe.py"), MANIFEST):
        digest.update(bytes.fromhex(run.sha_file(p)))
    return digest.hexdigest()


def directory(task):
    run.require(task in TASKS, "unknown frozen evaluation")
    return Path("outputs") / f"review_frozen_{task}"


def groups(task):
    run.require(task in TASKS, "unexpected task")
    if task == PROBE:
        return ()
    if task.startswith("c1"):
        return ev.C1
    if task == "m1-0":
        return tuple(ev.M1)
    residual = task == "residual-0"
    return tuple(k for k, codec in ev.M2.items() if (codec not in (None, 6)) == residual)


def paths(task, group):
    run.require(group in groups(task), "wrong cohort")
    name = f"{group}_s{task[-1]}"
    d = Path("outputs") / name
    codec = {**ev.M1, **ev.M2}.get(group)
    if codec is None:
        return [d / "colar_final.pt"]
    c = Path("outputs") / f"{ev.CODECS[codec]}_s{task[-1]}"
    return [d / "colar_codec_gen_final.pt", c / "codec_final.pt", c / "codec_metrics.json"]


def probe_path(c):
    return Path(f"outputs/track_a_unified_probe/unified_probe_c{c}.pt")


def inputs(task):
    pairs = [line.split("  ", 1) for line in MANIFEST.read_text().splitlines()]
    files = {(BASE / name[6:] if name.startswith("colar/") else Path(name)): sha for sha, name in pairs}
    shared = {p for p in files if p.parent == Path(run.MODEL)}
    run.require(len(files) == len(pairs) and Path(run.MODEL)/"model.safetensors" in shared, "bad input list")
    if task == PROBE:
        shared.update(p for p in files if BASE in p.parents)
        shared.update(probe_path(c) for c in FACTORS)
    else:
        shared.update(p for g in groups(task) for p in paths(task, g))
    return {str(p): files[p] for p in sorted(shared)}


def data(task):
    from dlm.data.gsm8k_aug import load_gsm8k_aug_splits
    from dlm.data.ood_math import load_ood_math_split
    from dlm.data.prontoqa_nl import assert_disjoint_splits
    source = load_gsm8k_aug_splits(mode="cot", seed=0)
    assert_disjoint_splits(source)
    tests = {"gsm8k": source["test"]}
    if task != PROBE:
        tests["validation"] = source["validation"]
        tests.update({k: load_ood_math_split(k) for k in SPLITS[2:]})
    for key, rows in tests.items():
        check_order(key, ((ex.question, ex.answer) for ex in rows))
    return tests


def check_order(key, pairs):
    run.require(grade.pair_digest(pairs) == grade.ORDER["test" if key == "gsm8k" else key],
                f"wrong split or order {key}")


def load(task, group, device, dtype):
    import torch
    from dlm.train.train_phase2_colar import build_colar_model, evaluate_phase2_colar
    from dlm.train.train_colar_codec_gen import evaluate_codec_colar_gen
    from scripts.eval_verifier_risk_coverage import load_route_b_model
    path, *extra = paths(task, group)
    ck = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    cfg, saved = ck["cfg"], ck["state_dict"]
    targets = ["q_proj", "v_proj"] if group in ev.C1 else run.MODULES.split(",")
    actual = {k.split(".lora_")[0].split(".")[-1] for k in saved if ".lora_" in k}
    run.require(actual == set(targets) and cfg["seed"] == int(task[-1]) and cfg["epochs"] == 3
                and (cfg["lora_r"], cfg["lora_alpha"]) == (128, 32)
                and Path(cfg["out_dir"]).name == path.parent.name, "wrong checkpoint configuration")
    print("CHECKPOINT", path, cfg, "targets", targets)
    if extra:
        gate = run.read(extra[1])
        ev.codec_values(gate)
        run.require(gate["gate_passed"] is True and Path(cfg["codec_ckpt"]).resolve() == extra[0].resolve()
                    and cfg["max_n_latent_forward"] == (160 if group in ev.M1 else 64), "wrong codec, gate or cap")
        model, _ = load_route_b_model(path.parent, run.MODEL, device, dtype)
        evaluate = evaluate_codec_colar_gen
    else:
        identical = cfg.get("identical_tokens", False)
        run.require(identical is group.startswith("ta_idtok"), "wrong token control")
        model = build_colar_model(
            model_name=run.MODEL, system=cfg["system"], c=cfg["c"], c_prime=cfg["c_prime"],
            K=cfg["K"], refine_steps=cfg["refine_steps"], lora_r=128, lora_alpha=32,
            base_dtype=dtype, device=device, gradient_checkpointing=False, target_modules=targets,
            identical_tokens=identical, chunk_strategy=cfg.get("chunk_strategy"), c_expr=cfg.get("c_expr", 12),
            c_res=cfg.get("c_res", 4), max_cot_len=cfg.get("max_cot_len", 160))
        model.load_state_dict(saved, strict=False)
        evaluate = evaluate_phase2_colar
    params = dict(model.named_parameters())
    run.require(set(saved) <= params.keys() and all(k in saved for k, v in params.items() if v.requires_grad),
                "incomplete generator weights")
    return model.eval(), evaluate, panel.latent_limit(cfg), bool(extra)


def probe(out, examples, device):
    import torch
    from dlm.eval.colar_probe import CoLaRProbeDecoder, load_colar_model
    from scripts.run_unified_colar_probe import evaluate_factor_c_unified
    d = BASE / "logs/colar/qsa-gsm/colar-final"
    model = load_colar_model(str(BASE), str(d/"checkpoints/colar_best.ckpt"), str(d/"hparams.yaml"),
                             device, torch.float16)
    for c in FACTORS:
        h = model.llm.config.hidden_size
        decoder = CoLaRProbeDecoder(len(model.tokenizer), h, min(512, h*2), 224, 4,
                                    frozen_embed_weight=model.embedding.weight).to(device)
        decoder.load_state_dict(torch.load(probe_path(c), weights_only=True, map_location="cpu"), strict=True)
        torch.manual_seed(0)
        metrics = evaluate_factor_c_unified(model, decoder, examples, c, device, batch_size=1)
        validate_probe(metrics, c)
        print("PROBE", c, metrics)
        save(out / f"probe{c}.json", metrics)
        del decoder


def validate_probe(metrics, c):
    run.require(metrics["compression_factor"] == c, "probe factor mismatch")
    for k in ("reconstruction_ceiling_lower_bound", "teacher_forced", "free_running"):
        run.require(metrics[k]["n"] == 1301, "probe denominator")
        ev.rate(metrics[k]["step_exact_accuracy"])


def save(path, value):
    with path.open("x") as f:
        json.dump(value, f, allow_nan=False)


def evaluate_group(task, group, out, tests, device):
    import torch
    from dlm.train.train_llm_codec import evaluate_chunk_local_ceiling, evaluate_codec_ceiling
    torch.manual_seed(int(task[-1]))
    model, evaluate, limit, codec = load(task, group, device, torch.bfloat16)
    for split in SPLITS:
        examples = tests[split]
        options = {}
        if codec and split in ("validation", "gsm8k"):
            ceiling = evaluate_chunk_local_ceiling if model.codec.cfg.chunk_local_decode else evaluate_codec_ceiling
            metrics = ceiling(model.codec, model.codec_tokenizer, examples, device, batch_size=1, amp_dtype=torch.bfloat16)
            save(out / f"{group}_{split}_ceiling.json", metrics)
            run.require(metrics["n"] == len(examples), "short reconstruction split")
            if split == "validation":
                run.require(ev.rate(metrics["step_exact_accuracy"]) >= .95, f"replay gate failed {group}")
            options["eval_teacher_forced"] = split == "gsm8k"
        model.eval()
        raw = out / f"{group}_{split}.jsonl"
        print(group, split, len(examples), limit, options)
        metrics = evaluate(model, examples=examples, batch_size=1, max_n_latent_forward=limit,
                           max_new_tokens=24, save_preds_path=str(raw), **options)
        panel.validate_predictions([json.loads(line) for line in raw.read_text().splitlines()], metrics, examples)
        save(out / f"{group}_{split}.json", metrics)
        print("ACCURACY", group, split, metrics["answer_accuracy"])


def main(task, sha):
    run.require(task in TASKS and sha == fingerprint(), "unreviewed implementation")
    import torch
    gpu = torch.cuda.get_device_name()
    if task == PROBE:
        run.require("V100" in gpu, "expected V100")
    else:
        run.require("A100" in gpu and torch.cuda.is_bf16_supported()
                    and torch.cuda.get_device_properties(0).total_memory > 70 * 2**30, "expected full A100")
    job, out = os.environ["SLURM_JOB_ID"], directory(task)
    run.require(str(out.resolve()).startswith("/mnt/beegfs/"), "BeeGFS required")
    out.mkdir(exist_ok=False)
    (out / "implementation.sha256").write_text(sha + "\n")
    dtype = "FP16" if task == PROBE else "BF16"
    print(f"IMPLEMENTATION {task} {sha} gpu={gpu} dtype={dtype} job={job}")
    print(f"Namespace(task={task!r}, batch_size=1, model_name={run.MODEL!r}, groups={groups(task)!r})")
    hashes = inputs(task)
    for path, digest in hashes.items():
        run.require(run.sha_file(Path(path)) == digest, f"changed input {path}")
    tests, device = data(task), torch.device("cuda")
    with torch.no_grad():
        if task == PROBE:
            probe(out, tests["gsm8k"], device)
        for group in groups(task):
            evaluate_group(task, group, out, tests, device)
            gc.collect()
            torch.cuda.empty_cache()
    run.require(sha == fingerprint(), "source drift during evaluation")
    save(out / f"{task}.json", dict(task=task, implementation=sha, job=job, gpu=gpu, dtype=dtype, batch_size=1,
                                  inputs=hashes, artifacts={p.name: run.sha_file(p) for p in out.glob("*.json*")}))
    print("COMPLETE", task, sha)


def registration():
    ids = run.read(Path("configs/frozen_jobs.json"))
    run.require(not ids or set(ids) == set(TASKS), "incomplete frozen register")
    return ids


def expected_files(task):
    if task == PROBE:
        return {f"probe{c}.json" for c in FACTORS}
    files = {f"{g}_{split}.{suffix}" for g in groups(task) for split in SPLITS for suffix in ("json", "jsonl")}
    files.update(f"{g}_{split}_ceiling.json" for g in groups(task) for split in SPLITS[:2]
                 if len(paths(task, g)) > 1)
    return files


def verify_outputs(task, receipt):
    from scripts.results_book import rescore
    out = directory(task)
    run.require(receipt["inputs"] == inputs(task) and receipt["batch_size"] == 1 and
                resources(task)[0].upper() in receipt["gpu"] and
                receipt["dtype"] == ("FP16" if task == PROBE else "BF16"), "wrong frozen receipt")
    if task == PROBE:
        for c in FACTORS:
            validate_probe(run.read(out / f"probe{c}.json"), c)
        return
    for g in groups(task):
        for split in SPLITS:
            n = 500 if split == "validation" else panel.SIZES[split]
            raw = out / f"{g}_{split}.jsonl"
            rows = [json.loads(s) for s in raw.read_text().splitlines()]
            check_order(split, ((r["question"], r["gold"]) for r in rows))
            total, _ = rescore(raw, split, n)
            result = run.read(out / f"{g}_{split}.json")
            run.require(ev.answer(result, n) == total/n, "answer regrade mismatch")
            if len(paths(task, g)) > 1 and split in SPLITS[:2]:
                metrics = run.read(out / f"{g}_{split}_ceiling.json")
                ev.answer(metrics, n)
                score = ev.rate(metrics["step_exact_accuracy"])
                run.require(split != "validation" or score >= .95, "replayed gate failed")


if __name__ == "__main__":
    main(*sys.argv[1:])
