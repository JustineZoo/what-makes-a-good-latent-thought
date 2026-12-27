"""Read-only 3-seed CoT SFT accuracy on Route B's verified vs. flagged subsets (GSM8K-Aug Test, n=1,319).

Reuses exact rollout, decoding, and symbolic verifier logic from
`scripts.eval_verifier_risk_coverage` and `scripts.eval_verifier_bon` for Route B,
and exact prompt formatting, PeftModel loading, greedy decoding, and answer
extraction from `dlm.train.train_llm_baseline` / `scripts.eval_m3_efficiency_ood`
for CoT SFT. Never modifies any existing code, checkpoint, or output file.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import socket
import subprocess
import time
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

# Logged 3-seed baselines on GSM8K-Aug Test (n=1,319) from fixed-regex A100 BF16
# rescore outputs/cot_rescore_fixed_regex/summary.json (Job 1149504).
# Note: load_logged_cot_targets() still overrides from metrics.json if present.
LOGGED_COT_SFT_PER_SEED: Dict[str, float] = {
    "s0": 0.5686125852918877,
    "s1": 0.5579984836997726,
    "s2": 0.5769522365428355,
}
LOGGED_COT_SFT_MEAN = sum(LOGGED_COT_SFT_PER_SEED.values()) / len(LOGGED_COT_SFT_PER_SEED)
LOGGED_COT_SFT_STD = math.sqrt(
    sum((v - LOGGED_COT_SFT_MEAN) ** 2 for v in LOGGED_COT_SFT_PER_SEED.values())
    / (len(LOGGED_COT_SFT_PER_SEED) - 1)
)

LOGGED_RB_RISK_COV_DEFAULT: Dict[str, Dict[str, float]] = {
    "s0": {
        "overall_acc": 0.4177407126611069,
        "cov_ge_0.50": 0.7968157695223654,
        "acc_ge_0.50": 0.5042816365366318,
        "rej_ge_0.50": 0.07835820895522388,
        "cov_ge_0.75": 0.5686125852918877,
        "acc_ge_0.75": 0.632,
        "rej_ge_0.75": 0.13532513181019332,
        "cov_eq_1.00": 0.47081122062168307,
        "acc_eq_1.00": 0.7085346215780999,
        "rej_eq_1.00": 0.15902578796561603,
    },
    "s1": {
        "overall_acc": 0.4139499620924943,
        "cov_ge_0.50": 0.7839272175890827,
        "acc_ge_0.50": 0.5077369439071566,
        "rej_ge_0.50": 0.07368421052631578,
        "cov_ge_0.75": 0.5390447308567097,
        "acc_ge_0.75": 0.6385372714486639,
        "rej_ge_0.75": 0.1513157894736842,
        "cov_eq_1.00": 0.44655041698256254,
        "acc_eq_1.00": 0.7266553480475382,
        "rej_eq_1.00": 0.16164383561643836,
    },
    "s2": {
        "overall_acc": 0.4268385140257771,
        "cov_ge_0.50": 0.7952994692949203,
        "acc_ge_0.50": 0.5233555767397522,
        "rej_ge_0.50": 0.05185185185185185,
        "cov_ge_0.75": 0.5708870356330553,
        "acc_ge_0.75": 0.6427622841965471,
        "rej_ge_0.75": 0.13957597173144876,
        "cov_eq_1.00": 0.4806671721000758,
        "acc_eq_1.00": 0.7113564668769716,
        "rej_eq_1.00": 0.1635036496350365,
    },
}

LOGGED_PROXY_CASCADE_MEAN: Dict[str, float] = {
    "valid_frac_eq_1.00": 0.6340233257518323,
    "valid_frac_ge_0.75": 0.6048732120293151,
    "valid_frac_ge_0.50": 0.5224744250694972,
}

THRESHOLD_ORDER: Tuple[str, ...] = (
    "valid_frac_eq_1.00",
    "valid_frac_ge_0.75",
    "valid_frac_ge_0.50",
)

THRESHOLD_PREDICATES: Dict[str, Callable[[Mapping[str, object]], bool]] = {
    # Matches scripts.eval_verifier_risk_coverage.DEFAULT_THRESHOLDS verbatim:
    # n_decoded_steps == 0 yields valid_frac=0.0 and accepted=False for all 3 thresholds.
    "valid_frac_ge_0.50": lambda r: int(r["n_decoded_steps"]) > 0 and float(r["valid_frac"]) >= 0.50 - 1e-12,
    "valid_frac_ge_0.75": lambda r: int(r["n_decoded_steps"]) > 0 and float(r["valid_frac"]) >= 0.75 - 1e-12,
    "valid_frac_eq_1.00": lambda r: bool(r["accepted_eq100"]),
}


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text)
    tmp.replace(path)


def _norm_question(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip())


def _norm_gold(text: str) -> str:
    from dlm.eval.gsm8k_metrics import parse_number

    s = str(text).strip()
    val = parse_number(s)
    if val is not None:
        if abs(val - round(val)) < 1e-6:
            return str(int(round(val)))
        return f"{val:.8g}"
    return s.rstrip(".").lower()


def _mean_std(vals: Sequence[float]) -> Dict[str, float]:
    n = len(vals)
    if n == 0:
        return {"mean": 0.0, "std": 0.0}
    mean = sum(vals) / n
    if n == 1:
        return {"mean": float(mean), "std": 0.0}
    var = sum((v - mean) ** 2 for v in vals) / (n - 1)
    return {"mean": float(mean), "std": float(math.sqrt(var))}


def exact_mcnemar_pvalue(b_rb_only: int, c_cot_only: int) -> float:
    """Two-sided exact McNemar p-value (binomial test p=0.5 on discordant pairs), overflow-safe."""
    n = int(b_rb_only) + int(c_cot_only)
    if n <= 0:
        return 1.0
    k_max = min(int(b_rb_only), int(c_cot_only))
    log_half_n = -n * math.log(2.0)
    log_gamma_n1 = math.lgamma(n + 1)
    log_probs = [
        log_gamma_n1 - math.lgamma(k + 1) - math.lgamma(n - k + 1) + log_half_n
        for k in range(k_max + 1)
    ]
    m = max(log_probs)
    tail = math.exp(m) * sum(math.exp(lp - m) for lp in log_probs)
    return float(min(1.0, 2.0 * tail))


def _query_gpu_name() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        return lines[0] if lines else "none"
    except Exception:
        return "unavailable"


def _seed_tag(run_dir: Path, fallback_idx: int) -> str:
    last = run_dir.name.split("_")[-1]
    if last.startswith("s") and last[1:].isdigit():
        return last
    return f"s{fallback_idx}"


def _cleanup_gpu(device) -> None:
    import torch

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def run_route_b_seed(
    run_dir: Path,
    test_exs: Sequence[object],
    model_name: str,
    batch_size: int,
    max_new_tokens: int,
    device,
    dtype,
) -> Tuple[List[Dict[str, object]], float, int]:
    """Run exact greedy rollout + symbolic verifier from eval_verifier_risk_coverage.py."""
    from scripts.eval_verifier_risk_coverage import (
        DEFAULT_THRESHOLDS,
        load_route_b_model,
        run_rollout_pass_extended,
    )

    thresh_map = dict(DEFAULT_THRESHOLDS)
    model, cfg = load_route_b_model(run_dir, model_name, device=device, dtype=dtype)
    max_lat_fwd = int(cfg.get("max_n_latent_forward", 64))
    rollouts, elapsed = run_rollout_pass_extended(
        model,
        test_exs,
        batch_size=batch_size,
        max_n_latent_forward=max_lat_fwd,
        max_new_tokens=max_new_tokens,
        latent_temperature=0.0,
        do_sample_answer=False,
    )
    if len(rollouts) != len(test_exs):
        raise RuntimeError(f"Route B {run_dir}: expected {len(test_exs)} rollouts, got {len(rollouts)}")

    records: List[Dict[str, object]] = []
    for idx, (ex, r) in enumerate(zip(test_exs, rollouts)):
        acc_050 = bool(thresh_map["valid_frac_ge_0.50"](r))
        acc_075 = bool(thresh_map["valid_frac_ge_0.75"](r))
        acc_100 = bool(thresh_map["valid_frac_eq_1.00"](r))
        # Double-check parity against our local predicate definitions.
        rec: Dict[str, object] = {
            "idx": idx,
            "question": str(ex.question),
            "gold": str(ex.answer).strip(),
            "pred": str(r["ans_extracted"]),
            "correct": bool(r["e2e_correct"]),
            "n_decoded_steps": int(r["n_pred_steps"]),
            "n_valid_steps": int(r["n_valid_steps"]),
            "valid_frac": float(r["valid_step_frac"]),
            "accepted_ge050": acc_050,
            "accepted_ge075": acc_075,
            "accepted_eq100": acc_100,
        }
        for t_name, fn in THRESHOLD_PREDICATES.items():
            expected_key = {
                "valid_frac_ge_0.50": "accepted_ge050",
                "valid_frac_ge_0.75": "accepted_ge075",
                "valid_frac_eq_1.00": "accepted_eq100",
            }[t_name]
            if bool(fn(rec)) != bool(rec[expected_key]):
                raise AssertionError(
                    f"Threshold mismatch at idx={idx}, {t_name}: local={fn(rec)} vs upstream={rec[expected_key]}"
                )
        records.append(rec)

    del model
    _cleanup_gpu(device)
    return records, float(elapsed), max_lat_fwd


def run_cot_sft_seed(
    run_dir: Path,
    test_exs: Sequence[object],
    model_name: str,
    batch_size: int,
    max_new_tokens: int,
    device,
    dtype,
) -> Tuple[List[Dict[str, object]], float]:
    """Run exact greedy CoT SFT eval mirroring train_llm_baseline.evaluate_split."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from dlm.eval.gsm8k_metrics import extract_final_answer, score_prediction

    ckpt_dir = run_dir / "ckpt_final"
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"Missing CoT SFT adapter directory: {ckpt_dir}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    base = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
    model = PeftModel.from_pretrained(base, str(ckpt_dir)).to(device)
    model.eval()
    model.config.use_cache = True

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    records: List[Dict[str, object]] = []
    try:
        with torch.no_grad():
            for start in range(0, len(test_exs), batch_size):
                chunk = test_exs[start : start + batch_size]
                prompts = [ex.prompt for ex in chunk]
                enc = tokenizer(
                    prompts,
                    return_tensors="pt",
                    padding=True,
                    add_special_tokens=True,
                ).to(device)
                prompt_len = int(enc["input_ids"].shape[1])

                with torch.amp.autocast("cuda", dtype=dtype, enabled=(device.type == "cuda")):
                    gen_ids = model.generate(
                        **enc,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )

                for offset, (row_ids, ex) in enumerate(zip(gen_ids[:, prompt_len:], chunk)):
                    idx = start + offset
                    pred_text = tokenizer.decode(row_ids, skip_special_tokens=True)
                    pred_val = extract_final_answer(pred_text)
                    res = score_prediction(pred_text, ex.steps, ex.answer)
                    pred_str = (
                        str(int(round(pred_val)))
                        if (pred_val is not None and abs(pred_val - round(pred_val)) < 1e-6)
                        else (f"{pred_val:.8g}" if pred_val is not None else "")
                    )
                    records.append(
                        {
                            "idx": idx,
                            "question": str(ex.question),
                            "gold": str(ex.answer).strip(),
                            "pred": pred_str,
                            "pred_text": pred_text,
                            "correct": bool(res.answer_correct),
                        }
                    )
    finally:
        tokenizer.padding_side = orig_side

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0

    del model, base
    _cleanup_gpu(device)
    return records, float(elapsed)


def assert_alignment(
    rb_by_seed: Mapping[str, Sequence[Mapping[str, object]]],
    cot_by_seed: Mapping[str, Sequence[Mapping[str, object]]],
    expected_n: int = 1319,
) -> Dict[str, object]:
    """Fail loudly on any length, index, normalized gold, or normalized question mismatch."""
    expected_seeds = ("s0", "s1", "s2")
    for label, group in (("Route B", rb_by_seed), ("CoT SFT", cot_by_seed)):
        missing = [s for s in expected_seeds if s not in group]
        if missing:
            raise AssertionError(f"{label} missing required seeds: {missing}")
        for s in expected_seeds:
            arr = group[s]
            if len(arr) != expected_n:
                raise AssertionError(f"{label} {s}: expected n={expected_n}, got {len(arr)}")
            idxs = [int(r["idx"]) for r in arr]
            if idxs != list(range(expected_n)):
                raise AssertionError(
                    f"{label} {s}: indices are not strictly 0..{expected_n - 1} "
                    f"(unique={len(set(idxs))}, min={min(idxs)}, max={max(idxs)})"
                )

    ref_seed = "s0"
    ref_arr = rb_by_seed[ref_seed]
    ref_golds = [_norm_gold(str(r["gold"])) for r in ref_arr]
    ref_questions = [_norm_question(str(r["question"])) for r in ref_arr]

    checked_pairs = 0
    for label, group in (("Route B", rb_by_seed), ("CoT SFT", cot_by_seed)):
        for s in expected_seeds:
            for i, r in enumerate(group[s]):
                g_norm = _norm_gold(str(r["gold"]))
                if g_norm != ref_golds[i]:
                    raise AssertionError(
                        f"Gold mismatch at idx={i} for {label} {s}: {g_norm!r} != ref {ref_golds[i]!r}"
                    )
                if "question" not in r or not str(r["question"]).strip():
                    raise AssertionError(f"Missing question field at idx={i} for {label} {s}")
                q_norm = _norm_question(str(r["question"]))
                if q_norm != ref_questions[i]:
                    raise AssertionError(
                        f"Question mismatch at idx={i} for {label} {s}: {q_norm!r} != ref {ref_questions[i]!r}"
                    )
                checked_pairs += 1

    return {
        "n_examples": expected_n,
        "indices_exact_0_to_n_minus_1": True,
        "gold_exact_match_all_6": True,
        "question_exact_match_all_6": True,
        "total_records_checked": checked_pairs,
        "unique_questions": len(set(ref_questions)),
    }


def load_logged_rb_targets(rb_risk_cov_path: Optional[Path]) -> Dict[str, Dict[str, float]]:
    if rb_risk_cov_path is not None and rb_risk_cov_path.exists():
        data = json.loads(rb_risk_cov_path.read_text())
        per_seed = data["part1_risk_coverage"]["per_seed"]
        out: Dict[str, Dict[str, float]] = {}
        for s in ("s0", "s1", "s2"):
            sb = per_seed[s]
            out[s] = {
                "overall_acc": float(sb["overall"]["answer_accuracy"]),
                "cov_ge_0.50": float(sb["thresholds"]["valid_frac_ge_0.50"]["coverage"]),
                "acc_ge_0.50": float(sb["thresholds"]["valid_frac_ge_0.50"]["selective_accuracy"]),
                "rej_ge_0.50": float(sb["thresholds"]["valid_frac_ge_0.50"]["rejected_route_b_accuracy"]),
                "cov_ge_0.75": float(sb["thresholds"]["valid_frac_ge_0.75"]["coverage"]),
                "acc_ge_0.75": float(sb["thresholds"]["valid_frac_ge_0.75"]["selective_accuracy"]),
                "rej_ge_0.75": float(sb["thresholds"]["valid_frac_ge_0.75"]["rejected_route_b_accuracy"]),
                "cov_eq_1.00": float(sb["thresholds"]["valid_frac_eq_1.00"]["coverage"]),
                "acc_eq_1.00": float(sb["thresholds"]["valid_frac_eq_1.00"]["selective_accuracy"]),
                "rej_eq_1.00": float(sb["thresholds"]["valid_frac_eq_1.00"]["rejected_route_b_accuracy"]),
            }
        return out
    return {k: dict(v) for k, v in LOGGED_RB_RISK_COV_DEFAULT.items()}


def load_logged_cot_targets(cot_dirs: Sequence[Path], prefer_defaults: bool = True) -> Dict[str, float]:
    """Return per-seed CoT SFT targets.

    By default (``prefer_defaults=True``), keeps the authoritative fixed-regex A100 BF16
    targets in ``LOGGED_COT_SFT_PER_SEED`` (Job 1149504) so stale pre-fix V100 FP16
    ``<dir>/metrics.json`` files cannot silently override them. Pass ``prefer_defaults=False``
    only when explicitly reconciling against saved ``metrics.json`` files.
    """
    out = dict(LOGGED_COT_SFT_PER_SEED)
    for idx, d in enumerate(cot_dirs):
        s = _seed_tag(d, idx)
        mp = d / "metrics.json"
        if mp.exists():
            data = json.loads(mp.read_text())
            val = float(data["test"]["answer_accuracy"])
            if s in out and abs(val - out[s]) > 1e-4:
                if prefer_defaults:
                    print(
                        f"[INFO] load_logged_cot_targets: keeping fixed-regex A100 BF16 default for {s} "
                        f"({out[s]*100:.2f}%); ignoring mismatched {mp} ({val*100:.2f}%)",
                        flush=True,
                    )
                    continue
                print(
                    f"[WARN] load_logged_cot_targets: {mp} overrides {s} "
                    f"({out[s]*100:.2f}% -> {val*100:.2f}%); may be pre-fix V100 FP16 metrics.json",
                    flush=True,
                )
            out[s] = val
    return out


def reconcile_against_logged(
    rb_by_seed: Mapping[str, Sequence[Mapping[str, object]]],
    cot_by_seed: Mapping[str, Sequence[Mapping[str, object]]],
    rb_targets: Mapping[str, Mapping[str, float]],
    cot_targets: Mapping[str, float],
    max_diff_pp: float = 0.5,
) -> Dict[str, object]:
    """Compare computed per-seed aggregates against logged metrics; fail if |diff| > max_diff_pp."""
    rb_diffs: Dict[str, Dict[str, Dict[str, float]]] = {}
    cot_diffs: Dict[str, Dict[str, float]] = {}
    violations: List[str] = []

    for s in ("s0", "s1", "s2"):
        rows = rb_by_seed[s]
        n = len(rows)
        overall_acc = sum(1 for r in rows if r["correct"]) / n
        computed = {"overall_acc": overall_acc}
        for tag, t_name in (
            ("ge_0.50", "valid_frac_ge_0.50"),
            ("ge_0.75", "valid_frac_ge_0.75"),
            ("eq_1.00", "valid_frac_eq_1.00"),
        ):
            fn = THRESHOLD_PREDICATES[t_name]
            acc_rows = [r for r in rows if fn(r)]
            rej_rows = [r for r in rows if not fn(r)]
            computed[f"cov_{tag}"] = len(acc_rows) / n
            computed[f"acc_{tag}"] = (sum(1 for r in acc_rows if r["correct"]) / len(acc_rows)) if acc_rows else 0.0
            computed[f"rej_{tag}"] = (sum(1 for r in rej_rows if r["correct"]) / len(rej_rows)) if rej_rows else 0.0

        rb_diffs[s] = {}
        for k, comp_v in computed.items():
            log_v = float(rb_targets[s][k])
            diff_pp = (comp_v - log_v) * 100.0
            rb_diffs[s][k] = {"computed": comp_v, "logged": log_v, "diff_pp": diff_pp}
            if abs(diff_pp) > max_diff_pp:
                violations.append(
                    f"Route B {s} {k}: computed={comp_v*100:.2f}% vs logged={log_v*100:.2f}% (diff={diff_pp:+.2f} pp > {max_diff_pp:.2f} pp)"
                )

    for s in ("s0", "s1", "s2"):
        rows = cot_by_seed[s]
        comp_v = sum(1 for r in rows if r["correct"]) / len(rows)
        log_v = float(cot_targets[s])
        diff_pp = (comp_v - log_v) * 100.0
        cot_diffs[s] = {"computed": comp_v, "logged": log_v, "diff_pp": diff_pp}
        if abs(diff_pp) > max_diff_pp:
            violations.append(
                f"CoT SFT {s} overall_acc: computed={comp_v*100:.2f}% vs logged={log_v*100:.2f}% (diff={diff_pp:+.2f} pp > {max_diff_pp:.2f} pp)"
            )

    return {
        "max_allowed_diff_pp": max_diff_pp,
        "passed": len(violations) == 0,
        "violations": violations,
        "route_b": rb_diffs,
        "cot_sft": cot_diffs,
    }


def _slice_stats(
    rb_rows: Sequence[Mapping[str, object]],
    cot_rows: Sequence[Mapping[str, object]],
    pred_fn: Callable[[Mapping[str, object]], bool],
    proxy_cot_flat: float = LOGGED_COT_SFT_MEAN,
) -> Dict[str, float]:
    n = len(rb_rows)
    mask = [bool(pred_fn(r)) for r in rb_rows]
    n_acc = sum(mask)
    n_flag = n - n_acc
    n_zero = sum(1 for r in rb_rows if int(r["n_decoded_steps"]) == 0)
    n_zero_flagged = sum(1 for r, m in zip(rb_rows, mask) if int(r["n_decoded_steps"]) == 0 and not m)
    if n_zero != n_zero_flagged:
        raise AssertionError(f"Expected all {n_zero} zero-step traces to be flagged, got {n_zero_flagged}")

    rb_all = sum(1 for r in rb_rows if r["correct"]) / n
    cot_all = sum(1 for c in cot_rows if c["correct"]) / n
    rb_acc_n = sum(1 for r, m in zip(rb_rows, mask) if m and r["correct"])
    rb_flag_n = sum(1 for r, m in zip(rb_rows, mask) if (not m) and r["correct"])
    cot_acc_n = sum(1 for c, m in zip(cot_rows, mask) if m and c["correct"])
    cot_flag_n = sum(1 for c, m in zip(cot_rows, mask) if (not m) and c["correct"])

    rb_acc = rb_acc_n / n_acc if n_acc > 0 else 0.0
    rb_flag = rb_flag_n / n_flag if n_flag > 0 else 0.0
    cot_acc = cot_acc_n / n_acc if n_acc > 0 else 0.0
    cot_flag = cot_flag_n / n_flag if n_flag > 0 else 0.0
    cov = n_acc / n
    emp_cascade = (rb_acc_n + cot_flag_n) / n
    proxy_logged = cov * rb_acc + (1.0 - cov) * proxy_cot_flat
    proxy_seed_cot = cov * rb_acc + (1.0 - cov) * cot_all

    return {
        "n_accepted": float(n_acc),
        "n_flagged": float(n_flag),
        "n_zero_decoded_steps": float(n_zero),
        "coverage": cov,
        "rb_acc_accepted": rb_acc,
        "rb_acc_flagged": rb_flag,
        "rb_acc_all": rb_all,
        "cot_acc_accepted": cot_acc,
        "cot_acc_flagged": cot_flag,
        "cot_acc_all": cot_all,
        "delta_accepted": rb_acc - cot_acc,
        "delta_flagged": rb_flag - cot_flag,
        "empirical_cascade_acc": emp_cascade,
        "proxy_cascade_logged_cot_mean": proxy_logged,
        "proxy_cascade_seed_cot": proxy_seed_cot,
        "empirical_minus_proxy_logged": emp_cascade - proxy_logged,
        "cot_flagged_minus_cot_all": cot_flag - cot_all,
        "cot_accepted_minus_cot_all": cot_acc - cot_all,
    }


def compute_all_statistics(
    rb_by_seed: Mapping[str, Sequence[Mapping[str, object]]],
    cot_by_seed: Mapping[str, Sequence[Mapping[str, object]]],
) -> Dict[str, object]:
    seeds = ("s0", "s1", "s2")

    # 1. Same-seed paired stats for all 3 thresholds
    same_seed: Dict[str, object] = {}
    for t_name in THRESHOLD_ORDER:
        fn = THRESHOLD_PREDICATES[t_name]
        per_seed = {s: _slice_stats(rb_by_seed[s], cot_by_seed[s], fn) for s in seeds}
        keys = list(per_seed["s0"].keys())
        summary = {k: _mean_std([per_seed[s][k] for s in seeds]) for k in keys}
        same_seed[t_name] = {
            "per_seed": per_seed,
            "summary_ddof1": summary,
            "logged_proxy_cascade_mean": LOGGED_PROXY_CASCADE_MEAN[t_name],
        }

    # 2. Cross-seed (3x3) sanity check for all 3 thresholds
    cross_seed_3x3: Dict[str, object] = {}
    for t_name in THRESHOLD_ORDER:
        fn = THRESHOLD_PREDICATES[t_name]
        matrix: Dict[str, Dict[str, Dict[str, float]]] = {}
        per_mask_avg: Dict[str, Dict[str, float]] = {}
        for rb_s in seeds:
            matrix[rb_s] = {}
            for cot_s in seeds:
                matrix[rb_s][cot_s] = _slice_stats(rb_by_seed[rb_s], cot_by_seed[cot_s], fn)
            keys = list(matrix[rb_s]["s0"].keys())
            per_mask_avg[rb_s] = {k: sum(matrix[rb_s][cs][k] for cs in seeds) / 3.0 for k in keys}
        keys = list(per_mask_avg["s0"].keys())
        summary_across_masks = {k: _mean_std([per_mask_avg[rs][k] for rs in seeds]) for k in keys}
        all9_summary = {
            k: _mean_std([matrix[rs][cs][k] for rs in seeds for cs in seeds]) for k in keys
        }
        cross_seed_3x3[t_name] = {
            "matrix": matrix,
            "per_rb_mask_mean_over_3_cot": per_mask_avg,
            "summary_across_3_masks_ddof1": summary_across_masks,
            "summary_across_all_9_pairs_ddof1": all9_summary,
        }

    # 3. 2x2 Agreement table on valid_frac == 1.00 accepted slice (same-seed paired)
    fn_100 = THRESHOLD_PREDICATES["valid_frac_eq_1.00"]
    agree_per_seed: Dict[str, Dict[str, object]] = {}
    tot_both = tot_rb_only = tot_cot_only = tot_neither = tot_n = 0
    for s in seeds:
        both = rb_only = cot_only = neither = 0
        for r, c in zip(rb_by_seed[s], cot_by_seed[s]):
            if not fn_100(r):
                continue
            rc = bool(r["correct"])
            cc = bool(c["correct"])
            if rc and cc:
                both += 1
            elif rc and not cc:
                rb_only += 1
            elif not rc and cc:
                cot_only += 1
            else:
                neither += 1
        n_acc = both + rb_only + cot_only + neither
        tot_both += both
        tot_rb_only += rb_only
        tot_cot_only += cot_only
        tot_neither += neither
        tot_n += n_acc
        agree_per_seed[s] = {
            "n_accepted": n_acc,
            "both_right": both,
            "rb_only_right": rb_only,
            "cot_only_right": cot_only,
            "both_wrong": neither,
            "pct_both_right": both / n_acc if n_acc else 0.0,
            "pct_rb_only_right": rb_only / n_acc if n_acc else 0.0,
            "pct_cot_only_right": cot_only / n_acc if n_acc else 0.0,
            "pct_both_wrong": neither / n_acc if n_acc else 0.0,
            "mcnemar_exact_p": exact_mcnemar_pvalue(rb_only, cot_only),
        }

    agreement_eq100 = {
        "per_seed": agree_per_seed,
        "summed_over_3_seeds": {
            "n_accepted_total": tot_n,
            "both_right": tot_both,
            "rb_only_right": tot_rb_only,
            "cot_only_right": tot_cot_only,
            "both_wrong": tot_neither,
            "pct_both_right": tot_both / tot_n if tot_n else 0.0,
            "pct_rb_only_right": tot_rb_only / tot_n if tot_n else 0.0,
            "pct_cot_only_right": tot_cot_only / tot_n if tot_n else 0.0,
            "pct_both_wrong": tot_neither / tot_n if tot_n else 0.0,
        },
        "mean_pct_ddof1": {
            k: _mean_std([float(agree_per_seed[s][k]) for s in seeds])
            for k in ("pct_both_right", "pct_rb_only_right", "pct_cot_only_right", "pct_both_wrong")
        },
        "mean_counts_ddof1": {
            k: _mean_std([float(agree_per_seed[s][k]) for s in seeds])
            for k in ("n_accepted", "both_right", "rb_only_right", "cot_only_right", "both_wrong")
        },
    }

    return {
        "same_seed_paired": same_seed,
        "cross_seed_3x3": cross_seed_3x3,
        "agreement_2x2_eq_1.00": agreement_eq100,
    }


def format_report(report: Mapping[str, object]) -> str:
    meta = report["meta"]
    rec = report["reconciliation"]
    stats = report["statistics"]
    lines: List[str] = [
        "=" * 126,
        " 3-Seed CoT SFT Accuracy on Route B Verified vs. Flagged Subsets (GSM8K-Aug Test, n=1,319)",
        "=" * 126,
        f"Host: {meta['hostname']} | GPU: {meta['gpu_name']} | Device: {meta['device']} | Dtype: {meta['dtype']}",
        f"Model: {meta['model_name']} | PyTorch: {meta['torch_version']} | Transformers: {meta['transformers_version']} | PEFT: {meta['peft_version']}",
        f"Alignment: PASS (n={report['alignment']['n_examples']}, indices=0..{report['alignment']['n_examples']-1}, exact gold & question match across all 6 checkpoints)",
        f"Reconciliation (|diff| <= {rec['max_allowed_diff_pp']:.2f} pp): {'PASS' if rec['passed'] else 'FAIL'}",
        "Zero-decoded-step rule: n_decoded_steps == 0 -> valid_frac=0.0, accepted=False on all 3 thresholds (flagged, not excluded).",
        "",
        "--- Reconciliation vs. Logged Aggregates ---",
        f"{'Model/Seed':<14s} | {'Metric':<12s} | {'Computed':>9s} | {'Logged':>9s} | {'Diff (pp)':>9s}",
        "-" * 66,
    ]
    for s in ("s0", "s1", "s2"):
        c = rec["cot_sft"][s]
        lines.append(
            f"{f'CoT SFT {s}':<14s} | {'overall_acc':<12s} | {c['computed']*100:8.2f}% | {c['logged']*100:8.2f}% | {c['diff_pp']:+8.2f}"
        )
    for s in ("s0", "s1", "s2"):
        for k in ("overall_acc", "cov_eq_1.00", "acc_eq_1.00", "rej_eq_1.00", "cov_ge_0.75", "acc_ge_0.75", "rej_ge_0.75", "cov_ge_0.50", "acc_ge_0.50", "rej_ge_0.50"):
            r = rec["route_b"][s][k]
            lines.append(
                f"{f'Route B {s}':<14s} | {k:<12s} | {r['computed']*100:8.2f}% | {r['logged']*100:8.2f}% | {r['diff_pp']:+8.2f}"
            )

    for t_name in THRESHOLD_ORDER:
        blk = stats["same_seed_paired"][t_name]
        sm = blk["summary_ddof1"]
        lines.extend([
            "",
            f"--- Same-Seed Paired Verified vs. Flagged: {t_name} (n=1,319) ---",
            f"{'Seed':<8s} | {'Acc/Flg (0/0)':<15s} | {'Cov':>6s} | {'RB Acc':>7s} | {'CoT Acc':>7s} | {'dAcc(pp)':>8s} | {'RB Flg':>7s} | {'CoT Flg':>7s} | {'dFlg(pp)':>8s} | {'EmpCasc':>7s} | {'PrxCasc':>7s}",
            "-" * 126,
        ])
        for s in ("s0", "s1", "s2"):
            ps = blk["per_seed"][s]
            lines.append(
                f"{s:<8s} | {int(ps['n_accepted']):3d}/{int(ps['n_flagged']):3d} ({int(ps['n_zero_decoded_steps']):2d})   | "
                f"{ps['coverage']*100:5.2f}% | {ps['rb_acc_accepted']*100:6.2f}% | {ps['cot_acc_accepted']*100:6.2f}% | "
                f"{ps['delta_accepted']*100:+7.2f}  | {ps['rb_acc_flagged']*100:6.2f}% | {ps['cot_acc_flagged']*100:6.2f}% | "
                f"{ps['delta_flagged']*100:+7.2f}  | {ps['empirical_cascade_acc']*100:6.2f}% | {ps['proxy_cascade_logged_cot_mean']*100:6.2f}%"
            )
        lines.append("-" * 126)
        lines.append(
            f"Mean±Std | {sm['n_accepted']['mean']:5.1f}±{sm['n_accepted']['std']:4.1f}/"
            f"{sm['n_flagged']['mean']:5.1f}±{sm['n_flagged']['std']:4.1f} "
            f"(0/0={sm['n_zero_decoded_steps']['mean']:.1f}±{sm['n_zero_decoded_steps']['std']:.1f}) | "
            f"Cov={sm['coverage']['mean']*100:.2f}±{sm['coverage']['std']*100:.2f}% | "
            f"RB_acc={sm['rb_acc_accepted']['mean']*100:.2f}±{sm['rb_acc_accepted']['std']*100:.2f}% | "
            f"CoT_acc={sm['cot_acc_accepted']['mean']*100:.2f}±{sm['cot_acc_accepted']['std']*100:.2f}% | "
            f"dAcc={sm['delta_accepted']['mean']*100:+.2f}±{sm['delta_accepted']['std']*100:.2f} pp"
        )
        lines.append(
            f"         | RB_flg={sm['rb_acc_flagged']['mean']*100:.2f}±{sm['rb_acc_flagged']['std']*100:.2f}% | "
            f"CoT_flg={sm['cot_acc_flagged']['mean']*100:.2f}±{sm['cot_acc_flagged']['std']*100:.2f}% | "
            f"dFlg={sm['delta_flagged']['mean']*100:+.2f}±{sm['delta_flagged']['std']*100:.2f} pp | "
            f"EmpCasc={sm['empirical_cascade_acc']['mean']*100:.2f}±{sm['empirical_cascade_acc']['std']*100:.2f}% | "
            f"Proxy({LOGGED_COT_SFT_MEAN:.4f})={sm['proxy_cascade_logged_cot_mean']['mean']*100:.2f}±{sm['proxy_cascade_logged_cot_mean']['std']*100:.2f}% "
            f"(diff={sm['empirical_minus_proxy_logged']['mean']*100:+.2f} pp)"
        )

    lines.extend([
        "",
        "--- Cross-Seed (3x3) Sanity Check: Each RB Mask vs. Mean of All 3 CoT SFT Seeds ---",
        f"{'Threshold':<20s} | {'RB_acc':>13s} | {'CoT_acc(3x3)':>13s} | {'dAcc (pp)':>13s} | {'CoT_flg(3x3)':>13s} | {'EmpCasc(3x3)':>13s}",
        "-" * 102,
    ])
    for t_name in THRESHOLD_ORDER:
        cs = stats["cross_seed_3x3"][t_name]["summary_across_3_masks_ddof1"]
        lines.append(
            f"{t_name:<20s} | "
            f"{cs['rb_acc_accepted']['mean']*100:5.2f}±{cs['rb_acc_accepted']['std']*100:4.2f}% | "
            f"{cs['cot_acc_accepted']['mean']*100:5.2f}±{cs['cot_acc_accepted']['std']*100:4.2f}% | "
            f"{cs['delta_accepted']['mean']*100:+5.2f}±{cs['delta_accepted']['std']*100:4.2f}  | "
            f"{cs['cot_acc_flagged']['mean']*100:5.2f}±{cs['cot_acc_flagged']['std']*100:4.2f}% | "
            f"{cs['empirical_cascade_acc']['mean']*100:5.2f}±{cs['empirical_cascade_acc']['std']*100:4.2f}%"
        )

    ag = stats["agreement_2x2_eq_1.00"]
    lines.extend([
        "",
        "--- 2x2 Agreement Table on valid_frac == 1.00 Accepted Slice (Same-Seed Paired) ---",
        f"{'Seed':<8s} | {'n_acc':>5s} | {'Both Right':>15s} | {'RB Only':>15s} | {'CoT Only':>15s} | {'Both Wrong':>15s} | {'McNemar p':>11s}",
        "-" * 102,
    ])
    for s in ("s0", "s1", "s2"):
        a = ag["per_seed"][s]
        lines.append(
            f"{s:<8s} | {a['n_accepted']:5d} | "
            f"{a['both_right']:4d} ({a['pct_both_right']*100:5.2f}%)  | "
            f"{a['rb_only_right']:4d} ({a['pct_rb_only_right']*100:5.2f}%)  | "
            f"{a['cot_only_right']:4d} ({a['pct_cot_only_right']*100:5.2f}%)  | "
            f"{a['both_wrong']:4d} ({a['pct_both_wrong']*100:5.2f}%)  | "
            f"{a['mcnemar_exact_p']:11.4g}"
        )
    su = ag["summed_over_3_seeds"]
    lines.append("-" * 102)
    lines.append(
        f"{'Sum/3s':<8s} | {su['n_accepted_total']:5d} | "
        f"{su['both_right']:4d} ({su['pct_both_right']*100:5.2f}%)  | "
        f"{su['rb_only_right']:4d} ({su['pct_rb_only_right']*100:5.2f}%)  | "
        f"{su['cot_only_right']:4d} ({su['pct_cot_only_right']*100:5.2f}%)  | "
        f"{su['both_wrong']:4d} ({su['pct_both_wrong']*100:5.2f}%)  | {'-':>11s}"
    )

    p100 = stats["same_seed_paired"]["valid_frac_eq_1.00"]["summary_ddof1"]
    lines.extend([
        "",
        "--- Section 4.3 Summary (valid_frac == 1.00, 3-seed mean ± sample std) ---",
        f"CoT verified (accepted): {p100['cot_acc_accepted']['mean']*100:.2f} ± {p100['cot_acc_accepted']['std']*100:.2f}% "
        f"(vs Route B {p100['rb_acc_accepted']['mean']*100:.2f} ± {p100['rb_acc_accepted']['std']*100:.2f}%, delta {p100['delta_accepted']['mean']*100:+.2f} pp)",
        f"CoT flagged (escalated): {p100['cot_acc_flagged']['mean']*100:.2f} ± {p100['cot_acc_flagged']['std']*100:.2f}% "
        f"(empirical cascade {p100['empirical_cascade_acc']['mean']*100:.2f} ± {p100['empirical_cascade_acc']['std']*100:.2f}% vs proxy {p100['proxy_cascade_logged_cot_mean']['mean']*100:.2f}%)",
        "=" * 126,
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(
        description="Read-only 3-seed CoT SFT accuracy on Route B verified vs. flagged subsets"
    )
    p.add_argument(
        "--route-b-dirs",
        nargs="+",
        default=[
            "outputs/m3_route_b_10ep_s0",
            "outputs/m3_route_b_10ep_s1",
            "outputs/m3_route_b_10ep_s2",
        ],
    )
    p.add_argument(
        "--cot-dirs",
        nargs="+",
        default=[
            "outputs/m3_cot_10ep_s0",
            "outputs/m3_cot_10ep_s1",
            "outputs/m3_cot_10ep_s2",
        ],
    )
    p.add_argument("--model-name", default="meta-llama/Llama-3.2-1B-Instruct")
    p.add_argument(
        "--rb-risk-cov-json",
        default=None,
        help="Optional refreshed Route B risk-coverage JSON; defaults to None (uses LOGGED_RB_RISK_COV_DEFAULT, avoiding stale outputs/route_b_verifier_risk_coverage.json).",
    )
    p.add_argument("--rb-batch-size", type=int, default=32)
    p.add_argument("--rb-max-new-tokens", type=int, default=24)
    p.add_argument("--cot-batch-size", type=int, default=32)
    p.add_argument("--cot-max-new-tokens", type=int, default=160)
    p.add_argument("--max-diff-pp", type=float, default=0.5)
    p.add_argument("--allow-reconciliation-mismatch", action="store_true")
    p.add_argument("--out-json", default="outputs/cot_verified_flagged_split.json")
    p.add_argument("--out-txt", default="outputs/cot_verified_flagged_split.txt")
    args = p.parse_args()

    import peft
    import torch
    import transformers

    from dlm.data.gsm8k_aug import load_gsm8k_aug_splits

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = (
        device.type == "cuda"
        and torch.cuda.get_device_capability(device)[0] >= 8
        and torch.cuda.is_bf16_supported()
    )
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device.type == "cuda" else torch.float32)

    gpu_name = _query_gpu_name()
    hostname = socket.gethostname()
    print(
        f"[cot-split] host={hostname} gpu={gpu_name} device={device} dtype={dtype} model={args.model_name}",
        flush=True,
    )

    # Load official GSM8K-Aug Test split once (seed=0 matches eval_verifier_risk_coverage.py;
    # extra_dev_size=0 means test split is independent of seed).
    test_exs = list(load_gsm8k_aug_splits(mode="cot", seed=0)["test"])
    if len(test_exs) != 1319:
        raise RuntimeError(f"Expected 1,319 GSM8K-Aug test examples, got {len(test_exs)}")

    rb_by_seed: Dict[str, List[Dict[str, object]]] = {}
    cot_by_seed: Dict[str, List[Dict[str, object]]] = {}
    timings: Dict[str, float] = {}
    rb_max_lat_fwd: Dict[str, int] = {}

    for i, rd_str in enumerate(args.route_b_dirs):
        rd = Path(rd_str)
        st = _seed_tag(rd, i)
        print(f"[cot-split] Running read-only Route B {st} ({rd})...", flush=True)
        recs, sec, max_lat = run_route_b_seed(
            rd,
            test_exs,
            model_name=args.model_name,
            batch_size=args.rb_batch_size,
            max_new_tokens=args.rb_max_new_tokens,
            device=device,
            dtype=dtype,
        )
        rb_by_seed[st] = recs
        timings[f"route_b_{st}_sec"] = sec
        rb_max_lat_fwd[st] = max_lat
        n_ok = sum(1 for r in recs if r["correct"])
        n_100 = sum(1 for r in recs if r["accepted_eq100"])
        n_0 = sum(1 for r in recs if int(r["n_decoded_steps"]) == 0)
        print(
            f"[cot-split] Route B {st}: E2E={n_ok/len(recs)*100:.2f}% | eq1.00={n_100}/{len(recs)} ({n_100/len(recs)*100:.2f}%) | 0/0={n_0} | {sec:.1f}s",
            flush=True,
        )

    for i, cd_str in enumerate(args.cot_dirs):
        cd = Path(cd_str)
        st = _seed_tag(cd, i)
        print(f"[cot-split] Running read-only CoT SFT {st} ({cd})...", flush=True)
        recs, sec = run_cot_sft_seed(
            cd,
            test_exs,
            model_name=args.model_name,
            batch_size=args.cot_batch_size,
            max_new_tokens=args.cot_max_new_tokens,
            device=device,
            dtype=dtype,
        )
        cot_by_seed[st] = recs
        timings[f"cot_sft_{st}_sec"] = sec
        n_ok = sum(1 for r in recs if r["correct"])
        print(
            f"[cot-split] CoT SFT {st}: E2E={n_ok/len(recs)*100:.2f}% | {sec:.1f}s",
            flush=True,
        )

    # Mandatory Step 3 alignment & reconciliation assertions
    alignment = assert_alignment(rb_by_seed, cot_by_seed, expected_n=len(test_exs))
    rb_targets = load_logged_rb_targets(Path(args.rb_risk_cov_json) if args.rb_risk_cov_json else None)
    cot_targets = load_logged_cot_targets([Path(x) for x in args.cot_dirs])
    reconciliation = reconcile_against_logged(
        rb_by_seed,
        cot_by_seed,
        rb_targets,
        cot_targets,
        max_diff_pp=args.max_diff_pp,
    )

    stats = compute_all_statistics(rb_by_seed, cot_by_seed)

    report = {
        "dataset": "gsm8k_aug_test",
        "n_examples": len(test_exs),
        "meta": {
            "hostname": hostname,
            "gpu_name": gpu_name,
            "device": str(device),
            "dtype": str(dtype),
            "model_name": args.model_name,
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "peft_version": peft.__version__,
            "rb_batch_size": args.rb_batch_size,
            "rb_max_new_tokens": args.rb_max_new_tokens,
            "rb_max_n_latent_forward": rb_max_lat_fwd,
            "cot_batch_size": args.cot_batch_size,
            "cot_max_new_tokens": args.cot_max_new_tokens,
            "timings_sec": timings,
            "zero_decoded_steps_rule": "n_decoded_steps == 0 -> valid_frac = 0.0, accepted = False (flagged) for all thresholds (==1.00, >=0.75, >=0.50); not excluded from n=1,319.",
        },
        "alignment": alignment,
        "reconciliation": reconciliation,
        "statistics": stats,
        "per_example": {
            "route_b": rb_by_seed,
            "cot_sft": cot_by_seed,
        },
    }

    _atomic_write_text(Path(args.out_json), json.dumps(report, indent=2))
    txt = format_report(report)
    _atomic_write_text(Path(args.out_txt), txt)
    print("\n" + txt, flush=True)

    if not reconciliation["passed"] and not args.allow_reconciliation_mismatch:
        msg = "Reconciliation failed (> %.2f pp diff):\n  - " % args.max_diff_pp + "\n  - ".join(reconciliation["violations"])
        raise SystemExit(msg)


if __name__ == "__main__":
    main()
