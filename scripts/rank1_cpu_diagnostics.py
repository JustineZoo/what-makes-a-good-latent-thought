#!/usr/bin/env python3
"""Rank 1 CPU-only diagnostics:
1. Decompose Route B's Idea-2 `operand_copied_error` bucket (100/400 in Job 1144341),
   including the 8 traces that reverted to y_base after local operand uptake.
2. Compute Dilgren & Wiegreffe (2026, arXiv:2604.04902v2) First Match & Stable Match
   metrics for non-CODI models from saved 1145125 (GSM8K-Aug) and 1144325 (ProsQA)
   early-stop JSONLs, and report saved-artifact availability for Incorrect-Predictions Top-10.

Read-only on inputs; writes strictly to --out-dir (default: outputs/rank1_diagnostics_20261227).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from dlm.eval.gsm8k_metrics import extract_steps, nums_equal

DEFAULT_AUDIT_DIR = "outputs/causal_audit"
DEFAULT_OUT_DIR = "outputs/rank1_diagnostics_20261227"

_NUM_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")

NON_CODI_EARLYSTOP_FILES: Tuple[Tuple[str, str], ...] = (
    ("gsm8k_route_b", "gsm8k_route_b_earlystop.jsonl"),
    ("gsm8k_colar_ca", "gsm8k_colar_ca_earlystop.jsonl"),
    ("prosqa_route_b", "prosqa_route_b_earlystop.jsonl"),
    ("prosqa_colar_ca", "prosqa_colar_ca_earlystop.jsonl"),
)


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text)
    tmp.replace(path)


def _norm_pred(pred: Any, is_math: bool) -> str:
    s = str(pred or "").strip()
    if is_math:
        s_clean = s.replace(",", "").strip()
        try:
            v = float(s_clean)
            if math.isfinite(v):
                return f"__NUM__:{v:.12g}"
        except ValueError:
            pass
    return re.sub(r"\s+", " ", s.lower()).rstrip(".,;:")


def _preds_match(a: Any, b: Any, is_math: bool) -> bool:
    if is_math:
        sa = str(a or "").replace(",", "").strip()
        sb = str(b or "").replace(",", "").strip()
        try:
            fa, fb = float(sa), float(sb)
            if math.isfinite(fa) and math.isfinite(fb):
                return nums_equal(fa, fb)
        except ValueError:
            pass
    return _norm_pred(a, is_math=False) == _norm_pred(b, is_math=False)


def _extract_nums(text: str) -> List[float]:
    out: List[float] = []
    for tok in _NUM_RE.findall(str(text)):
        try:
            v = float(tok)
            if math.isfinite(v):
                out.append(v)
        except ValueError:
            pass
    return out


def _eval_step_arith(expr: str) -> Optional[float]:
    """Safely evaluate simple arithmetic expressions like '5*6*.5' or '16/2'."""
    s = expr.replace(" ", "").replace("×", "*").replace("÷", "/").replace("−", "-")
    if not s or not re.fullmatch(r"[0-9+\-*/().]+", s):
        return None
    try:
        import ast

        tree = ast.parse(s, mode="eval")

        def _ev(node: ast.AST) -> float:
            if isinstance(node, ast.Expression):
                return _ev(node.body)
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
                return float(node.value)
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
                v = _ev(node.operand)
                return -v if isinstance(node.op, ast.USub) else v
            if isinstance(node, ast.BinOp):
                lv, rv = _ev(node.left), _ev(node.right)
                if isinstance(node.op, ast.Add):
                    return lv + rv
                if isinstance(node.op, ast.Sub):
                    return lv - rv
                if isinstance(node.op, ast.Mult):
                    return lv * rv
                if isinstance(node.op, ast.Div):
                    return lv / rv if rv != 0.0 else float("nan")
            raise ValueError("unsupported AST")

        val = _ev(tree)
        return val if math.isfinite(val) else None
    except Exception:
        return None


def classify_oce_row(
    row: Mapping[str, Any],
    cache_row: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Classify one `operand_copied_error` record into mutually exclusive primary failure mode."""
    sem = row["semantic_edit"]
    pred_num = sem.get("pred_num")
    y_base = row.get("y_base")
    y_cf = row.get("y_cf")
    v_orig = row.get("v_orig")
    v_cf = row.get("v_cf")
    chunk_j = int(row.get("chunk_j", -1))
    edited_step_idx = chunk_j // 2  # 0-based step index whose R=4 result was edited

    pred_eq_ybase = (
        pred_num is not None
        and y_base is not None
        and nums_equal(float(pred_num), float(y_base))
    )
    pred_is_none = pred_num is None or (isinstance(pred_num, float) and not math.isfinite(pred_num))
    base_n_lat = int(row["pos_control"]["n_latent"])
    sem_n_lat = int(sem["n_latent"])
    len_changed = sem_n_lat != base_n_lat

    decoded_trace = str(sem.get("decoded_trace", ""))
    parsed_steps = extract_steps(decoded_trace)  # list[(expr, val_str)]
    base_steps = extract_steps(str(cache_row.get("decoded_trace", ""))) if cache_row else []
    downstream_steps = parsed_steps[edited_step_idx + 1 :] if edited_step_idx + 1 <= len(parsed_steps) else []

    invalid_expr_res = 0
    expr_match_final = False
    stale_v_orig_used = False
    used_v_cf_in_downstream = False
    last_step_val: Optional[float] = None
    first_bad_step_idx: Optional[int] = None
    for s_i, (expr, v_str, parsed_v) in enumerate(parsed_steps):
        eval_v = _eval_step_arith(expr)
        if s_i > edited_step_idx:
            nums_in_expr = _extract_nums(expr)
            if v_cf is not None and any(nums_equal(x, float(v_cf)) for x in nums_in_expr):
                used_v_cf_in_downstream = True
            if v_orig is not None and any(nums_equal(x, float(v_orig)) for x in nums_in_expr):
                stale_v_orig_used = True
            if eval_v is None or parsed_v is None or not nums_equal(eval_v, parsed_v):
                invalid_expr_res += 1
                if first_bad_step_idx is None:
                    first_bad_step_idx = s_i
        if s_i == len(parsed_steps) - 1:
            last_step_val = parsed_v
            if pred_num is not None and parsed_v is not None and nums_equal(parsed_v, float(pred_num)):
                expr_match_final = True

    # Check if downstream trace ended at y_cf while final answer head disagreed
    last_step_eq_ycf = (
        last_step_val is not None and y_cf is not None and nums_equal(last_step_val, float(y_cf))
    )
    last_step_eq_ybase = (
        last_step_val is not None and y_base is not None and nums_equal(last_step_val, float(y_base))
    )
    step_count_changed = bool(base_steps) and len(parsed_steps) != len(base_steps)

    # Check error magnitude relative to y_cf
    err_vs_ycf = (float(pred_num) - float(y_cf)) if (not pred_is_none and y_cf is not None) else None
    err_eq_delta_v = (
        err_vs_ycf is not None
        and v_orig is not None
        and v_cf is not None
        and nums_equal(abs(err_vs_ycf), abs(float(v_cf) - float(v_orig)))
    )
    err_sign_flip = (
        not pred_is_none
        and y_cf is not None
        and float(y_cf) != 0.0
        and nums_equal(float(pred_num), -float(y_cf))
    )
    err_off_by_one = err_vs_ycf is not None and nums_equal(abs(err_vs_ycf), 1.0)
    err_scale_pow10 = False
    if not pred_is_none and y_cf is not None and float(y_cf) != 0.0 and float(pred_num) != 0.0:
        ratio = abs(float(pred_num) / float(y_cf))
        err_scale_pow10 = any(nums_equal(ratio, p) for p in (0.1, 10.0, 0.01, 100.0))

    # Primary mutually exclusive mechanism label (clear priority order)
    if pred_is_none:
        primary = "non_numeric_or_empty_pred"
    elif last_step_eq_ycf and not nums_equal(float(pred_num), float(y_cf)):
        primary = "final_head_ignores_ycf_trace"
    elif pred_eq_ybase:
        if last_step_eq_ybase and stale_v_orig_used:
            primary = "reverted_ybase_stale_v_orig"
        elif last_step_eq_ybase and invalid_expr_res > 0:
            primary = "reverted_ybase_arith_cancellation_or_err"
        elif last_step_eq_ybase:
            primary = "reverted_ybase_other_trace"
        else:
            primary = "reverted_ybase_head_only"
    elif step_count_changed or len_changed:
        primary = "length_or_step_count_shift"
    elif stale_v_orig_used and not used_v_cf_in_downstream:
        primary = "stale_v_orig_in_downstream"
    elif invalid_expr_res > 0 and expr_match_final:
        primary = "downstream_arith_error_propagated"
    elif invalid_expr_res > 0:
        primary = "downstream_arith_error_plus_head_mismatch"
    elif not expr_match_final and parsed_steps:
        primary = "valid_downstream_steps_wrong_final_head"
    elif not downstream_steps:
        primary = "no_downstream_steps_wrong_final"
    else:
        primary = "other_semantic_error"

    return {
        "idx": int(row["idx"]),
        "t": int(row["t"]),
        "chunk_j": chunk_j,
        "edited_step_idx": edited_step_idx,
        "v_orig": v_orig,
        "v_cf": v_cf,
        "y_base": y_base,
        "y_cf": y_cf,
        "pred": sem.get("pred"),
        "pred_num": pred_num,
        "pred_eq_ybase": bool(pred_eq_ybase),
        "err_vs_ycf": err_vs_ycf,
        "err_eq_delta_v": bool(err_eq_delta_v),
        "err_sign_flip": bool(err_sign_flip),
        "err_off_by_one": bool(err_off_by_one),
        "err_scale_pow10": bool(err_scale_pow10),
        "base_n_lat": base_n_lat,
        "sem_n_lat": sem_n_lat,
        "len_changed": bool(len_changed),
        "n_base_steps": len(base_steps),
        "n_sem_steps": len(parsed_steps),
        "step_count_changed": bool(step_count_changed),
        "cf_valid_frac": sem.get("cf_valid_frac"),
        "cf_downstream_valid_steps": sem.get("cf_downstream_valid_steps"),
        "n_downstream_invalid_expr": invalid_expr_res,
        "first_bad_step_idx": first_bad_step_idx,
        "used_v_cf_in_downstream": bool(used_v_cf_in_downstream),
        "stale_v_orig_used": bool(stale_v_orig_used),
        "expr_match_final": bool(expr_match_final),
        "last_step_eq_ycf": bool(last_step_eq_ycf),
        "last_step_eq_ybase": bool(last_step_eq_ybase),
        "primary_mechanism": primary,
        "decoded_trace": decoded_trace,
        "base_trace": str(cache_row.get("decoded_trace", "")) if cache_row else "",
        "cf_chunk_txt": row.get("cf_chunk_txt", ""),
        "orig_chunk_txt": row.get("orig_chunk_txt", ""),
        "ambiguous_with_q_const": bool(row.get("ambiguous_with_q_const", False)),
    }


def decompose_route_b_oce(audit_dir: Path) -> Dict[str, Any]:
    sem_path = audit_dir / "gsm8k_route_b_semantic.jsonl"
    cache_path = audit_dir / "gsm8k_route_b_cache_test.jsonl"
    sem_rows = read_jsonl(sem_path)
    cache_by_idx = (
        {int(r["idx"]): r for r in read_jsonl(cache_path)} if cache_path.exists() else {}
    )
    u_rows = [r for r in sem_rows if r.get("has_unique_y_cf")]
    outcome_counts = Counter(str(r["semantic_edit"]["outcome_class"]) for r in u_rows)
    oce_rows = [r for r in u_rows if r["semantic_edit"]["outcome_class"] == "operand_copied_error"]
    details = [classify_oce_row(r, cache_by_idx.get(int(r["idx"]))) for r in oce_rows]
    ybase_8 = [d for d in details if d["pred_eq_ybase"]]
    return {
        "source_file": str(sem_path),
        "n_eligible_all": len(sem_rows),
        "n_unique_y_cf": len(u_rows),
        "outcome_counts_unique_ycf": dict(outcome_counts),
        "n_oce": len(details),
        "n_oce_pred_eq_ybase": len(ybase_8),
        "primary_mechanism_counts": dict(Counter(d["primary_mechanism"] for d in details)),
        "primary_mechanism_ybase_counts": dict(Counter(d["primary_mechanism"] for d in ybase_8)),
        "flag_counts": {
            "len_changed": sum(1 for d in details if d["len_changed"]),
            "step_count_changed": sum(1 for d in details if d["step_count_changed"]),
            "used_v_cf_in_downstream": sum(1 for d in details if d["used_v_cf_in_downstream"]),
            "stale_v_orig_used": sum(1 for d in details if d["stale_v_orig_used"]),
            "has_downstream_invalid_expr": sum(1 for d in details if d["n_downstream_invalid_expr"] > 0),
            "expr_match_final": sum(1 for d in details if d["expr_match_final"]),
            "last_step_eq_ycf": sum(1 for d in details if d["last_step_eq_ycf"]),
            "last_step_eq_ybase": sum(1 for d in details if d["last_step_eq_ybase"]),
            "err_eq_delta_v": sum(1 for d in details if d["err_eq_delta_v"]),
            "err_off_by_one": sum(1 for d in details if d["err_off_by_one"]),
            "err_sign_flip": sum(1 for d in details if d["err_sign_flip"]),
            "err_scale_pow10": sum(1 for d in details if d["err_scale_pow10"]),
            "ambiguous_with_q_const": sum(1 for d in details if d["ambiguous_with_q_const"]),
        },
        "by_t": dict(sorted(Counter(str(d["t"]) for d in details).items(), key=lambda kv: int(kv[0]))),
        "by_edited_step_idx": dict(
            sorted(Counter(str(d["edited_step_idx"]) for d in details).items(), key=lambda kv: int(kv[0]))
        ),
        "mean_base_n_lat": statistics.mean([d["base_n_lat"] for d in details]) if details else float("nan"),
        "mean_sem_n_lat": statistics.mean([d["sem_n_lat"] for d in details]) if details else float("nan"),
        "mean_cf_valid_frac": (
            statistics.mean([float(d["cf_valid_frac"]) for d in details if d["cf_valid_frac"] is not None])
            if details
            else float("nan")
        ),
        "ybase_reverted_records": ybase_8,
        "all_oce_records": details,
        "sample_per_mechanism": {
            mech: [d for d in details if d["primary_mechanism"] == mech][:2]
            for mech in sorted({d["primary_mechanism"] for d in details})
        },
    }


def _stats_summary(vals: Sequence[float]) -> Dict[str, Any]:
    xs = [float(x) for x in vals if math.isfinite(float(x))]
    if not xs:
        return {"n": 0, "mean": None, "std_ddof0": None, "std_ddof1": None, "median": None, "min": None, "max": None}
    xs_sorted = sorted(xs)
    n = len(xs_sorted)
    med = statistics.median(xs_sorted)
    return {
        "n": n,
        "mean": statistics.mean(xs_sorted),
        "std_ddof0": statistics.pstdev(xs_sorted),
        "std_ddof1": statistics.stdev(xs_sorted) if n >= 2 else 0.0,
        "median": med,
        "q25": xs_sorted[max(0, int(0.25 * (n - 1)))],
        "q75": xs_sorted[max(0, int(0.75 * (n - 1)))],
        "min": xs_sorted[0],
        "max": xs_sorted[-1],
    }


def compute_first_and_stable_match(
    rows: Sequence[Mapping[str, Any]],
    is_math: bool,
    cache_by_idx: Optional[Mapping[int, Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """Compute Dilgren & Wiegreffe (2604.04902v2) First Match & Stable Match.

    Definitions (verbatim from 2604.04902v2 §4.1):
      - First match: minimum l at which pred(l) matches pred(L_full).
      - Stable match: minimum l at which pred(l') matches pred(L_full) for all l' >= l.
    Note: saved 1145125/1144325 JSONLs cover k in {1..min(12, L_full)}, so k=0 is absent
    and examples with L_full > 12 (missing k==L_full) are excluded and counted explicitly.
    """
    by_idx: Dict[int, List[Mapping[str, Any]]] = {}
    for r in rows:
        by_idx.setdefault(int(r["idx"]), []).append(r)

    def _agg_subset(items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        return {
            "n_included": len(items),
            "first_match_k": _stats_summary([x["first_k"] for x in items]),
            "first_match_pct_of_L": _stats_summary([x["first_pct"] for x in items]),
            "stable_match_k": _stats_summary([x["stable_k"] for x in items]),
            "stable_match_pct_of_L": _stats_summary([x["stable_pct"] for x in items]),
            "stable_minus_first_k": _stats_summary([x["stable_k"] - x["first_k"] for x in items]),
            "stable_minus_first_pct": _stats_summary([x["stable_pct"] - x["first_pct"] for x in items]),
            "first_eq_k1_rate": (sum(1 for x in items if x["first_k"] == 1) / len(items)) if items else None,
            "first_eq_full_rate": (sum(1 for x in items if x["first_k"] == x["L"]) / len(items)) if items else None,
            "stable_eq_full_rate": (sum(1 for x in items if x["stable_k"] == x["L"]) / len(items)) if items else None,
            "unstable_after_first_rate": (sum(1 for x in items if x["stable_k"] > x["first_k"]) / len(items)) if items else None,
        }

    records: List[Dict[str, Any]] = []
    n_excluded_no_full = 0
    n_excluded_gaps = 0
    n_cache_full_mismatch = 0

    for idx in sorted(by_idx.keys()):
        rs = sorted(by_idx[idx], key=lambda x: int(x["k"]))
        L = int(rs[0]["n_latent_pred"])
        k_map = {int(r["k"]): r for r in rs}
        if L not in k_map:
            n_excluded_no_full += 1
            continue
        expected_ks = list(range(1, L + 1))
        if any(k not in k_map for k in expected_ks):
            n_excluded_gaps += 1
            continue
        full_row = k_map[L]
        full_pred = full_row["pred"]
        if cache_by_idx is not None and idx in cache_by_idx:
            c_rec = cache_by_idx[idx]
            c_pred = c_rec.get("pred_extracted", c_rec.get("pred", c_rec.get("pred_raw")))
            if not _preds_match(full_pred, c_pred, is_math=is_math):
                n_cache_full_mismatch += 1

        matches = [_preds_match(k_map[k]["pred"], full_pred, is_math=is_math) for k in expected_ks]
        assert matches[-1] is True
        first_k = next(k for k, ok in zip(expected_ks, matches) if ok)
        # Stable match: smallest k such that matches[k-1:] are all True
        stable_k = L
        for pos in range(L - 1, -1, -1):
            if matches[pos]:
                stable_k = expected_ks[pos]
            else:
                break
        records.append(
            {
                "idx": idx,
                "L": L,
                "first_k": first_k,
                "stable_k": stable_k,
                "first_pct": 100.0 * first_k / L,
                "stable_pct": 100.0 * stable_k / L,
                "gold_correct": bool(full_row["gold_correct"]),
                "full_row_correct": bool(full_row["correct"]),
            }
        )

    l6_items = [x for x in records if x["L"] == 6]
    corr_items = [x for x in records if x["full_row_correct"]]
    wrong_items = [x for x in records if not x["full_row_correct"]]
    return {
        "n_total_examples": len(by_idx),
        "n_included": len(records),
        "n_excluded_missing_k_eq_L": n_excluded_no_full,
        "n_excluded_missing_intermediate_k": n_excluded_gaps,
        "n_cache_full_pred_mismatch": n_cache_full_mismatch,
        "k0_available": False,
        "all_included": _agg_subset(records),
        "fixed_L6": _agg_subset(l6_items),
        "correct_only": _agg_subset(corr_items),
        "incorrect_only": _agg_subset(wrong_items),
    }


def check_top10_saved_availability(audit_dir: Path) -> Dict[str, Any]:
    """Scan outputs/causal_audit/ filenames and earlystop keys for any saved logits / top-10 arrays."""
    files = sorted(p.name for p in audit_dir.iterdir() if p.is_file())
    logit_hits = [f for f in files if any(tok in f.lower() for tok in ("logit", "top10", "top_10", "topk", "probs", "vocab"))]
    return {
        "status": "UNVERIFIED_MISSING_SAVED_DATA",
        "reason": (
            "1145125 (GSM8K-Aug) and 1144325 (ProsQA) early-stop JSONLs only saved greedy `pred`, "
            "`first_ans_tok_entropy`, and `first_ans_tok_kl_from_prev` — no full logits, probability vectors, "
            "or top-10 vocabulary projections were saved. Computing Dilgren & Wiegreffe (2604.04902v2) Table 14 "
            "Incorrect-Predictions Top-10 requires a forward pass over incorrect test examples."
        ),
        "matching_filenames_in_causal_audit": logit_hits,
    }


def run(audit_dir: Path, out_dir: Path) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    oce = decompose_route_b_oce(audit_dir)

    earlystop_metrics: Dict[str, Any] = {}
    for mk, fname in NON_CODI_EARLYSTOP_FILES:
        ep = audit_dir / fname
        if not ep.exists():
            earlystop_metrics[mk] = {"status": "MISSING_FILE", "path": str(ep)}
            continue
        is_math = mk.startswith("gsm8k_")
        cp = audit_dir / f"{mk}_cache_test.jsonl"
        cache_by_idx = {int(r["idx"]): r for r in read_jsonl(cp)} if cp.exists() else None
        rows = read_jsonl(ep)
        earlystop_metrics[mk] = compute_first_and_stable_match(rows, is_math=is_math, cache_by_idx=cache_by_idx)

    top10_check = check_top10_saved_availability(audit_dir)

    payload = {
        "audit_dir": str(audit_dir),
        "route_b_oce_1144341": oce,
        "dilgren_earlystop_non_codi": earlystop_metrics,
        "dilgren_incorrect_top10": top10_check,
        "notes": {
            "codi_excluded": "Legacy CODI slices of 1145125/1144325 are excluded (quarantined pending faithful CODI runs).",
            "ddof_convention": "Both ddof=0 (population) and ddof=1 (sample) std are reported explicitly.",
            "k0_disclosure": "Saved 1145125/1144325 JSONLs start at k=1 (no k=0 rows); examples with L_pred > 12 are excluded and counted.",
        },
    }

    atomic_write_text(out_dir / "rank1_diagnostics.json", json.dumps(payload, indent=2))

    # Human-readable summary report
    lines: List[str] = [
        "=" * 96,
        "Rank 1 CPU Diagnostics (Non-CODI): Idea-2 OCE Decomposition + Dilgren Early-Stop Metrics",
        "=" * 96,
        "",
        f"## 1. Route B Idea-2 `operand_copied_error` Decomposition (1144341, n_oce={oce['n_oce']}/{oce['n_unique_y_cf']}, y_base_reverted={oce['n_oce_pred_eq_ybase']})",
        f"Outcome counts (unique y_cf): {oce['outcome_counts_unique_ycf']}",
        f"Primary mechanisms (all {oce['n_oce']}):",
    ]
    for mech, cnt in sorted(oce["primary_mechanism_counts"].items(), key=lambda kv: (-kv[1], kv[0])):
        lines.append(f"  - {mech:<42s}: {cnt:3d} ({cnt/max(1,oce['n_oce'])*100:5.1f}%)")
    lines.append(f"Flags across all {oce['n_oce']}: {oce['flag_counts']}")
    lines.append(f"Edited step idx (0-based): {oce['by_edited_step_idx']} | t: {oce['by_t']}")
    lines.append(f"Mean #L: base={oce['mean_base_n_lat']:.2f} vs sem={oce['mean_sem_n_lat']:.2f} | mean cf_valid_frac={oce['mean_cf_valid_frac']:.3f}")
    lines.append(f"\nExact {oce['n_oce_pred_eq_ybase']} traces inside OCE where pred == y_base:")
    for d in oce["ybase_reverted_records"]:
        lines.append(
            f"  idx={d['idx']:4d} t={d['t']} (step {d['edited_step_idx']}) "
            f"{d['orig_chunk_txt']}->{d['cf_chunk_txt']} | y_base={d['y_base']} y_cf={d['y_cf']} pred={d['pred']} "
            f"| mech={d['primary_mechanism']} | trace={d['decoded_trace']!r}"
        )

    lines.append("\n## 2. Dilgren & Wiegreffe (2604.04902v2) First Match & Stable Match (Non-CODI, k=1..L; k=0 absent)")
    lines.append(
        f"{'Model':<16s} | {'Slice':<10s} | {'n/tot':>10s} | {'First k (ddof=1)':>18s} | {'First %RT':>17s} | {'Stable k':>18s} | {'Stable %RT':>17s} | {'Unstab>F':>8s}"
    )
    lines.append("-" * 126)
    for mk, _ in NON_CODI_EARLYSTOP_FILES:
        res = earlystop_metrics[mk]
        if "all_included" not in res:
            lines.append(f"{mk:<16s} | MISSING")
            continue
        for sl in ("all_included", "fixed_L6", "correct_only", "incorrect_only"):
            b = res[sl]
            if b["n_included"] == 0:
                continue
            fk, fp = b["first_match_k"], b["first_match_pct_of_L"]
            sk, sp = b["stable_match_k"], b["stable_match_pct_of_L"]
            lines.append(
                f"{mk:<16s} | {sl:<10s} | {b['n_included']:>4d}/{res['n_total_examples']:<4d} | "
                f"{fk['mean']:5.2f} +/- {fk['std_ddof1']:4.2f}   | {fp['mean']:5.1f} +/- {fp['std_ddof1']:4.1f}% | "
                f"{sk['mean']:5.2f} +/- {sk['std_ddof1']:4.2f}   | {sp['mean']:5.1f} +/- {sp['std_ddof1']:4.1f}% | "
                f"{b['unstable_after_first_rate']*100:6.2f}%"
            )
        lines.append(
            f"  [excl] missing_k==L: {res['n_excluded_missing_k_eq_L']} | missing_mid_k: {res['n_excluded_missing_intermediate_k']} | cache_mismatch: {res['n_cache_full_pred_mismatch']}"
        )

    lines.append("\n## 3. Dilgren Incorrect-Predictions Top-10 (Table 14 of 2604.04902v2)")
    lines.append(f"Status: {top10_check['status']}")
    lines.append(f"Reason: {top10_check['reason']}")
    lines.append(f"Matching filenames in {audit_dir}: {top10_check['matching_filenames_in_causal_audit']}")

    txt = "\n".join(lines) + "\n"
    atomic_write_text(out_dir / "rank1_diagnostics.txt", txt)
    print(txt)
    return payload


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--audit-dir", default=DEFAULT_AUDIT_DIR)
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    args = p.parse_args()
    run(Path(args.audit_dir), Path(args.out_dir))


if __name__ == "__main__":
    main()
