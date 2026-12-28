#!/usr/bin/env python3
"""CPU-only Idea-4 stratification, summary tables, and 4 publication figures for Causal Audit (s0).

Reads JSONL/JSON artifacts from --audit-dir (default: outputs/causal_audit) and writes:
  - outputs/causal_audit/summary.{json,txt}
  - outputs/causal_audit/fig_rq2_influence_t6.{pdf,png}
  - outputs/causal_audit/fig_route_b_roles_semantic.{pdf,png}
  - outputs/causal_audit/fig_prosqa_earlystop_rq3.{pdf,png}
  - outputs/causal_audit/fig_stratified_drift_stop.{pdf,png}
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from scripts.causal_latent_eval import (
    atomic_write_text,
    compute_early_stop_curves,
    compute_flip_stats,
    compute_role_parity_agreement,
    compute_rq2_structure_metrics,
    fit_l2_logreg_balanced,
    make_grouped_kfold,
    predict_proba_logreg,
    read_jsonl,
    superposition_strength,
)

GSM8K_MODELS: Tuple[str, ...] = (
    "gsm8k_cot",
    "gsm8k_codi",
    "gsm8k_colar_c5",
    "gsm8k_colar_ca",
    "gsm8k_route_b",
)

PROSQA_MODELS: Tuple[str, ...] = (
    "prosqa_codi",
    "prosqa_colar_ca",
    "prosqa_route_b",
)

DISPLAY_NAME: Dict[str, str] = {
    "gsm8k_cot": "CoT-SFT",
    "gsm8k_codi": "CODI k=6",
    "gsm8k_colar_c5": "CoLaR c=5",
    "gsm8k_colar_ca": "CoLaR+CA 12/4",
    "gsm8k_route_b": "Route B 12/4",
    "prosqa_codi": "CODI k=6",
    "prosqa_colar_ca": "CoLaR+CA 12/4",
    "prosqa_route_b": "Route B 12/4",
}

MODEL_COLOR: Dict[str, str] = {
    "gsm8k_cot": "#2b2d42",
    "gsm8k_codi": "#2a9d8f",
    "gsm8k_colar_c5": "#e9c46a",
    "gsm8k_colar_ca": "#f4a261",
    "gsm8k_route_b": "#e76f51",
    "prosqa_codi": "#2a9d8f",
    "prosqa_colar_ca": "#f4a261",
    "prosqa_route_b": "#e76f51",
}

GOLD_BUCKETS: Tuple[Tuple[str, int, int], ...] = (
    ("<=4", 0, 4),
    ("5-6", 5, 6),
    ("7-8", 7, 8),
    (">=9", 9, 999),
)


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return obj


def _build_w_matrix(
    rows: Sequence[Mapping[str, Any]],
    L: int,
    metric_key: str = "kl_answer_tf",
    exact_L_only: bool = True,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Average `(t, s, metric_key)` into `(L, L)` matrix (0-indexed)."""
    sums = np.zeros((L, L), dtype=np.float64)
    cnts = np.zeros((L, L), dtype=np.int64)
    ex_ids = set()
    for r in rows:
        lp = int(r["n_latent_pred"])
        if exact_L_only and lp != L:
            continue
        t, s = int(r["t"]), int(r["s"])
        val = r.get(metric_key)
        if val is None or not math.isfinite(float(val)):
            continue
        if 1 <= t < s <= L:
            sums[t - 1, s - 1] += float(val)
            cnts[t - 1, s - 1] += 1
            ex_ids.add(int(r["idx"]))
    mat = np.divide(sums, cnts, out=np.zeros_like(sums), where=(cnts > 0))
    return mat, cnts, len(ex_ids)


def _load_json_if_exists(path: Path) -> Optional[Dict[str, Any]]:
    return json.loads(path.read_text()) if path.exists() else None


def _summarize_rq1_model(rq1_rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    ops = sorted({str(r["operator"]) for r in rq1_rows})
    for op in ops:
        op_rows = [r for r in rq1_rows if str(r["operator"]) == op]
        by_t: Dict[str, Any] = {}
        for t in sorted({int(r["t"]) for r in op_rows}):
            by_t[str(t)] = compute_flip_stats([r for r in op_rows if int(r["t"]) == t])
        by_role: Dict[str, Any] = {}
        for role in sorted({str(r.get("role_t", "unknown")) for r in op_rows}):
            r_sub = [r for r in op_rows if str(r.get("role_t", "unknown")) == role]
            by_role[role] = compute_flip_stats(r_sub)
        by_role_t: Dict[str, Any] = {}
        for role in ("R12_expr", "R4_res"):
            r_sub = [r for r in op_rows if str(r.get("role_t", "unknown")) == role]
            if r_sub:
                by_role_t[role] = {
                    str(t): compute_flip_stats([r for r in r_sub if int(r["t"]) == t])
                    for t in sorted({int(r["t"]) for r in r_sub})
                }
        out[op] = {
            "overall": compute_flip_stats(op_rows),
            "by_t": by_t,
            "by_role": by_role,
            "by_role_t": by_role_t,
        }
    return out


def _summarize_rq2_model(rq2_rows: Sequence[Mapping[str, Any]], model_key: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    ops = sorted({str(r["operator"]) for r in rq2_rows})
    has_lm = any(r.get("kl_lm_head") is not None for r in rq2_rows)
    for op in ops:
        op_rows = [r for r in rq2_rows if str(r["operator"]) == op]
        w6, c6, n6 = _build_w_matrix(op_rows, L=6, metric_key="kl_answer_tf", exact_L_only=True)
        m6 = compute_rq2_structure_metrics(w6, k_local=1, early_m=2, late_m=5, alpha_frac=0.1)
        m6["n_examples"] = n6
        m6["matrix"] = w6.tolist()
        m6["counts"] = c6.tolist()

        # Also pooled up to L=6 across all examples with #L_pred >= 6 (robustness check).
        op_ge6 = [r for r in op_rows if int(r["n_latent_pred"]) >= 6]
        w6_ge, _, n6_ge = _build_w_matrix(op_ge6, L=6, metric_key="kl_answer_tf", exact_L_only=False)
        m6_ge = compute_rq2_structure_metrics(w6_ge, k_local=1, early_m=2, late_m=5, alpha_frac=0.1)
        m6_ge["n_examples"] = len({int(r["idx"]) for r in op_ge6})

        entry: Dict[str, Any] = {"matched_L6": m6, "ge_L6_prefix6": m6_ge}
        # Per exact length L in {4, 5, 6, 7, 8, 9, 10, 12}
        by_L: Dict[str, Any] = {}
        for L in sorted({int(r["n_latent_pred"]) for r in op_rows}):
            if 2 <= L <= 12:
                wL, _, nL = _build_w_matrix(op_rows, L=L, metric_key="kl_answer_tf", exact_L_only=True)
                if nL >= 10:
                    ml = compute_rq2_structure_metrics(wL, k_local=1, early_m=2, late_m=max(2, L - 1), alpha_frac=0.1)
                    ml["n_examples"] = nL
                    by_L[str(L)] = ml
        entry["by_exact_L"] = by_L

        if has_lm:
            w6_lm, _, n6_lm = _build_w_matrix(op_rows, L=6, metric_key="kl_lm_head", exact_L_only=True)
            m6_lm = compute_rq2_structure_metrics(w6_lm, k_local=1, early_m=2, late_m=5, alpha_frac=0.1)
            m6_lm["n_examples"] = n6_lm
            m6_lm["matrix"] = w6_lm.tolist()
            entry["matched_L6_lm_head"] = m6_lm
        out[op] = entry
    return out


def _stratify_drift_and_buckets(
    rq1_rows: Sequence[Mapping[str, Any]],
    rq2_rows: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Stratify r_to_w/w_to_r and RQ2 Locality/Span/EarlyOut/LateIn by valid_frac and #L_gold buckets."""
    out: Dict[str, Any] = {"by_valid_frac": {}, "by_gold_latent_bucket": {}}
    ops = sorted({str(r["operator"]) for r in rq1_rows})
    for op in ops:
        r1 = [r for r in rq1_rows if str(r["operator"]) == op]
        r2 = [r for r in rq2_rows if str(r["operator"]) == op]

        vf_blk: Dict[str, Any] = {}
        for label, pred_fn in [
            ("valid_frac_eq_1.00", lambda x: float(x.get("valid_frac", 0.0)) >= 1.0 - 1e-12),
            ("valid_frac_lt_1.00", lambda x: float(x.get("valid_frac", 0.0)) < 1.0 - 1e-12),
        ]:
            sub1 = [r for r in r1 if pred_fn(r)]
            sub2 = [r for r in r2 if pred_fn(r)]
            fs = compute_flip_stats(sub1)
            fs["n_examples"] = len({int(r["idx"]) for r in sub1})
            w_all, _, n_w = _build_w_matrix(sub2, L=12, metric_key="kl_answer_tf", exact_L_only=False)
            ms = compute_rq2_structure_metrics(w_all, k_local=1, early_m=2, late_m=5, alpha_frac=0.1)
            w6, _, n6 = _build_w_matrix(sub2, L=6, metric_key="kl_answer_tf", exact_L_only=True)
            m6 = compute_rq2_structure_metrics(w6, k_local=1, early_m=2, late_m=5, alpha_frac=0.1)
            vf_blk[label] = {
                "rq1": fs,
                "rq2_all_pooled12": {k: ms[k] for k in ("locality_k1", "span", "early_out_m2", "late_in_m5", "total_weight")} | {"n_examples": n_w},
                "rq2_L6": {k: m6[k] for k in ("locality_k1", "span", "early_out_m2", "late_in_m5", "total_weight")} | {"n_examples": n6},
            }
        out["by_valid_frac"][op] = vf_blk

        gb_blk: Dict[str, Any] = {}
        for bname, lo, hi in GOLD_BUCKETS:
            sub1 = [r for r in r1 if lo <= int(r.get("n_gold_latents", r.get("n_gold_steps", 0))) <= hi]
            sub2 = [r for r in r2 if lo <= int(r.get("n_gold_latents", r.get("n_gold_steps", 0))) <= hi]
            fs = compute_flip_stats(sub1)
            fs["n_examples"] = len({int(r["idx"]) for r in sub1})
            w_all, _, n_w = _build_w_matrix(sub2, L=12, metric_key="kl_answer_tf", exact_L_only=False)
            ms = compute_rq2_structure_metrics(w_all, k_local=1, early_m=2, late_m=5, alpha_frac=0.1)
            gb_blk[bname] = {
                "rq1": fs,
                "rq2_all_pooled12": {k: ms[k] for k in ("locality_k1", "span", "early_out_m2", "late_in_m5", "total_weight")} | {"n_examples": n_w},
            }
        out["by_gold_latent_bucket"][op] = gb_blk
    return out


def _summarize_earlystop(es_rows: Sequence[Mapping[str, Any]], max_k: int) -> Dict[str, Any]:
    by_ex: Dict[int, Dict[int, bool]] = {}
    n_lat_by_ex: Dict[int, int] = {}
    for r in es_rows:
        idx = int(r["idx"])
        k = int(r["k"])
        by_ex.setdefault(idx, {})[k] = bool(r["correct"])
        n_lat_by_ex[idx] = int(r["n_latent_pred"])
    ex_ids = sorted(by_ex.keys())
    if not ex_ids:
        return {"all_padded": {"n": 0, "k": [], "acc_k": [], "s_k": []}, "fixed_L6": {"n": 0, "k": [], "acc_k": [], "s_k": []}}

    # Padded/stopped curve: for k > #L_i, carry forward naturally stopped result at #L_i.
    mat = np.zeros((len(ex_ids), max_k), dtype=bool)
    for row_i, idx in enumerate(ex_ids):
        d = by_ex[idx]
        last_val = False
        for k in range(1, max_k + 1):
            if k in d:
                last_val = d[k]
            mat[row_i, k - 1] = last_val
    all_padded = compute_early_stop_curves(mat, max_k=max_k)

    # Fixed #L_pred == 6 slice (or natural #L == 6)
    ex6 = [row_i for row_i, idx in enumerate(ex_ids) if n_lat_by_ex[idx] == 6]
    fixed_6 = compute_early_stop_curves(mat[ex6, :6], max_k=6) if ex6 else {"n": 0, "k": [], "acc_k": [], "s_k": []}

    return {"all_padded": all_padded, "fixed_L6": fixed_6}


def _two_sided_mwu_test(x: Sequence[float], y: Sequence[float]) -> Dict[str, Any]:
    """Two-sided Mann-Whitney U test (tie-corrected normal approx w/ continuity correction, pure numpy)."""
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    n1, n2 = int(a.size), int(b.size)
    if n1 == 0 or n2 == 0:
        return {"n1": n1, "n2": n2, "u_stat": float("nan"), "z_score": float("nan"), "p_two_sided": float("nan")}
    combined = np.concatenate([a, b])
    order = np.argsort(combined, kind="mergesort")
    s = combined[order]
    ranks_s = np.empty(combined.size, dtype=np.float64)
    tie_corr = 0.0
    i = 0
    while i < combined.size:
        j = i + 1
        while j < combined.size and s[j] == s[i]:
            j += 1
        t = j - i
        if t > 1:
            tie_corr += float(t * t * t - t)
        ranks_s[i:j] = 0.5 * ((i + 1) + j)
        i = j
    ranks = np.empty(combined.size, dtype=np.float64)
    ranks[order] = ranks_s
    r1 = float(ranks[:n1].sum())
    u1 = r1 - 0.5 * n1 * (n1 + 1)
    n_tot = float(n1 + n2)
    mu_u = 0.5 * n1 * n2
    denom_t = n_tot * (n_tot - 1.0)
    var_u = (n1 * n2 / 12.0) * ((n_tot + 1.0) - (tie_corr / denom_t if denom_t > 0.0 else 0.0))
    if var_u <= 0.0:
        return {"n1": n1, "n2": n2, "u_stat": float(u1), "z_score": 0.0, "p_two_sided": 1.0}
    diff = abs(u1 - mu_u)
    z = max(0.0, diff - 0.5) / math.sqrt(var_u)
    p = math.erfc(z / math.sqrt(2.0))
    return {"n1": n1, "n2": n2, "u_stat": float(u1), "z_score": float(z), "p_two_sided": float(min(1.0, max(0.0, p)))}


def _diff_mean_bootstrap_ci(
    x: Sequence[float],
    y: Sequence[float],
    n_resamples: int = 1000,
    seed: int = 12345,
) -> Dict[str, Any]:
    """Two-sample 95% percentile bootstrap CI on mean(x) - mean(y)."""
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if a.size == 0 or b.size == 0:
        return {"mean1": float("nan"), "mean2": float("nan"), "diff": float("nan"), "ci95": [float("nan"), float("nan")]}
    rng = np.random.default_rng(seed)
    idx1 = rng.integers(0, a.size, size=(n_resamples, a.size))
    idx2 = rng.integers(0, b.size, size=(n_resamples, b.size))
    diffs = a[idx1].mean(axis=1) - b[idx2].mean(axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    m1, m2 = float(a.mean()), float(b.mean())
    return {"mean1": m1, "mean2": m2, "diff": m1 - m2, "ci95": [float(lo), float(hi)]}


def _summarize_premature_stop_stability(es_rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """5-way step-stability audit controlling for final-stop vs continuing and R12 vs R4 parity."""
    group_names = (
        "prem_final",
        "exact_final",
        "late_final",
        "cont_odd",
        "cont_even",
        "prem_final_correct",
        "prem_final_wrong",
    )
    kl_all: Dict[str, List[float]] = {g: [] for g in group_names}
    ent_all: Dict[str, List[float]] = {g: [] for g in group_names}
    kl_by_k: Dict[str, Dict[int, List[float]]] = {g: {} for g in group_names}
    ent_by_k: Dict[str, Dict[int, List[float]]] = {g: {} for g in group_names}
    ex_sets: Dict[str, set] = {g: set() for g in group_names}

    for r in es_rows:
        k = int(r["k"])
        idx = int(r["idx"])
        n_pred = int(r["n_latent_pred"])
        n_gold_lat = int(r.get("n_gold_latents", r["n_gold_steps"]))
        kl = r.get("first_ans_tok_kl_from_prev")
        ent = r.get("first_ans_tok_entropy")
        is_final = bool(r.get("is_final_step", k == n_pred))
        tags: List[str] = []
        if is_final:
            if n_pred < n_gold_lat:
                tags.append("prem_final")
                tags.append("prem_final_correct" if bool(r.get("correct", r.get("gold_correct", False))) else "prem_final_wrong")
            elif n_pred == n_gold_lat:
                tags.append("exact_final")
            else:
                tags.append("late_final")
        elif k < n_pred:
            tags.append("cont_odd" if (k % 2 == 1) else "cont_even")

        for g in tags:
            ex_sets[g].add(idx)
            if kl is not None and math.isfinite(float(kl)):
                kl_val = float(kl)
                kl_all[g].append(kl_val)
                kl_by_k[g].setdefault(k, []).append(kl_val)
            if ent is not None and math.isfinite(float(ent)):
                ent_val = float(ent)
                ent_all[g].append(ent_val)
                ent_by_k[g].setdefault(k, []).append(ent_val)

    def _stats(vals: List[float]) -> Dict[str, Any]:
        if not vals:
            return {"n": 0, "mean": float("nan"), "std": float("nan"), "sem": float("nan")}
        arr = np.asarray(vals, dtype=np.float64)
        std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
        return {"n": int(arr.size), "mean": float(arr.mean()), "std": std, "sem": std / math.sqrt(arr.size)}

    groups_out = {
        g: {"n_examples": len(ex_sets[g]), "kl": _stats(kl_all[g]), "entropy": _stats(ent_all[g])}
        for g in group_names
    }

    target_ks = (2, 4, 6, 8, 10, 12)
    by_k: Dict[str, Any] = {}
    for k in target_ks:
        by_k[str(k)] = {
            g: {"kl": _stats(kl_by_k[g].get(k, [])), "entropy": _stats(ent_by_k[g].get(k, []))}
            for g in group_names
        }

    def _compare(g1: str, g2: str, k_filter: Optional[int], seed_off: int) -> Dict[str, Any]:
        x_kl = kl_all[g1] if k_filter is None else kl_by_k[g1].get(k_filter, [])
        y_kl = kl_all[g2] if k_filter is None else kl_by_k[g2].get(k_filter, [])
        x_ent = ent_all[g1] if k_filter is None else ent_by_k[g1].get(k_filter, [])
        y_ent = ent_all[g2] if k_filter is None else ent_by_k[g2].get(k_filter, [])
        return {
            "kl": {
                **_diff_mean_bootstrap_ci(x_kl, y_kl, n_resamples=1000, seed=12345 + seed_off),
                **_two_sided_mwu_test(x_kl, y_kl),
            },
            "entropy": {
                **_diff_mean_bootstrap_ci(x_ent, y_ent, n_resamples=1000, seed=22345 + seed_off),
                **_two_sided_mwu_test(x_ent, y_ent),
            },
        }

    comparisons: Dict[str, Any] = {
        "prem_final_vs_exact_final": {"pooled": _compare("prem_final", "exact_final", None, 0)},
        "late_final_vs_exact_final": {"pooled": _compare("late_final", "exact_final", None, 100)},
    }
    for k in (4, 6, 8):
        comparisons["prem_final_vs_exact_final"][f"k={k}"] = _compare("prem_final", "exact_final", k, k)
        comparisons["late_final_vs_exact_final"][f"k={k}"] = _compare("late_final", "exact_final", k, 100 + k)

    return {
        "groups": groups_out,
        "matched_by_step_k": by_k,
        "comparisons": comparisons,
    }


def compute_auroc_exact(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Exact rank-based AUROC (Mann-Whitney U) handling ties with average ranks (pure numpy)."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    valid = np.isfinite(s)
    y = y[valid]
    s = s[valid]
    pos = (y == 1)
    n_pos = int(pos.sum())
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    # Compute 1-based average ranks for ties.
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks_sorted = np.empty(y.size, dtype=np.float64)
    i = 0
    while i < y.size:
        j = i + 1
        while j < y.size and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)  # average of 1-based ranks i+1 .. j
        ranks_sorted[i:j] = avg_rank
        i = j
    ranks = np.empty(y.size, dtype=np.float64)
    ranks[order] = ranks_sorted

    rank_sum_pos = float(ranks[pos].sum())
    u_stat = rank_sum_pos - 0.5 * n_pos * (n_pos + 1)
    return float(u_stat / (n_pos * n_neg))


def compute_calibration_stats(y_true: Sequence[int], p_pos: Sequence[float]) -> Dict[str, float]:
    """Compute binary calibration stats: pair_acc, mean max(p, 1-p), Brier score, overconfidence gap."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(p_pos, dtype=np.float64)
    valid = np.isfinite(p)
    y = y[valid]
    p = np.clip(p[valid], 0.0, 1.0)
    if y.size == 0:
        return {"n": 0, "pair_acc": float("nan"), "mean_max_prob": float("nan"), "brier": float("nan"), "overconfidence_gap": float("nan")}
    pred = (p >= 0.5).astype(np.float64)
    acc = float((pred == y).mean())
    max_p = float(np.maximum(p, 1.0 - p).mean())
    brier = float(((p - y) ** 2).mean())
    return {
        "n": int(y.size),
        "pair_acc": acc,
        "mean_max_prob": max_p,
        "brier": brier,
        "overconfidence_gap": max_p - acc,
    }


def _reproduce_prosqa_probe_auroc(
    hidden_pt_path: Path,
    saved_probe_json: Mapping[str, Any],
    model_key: str,
    acc_tol: float = 0.01,
) -> Dict[str, Any]:
    """Reproduce 5-fold grouped CV out-of-fold probabilities on CPU and compute AUROC + calibration.

    Uses the exact same split (`make_grouped_kfold(q_ids, n_splits=5, seed=0)`),
    standardization (inside `fit_l2_logreg_balanced`), and L2 regularization (`C=1.0`).
    """
    import torch

    payload = torch.load(hidden_pt_path, map_location="cpu", weights_only=False)
    concepts = list(payload["concepts"])
    n_classes = len(concepts)
    h_by_t = payload["h_by_t"]
    saved_by_t = saved_probe_json.get("probe_by_t", {})

    out_by_t: Dict[str, Any] = {}
    max_acc_diff = 0.0
    max_ss_diff = 0.0
    for t in sorted(h_by_t.keys()):
        items = h_by_t[t]
        if len(items) < 20:
            continue
        q_ids = [it[0] for it in items]
        X = np.stack([it[1].astype(np.float64) for it in items], axis=0)
        y_gold = np.array([it[2] for it in items], dtype=np.int64)
        ca_ids = np.array([it[3] for it in items], dtype=np.int64)
        cb_ids = np.array([it[4] for it in items], dtype=np.int64)
        y_pos = np.array([it[5] for it in items], dtype=np.int64)

        folds = make_grouped_kfold(q_ids, n_splits=5, seed=0)
        oof_p_a: List[float] = []
        oof_y: List[int] = []
        oof_ss: List[float] = []
        for tr_idx, va_idx in folds:
            if len(va_idx) == 0 or len(tr_idx) == 0:
                continue
            W, b, _ = fit_l2_logreg_balanced(X[tr_idx], y_gold[tr_idx], n_classes=n_classes, C=1.0, device="cpu")
            probs = predict_proba_logreg(X[va_idx], W, b)
            for loc_i, orig_i in enumerate(va_idx):
                pa_raw = float(probs[loc_i, ca_ids[orig_i]])
                pb_raw = float(probs[loc_i, cb_ids[orig_i]])
                denom = pa_raw + pb_raw
                pa, pb = (pa_raw / denom, pb_raw / denom) if denom > 0.0 else (0.5, 0.5)
                oof_p_a.append(pa)
                oof_y.append(int(y_pos[orig_i]))
                oof_ss.append(superposition_strength(pa, pb))

        auroc = compute_auroc_exact(oof_y, oof_p_a)
        cal = compute_calibration_stats(oof_y, oof_p_a)
        ss_mean = float(np.mean(oof_ss)) if oof_ss else float("nan")
        ss_std = float(np.std(oof_ss, ddof=1)) if len(oof_ss) > 1 else 0.0

        saved_t = saved_by_t.get(str(t))
        acc_diff = None
        ss_diff = None
        if saved_t is not None and saved_t.get("pair_acc_concept_gold") is not None:
            saved_acc = float(saved_t["pair_acc_concept_gold"])
            acc_diff = cal["pair_acc"] - saved_acc
            max_acc_diff = max(max_acc_diff, abs(acc_diff))
            assert abs(acc_diff) <= acc_tol, (
                f"[{model_key} t={t}] Reproduced CPU pair_acc={cal['pair_acc']:.4f} != "
                f"saved CUDA pair_acc={saved_acc:.4f} (diff={acc_diff:+.4f} > tol={acc_tol})"
            )
            if saved_t.get("ss_concept_gold_mean") is not None:
                ss_diff = ss_mean - float(saved_t["ss_concept_gold_mean"])
                max_ss_diff = max(max_ss_diff, abs(ss_diff))

        out_by_t[str(t)] = {
            "n": cal["n"],
            "ss_mean": ss_mean,
            "ss_std": ss_std,
            "pair_acc": cal["pair_acc"],
            "auroc": auroc,
            "mean_max_prob": cal["mean_max_prob"],
            "brier": cal["brier"],
            "overconfidence_gap": cal["overconfidence_gap"],
            "saved_pair_acc_diff": acc_diff,
            "saved_ss_diff": ss_diff,
        }
    return {
        "model_key": model_key,
        "acc_tol": acc_tol,
        "max_abs_pair_acc_diff": max_acc_diff,
        "max_abs_ss_diff": max_ss_diff,
        "by_t": out_by_t,
    }


def _summarize_rq3_tf(tf_rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    by_t: Dict[int, List[Mapping[str, Any]]] = {}
    for r in tf_rows:
        by_t.setdefault(int(r["t"]), []).append(r)
    out: Dict[str, Any] = {}
    for t in sorted(by_t.keys()):
        rs = by_t[t]
        out[str(t)] = {
            "n": len(rs),
            "ss_sum_mean": float(np.mean([float(r["ss_sum"]) for r in rs])),
            "ss_sum_sem": float(np.std([float(r["ss_sum"]) for r in rs], ddof=1) / math.sqrt(len(rs))) if len(rs) > 1 else 0.0,
            "ss_mean_mean": float(np.mean([float(r["ss_mean"]) for r in rs])),
            "ss_mean_sem": float(np.std([float(r["ss_mean"]) for r in rs], ddof=1) / math.sqrt(len(rs))) if len(rs) > 1 else 0.0,
            "acc_sum": float(np.mean([int((float(r["p_A_sum"]) >= float(r["p_B_sum"])) == bool(r["gold_is_A"])) for r in rs])),
            "acc_mean": float(np.mean([int((float(r["p_A_mean"]) >= float(r["p_B_mean"])) == bool(r["gold_is_A"])) for r in rs])),
        }
    return out


# ---------------------------------------------------------------------------
# Plotting (4 clean 300-dpi PDF+PNG figures)
# ---------------------------------------------------------------------------


def _setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    return plt


def _draw_principal_graph(ax, struct_blk: Mapping[str, Any], title: str, color: str) -> None:
    from matplotlib.patches import FancyArrowPatch

    L = 6
    xs = np.arange(1, L + 1, dtype=float)
    ys = np.zeros(L, dtype=float)
    ax.set_xlim(0.4, L + 0.6)
    ax.set_ylim(-0.35, 2.35)
    ax.axis("off")

    edges = struct_blk.get("principal_edges", [])
    w_max = max(float(struct_blk.get("max_weight", 0.0)), 1e-12)
    for e in edges:
        t, s, w = int(e["t"]), int(e["s"]), float(e["weight"])
        span = s - t
        rel = min(1.0, w / w_max)
        rad = -0.32 - 0.14 * (span - 1)
        lw = 0.8 + 2.8 * rel
        alpha = 0.30 + 0.70 * rel
        arrow = FancyArrowPatch(
            (t + 0.16, 0.08),
            (s - 0.16, 0.08),
            connectionstyle=f"arc3,rad={rad:.2f}",
            arrowstyle="-|>,head_length=4.5,head_width=2.6",
            linewidth=lw,
            color=color,
            alpha=alpha,
            zorder=2,
        )
        ax.add_patch(arrow)

    ax.scatter(xs, ys, s=260, facecolor="white", edgecolor=color, linewidth=1.8, zorder=3)
    for x in xs:
        ax.text(x, 0.0, f"{int(x)}", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#222222", zorder=4)
    n_ex = struct_blk.get("n_examples", 0)
    loc = struct_blk.get("locality_k1")
    spn = struct_blk.get("span")
    sub = f"n={n_ex}"
    if loc is not None and spn is not None and math.isfinite(loc) and math.isfinite(spn):
        sub += f" | Loc={loc:.2f}, Span={spn:.2f}"
    ax.set_title(f"{title}\n({sub})", fontsize=8.8, pad=4)


def plot_fig1_rq2_influence_t6(summary: Mapping[str, Any], out_dir: Path) -> None:
    plt = _setup_mpl()
    fig = plt.figure(figsize=(14.0, 6.2))
    gs = fig.add_gridspec(2, 5, height_ratios=[1.1, 1.25], hspace=0.45, wspace=0.22)

    rq2_all = summary.get("rq2", {})
    for col, mk in enumerate(GSM8K_MODELS):
        ax = fig.add_subplot(gs[0, col])
        blk = rq2_all.get(mk, {}).get("mean_step", {}).get("matched_L6") or rq2_all.get(mk, {}).get("zero", {}).get("matched_L6") or {}
        _draw_principal_graph(ax, blk, DISPLAY_NAME[mk], MODEL_COLOR[mk])

    # Bottom row: grouped bar charts for zero and mean_step (+ W^LM markers for Route B & CODI k=6)
    metric_specs = [
        ("locality_k1", "Locality (k=1)"),
        ("span", "Span"),
        ("early_out_m2", "EarlyOut (m=2)"),
        ("late_in_m5", "LateIn (m=5)"),
    ]
    sub_gs = gs[1, :].subgridspec(1, 4, wspace=0.28)
    for m_i, (m_key, m_lbl) in enumerate(metric_specs):
        ax = fig.add_subplot(sub_gs[0, m_i])
        x = np.arange(len(GSM8K_MODELS))
        w = 0.36
        vals_z, vals_m, lm_z, lm_m = [], [], [], []
        for mk in GSM8K_MODELS:
            bz = rq2_all.get(mk, {}).get("zero", {}).get("matched_L6", {})
            bm = rq2_all.get(mk, {}).get("mean_step", {}).get("matched_L6", {})
            vals_z.append(float(bz[m_key]) if bz.get(m_key) is not None else np.nan)
            vals_m.append(float(bm[m_key]) if bm.get(m_key) is not None else np.nan)
            lz = rq2_all.get(mk, {}).get("zero", {}).get("matched_L6_lm_head", {})
            lm = rq2_all.get(mk, {}).get("mean_step", {}).get("matched_L6_lm_head", {})
            lm_z.append(float(lz[m_key]) if lz.get(m_key) is not None else np.nan)
            lm_m.append(float(lm[m_key]) if lm.get(m_key) is not None else np.nan)
        ax.bar(x - w / 2, vals_z, width=w, color="#457b9d", alpha=0.88, label="zero")
        ax.bar(x + w / 2, vals_m, width=w, color="#e76f51", alpha=0.88, label="mean_step")
        if any(np.isfinite(lm_z)):
            ax.scatter(x - w / 2, lm_z, marker="D", s=24, color="black", zorder=5, label="W^LM (zero)")
        if any(np.isfinite(lm_m)):
            ax.scatter(x + w / 2, lm_m, marker="^", s=26, color="#222222", facecolors="none", linewidths=1.1, zorder=5, label="W^LM (mean)")
        ax.set_xticks(x)
        ax.set_xticklabels([DISPLAY_NAME[m].replace(" ", "\n") for m in GSM8K_MODELS], fontsize=7.0)
        ax.set_title(m_lbl)
        if m_i == 0:
            ax.legend(frameon=False, fontsize=6.8, loc="upper right")
        if m_key != "span":
            ax.set_ylim(0.0, 1.05)

    fig.suptitle("RQ2 Causal Influence Structure — GSM8K-Aug Matched #L_pred = 6 Slice (s0, top row: mean_step principal graphs)", fontsize=11.5, y=0.98)
    fig.subplots_adjust(top=0.88, bottom=0.12, left=0.05, right=0.98)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig_rq2_influence_t6.{ext}")
    plt.close(fig)


def plot_fig2_route_b_roles_semantic(summary: Mapping[str, Any], out_dir: Path) -> None:
    plt = _setup_mpl()
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Left: Route B role-split Flip(t) (r_to_w + w_to_r) for R12_expr vs R4_res
    ax = axes[0]
    rb_rq1 = summary.get("rq1", {}).get("gsm8k_route_b", {})
    labels, r2w_vals, w2r_vals, ns = [], [], [], []
    for role in ("R12_expr", "R4_res"):
        for op in ("zero", "mean_step"):
            st = rb_rq1.get(op, {}).get("by_role", {}).get(role, {})
            labels.append(f"{role}\n({op})")
            r2w_vals.append(float(st.get("r_to_w", 0.0)))
            w2r_vals.append(float(st.get("w_to_r", 0.0)))
            ns.append(int(st.get("n", 0)))
    x = np.arange(len(labels))
    ax.bar(x, r2w_vals, width=0.58, color="#e76f51", label="r_to_w")
    ax.bar(x, w2r_vals, width=0.58, bottom=r2w_vals, color="#2a9d8f", label="w_to_r")
    for xi, a, b, n in zip(x, r2w_vals, w2r_vals, ns):
        ax.text(xi, a + b + 0.015, f"{(a+b)*100:.1f}%\n(n={n})", ha="center", va="bottom", fontsize=7.3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Flip(t) = r_to_w + w_to_r")
    ax.set_ylim(0.0, min(1.05, max([a + b for a, b in zip(r2w_vals, w2r_vals)] + [0.2]) + 0.16))
    ax.set_title("Route B (12/4) Decoded-Role Flip(t)")
    ax.legend(frameon=False, loc="upper right")

    # Right: Idea-2 semantic do-edit stacked outcomes on Route B (+ note CoLaR+CA count)
    ax = axes[1]
    sem_rb = summary.get("semantic", {}).get("gsm8k_route_b", {})
    arms = ("pos_control", "semantic_edit", "zero", "mean_step")
    arm_labels = ["Pos Ctrl\n(re-enc v)", "Semantic\n(edit v')", "Zero", "Mean\n(val μ_t)"]
    cats = [
        ("faithful_e2e", "Faithful E2E (y_cf)", "#2a9d8f"),
        ("operand_copied_error", "Operand Copied + Err", "#e9c46a"),
        ("bypass", "Pure Bypass (no uptake)", "#457b9d"),
        ("collapse", "Collapse", "#e76f51"),
        ("other_drift", "Other Drift", "#8d99ae"),
    ]
    n_u = int(sem_rb.get("funnel", {}).get("n_unique_y_cf", 0))
    u_counts = sem_rb.get("unique_ycf_outcome_counts", {})
    x_a = np.arange(len(arms))
    bottoms = np.zeros(len(arms))
    if n_u > 0:
        for c_key, c_lbl, c_col in cats:
            vals = np.array([u_counts.get(a, {}).get(c_key, 0) / max(1, n_u) for a in arms])
            ax.bar(x_a, vals, width=0.58, bottom=bottoms, color=c_col, label=c_lbl)
            bottoms += vals
        ax.set_ylim(0.0, 1.05)
        ax.legend(frameon=False, fontsize=7.0, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3)
    else:
        ax.text(0.5, 0.5, "No unique y_cf examples", ha="center", va="center", transform=ax.transAxes)
    ax.set_xticks(x_a)
    ax.set_xticklabels(arm_labels)
    ax.set_ylabel("Fraction of Unique-y_cf Traces")
    ca_n = int(summary.get("semantic", {}).get("gsm8k_colar_ca", {}).get("funnel", {}).get("n_unique_y_cf", 0))
    ax.set_title(f"Route B Semantic do-Edit Outcomes (n={n_u}; CoLaR+CA n={ca_n})")

    fig.subplots_adjust(bottom=0.22, top=0.88, left=0.07, right=0.98, wspace=0.24)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig_route_b_roles_semantic.{ext}")
    plt.close(fig)


def plot_fig3_prosqa_earlystop_rq3(summary: Mapping[str, Any], out_dir: Path) -> None:
    plt = _setup_mpl()
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.7))

    # Left: ProsQA Acc(k) (dashed) & S(k) (solid)
    ax = axes[0]
    es_all = summary.get("earlystop", {})
    for mk in PROSQA_MODELS:
        blk = es_all.get(mk, {}).get("all_padded", {})
        ks = blk.get("k", [])
        if not ks:
            continue
        ax.plot(ks, blk["s_k"], "-", color=MODEL_COLOR[mk], lw=2.0, marker="o", ms=3.5, label=f"{DISPLAY_NAME[mk]} S(k)")
        ax.plot(ks, blk["acc_k"], "--", color=MODEL_COLOR[mk], lw=1.4, alpha=0.85, label=f"{DISPLAY_NAME[mk]} Acc(k)")
    ax.set_xlabel("Stopped Step k")
    ax.set_ylabel("Accuracy / Cumulative Sufficiency")
    ax.set_ylim(0.0, 1.03)
    ax.set_title("ProsQA (n=500): Early-Stop Acc(k) & S(k)")
    ax.legend(frameon=False, fontsize=6.8, ncol=2, loc="lower right")
    ax.grid(alpha=0.2, ls=":")

    # Middle: ProsQA RQ3 SS(t) TF (sum/mean) vs 5-fold CV linear probe
    ax = axes[1]
    rq3_all = summary.get("rq3_prosqa", {})
    for mk in PROSQA_MODELS:
        tf_blk = rq3_all.get(mk, {}).get("tf_by_t", {})
        pr_blk = rq3_all.get(mk, {}).get("probe", {}).get("probe_by_t", {})
        n_tm = rq3_all.get(mk, {}).get("probe", {}).get("n_two_mode_prompts", 0)
        ts_tf = sorted(int(k) for k in tf_blk.keys())
        if ts_tf:
            ax.plot(
                ts_tf, [tf_blk[str(t)]["ss_sum_mean"] for t in ts_tf],
                "-", color=MODEL_COLOR[mk], lw=1.8, label=f"{DISPLAY_NAME[mk]} TF-sum (2m={n_tm})"
            )
            ax.plot(
                ts_tf, [tf_blk[str(t)]["ss_mean_mean"] for t in ts_tf],
                ":", color=MODEL_COLOR[mk], lw=1.5, alpha=0.9, label=f"{DISPLAY_NAME[mk]} TF-mean"
            )
        ts_pr = sorted(int(k) for k in pr_blk.keys())
        if ts_pr:
            ax.plot(
                ts_pr, [pr_blk[str(t)]["ss_concept_gold_mean"] for t in ts_pr],
                "--", color=MODEL_COLOR[mk], lw=1.4, marker="s", ms=3.0, alpha=0.85, label=f"{DISPLAY_NAME[mk]} Probe SS"
            )
    ax.axhline(0.5, color="#bbbbbb", ls="--", lw=0.8)
    ax.set_xlabel("Step t (t=0 prompt only)")
    ax.set_ylabel("Superposition Strength SS(t) = min(p_A, p_B)")
    ax.set_ylim(-0.02, 0.54)
    ax.set_title("ProsQA RQ3: TF vs. Concept Probe SS(t)")
    ax.legend(frameon=False, fontsize=6.2, ncol=2, loc="lower left")
    ax.grid(alpha=0.2, ls=":")

    # Right: Probe pair_acc, AUROC, and mean(max_p) calibration side-by-side
    ax = axes[2]
    has_diag = False
    for mk in PROSQA_MODELS:
        diag_t = rq3_all.get(mk, {}).get("probe_auroc_calib", {}).get("by_t", {})
        ts = sorted(int(k) for k in diag_t.keys())
        if not ts:
            continue
        has_diag = True
        ax.plot(ts, [diag_t[str(t)]["auroc"] for t in ts], "-", color=MODEL_COLOR[mk], lw=1.9, marker="o", ms=3.2, label=f"{DISPLAY_NAME[mk]} AUROC")
        ax.plot(ts, [diag_t[str(t)]["pair_acc"] for t in ts], "--", color=MODEL_COLOR[mk], lw=1.4, marker="s", ms=2.8, label=f"{DISPLAY_NAME[mk]} pair_acc")
        ax.plot(ts, [diag_t[str(t)]["mean_max_prob"] for t in ts], ":", color=MODEL_COLOR[mk], lw=1.3, alpha=0.85, label=f"{DISPLAY_NAME[mk]} mean(max p)")
    if not has_diag:
        ax.text(0.5, 0.5, "No saved hidden_test.pt", ha="center", va="center", transform=ax.transAxes)
    ax.axhline(0.5, color="#bbbbbb", ls="--", lw=0.8)
    ax.set_xlabel("Step t")
    ax.set_ylabel("Score (0.5 = chance)")
    ax.set_ylim(0.42, 1.03)
    ax.set_title("Concept Probe: AUROC, Acc & Confidence")
    ax.legend(frameon=False, fontsize=6.0, ncol=2, loc="lower left")
    ax.grid(alpha=0.2, ls=":")

    fig.subplots_adjust(bottom=0.14, top=0.88, left=0.05, right=0.985, wspace=0.23)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig_prosqa_earlystop_rq3.{ext}")
    plt.close(fig)


def plot_fig4_stratified_drift_stop(summary: Mapping[str, Any], out_dir: Path) -> None:
    plt = _setup_mpl()
    fig, axes = plt.subplots(1, 4, figsize=(16.8, 4.3))

    strat = summary.get("stratified", {}).get("gsm8k_route_b", {})
    # Left: r_to_w / w_to_r by valid_frac == 1.00 vs < 1.00
    ax = axes[0]
    vf_blk = strat.get("by_valid_frac", {})
    lbls, r2w, w2r, ns = [], [], [], []
    for op in ("zero", "mean_step"):
        for vk, vshort in [("valid_frac_eq_1.00", "valid=1.00"), ("valid_frac_lt_1.00", "valid<1.00")]:
            st = vf_blk.get(op, {}).get(vk, {}).get("rq1", {})
            lbls.append(f"{vshort}\n({op})")
            r2w.append(float(st.get("r_to_w", 0.0)))
            w2r.append(float(st.get("w_to_r", 0.0)))
            ns.append(int(st.get("n_examples", 0)))
    x = np.arange(len(lbls))
    ax.bar(x, r2w, width=0.58, color="#e76f51", label="r_to_w")
    ax.bar(x, w2r, width=0.58, bottom=r2w, color="#2a9d8f", label="w_to_r")
    for xi, a, b, n in zip(x, r2w, w2r, ns):
        ax.text(xi, a + b + 0.012, f"{(a+b)*100:.1f}%\n(n={n})", ha="center", va="bottom", fontsize=6.8)
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=7.5)
    ax.set_ylabel("Flip(t) = r_to_w + w_to_r")
    ax.set_ylim(0.0, min(1.05, max([a + b for a, b in zip(r2w, w2r)] + [0.2]) + 0.16))
    ax.set_title("Route B Flip by valid_frac")
    ax.legend(frameon=False, fontsize=7.2)

    # Middle: Locality(k=1) by #L_gold latent bucket across dynamic models
    ax = axes[1]
    bnames = [b[0] for b in GOLD_BUCKETS]
    xb = np.arange(len(bnames))
    for mk in ("gsm8k_cot", "gsm8k_colar_c5", "gsm8k_colar_ca", "gsm8k_route_b"):
        gb = summary.get("stratified", {}).get(mk, {}).get("by_gold_latent_bucket", {}).get("mean_step", {})
        ys = [gb.get(bn, {}).get("rq2_all_pooled12", {}).get("locality_k1", np.nan) for bn in bnames]
        ys = [float(v) if v is not None else np.nan for v in ys]
        if any(np.isfinite(ys)):
            ax.plot(xb, ys, "-o", color=MODEL_COLOR[mk], lw=1.8, ms=4.5, label=DISPLAY_NAME[mk])
    ax.set_xticks(xb)
    ax.set_xticklabels(bnames)
    ax.set_xlabel("#L_gold (gold latent chunks)")
    ax.set_ylabel("Locality (k=1) [mean_step]")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("RQ2 Locality by #L_gold Bucket")
    ax.legend(frameon=False, fontsize=7.0)
    ax.grid(alpha=0.2, ls=":")

    # Right 2 panels: Route B 5-way stop-step stability control (KL & Entropy, exact k=2,4,6,8,10,12)
    stab = summary.get("premature_stop_stability", {}).get("matched_by_step_k", {})
    ks = sorted(int(k) for k in stab.keys())
    series_defs = [
        ("prem_final", "prem_final (L<Lg)", "#e76f51", "-o"),
        ("exact_final", "exact_final (L==Lg)", "#264653", "-s"),
        ("late_final", "late_final (L>Lg)", "#e9c46a", "-^"),
        ("cont_even", "cont_even (R4_res)", "#457b9d", "--d"),
    ]
    for p_idx, (metric, ylabel, title) in enumerate([
        ("kl", "Step-to-step KL(p^(k) || p^(k-1))", "Route B Stop Stability: KL (5-way)"),
        ("entropy", "First-answer entropy H(p^(k)) [nats]", "Route B Stop Stability: Entropy (5-way)"),
    ]):
        ax = axes[2 + p_idx]
        if ks:
            for gkey, lbl, col, fmt in series_defs:
                vals = [stab[str(k)][gkey][metric]["mean"] for k in ks]
                sems = [stab[str(k)][gkey][metric]["sem"] for k in ks]
                xs_g = [k for k, v in zip(ks, vals) if v is not None and math.isfinite(float(v))]
                ys_g = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
                es_g = [float(e) if (e is not None and math.isfinite(float(e))) else 0.0 for v, e in zip(vals, sems) if v is not None and math.isfinite(float(v))]
                if xs_g:
                    ax.errorbar(xs_g, ys_g, yerr=es_g, fmt=fmt, color=col, capsize=2.5, lw=1.6, ms=4.0, label=lbl)
            ax.legend(frameon=False, fontsize=6.8)
        else:
            ax.text(0.5, 0.5, "Insufficient matched steps", ha="center", va="center", transform=ax.transAxes)
        ax.set_xticks(ks if ks else [2, 4, 6, 8, 10, 12])
        ax.set_xlabel("Even Step k (R4_res)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.2, ls=":")

    fig.subplots_adjust(bottom=0.14, top=0.88, left=0.045, right=0.985, wspace=0.27)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig_stratified_drift_stop.{ext}")
    plt.close(fig)


def format_summary_txt(summary: Mapping[str, Any]) -> str:
    lines = [
        "==========================================================================================",
        " Causal Structure & Counterfactual Audit Summary (1-seed s0, Read-Only)",
        "==========================================================================================",
        "",
        "--- Baseline Reconciliation (Test s0) ---",
    ]
    for mk, cs in summary.get("cache", {}).items():
        rpa = cs.get("role_parity_agreement")
        rpa_s = f" | role-parity={rpa['agreement_binary']*100:.1f}% (cov={rpa['coverage_binary']*100:.1f}%)" if rpa else ""
        lines.append(
            f"  {mk:<16s}: acc={cs['test_acc']*100:5.2f}% (exp={cs['expected_acc']*100:5.2f}%, "
            f"diff={cs['diff_pp']:+.2f}pp) | #L={cs['mean_n_latent']:.2f} | pass={cs['reconciliation_passed']}{rpa_s}"
        )

    lines.extend(["", "--- RQ2 Matched #L_pred = 6 Structure Metrics (GSM8K-Aug) ---"])
    lines.append(f"{'Model':<16s} | {'Op':<10s} | {'n':>4s} | {'Loc(1)':>6s} | {'Span':>5s} | {'EO(2)':>6s} | {'LI(5)':>6s} | {'W^LM Loc':>8s}")
    lines.append("-" * 82)
    for mk in GSM8K_MODELS:
        for op in ("zero", "mean_step"):
            blk = summary.get("rq2", {}).get(mk, {}).get(op, {})
            m6 = blk.get("matched_L6", {})
            lm6 = blk.get("matched_L6_lm_head", {})
            def _f(v): return f"{v:6.3f}" if (v is not None and math.isfinite(float(v))) else "   N/A"
            lines.append(
                f"{mk:<16s} | {op:<10s} | {m6.get('n_examples', 0):4d} | {_f(m6.get('locality_k1'))} | "
                f"{_f(m6.get('span')):>5s} | {_f(m6.get('early_out_m2'))} | {_f(m6.get('late_in_m5'))} | {_f(lm6.get('locality_k1')):>8s}"
            )

    lines.extend(["", "--- Idea 2: Semantic do-Edits (GSM8K-Aug Test) ---"])
    for mk, sb in summary.get("semantic", {}).items():
        fn = sb.get("funnel", {})
        lines.append(
            f"  {mk}: base_corr={fn.get('n_baseline_correct')} valid1={fn.get('n_valid_eq_1.00')} "
            f"ge4+v1={fn.get('n_ge4_and_valid')} eligible={fn.get('n_eligible_all')} unique_ycf={fn.get('n_unique_y_cf')} "
            f"pos_ctrl={sb.get('pos_control_match_y_base')}/{fn.get('n_eligible_all')} skips={sb.get('skip_counts')}"
        )
        for arm, cnts in sb.get("unique_ycf_outcome_counts", {}).items():
            lines.append(f"    {arm:<14s}: {cnts}")

    lines.extend(["", "--- ProsQA Early-Stop & RQ3 Superposition (n=500) ---"])
    for mk in PROSQA_MODELS:
        es = summary.get("earlystop", {}).get(mk, {}).get("all_padded", {})
        rq3_m = summary.get("rq3_prosqa", {}).get(mk, {})
        pr = rq3_m.get("probe", {})
        lines.append(
            f"  {mk:<16s}: n_two_mode={pr.get('n_two_mode_prompts')} probe={pr.get('probe_target_used')} "
            f"| S(k)={[round(v, 3) for v in es.get('s_k', [])[:6]]}"
        )
        diag = rq3_m.get("probe_auroc_calib", {})
        if diag and diag.get("by_t"):
            lines.append(
                f"    {'t':>2s} | {'n':>3s} | {'SS(t)':>6s} | {'pair_acc':>8s} | {'AUROC':>6s} | {'mean(maxp)':>10s} | {'Brier':>6s} | {'Gap':>7s}"
                f"  (max |acc diff vs saved|={diag.get('max_abs_pair_acc_diff', 0.0):.4f})"
            )
            for t_str in sorted(diag["by_t"].keys(), key=lambda s: int(s)):
                d = diag["by_t"][t_str]
                def _fmt(v): return f"{v:6.3f}" if (v is not None and math.isfinite(float(v))) else "   N/A"
                lines.append(
                    f"    {int(t_str):2d} | {d['n']:3d} | {_fmt(d['ss_mean'])} | {_fmt(d['pair_acc']):>8s} | "
                    f"{_fmt(d['auroc'])} | {_fmt(d['mean_max_prob']):>10s} | {_fmt(d['brier'])} | {d['overconfidence_gap']:+7.3f}"
                )

    lines.extend(["", "--- Route B Stop-Step Stability Audit (5-Way Control, GSM8K-Aug) ---"])
    ps = summary.get("premature_stop_stability", {})
    if ps and ps.get("groups"):
        for g in ("prem_final", "prem_final_correct", "prem_final_wrong", "exact_final", "late_final", "cont_odd", "cont_even"):
            gd = ps["groups"][g]
            lines.append(
                f"  {g:<20s}: n_kl={gd['kl']['n']:4d} KL={gd['kl']['mean']:.4f}+/-{gd['kl']['std']:.4f} "
                f"| n_ent={gd['entropy']['n']:4d} Ent={gd['entropy']['mean']:.4f}+/-{gd['entropy']['std']:.4f}"
            )
        lines.append("  Step-matched (k=2,4,6,8,10,12): KL / Ent (n)")
        for k_str in sorted(ps.get("matched_by_step_k", {}).keys(), key=lambda s: int(s)):
            kd = ps["matched_by_step_k"][k_str]
            parts = []
            for g in ("prem_final", "exact_final", "late_final", "cont_even"):
                parts.append(
                    f"{g[:4]}={kd[g]['kl']['mean']:.2f}/{kd[g]['entropy']['mean']:.2f}({kd[g]['entropy']['n']})"
                )
            lines.append(f"    k={int(k_str):2d}: " + " | ".join(parts))
        lines.append("  Mann-Whitney U & 1000-resample 95% bootstrap CI (diff = g1 - g2):")
        for cname, cdict in ps.get("comparisons", {}).items():
            for sl_name, res in cdict.items():
                ek = res["kl"]
                ee = res["entropy"]
                lines.append(
                    f"    {cname} [{sl_name:<6s}] | KL diff={ek['diff']:+.3f} [{ek['ci95'][0]:+.3f},{ek['ci95'][1]:+.3f}] p={ek['p_two_sided']:.2e} "
                    f"| Ent diff={ee['diff']:+.3f} [{ee['ci95'][0]:+.3f},{ee['ci95'][1]:+.3f}] p={ee['p_two_sided']:.2e}"
                )
    lines.append("==========================================================================================")
    return "\n".join(lines) + "\n"


def run_analysis(audit_dir: Path, make_plots: bool = True) -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        "cache": {},
        "smoke": {},
        "rq1": {},
        "rq2": {},
        "semantic": {},
        "earlystop": {},
        "rq3_prosqa": {},
        "stratified": {},
        "premature_stop_stability": {},
    }

    def model_dir(key):
        return audit_dir / "faithful_codi" if key.endswith("_codi") else audit_dir

    for mk in list(GSM8K_MODELS) + list(PROSQA_MODELS):
        cs = _load_json_if_exists(model_dir(mk) / f"{mk}_cache_summary.json")
        if cs:
            if mk == "gsm8k_route_b":
                c_rows = read_jsonl(model_dir(mk) / f"{mk}_cache_test.jsonl")
                if c_rows:
                    tot = bin_n = agr = 0
                    for cr in c_rows:
                        ep = compute_role_parity_agreement(cr.get("role_tags", []))
                        tot += int(ep["n_total_chunks"])
                        bin_n += int(ep["n_binary_classified"])
                        agr += int(ep["n_agree_with_parity"])
                    cs = dict(cs)
                    cs["role_parity_agreement"] = {
                        "n_total_chunks": tot,
                        "n_binary_classified": bin_n,
                        "n_agree_with_parity": agr,
                        "agreement_binary": (agr / bin_n) if bin_n > 0 else float("nan"),
                        "agreement_over_all": (agr / tot) if tot > 0 else float("nan"),
                        "coverage_binary": (bin_n / tot) if tot > 0 else float("nan"),
                    }
            summary["cache"][mk] = cs
        sm = _load_json_if_exists(model_dir(mk) / f"{mk}_smoke.json")
        if sm:
            summary["smoke"][mk] = sm

    for mk in GSM8K_MODELS:
        r1 = read_jsonl(model_dir(mk) / f"{mk}_rq1.jsonl")
        r2 = read_jsonl(model_dir(mk) / f"{mk}_rq2.jsonl")
        if r1:
            summary["rq1"][mk] = _summarize_rq1_model(r1)
        if r2:
            summary["rq2"][mk] = _summarize_rq2_model(r2, mk)
        if r1 or r2:
            summary["stratified"][mk] = _stratify_drift_and_buckets(r1, r2)

    for mk in ("gsm8k_route_b", "gsm8k_colar_ca"):
        ss = _load_json_if_exists(model_dir(mk) / f"{mk}_semantic_summary.json")
        if ss:
            summary["semantic"][mk] = ss

    zero_chk = _load_json_if_exists(audit_dir / "gsm8k_route_b_zero_hook_check.json")
    if zero_chk:
        summary["route_b_zero_hook_check"] = zero_chk

    for mk in ("gsm8k_codi", "gsm8k_colar_ca", "gsm8k_route_b") + PROSQA_MODELS:
        es_rows = read_jsonl(model_dir(mk) / f"{mk}_earlystop.jsonl")
        if es_rows:
            cap = 6 if "codi" in mk else 12
            summary["earlystop"][mk] = _summarize_earlystop(es_rows, max_k=cap)
            if mk == "gsm8k_route_b":
                summary["premature_stop_stability"] = _summarize_premature_stop_stability(es_rows)

    for mk in PROSQA_MODELS:
        tf_rows = read_jsonl(model_dir(mk) / f"{mk}_rq3_tf.jsonl")
        pr = _load_json_if_exists(model_dir(mk) / f"{mk}_rq3_probe.json")
        h_pt = model_dir(mk) / f"{mk}_rq3_hidden_test.pt"
        if tf_rows or pr:
            entry_rq3: Dict[str, Any] = {
                "tf_by_t": _summarize_rq3_tf(tf_rows) if tf_rows else {},
                "probe": pr or {},
            }
            if h_pt.exists() and pr:
                entry_rq3["probe_auroc_calib"] = _reproduce_prosqa_probe_auroc(h_pt, pr, mk)
            summary["rq3_prosqa"][mk] = entry_rq3

    clean = _sanitize_json(summary)
    atomic_write_text(audit_dir / "summary.json", json.dumps(clean, indent=2))
    txt = format_summary_txt(clean)
    atomic_write_text(audit_dir / "summary.txt", txt)

    if make_plots:
        plot_fig1_rq2_influence_t6(clean, audit_dir)
        plot_fig2_route_b_roles_semantic(clean, audit_dir)
        plot_fig3_prosqa_earlystop_rq3(clean, audit_dir)
        plot_fig4_stratified_drift_stop(clean, audit_dir)
    return clean


def main() -> None:
    p = argparse.ArgumentParser(description="Analyze Causal Audit JSONLs and render 4 figures")
    p.add_argument("--audit-dir", default="outputs/causal_audit")
    p.add_argument("--no-plots", action="store_true")
    args = p.parse_args()
    summary = run_analysis(Path(args.audit_dir), make_plots=(not args.no_plots))
    print((Path(args.audit_dir) / "summary.txt").read_text())


if __name__ == "__main__":
    main()
