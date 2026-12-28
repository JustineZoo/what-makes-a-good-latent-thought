#!/usr/bin/env python3
"""CPU-only statistical analysis, 3-way verdict, LaTeX tables, and 3 figures for Step 2 Redundancy Audit.

Reads JSON/JSONL artifacts from --audit-dir (default: outputs/causal_audit/redundancy_step2) and writes:
  - summary.json
  - summary.txt
  - tables_step2.tex
  - fig_step2_variance_static_bias.{pdf,png}
  - fig_step2_all_slot_ablations.{pdf,png}
  - fig_step2_m_of_t_curve.{pdf,png}
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from scripts.codi_redundancy_audit import (
    MODEL_SPECS,
    RQ1_REF_FLIP,
    atomic_write_json,
    atomic_write_text,
    read_jsonl,
    sanitize_for_json,
)

DEFAULT_AUDIT_DIR = "outputs/causal_audit/redundancy_step2"
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 12345

DATASET_EXPECTED_N: Dict[str, int] = {
    "gsm8k": 1319,
    "prosqa": 500,
}

DATASET_MODELS: Dict[str, Tuple[str, ...]] = {
    "gsm8k": ("route_b", "codi", "colar_ca", "colar_c5"),
    "prosqa": ("route_b", "codi", "colar_ca"),
}

NO_COT_REF: Dict[str, float] = {
    "gsm8k": 0.2820,
    "prosqa": 0.9987,
}

DISPLAY_NAME: Dict[str, str] = {
    "route_b": "Route B 12/4",
    "codi": "CODI k=6",
    "colar_ca": "CoLaR+CA 12/4",
    "colar_c5": "CoLaR c=5",
}

MODEL_COLOR: Dict[str, str] = {
    "route_b": "#e76f51",
    "codi": "#2a9d8f",
    "colar_ca": "#f4a261",
    "colar_c5": "#457b9d",
}


# ---------------------------------------------------------------------------
# Exact Statistical Tests & Curve Metrics (Zero-SciPy, Pure Python + NumPy)
# ---------------------------------------------------------------------------


def exact_mcnemar_test(base_correct: Sequence[bool], cf_correct: Sequence[bool]) -> Dict[str, Any]:
    """Exact two-sided binomial McNemar test on paired correctness arrays.

    Counts:
      b = base correct & cf wrong (r2w)
      c = base wrong   & cf correct (w2r)
    Uses log-space exact binomial PMF sum to avoid overflow at any b+c.
    """
    if len(base_correct) != len(cf_correct):
        raise ValueError(f"Length mismatch: {len(base_correct)} vs {len(cf_correct)}")
    b = 0
    c = 0
    for yb, yc in zip(base_correct, cf_correct):
        if yb and not yc:
            b += 1
        elif (not yb) and yc:
            c += 1
    n = b + c
    if n == 0:
        return {"b_r2w": 0, "c_w2r": 0, "n_discordant": 0, "p_exact": 1.0}

    k = min(b, c)
    log_half_n = -n * math.log(2.0)
    log_fact_n = math.lgamma(n + 1)
    log_terms = [
        log_fact_n - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_n
        for i in range(k + 1)
    ]
    m = max(log_terms)
    p_one_sided = math.exp(m) * sum(math.exp(lt - m) for lt in log_terms)
    p_two_sided = min(1.0, max(0.0, 2.0 * p_one_sided))
    return {
        "b_r2w": int(b),
        "c_w2r": int(c),
        "n_discordant": int(n),
        "p_exact": float(p_two_sided),
    }


def benjamini_hochberg_fdr(p_values: Sequence[float]) -> List[float]:
    """Compute Benjamini-Hochberg adjusted FDR q-values, monotone in p and clipped to [0, 1]."""
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda idx: float(p_values[idx]))
    q_sorted = [0.0] * m
    running_min = 1.0
    for rank_0 in range(m - 1, -1, -1):
        rank_1 = rank_0 + 1
        p = float(p_values[order[rank_0]])
        if not math.isfinite(p):
            raise ValueError(f"Non-finite p-value in BH FDR: {p}")
        p = min(1.0, max(0.0, p))
        raw_q = p * (m / rank_1)
        running_min = min(running_min, raw_q)
        q_sorted[rank_0] = min(1.0, max(0.0, running_min))
    q_out = [0.0] * m
    for rank_0, orig_idx in enumerate(order):
        q_out[orig_idx] = q_sorted[rank_0]
    return q_out


def paired_bootstrap_ci(
    base_correct: Sequence[bool],
    cf_correct: Sequence[bool],
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Paired 95% percentile bootstrap CIs for Acc_base, Acc_cf, and Delta = Acc_cf - Acc_base."""
    yb = np.asarray(base_correct, dtype=np.float64)
    yc = np.asarray(cf_correct, dtype=np.float64)
    if yb.shape != yc.shape or yb.size == 0:
        raise ValueError(f"Invalid paired arrays: {yb.shape} vs {yc.shape}")
    n = yb.shape[0]
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, n, size=(n_resamples, n))
    b_means = yb[idx].mean(axis=1)
    c_means = yc[idx].mean(axis=1)
    d_means = c_means - b_means
    lo_q = 100.0 * (alpha / 2.0)
    hi_q = 100.0 * (1.0 - alpha / 2.0)
    return {
        "n": int(n),
        "n_resamples": int(n_resamples),
        "seed": int(seed),
        "acc_base": float(yb.mean()),
        "acc_base_ci95": [float(np.percentile(b_means, lo_q)), float(np.percentile(b_means, hi_q))],
        "acc_cf": float(yc.mean()),
        "acc_cf_ci95": [float(np.percentile(c_means, lo_q)), float(np.percentile(c_means, hi_q))],
        "delta": float(yc.mean() - yb.mean()),
        "delta_ci95": [float(np.percentile(d_means, lo_q)), float(np.percentile(d_means, hi_q))],
    }


def compute_retention_metrics(
    m_vals: Sequence[int],
    acc_vals: Sequence[float],
    acc_base: float,
    acc_all_mean: float,
    T: int,
    eps: float = 1e-3,
    min_gap_well_defined: float = 0.02,
) -> Dict[str, Any]:
    """Compute normalized retention curve, m_50 linear interpolation, and trapezoidal Retention AUC."""
    if len(m_vals) != len(acc_vals) or len(m_vals) < 2:
        raise ValueError("Need >=2 paired (m, acc) points for retention metrics")
    pairs = sorted(zip(m_vals, acc_vals), key=lambda p: p[0])
    ms = [int(p[0]) for p in pairs]
    accs = [float(p[1]) for p in pairs]
    gap = float(acc_base - acc_all_mean)
    well_defined = gap >= min_gap_well_defined
    denom = max(gap, eps)
    rets = [float((a - acc_all_mean) / denom) for a in accs]

    m_50: Optional[float] = None
    if well_defined:
        for i in range(len(ms) - 1):
            r0, r1 = rets[i], rets[i + 1]
            m0, m1 = ms[i], ms[i + 1]
            if r0 >= 0.5 and r1 <= 0.5:
                if abs(r1 - r0) < 1e-12:
                    m_50 = float(m0)
                else:
                    frac = (0.5 - r0) / (r1 - r0)
                    m_50 = float(m0 + frac * (m1 - m0))
                break

    xs = np.asarray([m / max(1, T) for m in ms], dtype=np.float64)
    ys = np.asarray(rets, dtype=np.float64)
    # Use np.trapezoid (NumPy 2.x) with compatibility guard for NumPy 1.x.
    trap_fn = getattr(np, "trapezoid", None) or np.trapz
    auc = float(trap_fn(ys, xs))
    return {
        "m": ms,
        "acc": accs,
        "retention": rets,
        "acc_base": float(acc_base),
        "acc_all_mean": float(acc_all_mean),
        "gap_base_minus_all_mean": gap,
        "retention_well_defined": bool(well_defined),
        "m_50": m_50,
        "retention_auc": auc if well_defined else None,
    }


def _mean_std_flag(vals: Sequence[float]) -> Dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    rng = float(arr.max() - arr.min()) if arr.size > 1 else 0.0
    return {
        "values": [float(v) for v in vals],
        "mean": mean,
        "std": std,
        "range": rng,
        "bimodal_flag": bool(std >= 0.015 or rng >= 0.03),
    }


# ---------------------------------------------------------------------------
# Strict Integrity Assertions & Artifact Readers
# ---------------------------------------------------------------------------


def load_and_verify_all_slot(
    audit_dir: Path,
    dataset: str,
    model_key: str,
    seeds: Sequence[int],
) -> Tuple[Dict[int, Dict[str, Any]], Dict[str, Any]]:
    """Load all_slot JSONL files with exact count, uniqueness, and non-NaN checks."""
    exp_n = DATASET_EXPECTED_N[dataset]
    per_seed: Dict[int, Dict[str, Any]] = {}
    seen_keys = set()

    for seed in seeds:
        meta_path = audit_dir / "all_slot" / f"{dataset}_{model_key}_s{seed}_meta.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text())
        conds = list(meta["conditions"])
        by_cond: Dict[str, Dict[str, Any]] = {}
        base_rows = read_jsonl(audit_dir / "all_slot" / f"{dataset}_{model_key}_s{seed}_baseline.jsonl")
        if len(base_rows) != exp_n:
            raise AssertionError(f"Expected {exp_n} rows in baseline {dataset}:{model_key}:s{seed}, got {len(base_rows)}")
        base_rows_sorted = sorted(base_rows, key=lambda r: int(r["idx"]))
        base_corr = [bool(r["correct"]) for r in base_rows_sorted]

        p_vals_for_fdr: List[float] = []
        cond_order_for_fdr: List[str] = []

        for cond in conds:
            jl = audit_dir / "all_slot" / f"{dataset}_{model_key}_s{seed}_{cond}.jsonl"
            rows = read_jsonl(jl)
            if len(rows) != exp_n:
                raise AssertionError(f"Row count mismatch for {jl}: {len(rows)} != {exp_n}")
            for r in rows:
                k = (r["model"], int(r["seed"]), r["condition"], int(r["idx"]))
                if k in seen_keys:
                    raise AssertionError(f"Duplicate key in all_slot: {k}")
                seen_keys.add(k)
            rows_sorted = sorted(rows, key=lambda r: int(r["idx"]))
            cf_corr = [bool(r["correct"]) for r in rows_sorted]
            flip_rate = float(np.mean([bool(r["flipped"]) for r in rows_sorted]))
            corr_flip_rate = float(np.mean([b != c for b, c in zip(base_corr, cf_corr)]))
            mal_rate = float(np.mean([bool(r["empty_or_malformed"]) for r in rows_sorted]))
            mean_L_cf = float(np.mean([int(r["n_latent_cf"]) for r in rows_sorted]))
            stop_chg = float(np.mean([bool(r["stop_changed"]) for r in rows_sorted]))
            if not all(math.isfinite(x) for x in (flip_rate, corr_flip_rate, mal_rate, mean_L_cf, stop_chg)):
                raise AssertionError(f"Non-finite summary metric in {dataset}:{model_key}:s{seed}:{cond}")

            boot = paired_bootstrap_ci(base_corr, cf_corr, BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED)
            mcn = exact_mcnemar_test(base_corr, cf_corr) if cond != "baseline" else {"b_r2w": 0, "c_w2r": 0, "n_discordant": 0, "p_exact": 1.0}
            v_vals = [float(r["valid_frac"]) for r in rows_sorted if r.get("valid_frac") is not None]
            e_vals = [bool(r["is_all_valid"]) for r in rows_sorted if r.get("is_all_valid") is not None]
            by_cond[cond] = {
                "n": len(rows_sorted),
                "acc": boot["acc_cf"],
                "acc_ci95": boot["acc_cf_ci95"],
                "acc_base": boot["acc_base"],
                "acc_base_ci95": boot["acc_base_ci95"],
                "delta": boot["delta"],
                "delta_ci95": boot["delta_ci95"],
                "flip_rate": flip_rate,
                "correctness_flip_rate": corr_flip_rate,
                "malformed_rate": mal_rate,
                "mean_n_latent_cf": mean_L_cf,
                "stop_changed_rate": stop_chg,
                "mean_valid_frac": float(np.mean(v_vals)) if v_vals else None,
                "eq100_rate": float(np.mean(e_vals)) if e_vals else None,
                "mcnemar": mcn,
                "correct_vec": cf_corr,
            }
            if cond != "baseline":
                p_vals_for_fdr.append(mcn["p_exact"])
                cond_order_for_fdr.append(cond)

        qs = benjamini_hochberg_fdr(p_vals_for_fdr)
        for c_name, q_val in zip(cond_order_for_fdr, qs):
            by_cond[c_name]["mcnemar"]["q_bh"] = float(q_val)
        by_cond["baseline"]["mcnemar"]["q_bh"] = 1.0

        per_seed[seed] = {
            "meta": meta,
            "conditions": by_cond,
        }

    # Aggregate 3-seed means/stds & pooled McNemar across available seeds.
    agg: Dict[str, Any] = {}
    avail_seeds = sorted(per_seed.keys())
    if avail_seeds:
        common_conds = [c for c in per_seed[avail_seeds[0]]["conditions"] if all(c in per_seed[s]["conditions"] for s in avail_seeds)]
        p_pool_list: List[float] = []
        c_pool_list: List[str] = []
        for cond in common_conds:
            accs = [per_seed[s]["conditions"][cond]["acc"] for s in avail_seeds]
            deltas = [per_seed[s]["conditions"][cond]["delta"] for s in avail_seeds]
            flips = [per_seed[s]["conditions"][cond]["flip_rate"] for s in avail_seeds]
            cflips = [per_seed[s]["conditions"][cond]["correctness_flip_rate"] for s in avail_seeds]
            mals = [per_seed[s]["conditions"][cond]["malformed_rate"] for s in avail_seeds]
            pooled_base = [b for s in avail_seeds for b in per_seed[s]["conditions"]["baseline"]["correct_vec"]]
            pooled_cf = [b for s in avail_seeds for b in per_seed[s]["conditions"][cond]["correct_vec"]]
            mcn_pool = exact_mcnemar_test(pooled_base, pooled_cf) if cond != "baseline" else {"b_r2w": 0, "c_w2r": 0, "n_discordant": 0, "p_exact": 1.0}
            boot_pool = paired_bootstrap_ci(pooled_base, pooled_cf, BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED)
            agg[cond] = {
                "n_seeds": len(avail_seeds),
                "seeds": avail_seeds,
                "acc": _mean_std_flag(accs),
                "delta": _mean_std_flag(deltas),
                "flip_rate": _mean_std_flag(flips),
                "correctness_flip_rate": _mean_std_flag(cflips),
                "malformed_rate": _mean_std_flag(mals),
                "pooled_n": len(pooled_base),
                "pooled_acc": boot_pool["acc_cf"],
                "pooled_acc_ci95": boot_pool["acc_cf_ci95"],
                "pooled_delta": boot_pool["delta"],
                "pooled_delta_ci95": boot_pool["delta_ci95"],
                "pooled_mcnemar": mcn_pool,
            }
            if cond != "baseline":
                p_pool_list.append(mcn_pool["p_exact"])
                c_pool_list.append(cond)
        qs_pool = benjamini_hochberg_fdr(p_pool_list)
        for cn, qv in zip(c_pool_list, qs_pool):
            agg[cn]["pooled_mcnemar"]["q_bh"] = float(qv)
        if "baseline" in agg:
            agg["baseline"]["pooled_mcnemar"]["q_bh"] = 1.0

    # Strip raw boolean vectors before JSON serialization.
    for s in per_seed:
        for cond in per_seed[s]["conditions"]:
            per_seed[s]["conditions"][cond].pop("correct_vec", None)

    return per_seed, agg


def analyze_m_of_t(audit_dir: Path, dataset: str, model_key: str, seed: int = 0) -> Optional[Dict[str, Any]]:
    jl = audit_dir / "m_of_t" / f"{dataset}_{model_key}_s{seed}.jsonl"
    mp = audit_dir / "m_of_t" / f"{dataset}_{model_key}_s{seed}_meta.json"
    if not (jl.exists() and mp.exists()):
        return None
    meta = json.loads(mp.read_text())
    rows = read_jsonl(jl)

    seen = set()
    for r in rows:
        k = (r["model"], int(r["seed"]), r["semantics"], r["subset_type"], int(r["perm_id"]), int(r["m"]), int(r["idx"]))
        if k in seen:
            raise AssertionError(f"Duplicate key in m_of_t: {k}")
        seen.add(k)

    def _summarize_slice(slice_name: str, filt_rows: Sequence[Mapping[str, Any]], T_ref: int) -> Dict[str, Any]:
        out: Dict[str, Any] = {"n_rows": len(filt_rows), "by_semantics": {}}
        for sem in ("closed_loop", "cached_override"):
            srows = [r for r in filt_rows if r["semantics"] == sem]
            base_rows = [r for r in srows if r["subset_type"] == "baseline"]
            allm_rows = [r for r in srows if r["subset_type"] == "all_mean"]
            if not base_rows or not allm_rows:
                continue
            acc_base = float(np.mean([bool(r["correct"]) for r in base_rows]))
            acc_allm = float(np.mean([bool(r["correct"]) for r in allm_rows]))
            n_ex = len(base_rows)

            curves: Dict[str, Any] = {}
            for stype in ("random", "prefix", "suffix"):
                sr = [r for r in srows if r["subset_type"] == stype]
                if not sr:
                    continue
                by_m: Dict[int, List[Mapping[str, Any]]] = {}
                for r in sr:
                    by_m.setdefault(int(r["m"]), []).append(r)
                ms = sorted(by_m.keys())
                m_curve: Dict[str, Any] = {}
                for m in ms:
                    mr = by_m[m]
                    if stype == "random":
                        by_p: Dict[int, List[Mapping[str, Any]]] = {}
                        for r in mr:
                            by_p.setdefault(int(r["perm_id"]), []).append(r)
                        p_accs = [float(np.mean([bool(x["correct"]) for x in pr])) for pr in by_p.values()]
                        p_flips = [float(np.mean([bool(x["flipped"]) for x in pr])) for pr in by_p.values()]
                        p_cflips = [float(np.mean([bool(x["correct"]) != bool(x["base_correct"]) for x in pr])) for pr in by_p.values()]
                        m_curve[str(m)] = {
                            "n_rows": len(mr),
                            "n_perms": len(by_p),
                            "acc_mean": float(np.mean(p_accs)),
                            "acc_min": float(np.min(p_accs)),
                            "acc_max": float(np.max(p_accs)),
                            "flip_mean": float(np.mean(p_flips)),
                            "flip_min": float(np.min(p_flips)),
                            "flip_max": float(np.max(p_flips)),
                            "corr_flip_mean": float(np.mean(p_cflips)),
                            "corr_flip_min": float(np.min(p_cflips)),
                            "corr_flip_max": float(np.max(p_cflips)),
                        }
                    else:
                        m_curve[str(m)] = {
                            "n_rows": len(mr),
                            "acc_mean": float(np.mean([bool(x["correct"]) for x in mr])),
                            "flip_mean": float(np.mean([bool(x["flipped"]) for x in mr])),
                            "corr_flip_mean": float(np.mean([bool(x["correct"]) != bool(x["base_correct"]) for x in mr])),
                        }
                ret_ms = [0] + ms + ([T_ref] if T_ref not in ms else [])
                ret_accs = [acc_base] + [m_curve[str(m)]["acc_mean"] for m in ms] + ([acc_allm] if T_ref not in ms else [])
                ret = compute_retention_metrics(ret_ms, ret_accs, acc_base, acc_allm, T=T_ref)
                curves[stype] = {"by_m": m_curve, "retention": ret}

            # Leave-one-in (m=T-1, L6 only)
            loi_rows = [r for r in srows if r["subset_type"] == "leave_one_in"]
            loi_by_slot: Dict[str, Any] = {}
            for slot in range(1, 7):
                lr = [r for r in loi_rows if r.get("kept_slot") == slot]
                if lr:
                    loi_by_slot[str(slot)] = {
                        "n": len(lr),
                        "acc": float(np.mean([bool(x["correct"]) for x in lr])),
                        "flip_rate": float(np.mean([bool(x["flipped"]) for x in lr])),
                        "corr_flip_rate": float(np.mean([bool(x["correct"]) != bool(x["base_correct"]) for x in lr])),
                    }

            # Role-only subsets
            role_out: Dict[str, Any] = {}
            for rtype in (
                "role_replace_r4_keep_r12",
                "role_replace_r12_keep_r4",
                "role_replace_even_keep_odd",
                "role_replace_odd_keep_even",
            ):
                rr = [r for r in srows if r["subset_type"] == rtype]
                if rr:
                    role_out[rtype] = {
                        "n": len(rr),
                        "acc": float(np.mean([bool(x["correct"]) for x in rr])),
                        "flip_rate": float(np.mean([bool(x["flipped"]) for x in rr])),
                        "corr_flip_rate": float(np.mean([bool(x["correct"]) != bool(x["base_correct"]) for x in rr])),
                        "acc_delta_vs_base": float(np.mean([bool(x["correct"]) for x in rr]) - acc_base),
                        "mean_m": float(np.mean([int(x["m"]) for x in rr])),
                    }

            out["by_semantics"][sem] = {
                "n_examples": n_ex,
                "acc_base": acc_base,
                "acc_all_mean": acc_allm,
                "all_mean_flip": float(np.mean([bool(r["flipped"]) for r in allm_rows])),
                "all_mean_corr_flip": float(np.mean([bool(r["correct"]) != bool(r["base_correct"]) for r in allm_rows])),
                "curves": curves,
                "leave_one_in": loi_by_slot,
                "role_only": role_out,
            }
        return out

    l6_rows = [r for r in rows if bool(r["is_L6"])]
    return {
        "meta": meta,
        "L6_matched": _summarize_slice("L6_matched", l6_rows, T_ref=6),
        "full_variable_L": _summarize_slice("full_variable_L", rows, T_ref=6),
    }


def _pooled_mu_t_ref_stats(hs: Mapping[str, Any], ref_key: str = "vs_train1k") -> Dict[str, Any]:
    """Sample-weighted average of per-step `geometry_by_step[1..6][ref_key]` (centered on `mu_t`, not `mu_global`)."""
    gs = hs.get("geometry_by_step", {})
    w_tot = 0.0
    cos_sum = 0.0
    rel_sum = 0.0
    nr_sum = 0.0
    for t_str, blk in gs.items():
        ref = blk.get(ref_key)
        n_t = float(blk.get("n", 0))
        if ref is None or n_t <= 0:
            continue
        w_tot += n_t
        cos_sum += n_t * float(ref["cos_mean"])
        rel_sum += n_t * float(ref["rel_dev_mean"])
        nr_sum += n_t * float(ref["norm_ratio_mu_over_mean_z"])
    if w_tot <= 0.0:
        return {"n_total": 0, "cos_mean": float("nan"), "rel_dev_mean": float("nan"), "norm_ratio_mu_over_mean_z": float("nan")}
    return {
        "n_total": int(w_tot),
        "cos_mean": cos_sum / w_tot,
        "rel_dev_mean": rel_sum / w_tot,
        "norm_ratio_mu_over_mean_z": nr_sum / w_tot,
    }


def compute_effective_fallbacks(audit_dir: Path, dataset: str, model_key: str, seed: int) -> Optional[Dict[str, Any]]:
    """Recompute natural_stop fallback counts counting ONLY actually queried steps t <= max_L_cf."""
    meta_path = audit_dir / "all_slot" / f"{dataset}_{model_key}_s{seed}_meta.json"
    if not meta_path.exists():
        return None
    meta = json.loads(meta_path.read_text())
    fbs = meta.get("fallbacks", {})
    out: Dict[str, Any] = {}
    for cond, fb in fbs.items():
        if not isinstance(fb, dict):
            continue
        by_t = fb.get("by_t", {})
        if "natural" not in cond:
            out[cond] = {
                "logged_total": int(fb.get("total_fallbacks", 0)),
                "effective_total": int(fb.get("total_fallbacks", 0)),
                "max_L_cf": None,
                "min_fb_t": min((int(t) for t, v in by_t.items() if v.get("used_fallback")), default=None),
            }
            continue
        jl = audit_dir / "all_slot" / f"{dataset}_{model_key}_s{seed}_{cond}.jsonl"
        max_L = max((int(r["n_latent_cf"]) for r in read_jsonl(jl)), default=0) if jl.exists() else 0
        rows_c = read_jsonl(jl) if jl.exists() else []
        eff_tot = 0
        fb_ts = sorted(int(t) for t, v in by_t.items() if v.get("used_fallback"))
        for r in rows_c:
            lc = int(r["n_latent_cf"])
            for t in fb_ts:
                if t <= lc:
                    eff_tot += 1
        out[cond] = {
            "logged_total": int(fb.get("total_fallbacks", 0)),
            "effective_total": int(eff_tot),
            "max_L_cf": int(max_L),
            "min_fb_t": fb_ts[0] if fb_ts else None,
        }
    return out


def compute_verdict(
    dataset: str,
    var_reports: Mapping[str, Any],
    all_slot_agg: Mapping[str, Any],
    all_slot_s0: Mapping[str, Any],
    m_of_t_reports: Mapping[str, Any],
) -> Dict[str, Any]:
    """Explicit evidence-based 3-way H1/H2/H3 diagnostic verdict (no forced winner)."""
    no_cot = NO_COT_REF[dataset]
    evidence: Dict[str, Any] = {}
    for mk in ("codi", "route_b", "colar_ca", "colar_c5"):
        if mk not in DATASET_MODELS[dataset]:
            continue
        vd = var_reports.get(mk, {}).get("views", {}).get("hook_space", {})
        b6 = vd.get("slices", {}).get("balanced_L6_exact", {})
        gp = vd.get("geometry_pooled_1_6", {})
        pw = gp.get("pairwise_cos", {}).get("mean")
        mu_t_tr1k = _pooled_mu_t_ref_stats(vd, "vs_train1k")
        rel_dev = mu_t_tr1k.get("rel_dev_mean")
        rel_dev_global = gp.get("vs_train1k", {}).get("rel_dev_mean")
        var_t_share = b6.get("share_time")

        ag = all_slot_agg.get(mk, {})
        base_acc = ag.get("baseline", {}).get("acc", {}).get("mean")
        k0_acc = ag.get("k0_strip", {}).get("acc", {}).get("mean")
        mean_key = "all_mean_lat_train1k" if mk == "codi" else "all_mean_lat_train1k_matched"
        mean_acc = ag.get(mean_key, {}).get("acc", {}).get("mean")
        zero_key = "all_zero" if mk == "codi" else "all_zero_matched"
        zero_acc = ag.get(zero_key, {}).get("acc", {}).get("mean")

        mt = m_of_t_reports.get(mk, {})
        l6_sem = mt.get("L6_matched", {}).get("by_semantics", {})
        cl_m1 = l6_sem.get("closed_loop", {}).get("curves", {}).get("random", {}).get("by_m", {}).get("1", {})
        co_m1 = l6_sem.get("cached_override", {}).get("curves", {}).get("random", {}).get("by_m", {}).get("1", {})
        cl_accs = l6_sem.get("closed_loop", {}).get("curves", {}).get("random", {}).get("by_m", {})
        co_accs = l6_sem.get("cached_override", {}).get("curves", {}).get("random", {}).get("by_m", {})
        cl_minus_co = []
        for m_str in ("1", "2", "3", "4", "5"):
            if m_str in cl_accs and m_str in co_accs:
                cl_minus_co.append(float(cl_accs[m_str]["acc_mean"] - co_accs[m_str]["acc_mean"]))

        evidence[mk] = {
            "baseline_acc_3s": base_acc,
            "k0_strip_acc_3s": k0_acc,
            "k0_delta_pp": (k0_acc - base_acc) * 100.0 if (base_acc is not None and k0_acc is not None) else None,
            "all_mean_train1k_acc_3s": mean_acc,
            "all_mean_delta_pp": (mean_acc - base_acc) * 100.0 if (base_acc is not None and mean_acc is not None) else None,
            "all_mean_minus_nocot_pp": (mean_acc - no_cot) * 100.0 if mean_acc is not None else None,
            "all_zero_acc_3s": zero_acc,
            "var_time_share_L6": var_t_share,
            "pairwise_cos_pooled_1_6": pw,
            "cos_vs_mu_t_train1k_1_6": mu_t_tr1k.get("cos_mean"),
            "rel_dev_vs_mu_t_train1k_1_6": rel_dev,
            "rel_dev_vs_mu_global_train1k_1_6": rel_dev_global,
            "m1_closed_loop_ans_flip_L6": cl_m1.get("flip_mean"),
            "m1_closed_loop_corr_flip_L6": cl_m1.get("corr_flip_mean"),
            "m1_cached_override_ans_flip_L6": co_m1.get("flip_mean"),
            "m1_cached_override_corr_flip_L6": co_m1.get("corr_flip_mean"),
            "mean_acc_cl_minus_co_pp": float(np.mean(cl_minus_co) * 100.0) if cl_minus_co else None,
        }

    # Build transparent CODI verdict tags (allows mixed hypotheses!).
    ce = evidence.get("codi", {})
    tags: List[str] = []
    if ce:
        pw = ce.get("pairwise_cos_pooled_1_6")
        vt = ce.get("var_time_share_L6")
        am_drop = ce.get("all_mean_delta_pp")
        k0_drop = ce.get("k0_delta_pp")
        cl_co = ce.get("mean_acc_cl_minus_co_pp")
        if pw is not None and pw >= 0.70 and (vt is not None and vt >= 0.50):
            tags.append("H1_supported_high_static_bias")
        elif pw is not None and pw >= 0.50:
            tags.append("H1_partial_static_bias")
        if am_drop is not None and am_drop <= -5.0:
            tags.append("H2_supported_multislot_drop")
        if cl_co is not None and cl_co >= 2.0:
            tags.append("H2_supported_closed_loop_compensation")
        if k0_drop is not None and am_drop is not None and abs(k0_drop) <= 3.0 and abs(am_drop) <= 3.0:
            tags.append("H3_supported_thought_bypass")
        if not tags:
            tags.append("mixed_or_inconclusive_see_numbers")

    return {"dataset": dataset, "no_cot_ref": no_cot, "codi_verdict_tags": tags, "by_model": evidence}


# ---------------------------------------------------------------------------
# Figure Generation (3 crisp 300-dpi PDF + PNG figures)
# ---------------------------------------------------------------------------


def make_figures(summary: Mapping[str, Any], out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "figure.dpi": 150,
    })

    # Figure 1: Variance Decomposition + Per-Step Cosine & Pairwise Off-Diag Cosine
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.5))
    for col_idx, ds in enumerate(("gsm8k", "prosqa")):
        ds_title = "GSM8K-Aug" if ds == "gsm8k" else "ProsQA"
        vd_all = summary["var_decomp"].get(ds, {})
        models = [m for m in DATASET_MODELS[ds] if m in vd_all]

        ax_top = axes[0, col_idx]
        labels, st_vals, si_vals, sr_vals = [], [], [], []
        for m in models:
            hs = vd_all[m]["views"]["hook_space"]
            b6 = hs["slices"]["balanced_L6_exact"]
            if b6.get("n_examples", 0) >= 2:
                labels.append(f"{DISPLAY_NAME[m]}\n(L=6, n={b6['n_examples']})")
                st_vals.append(b6["share_time"] * 100.0)
                si_vals.append(b6["share_inst"] * 100.0)
                sr_vals.append(b6["share_resid"] * 100.0)
            if m in ("route_b", "colar_ca"):
                rs = hs.get("role_slices", {})
                r_keys = ("R12_expr_bal_first3", "R4_res_bal_first3") if ds == "gsm8k" else ("odd_premise_bal_first3", "even_commit_bal_first3")
                for rk, short in zip(r_keys, ("R12" if ds == "gsm8k" else "Odd", "R4" if ds == "gsm8k" else "Even")):
                    blk = rs.get(rk, {})
                    if blk.get("n_examples", 0) >= 2:
                        labels.append(f"{DISPLAY_NAME[m]}\n({short}, n={blk['n_examples']})")
                        st_vals.append(blk["share_time"] * 100.0)
                        si_vals.append(blk["share_inst"] * 100.0)
                        sr_vals.append(blk["share_resid"] * 100.0)
        x = np.arange(len(labels))
        if len(x) > 0:
            ax_top.bar(x, st_vals, label="Var_time", color="#264653")
            ax_top.bar(x, si_vals, bottom=st_vals, label="Var_inst", color="#2a9d8f")
            bot2 = [a + b for a, b in zip(st_vals, si_vals)]
            ax_top.bar(x, sr_vals, bottom=bot2, label="Var_resid", color="#e9c46a")
            ax_top.set_xticks(x)
            ax_top.set_xticklabels(labels, rotation=20, ha="right")
        ax_top.set_ylim(0, 105)
        ax_top.set_ylabel("Variance Share (%)")
        ax_top.set_title(f"{ds_title}: ANOVA Shares (Balanced Slices, s0)")
        ax_top.legend(loc="upper right", frameon=False)
        ax_top.grid(axis="y", alpha=0.25)

        ax_bot = axes[1, col_idx]
        for m in models:
            gs = vd_all[m]["views"]["hook_space"]["geometry_by_step"]
            ts = sorted(int(k) for k in gs.keys())
            cos_mu = [gs[str(t)]["vs_train1k"]["cos_mean"] for t in ts if "vs_train1k" in gs[str(t)]]
            pw_cos = [gs[str(t)]["pairwise_cos"]["mean"] for t in ts]
            if len(cos_mu) == len(ts):
                ax_bot.plot(ts, cos_mu, "-o", color=MODEL_COLOR[m], label=f"{DISPLAY_NAME[m]} cos(z, mu_t)")
            ax_bot.plot(ts, pw_cos, "--s", color=MODEL_COLOR[m], alpha=0.75, label=f"{DISPLAY_NAME[m]} pair-cos")
        ax_bot.set_ylim(-0.05, 1.05)
        ax_bot.set_xticks([1, 2, 3, 4, 5, 6])
        ax_bot.set_xlabel("Latent Slot t")
        ax_bot.set_ylabel("Cosine Similarity")
        ax_bot.set_title(f"{ds_title}: Static-Bias Cosine Diagnostics (s0)")
        ax_bot.legend(ncol=2, fontsize=6.5, loc="lower left", frameon=True, framealpha=0.85)
        ax_bot.grid(alpha=0.25)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig_step2_variance_static_bias.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: All-Slot Ablations (s0..s2 w/ 95% pooled CI) + Variance-Component Arms (s0)
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 7.8))
    for col_idx, ds in enumerate(("gsm8k", "prosqa")):
        ds_title = "GSM8K-Aug" if ds == "gsm8k" else "ProsQA"
        agg_all = summary["all_slot_agg"].get(ds, {})
        s0_all = summary["all_slot_per_seed"].get(ds, {})
        models = [m for m in DATASET_MODELS[ds] if m in agg_all]

        ax_top = axes[0, col_idx]
        bar_defs = [
            ("Baseline", lambda m: "baseline", "#264653"),
            ("k=0 Strip", lambda m: "k0_strip", "#8ab17d"),
            ("All-Mean (Tr1k)", lambda m: "all_mean_lat_train1k" if m == "codi" else "all_mean_lat_train1k_matched", "#e9c46a"),
            ("All-Mean (Val)", lambda m: "all_mean_lat_val" if m == "codi" else "all_mean_lat_val_matched", "#f4a261"),
            ("All-Zero", lambda m: "all_zero" if m == "codi" else "all_zero_matched", "#e76f51"),
        ]
        width = 0.155
        xm = np.arange(len(models))
        for j, (lbl, key_fn, col) in enumerate(bar_defs):
            vals, yerr_lo, yerr_hi = [], [], []
            for m in models:
                ck = key_fn(m)
                blk = agg_all[m].get(ck)
                if blk is None:
                    vals.append(0.0); yerr_lo.append(0.0); yerr_hi.append(0.0)
                else:
                    p = blk["pooled_acc"] * 100.0
                    lo, hi = blk["pooled_acc_ci95"][0] * 100.0, blk["pooled_acc_ci95"][1] * 100.0
                    vals.append(p); yerr_lo.append(max(0.0, p - lo)); yerr_hi.append(max(0.0, hi - p))
            ax_top.bar(xm + (j - 2) * width, vals, width=width, color=col, label=lbl, yerr=[yerr_lo, yerr_hi], capsize=2, error_kw={"lw": 0.8})
        ax_top.axhline(NO_COT_REF[ds] * 100.0, color="#1d3557", linestyle="--", lw=1.1, label=f"No-CoT SFT ({NO_COT_REF[ds]*100:.1f}%)")
        ax_top.set_xticks(xm)
        ax_top.set_xticklabels([DISPLAY_NAME[m] for m in models])
        ax_top.set_ylim(0, 108 if ds == "prosqa" else 55)
        ax_top.set_ylabel("Accuracy (%) [pooled 95% CI]")
        ax_top.set_title(f"{ds_title}: Simultaneous All-Slot Ablations (s0..s2)")
        ax_top.legend(ncol=3, fontsize=6.8, loc="upper right" if ds == "gsm8k" else "lower left", frameon=True)
        ax_top.grid(axis="y", alpha=0.25)

        ax_bot = axes[1, col_idx]
        vc_arms = [
            ("baseline", "Base"),
            ("vc_ablate_time", "-Time"),
            ("vc_ablate_inst", "-Inst"),
            ("vc_ablate_resid", "-Resid"),
            ("vc_isolate_time", "Only Time"),
            ("vc_isolate_inst", "Only Inst"),
            ("vc_isolate_resid", "Only Resid"),
            ("vc_matched_norm_rand", "Rand Match"),
        ]
        xv = np.arange(len(vc_arms))
        w_vc = 0.8 / max(1, len(models))
        for j, m in enumerate(models):
            s0_c = s0_all.get(m, {}).get("0", {}).get("conditions", {})
            vals = [s0_c[ak]["acc"] * 100.0 if ak in s0_c else float("nan") for ak, _ in vc_arms]
            ax_bot.bar(xv + (j - (len(models) - 1) / 2.0) * w_vc, vals, width=w_vc, color=MODEL_COLOR[m], label=DISPLAY_NAME[m])
        ax_bot.axhline(NO_COT_REF[ds] * 100.0, color="#1d3557", linestyle="--", lw=1.0)
        ax_bot.set_xticks(xv)
        ax_bot.set_xticklabels([lbl for _, lbl in vc_arms], rotation=22, ha="right")
        ax_bot.set_ylim(0, 108 if ds == "prosqa" else 55)
        ax_bot.set_ylabel("Accuracy (%) [s0]")
        ax_bot.set_title(f"{ds_title}: Variance-Component Arms (Aswal Fig. 20, s0)")
        ax_bot.legend(fontsize=7, frameon=False)
        ax_bot.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig_step2_all_slot_ablations.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure 3: Cumulative m-of-T Acc(m), Correctness Flip(m) [RQ1], and Answer-String Flip(m)
    fig, axes = plt.subplots(3, 2, figsize=(12.2, 10.6))
    for col_idx, ds in enumerate(("gsm8k", "prosqa")):
        ds_title = "GSM8K-Aug" if ds == "gsm8k" else "ProsQA"
        mt_all = summary["m_of_t"].get(ds, {})
        models = [m for m in DATASET_MODELS[ds] if m in mt_all]

        ax_acc = axes[0, col_idx]
        ax_cflp = axes[1, col_idx]
        ax_aflp = axes[2, col_idx]
        for m in models:
            l6 = mt_all[m]["L6_matched"]["by_semantics"]
            col = MODEL_COLOR[m]
            for sem, ls in (("closed_loop", "-"), ("cached_override", "--")):
                if sem not in l6:
                    continue
                sb = l6[sem]
                cr = sb["curves"].get("random", {}).get("by_m", {})
                ms = [0] + sorted(int(k) for k in cr.keys()) + [6]
                accs = [sb["acc_base"] * 100.0] + [cr[str(k)]["acc_mean"] * 100.0 for k in ms[1:-1]] + [sb["acc_all_mean"] * 100.0]
                cflips = [0.0] + [cr[str(k)]["corr_flip_mean"] * 100.0 for k in ms[1:-1]] + [sb["all_mean_corr_flip"] * 100.0]
                aflips = [0.0] + [cr[str(k)]["flip_mean"] * 100.0 for k in ms[1:-1]] + [sb["all_mean_flip"] * 100.0]
                lbl = f"{DISPLAY_NAME[m]} ({'CL' if sem == 'closed_loop' else 'CO'})"
                ax_acc.plot(ms, accs, linestyle=ls, marker="o", ms=3.5, color=col, label=lbl)
                ax_cflp.plot(ms, cflips, linestyle=ls, marker="o", ms=3.5, color=col, label=lbl)
                ax_aflp.plot(ms, aflips, linestyle=ls, marker="o", ms=3.5, color=col, label=lbl)
                if sem == "closed_loop" and ms[1:-1]:
                    alo = [sb["acc_base"] * 100.0] + [cr[str(k)]["acc_min"] * 100.0 for k in ms[1:-1]] + [sb["acc_all_mean"] * 100.0]
                    ahi = [sb["acc_base"] * 100.0] + [cr[str(k)]["acc_max"] * 100.0 for k in ms[1:-1]] + [sb["acc_all_mean"] * 100.0]
                    ax_acc.fill_between(ms, alo, ahi, color=col, alpha=0.10)
            if "closed_loop" in l6:
                for stype, ls2 in (("prefix", ":"), ("suffix", "-.")):
                    cs = l6["closed_loop"]["curves"].get(stype, {}).get("by_m", {})
                    if cs:
                        ms2 = [0] + sorted(int(k) for k in cs.keys()) + [6]
                        a2 = [l6["closed_loop"]["acc_base"] * 100.0] + [cs[str(k)]["acc_mean"] * 100.0 for k in ms2[1:-1]] + [l6["closed_loop"]["acc_all_mean"] * 100.0]
                        ax_acc.plot(ms2, a2, linestyle=ls2, color=col, alpha=0.45, lw=0.9)

        ax_acc.axhline(NO_COT_REF[ds] * 100.0, color="#1d3557", linestyle=":", lw=1.1, label="No-CoT SFT")
        ax_acc.set_xticks(list(range(7)))
        ax_acc.set_ylabel("Accuracy (%)")
        ax_acc.set_title(f"{ds_title}: Cumulative m-of-6 Acc(m) [solid=CL, dashed=CO]")
        ax_acc.legend(ncol=2, fontsize=6.5, frameon=True, framealpha=0.85)
        ax_acc.grid(alpha=0.25)

        ax_cflp.set_xticks(list(range(7)))
        ax_cflp.set_ylabel("Correctness Flip (%) [RQ1]")
        ax_cflp.set_title(f"{ds_title}: Cumulative m-of-6 Correctness Flip(m) [solid=CL, dashed=CO]")
        ax_cflp.set_ylim(-2, 102)
        ax_cflp.grid(alpha=0.25)

        ax_aflp.set_xticks(list(range(7)))
        ax_aflp.set_xlabel("Replaced Slots m (of T=6)")
        ax_aflp.set_ylabel("Answer-String Flip (%)")
        ax_aflp.set_title(f"{ds_title}: Cumulative m-of-6 Answer-String Flip(m) [solid=CL, dashed=CO]")
        ax_aflp.set_ylim(-2, 102)
        ax_aflp.grid(alpha=0.25)

        # Inset: leave_one_in mean + role-only summary text box.
        inset_lines = []
        for m in models:
            cl = mt_all[m]["L6_matched"]["by_semantics"].get("closed_loop", {})
            loi = cl.get("leave_one_in", {})
            if loi:
                mean_loi = np.mean([v["acc"] for v in loi.values()]) * 100.0
                inset_lines.append(f"{DISPLAY_NAME[m]} LOI: {mean_loi:.1f}%")
            ro = mt_all[m]["full_variable_L"]["by_semantics"].get("closed_loop", {}).get("role_only", {})
            for rk, rv in ro.items():
                short = rk.replace("role_replace_", "rep_").replace("_keep_", "/")
                inset_lines.append(f"  {short}: {rv['acc']*100:.1f}%")
        if inset_lines:
            ax_aflp.text(
                0.02, 0.96, "\n".join(inset_lines),
                transform=ax_aflp.transAxes, va="top", ha="left",
                fontsize=6.2, bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "#ccc", "alpha": 0.88},
            )

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig_step2_m_of_t_curve.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Text & LaTeX Report Writers
# ---------------------------------------------------------------------------


def format_reports(summary: Mapping[str, Any]) -> Tuple[str, str]:
    lines: List[str] = [
        "=" * 108,
        " Step 2 Multi-Slot Redundancy & Static-Bias Audit Report",
        "=" * 108,
    ]
    tex_lines: List[str] = ["% Auto-generated by scripts/analyze_codi_redundancy.py"]

    for ds in ("gsm8k", "prosqa"):
        ds_title = "GSM8K-Aug" if ds == "gsm8k" else "ProsQA"
        lines.append(f"\n### {ds_title} — Variance Decomposition & Static-Bias Diagnostics (s0)")
        lines.append(f"{'Model':<16s} | {'Slice':<18s} | {'n':>5s} | {'VarT%':>6s} | {'VarI%':>6s} | {'VarR%':>6s} | {'Cross%':>7s} | {'cos(mu_t)':>9s} | {'cos(mu_g)':>9s} | {'pairCos':>7s} | {'effRk':>6s}")
        lines.append("-" * 124)
        for m in DATASET_MODELS[ds]:
            vd = summary["var_decomp"].get(ds, {}).get(m)
            if not vd:
                continue
            hs = vd["views"]["hook_space"]
            mt_stats = _pooled_mu_t_ref_stats(hs, "vs_train1k")
            for sname in ("balanced_L6_exact", "balanced_prefix6", "full_unbalanced"):
                sl = hs["slices"].get(sname, {})
                if sl.get("n_examples", 0) < 2:
                    continue
                gp = hs["geometry_pooled_1_6"]
                cm_t = mt_stats["cos_mean"]
                cm_g = gp.get("vs_train1k", {}).get("cos_mean", float("nan"))
                pc = gp.get("pairwise_cos", {}).get("mean", float("nan"))
                er = gp.get("pca", {}).get("entropy_eff_rank", float("nan"))
                lines.append(
                    f"{DISPLAY_NAME[m]:<16s} | {sname:<18s} | {sl['n_examples']:>5d} | "
                    f"{sl['share_time']*100:5.1f}% | {sl['share_inst']*100:5.1f}% | {sl['share_resid']*100:5.1f}% | "
                    f"{sl['share_cross']*100:+6.2f}% | {cm_t:9.4f} | {cm_g:9.4f} | {pc:7.4f} | {er:6.1f}"
                )

        lines.append(f"\n### {ds_title} — All-Slot Ablations (3-Seed Mean +/- Std, Pooled 95% CI, Exact McNemar & BH q)")
        lines.append(f"{'Model':<15s} | {'Condition':<28s} | {'Mean+/-Std':>15s} | {'Delta':>7s} | {'Flip':>6s} | {'(b, c)':>11s} | {'p_exact':>9s} | {'q_BH':>9s}")
        lines.append("-" * 116)
        tex_lines.append(f"\n% {ds_title} All-Slot Ablations")
        tex_lines.append("\\begin{tabular}{llrrrrr}")
        tex_lines.append("\\toprule")
        tex_lines.append("Model & Condition & Acc (\\%) & $\\Delta$ (pp) & Flip (\\%) & $(b,c)$ & $q_{\\text{BH}}$ \\\\")
        tex_lines.append("\\midrule")
        for m in DATASET_MODELS[ds]:
            ag = summary["all_slot_agg"].get(ds, {}).get(m, {})
            for cond, blk in ag.items():
                am, asd = blk["acc"]["mean"] * 100.0, blk["acc"]["std"] * 100.0
                bm = "!" if blk["acc"]["bimodal_flag"] else " "
                dl = blk["delta"]["mean"] * 100.0
                fl = blk["flip_rate"]["mean"] * 100.0
                mc = blk["pooled_mcnemar"]
                lines.append(
                    f"{DISPLAY_NAME[m]:<15s} | {cond:<28s} | {am:5.2f}+/-{asd:4.2f}%{bm} | {dl:+6.2f} | {fl:5.1f}% | "
                    f"({mc['b_r2w']:4d},{mc['c_w2r']:4d}) | {mc['p_exact']:9.2e} | {mc['q_bh']:9.2e}"
                )
                cond_tex = cond.replace("_", r"\_")
                tex_lines.append(
                    f"{DISPLAY_NAME[m]} & {cond_tex} & {am:.2f}$\\pm${asd:.2f} & {dl:+.2f} & {fl:.1f} & ({mc['b_r2w']},{mc['c_w2r']}) & {mc['q_bh']:.2e} \\\\"
                )
        tex_lines.append("\\bottomrule\n\\end{tabular}")

        verdict = summary["verdicts"].get(ds, {})
        if verdict:
            lines.append(f"\n### {ds_title} — Diagnostic Verdict (CODI 3.45% Mystery)")
            lines.append(f"Verdict tags: {verdict['codi_verdict_tags']}")
            for m, ev in verdict["by_model"].items():
                lines.append(f"  {DISPLAY_NAME[m]}: {json.dumps(sanitize_for_json(ev))}")

    return "\n".join(lines) + "\n", "\n".join(tex_lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Analyze Step 2 Multi-Slot Redundancy Audit")
    p.add_argument("--audit-dir", default=DEFAULT_AUDIT_DIR)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--no-plots", action="store_true")
    args = p.parse_args(argv)

    audit_dir = Path(args.audit_dir)
    if not audit_dir.exists():
        raise FileNotFoundError(f"Audit dir not found: {audit_dir}")

    summary: Dict[str, Any] = {
        "var_decomp": {},
        "all_slot_per_seed": {},
        "all_slot_agg": {},
        "m_of_t": {},
        "verdicts": {},
        "baseline_meta": {},
        "fallbacks_effective": {},
        "mu_t_pooled_1_6": {},
    }

    for ds in ("gsm8k", "prosqa"):
        summary["var_decomp"][ds] = {}
        summary["all_slot_per_seed"][ds] = {}
        summary["all_slot_agg"][ds] = {}
        summary["m_of_t"][ds] = {}
        summary["baseline_meta"][ds] = {}
        summary["fallbacks_effective"][ds] = {}
        summary["mu_t_pooled_1_6"][ds] = {}

        for m in DATASET_MODELS[ds]:
            model_dir = audit_dir / "faithful_codi" if m == "codi" else audit_dir
            vd_path = model_dir / "var_decomp" / f"{ds}_{m}_s0.json"
            if vd_path.exists():
                vd_obj = json.loads(vd_path.read_text())
                summary["var_decomp"][ds][m] = vd_obj
                hs_obj = vd_obj.get("views", {}).get("hook_space", {})
                summary["mu_t_pooled_1_6"][ds][m] = {
                    "vs_train1k": _pooled_mu_t_ref_stats(hs_obj, "vs_train1k"),
                    "vs_val": _pooled_mu_t_ref_stats(hs_obj, "vs_val"),
                }

            bm_map: Dict[str, Any] = {}
            fb_map: Dict[str, Any] = {}
            for s in args.seeds:
                mp = model_dir / "baseline" / f"{ds}_{m}_s{s}_meta.json"
                if mp.exists():
                    bm_map[str(s)] = json.loads(mp.read_text())
                eff = compute_effective_fallbacks(model_dir, ds, m, s)
                if eff is not None:
                    fb_map[str(s)] = eff
            if bm_map:
                summary["baseline_meta"][ds][m] = bm_map
            if fb_map:
                summary["fallbacks_effective"][ds][m] = fb_map

            per_seed, agg = load_and_verify_all_slot(model_dir, ds, m, args.seeds)
            if per_seed:
                summary["all_slot_per_seed"][ds][m] = {str(s): v for s, v in per_seed.items()}
                summary["all_slot_agg"][ds][m] = agg

            mt = analyze_m_of_t(model_dir, ds, m, seed=0)
            if mt is not None:
                summary["m_of_t"][ds][m] = mt

        summary["verdicts"][ds] = compute_verdict(
            ds,
            summary["var_decomp"][ds],
            summary["all_slot_agg"][ds],
            summary["all_slot_per_seed"][ds],
            summary["m_of_t"][ds],
        )

    atomic_write_json(audit_dir / "summary.json", summary)
    txt, tex = format_reports(summary)
    atomic_write_text(audit_dir / "summary.txt", txt)
    atomic_write_text(audit_dir / "tables_step2.tex", tex)
    print(txt)

    if not args.no_plots:
        make_figures(summary, audit_dir)
        print(f"[analyze] Wrote 3 PDF+PNG figures to {audit_dir}")


if __name__ == "__main__":
    main()
