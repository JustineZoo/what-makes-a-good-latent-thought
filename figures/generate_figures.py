"""Generate publication-quality vector figures for the revised CS 4999 report.

Outputs both PDF (for LaTeX inclusion) and high-DPI PNG (for visual inspection)
into the same directory as this script.

Follows Yingheng's exact palette, layout, typography, and helper conventions,
updated with verified 3-seed results (loading live from ../outputs/ JSONs when
present, with verified results_log.md fallbacks for artifacts not synced locally)
and adding Figure 6 (paired verify-then-fallback on full A100 BF16).
"""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Patch

OUT_DIR = Path(__file__).resolve().parent
ROOT_DIR = OUT_DIR.parent
OUTPUTS_DIR = ROOT_DIR / "outputs"

# Cohesive palette aligned with the lab's paper style (figure_style.py)
INK = "#1E293B"
MUTED = "#64748B"
GRID = "#E2E8F0"

SLATE = "#475569"
SLATE_FILL = "#F1F5F9"

TEAL = "#0F766E"
TEAL_MID = "#14B8A6"
TEAL_FILL = "#E6F4F1"
TEAL_BORDER = "#0D9488"

BLUE = "#2373B5"
BLUE_FILL = "#E8F2FA"

ORANGE = "#D97706"
ORANGE_FILL = "#FEF3C7"

CRIMSON = "#BE123C"
CRIMSON_FILL = "#FFE4E6"

PURPLE = "#7C3AED"
PURPLE_FILL = "#F3E8FF"

GOLD_FILL = "#FEF9C3"
GOLD_EDGE = "#CA8A04"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.8,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def _load_json(rel_path: str) -> Optional[dict]:
    p = OUTPUTS_DIR / rel_path
    return json.loads(p.read_text()) if p.exists() else None


def _mean_std(vals: Sequence[float]) -> Tuple[float, float]:
    if not vals:
        return (0.0, 0.0)
    if len(vals) == 1:
        return (float(vals[0]), 0.0)
    return (float(statistics.mean(vals)), float(statistics.stdev(vals)))


def _seed_vals(rel_pat: str, fn: Callable[[dict], float], seeds: Sequence[int] = (0, 1, 2)) -> List[float]:
    out: List[float] = []
    for s in seeds:
        d = _load_json(rel_pat.format(s))
        if d is not None:
            out.append(float(fn(d)))
    return out if len(out) == len(seeds) and all(map(math.isfinite, out)) else []


def _load_latest_metrics() -> Dict[str, object]:
    """Load newest verified 3-seed metrics from ../outputs/, falling back only when absent locally."""
    def _m3(rel_pat: str, fn: Callable[[dict], float], fb: Tuple[float, float]) -> Tuple[float, float]:
        vs = _seed_vals(rel_pat, fn)
        return _mean_std(vs) if vs else fb

    def _m3_lat(rel_pat: str, seeds: Sequence[int], fb: float) -> float:
        vs = _seed_vals(rel_pat, lambda d: d["ms_per_sample"], seeds=seeds)
        return float(statistics.mean(vs)) if vs else fb

    # Matched single-node full-A100 BF16 bs=1 latencies (c0019, NVIDIA A100 80GB PCIe, n=200)
    gsm_eff = _load_json("m3_gsm8k_bs1_a100_matched.json")
    pq_eff = _load_json("m3_prontoqa_v2_bs1_a100_matched.json")
    ps_eff = _load_json("m3_prosqa_bs1_a100_matched.json")
    split_doc = _load_json("cot_verified_flagged_split_fixed_regex.json")

    def _matched_lat(doc: Optional[dict], key: str, fb: float) -> float:
        if doc and key in doc.get("summary", {}):
            return float(doc["summary"][key]["ms_per_sample"]["mean"])
        return fb

    def _matched_kv(doc: Optional[dict], key: str, fb: float) -> float:
        if doc and key in doc.get("summary", {}):
            return float(doc["summary"][key]["mean_kv_kb"]["mean"])
        return fb

    cot_a100 = (
        split_doc["statistics"]["same_seed_paired"]["valid_frac_eq_1.00"]["summary_ddof1"]["cot_acc_all"]
        if split_doc and "statistics" in split_doc else None
    )
    nocot_doc = _load_json("audit_rescores_20261225/nocot_id_summary.json")
    if nocot_doc is None or "test_agg" not in nocot_doc:
        raise FileNotFoundError(f"Missing {OUTPUTS_DIR / 'audit_rescores_20261225/nocot_id_summary.json'}")
    nocot_acc = (
        float(nocot_doc["test_agg"]["mean"]) * 100.0,
        float(nocot_doc["test_agg"]["std_ddof1"]) * 100.0,
    )
    nan = float("nan")
    m10 = {
        "cot": {
            "acc": (float(cot_a100["mean"]) * 100.0, float(cot_a100["std"]) * 100.0) if cot_a100 else (nan, nan),
            "lat": _matched_lat(gsm_eff, "m3_cot_10ep", nan),
            "kv": _matched_kv(gsm_eff, "m3_cot_10ep", nan),
        },
        "nocot": {
            "acc": nocot_acc,
            "lat": _matched_lat(gsm_eff, "m3_nocot_10ep", nan),
        },
        "route_b": {
            "acc": _m3("m3_route_b_10ep_s{}/metrics_gsm8k.json", lambda d: d["answer_accuracy"] * 100.0, (nan, nan)),
            "ver": _m3("m3_route_b_10ep_s{}/metrics_gsm8k.json", lambda d: d["decodability"]["problem_full_step_decodability"] * 100.0, (nan, nan)),
            "ma": _m3("m3_route_b_10ep_s{}/metrics_ood.json", lambda d: d["multiarith"]["answer_accuracy"] * 100.0, (nan, nan)),
            "lat": _matched_lat(gsm_eff, "m3_route_b_10ep", nan),
            "lat_verify": _matched_lat(gsm_eff, "m3_route_b_10ep_with_verify", nan),
            "kv": _matched_kv(gsm_eff, "m3_route_b_10ep", nan),
        },
        "colar_ca": {
            "acc": _m3("m3_colar_ca_b12_4_10ep_s{}/metrics_gsm8k.json", lambda d: d["answer_accuracy"] * 100.0, (nan, nan)),
            "ver": _m3("m3_colar_ca_b12_4_10ep_s{}/probe_decomposition_eos_s20000.json", lambda d: d["free_running_decodability"]["problem_full_step_decodability"] * 100.0, (nan, nan)),
            "ma": _m3("m3_colar_ca_b12_4_10ep_s{}/metrics_ood.json", lambda d: d["multiarith"]["answer_accuracy"] * 100.0, (nan, nan)),
            "lat": _matched_lat(gsm_eff, "m3_colar_ca_b12_4_10ep", nan),
        },
        "colar_c4": {
            "acc": _m3("m3_colar7_c4_10ep_s{}/metrics_gsm8k.json", lambda d: d["answer_accuracy"] * 100.0, (nan, nan)),
            "ver": _m3("m3_colar7_c4_10ep_s{}/probe_decomposition_eos_s20000.json", lambda d: d["free_running_decodability"]["problem_full_step_decodability"] * 100.0, (nan, nan)),
            "lat": _matched_lat(gsm_eff, "m3_colar7_c4_10ep", nan),
        },
        "colar_c5": {
            "acc": _m3("m3_colar7_10ep_s{}/metrics_gsm8k.json", lambda d: d["answer_accuracy"] * 100.0, (nan, nan)),
            "ver": _m3("m3_colar7_10ep_s{}/probe_decomposition_eos_s20000.json", lambda d: d["free_running_decodability"]["problem_full_step_decodability"] * 100.0, (nan, nan)),
            "ma": _m3("m3_colar7_10ep_s{}/metrics_ood.json", lambda d: d["multiarith"]["answer_accuracy"] * 100.0, (nan, nan)),
            "lat": _matched_lat(gsm_eff, "m3_colar7_10ep", nan),
        },
        "mtp_c5": {
            "acc": _m3("m3_mtp_c5_10ep_s{}/metrics_gsm8k.json", lambda d: d["answer_accuracy"] * 100.0, (nan, nan)),
            "lat": _matched_lat(gsm_eff, "m3_mtp_c5_10ep", nan),
        },
        # Faithful CODI re-runs (1153425/26/452/453 + resume slices) are pending; never fall back to quarantined legacy CODI
        "codi": {
            "acc": _m3("m3_gsm8k_codi_faithful_k6_10ep_s{}/metrics_gsm8k.json", lambda d: d["answer_accuracy"] * 100.0, (nan, nan)),
            "ver": _m3("m3_gsm8k_codi_faithful_k6_10ep_s{}/probe_decomposition_eos_fixed.json", lambda d: d["free_running_decodability"]["problem_full_step_decodability"] * 100.0, (nan, nan)),
            "ma": _m3("m3_gsm8k_codi_faithful_k6_10ep_s{}/metrics_ood.json", lambda d: d["multiarith"]["answer_accuracy"] * 100.0, (nan, nan)),
            "lat": _matched_lat(gsm_eff, "m3_gsm8k_codi_faithful_k6_10ep", nan),
        },
    }

    # Boundary-crossing stats (official GSM8K-Aug Test n=1,319 newline-joined breakdown)
    sb = _load_json("phase1b_step_boundary_breakdown.json")
    c5_cross_pct = float(sb["c=5"]["recon"]["crossing_fraction"]) * 100.0 if (sb and "c=5" in sb) else 38.41

    # CoT SFT average generated token count on GSM8K-Aug
    cot_eff = _load_json("m3_cot_10ep_s0/efficiency_bs1.json")
    noc_eff = _load_json("m3_nocot_10ep_s0/efficiency_bs1.json")
    cot_gen_toks = (
        float(cot_eff["mean_kv_tokens"]) - float(noc_eff["mean_pre_answer_kv_tokens"])
        if (cot_eff and noc_eff) else 29.65
    )

    # Logic 15-epoch (3 seeds each; ProntoQA uses clean disjoint v2 splits;
    # NOTE: regenerating figures/report.pdf awaits faithful CODI runs & clean v2 m3_prontoqa_v2_bs1_a100_matched.json)
    logic = {}
    for ds, ds_prefix, mf, eff_doc in [
        ("prontoqa", "prontoqa_v2", "metrics_prontoqa.json", pq_eff),
        ("prosqa", "prosqa", "metrics_prosqa.json", ps_eff),
    ]:
        probe_file = "probe_decomposition_eos_s8000.json" if ds == "prontoqa" else "probe_decomposition_eos_fixed.json"
        logic[ds] = {
            "cot_acc": _m3(f"m3_{ds_prefix}_cot_15ep_s{{}}/metrics.json", lambda d: d["test"]["answer_accuracy"] * 100.0, (nan, nan)),
            "cot_lat": _matched_lat(eff_doc, f"m3_{ds_prefix}_cot_15ep", nan),
            "rb_lat": _matched_lat(eff_doc, f"m3_{ds_prefix}_rb_gen_15ep", nan),
            "codi_ans": _m3(f"m3_{ds}_codi_faithful_k6_15ep_s{{}}/{mf}", lambda d: d["answer_accuracy"] * 100.0, (nan, nan)),
            "codi_prf": _m3(f"m3_{ds}_codi_faithful_k6_15ep_s{{}}/probe_decomposition_eos_fixed.json", lambda d: d["free_running_decodability"]["problem_full_step_decodability"] * 100.0, (nan, nan)),
            "colar5_ans": _m3(f"m3_{ds_prefix}_colar7_15ep_s{{}}/{mf}", lambda d: d["answer_accuracy"] * 100.0, (nan, nan)),
            "colar5_prf": _m3(f"m3_{ds_prefix}_colar7_15ep_s{{}}/{probe_file}", lambda d: d["free_running_decodability"]["problem_full_step_decodability"] * 100.0, (nan, nan)),
            "ca_ans": _m3(f"m3_{ds_prefix}_colar_ca_b12_4_15ep_s{{}}/{mf}", lambda d: d["answer_accuracy"] * 100.0, (nan, nan)),
            "ca_prf": _m3(f"m3_{ds_prefix}_colar_ca_b12_4_15ep_s{{}}/{probe_file}", lambda d: d["free_running_decodability"]["problem_full_step_decodability"] * 100.0, (nan, nan)),
            "rap_ans": _m3(f"m3_{ds_prefix}_rap_gen_15ep_s{{}}/{mf}", lambda d: d["answer_accuracy"] * 100.0, (nan, nan)),
            "rap_prf": _m3(f"m3_{ds_prefix}_rap_gen_15ep_s{{}}/{mf}", lambda d: d["decodability"]["problem_full_step_decodability"] * 100.0, (nan, nan)),
            "rb_ans": _m3(f"m3_{ds_prefix}_rb_gen_15ep_s{{}}/{mf}", lambda d: d["answer_accuracy"] * 100.0, (nan, nan)),
            "rb_prf": _m3(f"m3_{ds_prefix}_rb_gen_15ep_s{{}}/{mf}", lambda d: d["decodability"]["problem_full_step_decodability"] * 100.0, (nan, nan)),
        }

    required = [value for row in m10.values() for value in row.values()]
    required.extend(value for row in logic.values() for value in row.values())
    if not all(math.isfinite(item) for value in required
               for item in (value if isinstance(value, tuple) else (value,))):
        raise ValueError("Incomplete seed, probe or timing inputs. Keep prior report quarantined.")

    # Verify-then-fallback (full A100 BF16, 3 seeds, paired per-example, fixed regex only — never fall back to pre-fix JSON)
    vfb = _load_json("cot_verified_flagged_split_fixed_regex.json")
    if vfb is None:
        raise FileNotFoundError(f"Missing {OUTPUTS_DIR / 'cot_verified_flagged_split_fixed_regex.json'}")
    p100 = vfb["statistics"]["same_seed_paired"]["valid_frac_eq_1.00"]["summary_ddof1"]
    cov = float(p100["coverage"]["mean"])
    esc = 1.0 - cov
    rb_lat = m10["route_b"]["lat"]
    rb_ver_lat = m10["route_b"]["lat_verify"]
    cot_lat = m10["cot"]["lat"]
    casc_lat_nover = rb_lat + esc * cot_lat
    casc_lat_ver = rb_ver_lat + esc * cot_lat
    verify_overhead_ms = rb_ver_lat - rb_lat

    fig6 = {
        "cov_pct": cov * 100.0,
        "esc_pct": esc * 100.0,
        "rb_acc": (float(p100["rb_acc_accepted"]["mean"]) * 100.0, float(p100["rb_acc_accepted"]["std"]) * 100.0),
        "rb_flg": (float(p100["rb_acc_flagged"]["mean"]) * 100.0, float(p100["rb_acc_flagged"]["std"]) * 100.0),
        "rb_all": (float(p100["rb_acc_all"]["mean"]) * 100.0, float(p100["rb_acc_all"]["std"]) * 100.0),
        "cot_acc": (float(p100["cot_acc_accepted"]["mean"]) * 100.0, float(p100["cot_acc_accepted"]["std"]) * 100.0),
        "cot_flg": (float(p100["cot_acc_flagged"]["mean"]) * 100.0, float(p100["cot_acc_flagged"]["std"]) * 100.0),
        "cot_all": (float(p100["cot_acc_all"]["mean"]) * 100.0, float(p100["cot_acc_all"]["std"]) * 100.0),
        "delta_acc": float(p100["delta_accepted"]["mean"]) * 100.0,
        "delta_flg": float(p100["delta_flagged"]["mean"]) * 100.0,
        "emp_casc": (float(p100["empirical_cascade_acc"]["mean"]) * 100.0, float(p100["empirical_cascade_acc"]["std"]) * 100.0),
        "zero_steps": (float(p100["n_zero_decoded_steps"]["mean"]), float(p100["n_zero_decoded_steps"]["std"])),
        "rb_speedup": cot_lat / rb_lat,
        "casc_speedup": cot_lat / casc_lat_ver,
        "casc_speedup_nover": cot_lat / casc_lat_nover,
        "verify_overhead_ms": verify_overhead_ms,
        "emp_pct_of_cot": (float(p100["empirical_cascade_acc"]["mean"]) / float(p100["cot_acc_all"]["mean"])) * 100.0,
    }

    return {
        "m10": m10,
        "c5_cross_pct": c5_cross_pct,
        "cot_gen_toks": cot_gen_toks,
        "logic": logic,
        "fig6": fig6,
    }


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=220, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def rounded_box(
    ax, x, y, w, h, fc="white", ec=INK, lw=1.0, r=0.08, ls="-", zorder=2, alpha=1.0
):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls,
        zorder=zorder, alpha=alpha,
    )
    ax.add_patch(patch)
    return patch


def arrow(ax, x1, y1, x2, y2, color=MUTED, lw=1.1, ls="-", rad=0.0, head=8, zorder=4):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=f"-|>,head_length={head*0.55},head_width={head*0.35}",
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def pill(ax, cx, cy, w, h, text, fc, ec, tc, fontsize=7.6, weight="bold", zorder=5):
    rounded_box(ax, cx - w / 2, cy - h / 2, w, h, fc=fc, ec=ec, lw=0.9, r=h * 0.45, zorder=zorder)
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fontsize, fontweight=weight, color=tc, zorder=zorder + 1)


# ==============================================================================
# FIGURE 1: Paradigm Comparison on a Concrete Math Problem
# ==============================================================================
def make_fig1(data: Dict[str, object]) -> None:
    m10 = data["m10"]
    cot_ms = m10["cot"]["lat"]
    c5_ms = m10["colar_c5"]["lat"]
    codi_ms = m10["codi"]["lat"]
    rb_ms = m10["route_b"]["lat"]
    gain_vs_c5 = m10["route_b"]["acc"][0] - m10["colar_c5"]["acc"][0]
    pq_codi = data["logic"]["prontoqa"]["codi_ans"][0]
    pq_rb = data["logic"]["prontoqa"]["rb_ans"][0]
    pq_rb_prf = data["logic"]["prontoqa"]["rb_prf"][0]

    fig, ax = plt.subplots(figsize=(10.6, 5.75))
    ax.set_xlim(0, 10.6)
    ax.set_ylim(-0.18, 5.65)
    ax.axis("off")

    # Top example banner
    rounded_box(ax, 0.10, 5.02, 10.40, 0.56, fc="#F1F5F9", ec="#94A3B8", lw=0.95, r=0.08)
    ax.text(0.28, 5.39, "Running Example (GSM8K):", fontsize=8.0, fontweight="bold", color=INK, va="center")
    ax.text(
        2.78, 5.39,
        "\"Natalia sold 48 clips in April, and half as many in May. How many clips did she sell altogether?\"",
        fontsize=7.8, style="italic", color="#334155", va="center",
    )
    ax.text(0.28, 5.16, "Gold Reasoning Trace:", fontsize=8.0, fontweight="bold", color=INK, va="center")
    ax.text(
        2.78, 5.16,
        "<<48/2=24>>  <<48+24=72>>   →   Final Answer: 72",
        fontsize=8.0, family="monospace", fontweight="bold", color=TEAL, va="center",
    )

    # Column headers
    ax.text(1.28, 4.83, "Reasoning Paradigm", ha="center", va="center", fontsize=8.0, fontweight="bold", color=MUTED)
    ax.text(5.32, 4.83, "How Intermediate Steps Are Represented & Executed", ha="center", va="center", fontsize=8.0, fontweight="bold", color=MUTED)
    ax.text(9.34, 4.83, "GSM8K Trade-Off (3-Seed Means)", ha="center", va="center", fontsize=7.9, fontweight="bold", color=MUTED)

    lanes = [
        ("a", "Discrete CoT\n(Standard LLM)", "1 forward pass\nper text token", 3.68, 0.98, SLATE_FILL, SLATE, SLATE),
        ("b", "Uniform Pooling\n(e.g., CoLaR, c = 5)", "Fixed 5-token windows\naveraged into latents", 2.52, 1.04, "#FFFBEB", ORANGE, "#B45309"),
        ("c", "Black-Box Latents\n(e.g., CODI, k = 6)", "Unconstrained hidden\nvectors via distillation", 1.40, 1.00, "#FFF1F2", CRIMSON, CRIMSON),
        ("d", "Compute-Aware\nCodec-Gen (Ours)", "Role-split chunks\n+ frozen local decoder", 0.08, 1.20, TEAL_FILL, TEAL_BORDER, TEAL),
    ]

    for tag, title, sub, y, h, fc, ec, title_c in lanes:
        lw = 1.65 if tag == "d" else 0.9
        rounded_box(ax, 0.10, y, 10.40, h, fc=fc, ec=ec, lw=lw, r=0.09, zorder=1)
        ax.plot([2.45, 2.45], [y + 0.08, y + h - 0.08], color=ec, lw=0.6, alpha=0.45, zorder=2)
        ax.plot([8.18, 8.18], [y + 0.08, y + h - 0.08], color=ec, lw=0.6, alpha=0.45, zorder=2)

        circle_fc = ec if tag == "d" else "white"
        circle_tc = "white" if tag == "d" else ec
        rounded_box(ax, 0.22, y + h - 0.34, 0.24, 0.24, fc=circle_fc, ec=ec, lw=0.9, r=0.12, zorder=3)
        ax.text(0.34, y + h - 0.22, tag, ha="center", va="center", fontsize=8.0, fontweight="bold", color=circle_tc, zorder=4)

        ax.text(0.54, y + h * 0.66, title, ha="left", va="center", fontsize=8.5, fontweight="bold", color=title_c, zorder=3)
        ax.text(0.54, y + h * 0.24, sub, ha="left", va="center", fontsize=7.2, color=MUTED, zorder=3)

    # --- Lane (a): Discrete CoT tokens ---
    y_a = 3.68
    tokens_a = ["<<", "48", "/", "2", "=", "24", ">>", "<<", "48", "+", "24", "=", "72", ">>"]
    x0 = 2.62
    tw = 0.31
    gap = 0.045
    for i, tok in enumerate(tokens_a):
        tx = x0 + i * (tw + gap)
        is_val = tok in ("24", "72")
        rounded_box(
            ax, tx, y_a + 0.45, tw, 0.32,
            fc=GOLD_FILL if is_val else "white",
            ec=GOLD_EDGE if is_val else "#94A3B8", lw=0.85, r=0.04, zorder=3,
        )
        ax.text(tx + tw / 2, y_a + 0.61, tok, ha="center", va="center", fontsize=6.9, family="monospace", fontweight="bold" if is_val else "normal", color=INK, zorder=4)
    arrow(ax, x0 + len(tokens_a) * (tw + gap) + 0.02, y_a + 0.61, 7.66, y_a + 0.61, color=SLATE, lw=1.0, head=6)
    rounded_box(ax, 7.68, y_a + 0.45, 0.44, 0.32, fc="#E2E8F0", ec=SLATE, lw=0.9, r=0.05, zorder=3)
    ax.text(7.90, y_a + 0.61, "72", ha="center", va="center", fontsize=8.0, fontweight="bold", color=INK, zorder=4)
    ax.text(5.32, y_a + 0.22, f"Every intermediate token requires 1 full Transformer pass (~{data['cot_gen_toks']:.0f} tokens avg. on GSM8K)", ha="center", va="center", fontsize=6.75, color=MUTED, zorder=3)

    pill(ax, 9.34, y_a + 0.75, 2.08, 0.22, f"Speed: Slow (1.0×, {cot_ms:.0f} ms)", "#E2E8F0", SLATE, INK, 6.45)
    pill(ax, 9.34, y_a + 0.49, 2.08, 0.22, f"Accuracy: {m10['cot']['acc'][0]:.1f}% (Upper Bd)", "white", "#94A3B8", INK, 6.45, "normal")
    pill(ax, 9.34, y_a + 0.23, 2.08, 0.22, "Auditable: Full text", TEAL_FILL, TEAL_BORDER, TEAL, 6.5)

    # --- Lane (b): Uniform Pooling (CoLaR c=5) ---
    y_b = 2.52
    chunks_b = [
        ("<< 48 / 2 =", "z1", 2.65, 1.48),
        ("24 >> << 48 +", "z2", 4.30, 1.56),
        ("24 = 72 >>", "z3", 6.03, 1.35),
    ]
    for txt, zlbl, cx, cw in chunks_b:
        rounded_box(ax, cx, y_b + 0.50, cw, 0.27, fc="white", ec=ORANGE, lw=0.9, r=0.04, zorder=3)
        ax.text(cx + cw / 2, y_b + 0.635, txt, ha="center", va="center", fontsize=7.1, family="monospace", color=INK, zorder=4)
        arrow(ax, cx + cw / 2, y_b + 0.49, cx + cw / 2, y_b + 0.34, color=ORANGE, lw=0.9, head=5)
        rounded_box(ax, cx + cw / 2 - 0.26, y_b + 0.10, 0.52, 0.23, fc=ORANGE_FILL, ec=ORANGE, lw=0.95, r=0.05, zorder=3)
        ax.text(cx + cw / 2, y_b + 0.215, zlbl, ha="center", va="center", fontsize=7.5, fontweight="bold", color="#92400E", zorder=4)

    for cut_x in (4.21, 5.94):
        ax.plot([cut_x, cut_x], [y_b + 0.46, y_b + 0.81], color=CRIMSON, lw=1.2, ls="--", zorder=5)
    ax.text(5.32, y_b + 0.90, f"Fixed stride cuts step boundaries ({data['c5_cross_pct']:.1f}% of test chunks) & smears computed numbers", ha="center", va="center", fontsize=6.35, fontweight="bold", color=CRIMSON, zorder=6)

    arrow(ax, 7.42, y_b + 0.215, 7.68, y_b + 0.215, color=ORANGE, lw=1.0, head=6)
    rounded_box(ax, 7.70, y_b + 0.10, 0.40, 0.23, fc=ORANGE_FILL, ec=ORANGE, lw=0.9, r=0.05, zorder=3)
    ax.text(7.90, y_b + 0.215, "?", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#92400E", zorder=4)

    c5_spd_lbl = f"Speed: Fast ({cot_ms/c5_ms:.1f}×, {c5_ms:.0f} ms)" if (math.isfinite(cot_ms) and math.isfinite(c5_ms) and c5_ms > 0) else "Speed: [PENDING]"
    c5_acc_lbl = f"Accuracy: Drops ({m10['colar_c5']['acc'][0]:.1f}%)" if math.isfinite(m10["colar_c5"]["acc"][0]) else "Accuracy: [PENDING]"
    c5_ver_lbl = f"Auditable: {m10['colar_c5']['ver'][0]:.1f}% (GSM8K)" if math.isfinite(m10["colar_c5"]["ver"][0]) else "Auditable: [PENDING]"
    pill(ax, 9.34, y_b + 0.78, 2.08, 0.22, c5_spd_lbl, TEAL_FILL if math.isfinite(c5_ms) else "#F1F5F9", TEAL_BORDER if math.isfinite(c5_ms) else "#94A3B8", TEAL if math.isfinite(c5_ms) else SLATE, 6.45)
    pill(ax, 9.34, y_b + 0.51, 2.08, 0.22, c5_acc_lbl, ORANGE_FILL, ORANGE, "#92400E", 6.45)
    pill(ax, 9.34, y_b + 0.24, 2.08, 0.22, c5_ver_lbl, CRIMSON_FILL if math.isfinite(m10["colar_c5"]["ver"][0]) else "#F1F5F9", CRIMSON if math.isfinite(m10["colar_c5"]["ver"][0]) else "#94A3B8", CRIMSON if math.isfinite(m10["colar_c5"]["ver"][0]) else SLATE, 6.35)

    # --- Lane (c): Black-Box Distillation (CODI) ---
    y_c = 1.40
    z_xs = [2.72, 3.45, 4.18, 4.91, 5.64, 6.37]
    for i, zx in enumerate(z_xs):
        rounded_box(ax, zx, y_c + 0.57, 0.52, 0.28, fc="#334155", ec="#0F172A", lw=0.9, r=0.05, zorder=3)
        ax.text(zx + 0.26, y_c + 0.71, f"z{i+1}", ha="center", va="center", fontsize=7.6, fontweight="bold", color="white", zorder=4)
        if i < len(z_xs) - 1:
            arrow(ax, zx + 0.53, y_c + 0.71, z_xs[i + 1] - 0.02, y_c + 0.71, color="#475569", lw=0.85, head=5)
    arrow(ax, 6.91, y_c + 0.71, 7.66, y_c + 0.71, color="#475569", lw=1.0, head=6)
    rounded_box(ax, 7.68, y_c + 0.57, 0.44, 0.28, fc="#E2E8F0", ec=SLATE, lw=0.9, r=0.05, zorder=3)
    ax.text(7.90, y_c + 0.71, "72", ha="center", va="center", fontsize=7.8, fontweight="bold", color=INK, zorder=4)

    arrow(ax, 4.82, y_c + 0.54, 4.82, y_c + 0.35, color=CRIMSON, lw=1.0, ls="--", head=5)
    rounded_box(ax, 2.86, y_c + 0.10, 3.92, 0.24, fc=CRIMSON_FILL, ec=CRIMSON, lw=0.85, ls="--", r=0.05, zorder=3)
    codi_ready = math.isfinite(codi_ms) and math.isfinite(m10["codi"]["acc"][0])
    codi_box_lbl = (
        f"Post-hoc Decode: {m10['codi']['ver'][0]:.1f}% verifiable"
        if codi_ready else "Post-hoc Decode: [PENDING faithful CODI]"
    )
    ax.text(4.82, y_c + 0.22, codi_box_lbl, ha="center", va="center", fontsize=7.2, fontweight="bold", color=CRIMSON if codi_ready else SLATE, zorder=4)

    codi_spd_lbl = f"Speed: Fast ({cot_ms/codi_ms:.1f}×, {codi_ms:.0f} ms)" if codi_ready else "Speed: [PENDING]"
    codi_acc_lbl = (
        f"Acc: {m10['codi']['acc'][0]:.1f}% (MultiArith {m10['codi']['ma'][0]:.0f}%)"
        if codi_ready else "Acc: [PENDING faithful CODI]"
    )
    codi_ver_lbl = f"Auditable: {m10['codi']['ver'][0]:.1f}% (GSM8K)" if math.isfinite(m10["codi"]["ver"][0]) else "Auditable: [PENDING]"
    pill(ax, 9.34, y_c + 0.76, 2.08, 0.22, codi_spd_lbl, TEAL_FILL if codi_ready else "#F1F5F9", TEAL_BORDER if codi_ready else "#94A3B8", TEAL if codi_ready else SLATE, 6.35)
    pill(ax, 9.34, y_c + 0.49, 2.08, 0.22, codi_acc_lbl, CRIMSON_FILL if codi_ready else "#F1F5F9", CRIMSON if codi_ready else "#94A3B8", CRIMSON if codi_ready else SLATE, 6.0)
    pill(ax, 9.34, y_c + 0.22, 2.08, 0.22, codi_ver_lbl, CRIMSON_FILL if codi_ready else "#F1F5F9", CRIMSON if codi_ready else "#94A3B8", CRIMSON if codi_ready else SLATE, 6.35)

    # --- Lane (d): Ours (Compute-Aware 12/4 + Frozen Local Codec) ---
    y_d = 0.08
    chunks_d = [
        ("<<48/2=", "Expr ≤12 tok", "z1", 2.62, 1.16, BLUE_FILL, BLUE),
        ("24>>", "Val ≤4 tok", "z2", 3.92, 0.90, GOLD_FILL, GOLD_EDGE),
        ("<<48+24=", "Expr ≤12 tok", "z3", 4.96, 1.24, BLUE_FILL, BLUE),
        ("72>>", "Val ≤4 tok", "z4", 6.34, 0.90, GOLD_FILL, GOLD_EDGE),
    ]
    for i, (txt, role, zlbl, cx, cw, cfc, cec) in enumerate(chunks_d):
        ax.text(cx + cw / 2, y_d + 1.07, role, ha="center", va="center", fontsize=6.7, fontweight="bold", color=cec, zorder=4)
        rounded_box(ax, cx, y_d + 0.72, cw, 0.25, fc=cfc, ec=cec, lw=0.95, r=0.04, zorder=3)
        ax.text(cx + cw / 2, y_d + 0.845, txt, ha="center", va="center", fontsize=7.1, family="monospace", fontweight="bold", color=INK, zorder=4)
        arrow(ax, cx + cw / 2, y_d + 0.71, cx + cw / 2, y_d + 0.58, color=TEAL, lw=0.9, head=5)
        rounded_box(ax, cx + cw / 2 - 0.24, y_d + 0.34, 0.48, 0.23, fc=TEAL, ec=TEAL, lw=0.9, r=0.05, zorder=3)
        ax.text(cx + cw / 2, y_d + 0.455, zlbl, ha="center", va="center", fontsize=7.5, fontweight="bold", color="white", zorder=4)
        if i < len(chunks_d) - 1:
            nx = chunks_d[i + 1][3] + chunks_d[i + 1][4] / 2 - 0.24
            arrow(ax, cx + cw / 2 + 0.25, y_d + 0.455, nx - 0.02, y_d + 0.455, color=TEAL, lw=0.95, head=5)

    arrow(ax, 6.79 + 0.25, y_d + 0.455, 7.66, y_d + 0.455, color=TEAL, lw=1.1, head=6)
    rounded_box(ax, 7.68, y_d + 0.33, 0.44, 0.25, fc=TEAL, ec=TEAL, lw=1.0, r=0.05, zorder=3)
    ax.text(7.90, y_d + 0.455, "72", ha="center", va="center", fontsize=8.0, fontweight="bold", color="white", zorder=4)

    rounded_box(ax, 2.60, y_d + 0.07, 5.46, 0.21, fc="white", ec=TEAL_BORDER, lw=0.9, ls="--", r=0.05, zorder=3)
    ax.text(
        5.33, y_d + 0.175,
        "On-Demand Frozen Decoder  →  <<48/2=24>> <<48+24=72>>  (step-auditable!)",
        ha="center", va="center", fontsize=6.3, fontweight="bold", color=TEAL, zorder=4,
    )

    rb_spd_lbl = f"Speed: Fast ({cot_ms/rb_ms:.1f}×, {rb_ms:.0f} ms)" if (math.isfinite(cot_ms) and math.isfinite(rb_ms) and rb_ms > 0) else "Speed: [PENDING]"
    rb_acc_lbl = (
        f"Acc: {m10['route_b']['acc'][0]:.1f}% (+{gain_vs_c5:.1f} vs CoLaR)"
        if (math.isfinite(m10["route_b"]["acc"][0]) and math.isfinite(gain_vs_c5)) else "Acc: [PENDING]"
    )
    rb_ver_lbl = f"Auditable: {m10['route_b']['ver'][0]:.1f}% (GSM8K)" if math.isfinite(m10["route_b"]["ver"][0]) else "Auditable: [PENDING]"
    pill(ax, 9.34, y_d + 0.92, 2.08, 0.24, rb_spd_lbl, TEAL, TEAL, "white", 6.45)
    pill(ax, 9.34, y_d + 0.60, 2.08, 0.24, rb_acc_lbl, TEAL_FILL, TEAL_BORDER, TEAL, 6.25)
    pill(ax, 9.34, y_d + 0.28, 2.08, 0.24, rb_ver_lbl, TEAL_FILL, TEAL_BORDER, TEAL, 6.3)

    codi_ma_note = f" vs. CODI {m10['codi']['ma'][0]:.1f}%" if math.isfinite(m10["codi"]["ma"][0]) else " (faithful CODI pending)"
    ax.text(
        10.48, -0.04,
        f"All GSM8K-Aug 10-ep metrics: 3-seed means (n = 1,319). Latencies: matched full A100 80GB BF16 (batch size = 1, n = 200). MultiArith OOD: Ours {m10['route_b']['ma'][0]:.1f}%{codi_ma_note}.",
        ha="right", va="top", fontsize=6.6, color=MUTED, style="italic",
    )

    save_fig(fig, "fig1_paradigm_comparison")


# ==============================================================================
# FIGURE 2: GSM8K-Aug Diagnostic Funnel (Main Text)
# FIGURE B.1: Synthetic 8-Hop State Tracking (Appendix B)
# ==============================================================================
def make_fig_b1() -> None:
    fig, ax1 = plt.subplots(figsize=(6.4, 3.7))

    labels_a = [
        "Standalone Codec\n(32× Recon)",
        "Discrete Token-AR\n(40 tokens)",
        "Entangled Latent-AR\n(8×, K=1)",
        "Factorized Latent-AR\n(16×, K=4)",
        "High-Load Latent-AR\n(32×, ~6.4 ops/z)",
        "Controls: +Larger Head\n/ +2nd Backbone Pass",
        "High-Load 32× +\nRefinement (T=4)",
    ]
    vals_a = [100.0, 100.0, 90.56, 99.64, 2.10, 2.62, 80.83]
    errs_a = [0.0, 0.0, 9.60, 0.19, 0.55, 0.41, 11.14]
    colors_a = [TEAL, SLATE, ORANGE, BLUE, CRIMSON, "#94A3B8", TEAL_MID]

    y_pos = np.arange(len(labels_a))[::-1]
    ax1.barh(y_pos, vals_a, height=0.62, color=colors_a, edgecolor="none", alpha=0.92, zorder=3)
    for yp, v, e in zip(y_pos, vals_a, errs_a):
        if e > 0:
            ax1.errorbar(v, yp, xerr=e, fmt="none", ecolor=INK, elinewidth=1.0, capsize=2.8, zorder=4)

    for yp, v, e, idx in zip(y_pos, vals_a, errs_a, range(len(vals_a))):
        if idx == 5:
            ax1.text(v + e + 2.2, yp, "2.6% / 1.9%", ha="left", va="center", fontsize=7.5, fontweight="bold", color=INK, zorder=5)
        elif idx == 4:
            ax1.text(v + e + 2.2, yp, f"{v:.1f} ± {e:.1f}%", ha="left", va="center", fontsize=7.5, fontweight="bold", color=CRIMSON, zorder=5)
        elif idx in (2, 6):
            ax1.text(v - e - 2.4, yp, f"{v:.1f} ± {e:.1f}%", ha="right", va="center", fontsize=7.5, fontweight="bold", color="white", zorder=5)
        else:
            ax1.text(v - 2.4, yp, f"{v:.1f}%", ha="right", va="center", fontsize=7.6, fontweight="bold", color="white", zorder=5)

    ax1.annotate(
        "Compute-load cliff\n(not capacity!)",
        xy=(19, 2.0), xytext=(45, 1.55),
        fontsize=7.4, fontweight="bold", color=CRIMSON, ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.22", fc=CRIMSON_FILL, ec=CRIMSON, lw=0.7),
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.0, connectionstyle="arc3,rad=-0.12"),
    )

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels_a, fontsize=7.6)
    ax1.set_xlim(0, 106)
    ax1.set_xlabel("8-Hop Accuracy / Exact Reconstruction (%)", fontsize=8.3, fontweight="bold")
    ax1.set_title("Synthetic 8-Hop State Tracking (BBH S5)", fontsize=9.2, fontweight="bold", loc="left", pad=8)
    ax1.grid(axis="x", color=GRID, lw=0.7, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    save_fig(fig, "fig_b1_synthetic_diagnosis")


def make_fig2() -> None:
    fig, ax2 = plt.subplots(figsize=(6.4, 3.85))

    stages = ["Autoencoder\nCeiling", "Teacher-Forced\nStep", "Free-Running\nStep", "Final Answer\nAcc."]
    x = np.arange(len(stages))

    series = [
        ("Chunk-Local + CoLaR Gen (1×)", [99.95, 85.48, 49.82, 47.16], TEAL, "o", "-", 2.3),
        ("Official CoLaR (c = 1, 50 ep)", [97.17, 82.66, 46.83, 46.85], BLUE, "s", "--", 1.8),
        ("Official CoLaR (c = 5, 50 ep)", [75.53, 51.68, 32.80, 26.83], ORANGE, "^", "-", 2.1),
        ("Global Codec + Flow-AR (1×)", [99.29, 58.35, 14.66, 4.70], CRIMSON, "D", ":", 2.0),
    ]

    for lbl, vals, col, mk, ls, lw in series:
        ax2.plot(x, vals, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=6.0, label=lbl, zorder=4)

    ax2.text(0.05, 103.8, "97.2%–99.95%", fontsize=7.1, fontweight="bold", color=TEAL, ha="left")
    ax2.text(-0.02, 79.8, "75.5%", fontsize=7.2, fontweight="bold", color=ORANGE, ha="left")

    ax2.text(3.07, 49.0, "47.2%", fontsize=7.4, fontweight="bold", color=TEAL, ha="left", va="center")
    ax2.text(3.07, 42.0, "46.9%", fontsize=7.2, fontweight="bold", color=BLUE, ha="left", va="center")
    ax2.text(3.07, 26.8, "26.8%", fontsize=7.4, fontweight="bold", color=ORANGE, ha="left", va="center")
    ax2.text(3.07, 5.2, "4.7%", fontsize=7.4, fontweight="bold", color=CRIMSON, ha="left", va="center")

    ax2.annotate(
        "−24.4 pts vs. local\n(−21.6 vs. c = 1)",
        xy=(0.03, 73.5), xytext=(0.48, 42.0),
        fontsize=6.9, fontweight="bold", color="#92400E", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.22", fc=ORANGE_FILL, ec=ORANGE, lw=0.75),
        arrowprops=dict(arrowstyle="->", color=ORANGE, lw=0.95, connectionstyle="arc3,rad=0.12"),
    )
    ax2.annotate(
        "Wrong gen. objective\n→ rollout collapse",
        xy=(1.92, 14.8), xytext=(0.95, 14.8),
        fontsize=7.0, fontweight="bold", color=CRIMSON, ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.22", fc=CRIMSON_FILL, ec=CRIMSON, lw=0.75),
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=0.95),
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(stages, fontsize=7.6)
    ax2.set_xlim(-0.22, 3.52)
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Accuracy (%)", fontsize=8.3, fontweight="bold")
    ax2.set_title("Accuracy Drop Across Stages (GSM8K-Aug)", fontsize=9.2, fontweight="bold", loc="left", pad=8)
    ax2.grid(axis="y", color=GRID, lw=0.7, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=6.9, handlelength=2.1)

    save_fig(fig, "fig2_diagnosis")


# ==============================================================================
# FIGURE 3: Method Architecture (Stage 1 Frozen Local Codec + Stage 2 Generator)
# ==============================================================================
def make_fig3(data: Dict[str, object]) -> None:
    gsm_sp = data["m10"]["cot"]["lat"] / data["m10"]["route_b"]["lat"]
    pq_cot_l, pq_rb_l = data["logic"]["prontoqa"]["cot_lat"], data["logic"]["prontoqa"]["rb_lat"]
    ps_cot_l, ps_rb_l = data["logic"]["prosqa"]["cot_lat"], data["logic"]["prosqa"]["rb_lat"]
    finite_sps = [gsm_sp]
    if math.isfinite(pq_cot_l) and math.isfinite(pq_rb_l) and pq_rb_l > 0:
        finite_sps.append(pq_cot_l / pq_rb_l)
    if math.isfinite(ps_cot_l) and math.isfinite(ps_rb_l) and ps_rb_l > 0:
        finite_sps.append(ps_cot_l / ps_rb_l)
    sp_lo = min(finite_sps)
    sp_hi = max(finite_sps)

    fig, ax = plt.subplots(figsize=(10.6, 4.65))
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 4.65)
    ax.axis("off")

    # ---- TOP PANEL: Stage 1 (Codec Training & Freezing) ----
    rounded_box(ax, 0.12, 2.52, 10.36, 2.02, fc="#F8FAFC", ec=BLUE, lw=1.2, r=0.10, zorder=1)
    pill(ax, 2.05, 4.35, 3.62, 0.27, "STAGE 1: Train & Freeze Chunk-Local Codec", BLUE, BLUE, "white", 8.0)
    pill(ax, 9.15, 4.35, 2.35, 0.25, "FROZEN before Stage 2", "#E0F2FE", BLUE, BLUE, 7.2)

    rounded_box(ax, 0.30, 2.74, 2.55, 1.38, fc="white", ec="#94A3B8", lw=0.95, r=0.07, zorder=2)
    ax.text(1.575, 3.96, "1. Compute-Aware Splitter", ha="center", va="center", fontsize=7.4, fontweight="bold", color=INK, zorder=3)
    rounded_box(ax, 0.42, 3.45, 1.34, 0.33, fc=BLUE_FILL, ec=BLUE, lw=0.8, r=0.04, zorder=3)
    ax.text(1.09, 3.66, "Expr. / Premise", ha="center", va="center", fontsize=6.0, fontweight="bold", color=BLUE, zorder=4)
    ax.text(1.09, 3.53, "≤ 12 tokens / z", ha="center", va="center", fontsize=5.8, color=INK, zorder=4)
    rounded_box(ax, 1.83, 3.45, 0.91, 0.33, fc=GOLD_FILL, ec=GOLD_EDGE, lw=0.8, r=0.04, zorder=3)
    ax.text(2.285, 3.66, "Result / Concl.", ha="center", va="center", fontsize=5.7, fontweight="bold", color="#92400E", zorder=4)
    ax.text(2.285, 3.53, "≤ 4 tok / z", ha="center", va="center", fontsize=5.8, color=INK, zorder=4)
    ax.text(1.575, 3.16, "Math:  <<48/2=  |  24>>", ha="center", va="center", fontsize=7.0, family="monospace", color=INK, zorder=3)
    ax.text(1.575, 2.93, "Logic: Premise  |  Conclusion", ha="center", va="center", fontsize=7.0, family="monospace", color=MUTED, zorder=3)

    arrow(ax, 2.86, 3.43, 3.24, 3.43, color=BLUE, lw=1.2, head=6)

    rounded_box(ax, 3.26, 2.94, 1.82, 0.98, fc=BLUE_FILL, ec=BLUE, lw=1.05, r=0.07, zorder=2)
    ax.text(4.17, 3.62, "Chunk-Local\nLoRA Encoder", ha="center", va="center", fontsize=8.0, fontweight="bold", color=BLUE, zorder=3)
    ax.text(4.17, 3.16, "Encodes each chunk\nindependently\n(zero future leakage)", ha="center", va="center", fontsize=6.7, color=INK, zorder=3)

    arrow(ax, 5.09, 3.43, 5.44, 3.43, color=BLUE, lw=1.2, head=6)

    rounded_box(ax, 5.46, 2.94, 1.72, 0.98, fc=TEAL_FILL, ec=TEAL_BORDER, lw=1.05, r=0.07, zorder=2)
    ax.text(6.32, 3.70, "Target Latents", ha="center", va="center", fontsize=7.9, fontweight="bold", color=TEAL, zorder=3)
    for idx, zt in enumerate(["z1*", "z2*", "…", "zm*"]):
        zx = 5.58 + idx * 0.39
        rounded_box(ax, zx, 3.28, 0.32, 0.25, fc=TEAL if zt != "…" else "white", ec=TEAL, lw=0.8, r=0.04, zorder=3)
        ax.text(zx + 0.16, 3.405, zt, ha="center", va="center", fontsize=6.9, fontweight="bold", color="white" if zt != "…" else TEAL, zorder=4)
    ax.text(6.32, 3.09, "~6.5 latents / problem\n(vs. ~26 CoT step tokens)", ha="center", va="center", fontsize=6.1, color=MUTED, zorder=3)

    arrow(ax, 7.19, 3.43, 7.54, 3.43, color=BLUE, lw=1.2, head=6)

    rounded_box(ax, 7.56, 2.94, 2.72, 0.98, fc="white", ec=TEAL_BORDER, lw=1.05, r=0.07, zorder=2)
    ax.text(8.92, 3.66, "Chunk-Local LoRA Decoder", ha="center", va="center", fontsize=7.9, fontweight="bold", color=TEAL, zorder=3)
    ax.text(8.92, 3.34, "Reconstructs exact chunk text", ha="center", va="center", fontsize=7.0, color=INK, zorder=3)
    pill(ax, 8.92, 3.09, 2.38, 0.21, "99.85%–100.0% Exact Recon.", TEAL_FILL, TEAL_BORDER, TEAL, 6.9)

    arrow(ax, 6.32, 2.92, 6.32, 2.24, color=TEAL, lw=1.4, ls="--", head=7)
    ax.text(6.44, 2.38, "Supervision targets z1*…zm*", ha="left", va="center", fontsize=7.1, fontweight="bold", color=TEAL)

    # ---- BOTTOM PANEL: Stage 2 (Latent Generator & Fast Inference) ----
    rounded_box(ax, 0.12, 0.10, 10.36, 2.15, fc=TEAL_FILL, ec=TEAL_BORDER, lw=1.35, r=0.10, zorder=1)
    pill(ax, 2.50, 2.08, 4.55, 0.27, "STAGE 2: Autoregressive Latent Generator & Inference", TEAL, TEAL, "white", 7.3)
    pill(ax, 9.05, 2.08, 2.55, 0.25, f"{sp_lo:.1f}×–{sp_hi:.1f}× Faster than CoT", "white", TEAL_BORDER, TEAL, 6.8)

    rounded_box(ax, 0.30, 1.12, 1.38, 0.70, fc="white", ec=SLATE, lw=0.95, r=0.07, zorder=2)
    ax.text(0.99, 1.56, "Question\nPrompt", ha="center", va="center", fontsize=7.9, fontweight="bold", color=INK, zorder=3)
    ax.text(0.99, 1.24, "(Math / Logic)", ha="center", va="center", fontsize=6.7, color=MUTED, zorder=3)

    arrow(ax, 1.69, 1.47, 2.06, 1.47, color=TEAL, lw=1.2, head=6)

    rounded_box(ax, 2.08, 1.04, 2.28, 0.86, fc="white", ec=TEAL, lw=1.15, r=0.07, zorder=2)
    ax.text(3.22, 1.67, "Llama-3.2-1B-Instruct", ha="center", va="center", fontsize=8.1, fontweight="bold", color=TEAL, zorder=3)
    ax.text(3.22, 1.43, "(7-module LoRA + latent head)", ha="center", va="center", fontsize=6.9, color=INK, zorder=3)
    ax.text(3.22, 1.22, "Autoregressive CoLaR objective\n+ dynamic ### (STOP) gate", ha="center", va="center", fontsize=6.4, color=MUTED, zorder=3)

    arrow(ax, 4.37, 1.47, 4.74, 1.47, color=TEAL, lw=1.2, head=6)

    rounded_box(ax, 4.76, 1.08, 3.06, 0.78, fc="white", ec=TEAL_BORDER, lw=1.05, r=0.07, zorder=2)
    ax.text(6.29, 1.72, "Generated Latent Trajectory (Fast Runtime)", ha="center", va="center", fontsize=6.55, fontweight="bold", color=TEAL, zorder=3)
    g_xs = [4.90, 5.44, 5.98, 6.52, 7.06]
    g_lbls = ["z1", "z2", "…", "zm", "STOP"]
    for i, (gx, gl) in enumerate(zip(g_xs, g_lbls)):
        gw = 0.62 if gl == "STOP" else 0.38
        fc_g = "#CBD5E1" if gl == "STOP" else (TEAL if gl != "…" else "white")
        tc_g = INK if gl == "STOP" else ("white" if gl != "…" else TEAL)
        rounded_box(ax, gx, 1.24, gw, 0.32, fc=fc_g, ec=TEAL if gl != "STOP" else SLATE, lw=0.85, r=0.04, zorder=3)
        ax.text(gx + gw / 2, 1.40, gl, ha="center", va="center", fontsize=7.0, fontweight="bold", color=tc_g, zorder=4)
        if i < len(g_xs) - 1:
            arrow(ax, gx + gw + 0.01, 1.40, g_xs[i + 1] - 0.01, 1.40, color=TEAL, lw=0.8, head=4.5)

    arrow(ax, 7.83, 1.47, 8.22, 1.47, color=TEAL, lw=1.3, head=6)

    rounded_box(ax, 8.24, 1.12, 2.04, 0.70, fc=TEAL, ec=TEAL, lw=1.0, r=0.07, zorder=2)
    ax.text(9.26, 1.56, "Final Text Answer", ha="center", va="center", fontsize=8.1, fontweight="bold", color="white", zorder=3)
    ax.text(9.26, 1.28, "e.g., 72 / True / False", ha="center", va="center", fontsize=7.1, color="#CCFBF1", zorder=3)

    arrow(ax, 6.29, 1.07, 6.29, 0.78, color=PURPLE, lw=1.2, ls="--", head=6)
    rounded_box(ax, 0.30, 0.24, 9.98, 0.52, fc="white", ec=PURPLE, lw=1.0, ls="--", r=0.06, zorder=2)
    pill(ax, 2.02, 0.50, 3.16, 0.27, "Optional Check (on-demand decode)", PURPLE_FILL, PURPLE, PURPLE, 6.45)
    ax.text(
        6.96, 0.50,
        "Frozen Stage-1 Decoder translates z1…zm  →  readable steps  <<48/2=24>> <<48+24=72>>",
        ha="center", va="center", fontsize=6.5, fontweight="bold", color=INK, zorder=3,
    )

    save_fig(fig, "fig3_method_architecture")


# ==============================================================================
# FIGURE 4: Converged 10-Epoch Math Results (Pareto + Component Attribution)
# ==============================================================================
def make_fig4(data: Dict[str, object]) -> None:
    m10 = data["m10"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.95), gridspec_kw={"width_ratios": [1.06, 1.0], "wspace": 0.28})

    # --- Panel A: Accuracy vs Latency Pareto (10-Epoch GSM8K-Aug, 3-seed acc) ---
    ax1.plot(
        [m10["nocot"]["lat"], m10["route_b"]["lat"], m10["cot"]["lat"]],
        [m10["nocot"]["acc"][0], m10["route_b"]["acc"][0], m10["cot"]["acc"][0]],
        color="#CBD5E1", ls="--", lw=1.0, zorder=1,
    )

    pts = [
        (f"Direct Answer\n(No-CoT, {m10['nocot']['acc'][0]:.1f}%)", m10["nocot"]["lat"], m10["nocot"]["acc"][0], m10["nocot"]["acc"][1], SLATE, "s", 64, (14, -8), "left"),
        *([(f"CODI (6 latents,\n{m10['codi']['acc'][0]:.1f}%, {m10['codi']['ver'][0]:.0f}% ver.)", m10["codi"]["lat"], m10["codi"]["acc"][0], m10["codi"]["acc"][1], CRIMSON, "D", 58, (-10, 28), "center")] if (math.isfinite(m10["codi"]["lat"]) and math.isfinite(m10["codi"]["acc"][0])) else []),
        (f"CoLaR (c = 5, {m10['colar_c5']['acc'][0]:.1f}%)", m10["colar_c5"]["lat"], m10["colar_c5"]["acc"][0], m10["colar_c5"]["acc"][1], ORANGE, "^", 74, (6, -24), "center"),
        (f"CoLaR (c = 4, {m10['colar_c4']['acc'][0]:.1f}%)", m10["colar_c4"]["lat"], m10["colar_c4"]["acc"][0], m10["colar_c4"]["acc"][1], "#64748B", "v", 60, (16, -2), "left"),
        (f"CoLaR + role pool\n({m10['colar_ca']['acc'][0]:.1f}%)", m10["colar_ca"]["lat"], m10["colar_ca"]["acc"][0], m10["colar_ca"]["acc"][1], BLUE, "o", 72, (-46, -15), "center"),
        (f"Token-MTP\n(c = 5, {m10['mtp_c5']['acc'][0]:.1f}%)", m10["mtp_c5"]["lat"], m10["mtp_c5"]["acc"][0], m10["mtp_c5"]["acc"][1], PURPLE, "D", 62, (16, -12), "left"),
        (f"Compute-Aware\nCodec-Gen (Ours, {m10['route_b']['acc'][0]:.1f}%)", m10["route_b"]["lat"], m10["route_b"]["acc"][0], m10["route_b"]["acc"][1], TEAL, "*", 220, (16, 17), "left"),
        (f"Discrete CoT\n(Upper Bound, {m10['cot']['acc'][0]:.1f}%)", m10["cot"]["lat"], m10["cot"]["acc"][0], m10["cot"]["acc"][1], INK, "P", 84, (-16, 14), "right"),
    ]

    for label, lat, acc, err, col, mk, sz, (dx, dy), ha in pts:
        ax1.scatter(lat, acc, s=sz, facecolor=col, marker=mk, edgecolors="white" if mk != "*" else INK, linewidths=0.7, zorder=5)
        if err > 0:
            ax1.errorbar(lat, acc, yerr=err, fmt="none", ecolor=col, elinewidth=1.05, capsize=2.8, zorder=4)
        ax1.annotate(
            label,
            xy=(lat, acc), xytext=(dx, dy), textcoords="offset points",
            fontsize=6.9, fontweight="bold" if "Ours" in label else "normal",
            color=col if "Ours" in label else INK,
            ha=ha, va="center",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.7),
            zorder=6,
        )

    sp = m10["cot"]["lat"] / m10["route_b"]["lat"]
    kv_drop_pct = (1.0 - m10["route_b"]["kv"] / m10["cot"]["kv"]) * 100.0
    ax1.annotate(
        "", xy=(m10["route_b"]["lat"] + 6, 49.0), xytext=(m10["cot"]["lat"] - 6, 49.0),
        arrowprops=dict(arrowstyle="<->", color=TEAL, lw=1.35),
    )
    ax1.text(
        (m10["route_b"]["lat"] + m10["cot"]["lat"]) / 2, 50.2,
        f"{sp:.1f}× faster ({m10['route_b']['lat']:.0f} ms vs. {m10['cot']['lat']:.0f} ms)\n{kv_drop_pct:.0f}% smaller KV cache",
        ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=TEAL,
    )

    ax1.set_xlim(30, 765)
    ax1.set_ylim(22, 64.5)
    ax1.set_xlabel("Matched Full-A100 BF16 Latency (ms, batch size = 1, n = 200)", fontsize=8.0, fontweight="bold")
    ax1.set_ylabel("GSM8K-Aug Test Accuracy (%, 3 seeds)", fontsize=8.3, fontweight="bold")
    ax1.set_title("A. Speed–Accuracy Trade-Off (10 Epochs)", fontsize=9.2, fontweight="bold", loc="left", pad=8)
    ax1.grid(color=GRID, lw=0.7, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # --- Panel B: Component Attribution (3-seed means: Chunking vs. Learned Codec) ---
    metrics = ["GSM8K\nTest Acc.", "MultiArith\n(OOD Acc.)", "Whole-Trace\nExact Verify"]
    x = np.arange(len(metrics))
    w = 0.25

    colar_vals = [m10["colar_c5"]["acc"][0], m10["colar_c5"]["ma"][0], m10["colar_c5"]["ver"][0]]
    mp_vals = [m10["colar_ca"]["acc"][0], m10["colar_ca"]["ma"][0], m10["colar_ca"]["ver"][0]]
    ours_vals = [m10["route_b"]["acc"][0], m10["route_b"]["ma"][0], m10["route_b"]["ver"][0]]

    colar_plot = [v if math.isfinite(v) else 0.0 for v in colar_vals]
    mp_plot = [v if math.isfinite(v) else 0.0 for v in mp_vals]
    ours_plot = [v if math.isfinite(v) else 0.0 for v in ours_vals]
    b1 = ax2.bar(x - w, colar_plot, width=w, color=ORANGE, label="CoLaR (c = 5)", alpha=0.90, zorder=3)
    b2 = ax2.bar(x, mp_plot, width=w, color=BLUE, label="CoLaR + role pool (mean-pool)", alpha=0.90, zorder=3)
    b3 = ax2.bar(x + w, ours_plot, width=w, color=TEAL, label="Compute-Aware Codec-Gen", alpha=0.95, zorder=3)

    for bars, raw_vals, col in [(b1, colar_vals, "#92400E"), (b2, mp_vals, BLUE), (b3, ours_vals, TEAL)]:
        for bar, rv in zip(bars, raw_vals):
            if not math.isfinite(rv):
                ax2.text(
                    bar.get_x() + bar.get_width() / 2, 2.5, "PEND",
                    ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=MUTED, rotation=90,
                )
                continue
            h = bar.get_height()
            lbl = f"{h:.2f}%" if h < 1.0 else f"{h:.1f}%"
            ax2.text(
                bar.get_x() + bar.get_width() / 2, h + 1.6, lbl,
                ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=col,
            )

    if math.isfinite(ours_vals[2]) and math.isfinite(mp_vals[2]):
        mult = ours_vals[2] / max(mp_vals[2], 1e-6)
        mult_lbl = ">100×" if mult > 100 else f"{mult:.0f}×"
        ann_text = f"Learned codec:\n{mult_lbl} vs. mean-pool\n({ours_vals[2]:.1f}% vs. {mp_vals[2]:.2f}%)"
    else:
        ann_text = "Learned codec:\nEOS probe pending\nfor mean-pool baseline"
    ax2.annotate(
        ann_text,
        xy=(2 + w, 24.5), xytext=(1.98, 55.0),
        fontsize=7.2, fontweight="bold", color=TEAL, ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.26", fc=TEAL_FILL, ec=TEAL_BORDER, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.0),
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(metrics, fontsize=8.0, fontweight="bold")
    ax2.set_ylim(0, 126)
    ax2.set_ylabel("Score (%)", fontsize=8.3, fontweight="bold")
    ax2.set_title("B. Disentangling Chunking vs. Learned Codec", fontsize=9.2, fontweight="bold", loc="left", pad=8)
    ax2.grid(axis="y", color=GRID, lw=0.7, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=GRID, fontsize=6.8)

    save_fig(fig, "fig4_math_results")


# ==============================================================================
# FIGURE 5: Cross-Domain Logic Verification (ProntoQA & ProsQA, 15 Epochs)
# ==============================================================================
def make_fig5(data: Dict[str, object]) -> None:
    lg = data["logic"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.10), sharey=True, gridspec_kw={"wspace": 0.10})

    methods = [
        "CODI\n(black-box)",
        "CoLaR\n(c = 5)",
        "CoLaR + role\n(mean-pool)",
        "Uniform Codec\n(5-tok)",
        "Compute-Aware\nCodec-Gen",
    ]
    x = np.arange(len(methods))
    w = 0.35

    ans_cols = ["#FDA4AF", "#FCD34D", "#93C5FD", "#C4B5FD", "#5EEAD4"]
    prf_cols = [CRIMSON, ORANGE, BLUE, PURPLE, TEAL]

    for ax, ds, title in [
        (ax1, "prontoqa", "A. ProntoQA Deductive Logic (n = 800, 15 ep)"),
        (ax2, "prosqa", "B. ProsQA Branching Graph Logic (n = 500, 15 ep)"),
    ]:
        d = lg[ds]
        ans = [d["codi_ans"][0], d["colar5_ans"][0], d["ca_ans"][0], d["rap_ans"][0], d["rb_ans"][0]]
        aerr = [d["codi_ans"][1], d["colar5_ans"][1], d["ca_ans"][1], d["rap_ans"][1], d["rb_ans"][1]]
        prf = [d["codi_prf"][0], d["colar5_prf"][0], d["ca_prf"][0], d["rap_prf"][0], d["rb_prf"][0]]
        perr = [d["codi_prf"][1], d["colar5_prf"][1], d["ca_prf"][1], d["rap_prf"][1], d["rb_prf"][1]]
        cot_acc = d["cot_acc"][0]
        cot_lat = d["cot_lat"]
        our_lat = d["rb_lat"]
        has_matched_lat = math.isfinite(cot_lat) and math.isfinite(our_lat) and our_lat > 0
        speedup = (cot_lat / our_lat) if has_matched_lat else float("nan")

        ax.axhline(cot_acc, color=SLATE, ls="--", lw=1.0, zorder=1)
        cot_lbl = (
            f"--- Dashed line: Discrete CoT Acc. ({cot_acc:.1f}%, {cot_lat:,.0f} ms)"
            if has_matched_lat
            else f"--- Dashed line: Discrete CoT Acc. ({cot_acc:.1f}%, A100 bs=1 pending)"
        )
        ax.text(
            4.46, 114.5, cot_lbl,
            ha="right", va="center", fontsize=6.9, color=SLATE, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.20", fc="#F8FAFC", ec="#CBD5E1", lw=0.7),
        )

        ans_plot = [v if math.isfinite(v) else 0.0 for v in ans]
        prf_plot = [v if math.isfinite(v) else 0.0 for v in prf]
        b_ans = ax.bar(x - w / 2, ans_plot, width=w, color=ans_cols, edgecolor=INK, linewidth=0.55, zorder=3)
        b_prf = ax.bar(x + w / 2, prf_plot, width=w, color=prf_cols, edgecolor=INK, linewidth=0.55, zorder=3)

        for xi, av, ae_v in zip(x - w / 2, ans, aerr):
            if math.isfinite(av) and math.isfinite(ae_v) and ae_v > 0.2:
                ax.errorbar(xi, av, yerr=ae_v, fmt="none", ecolor=INK, elinewidth=0.9, capsize=2.5, zorder=4)
        for xi, pv, pe_v in zip(x + w / 2, prf, perr):
            if math.isfinite(pv) and math.isfinite(pe_v) and pe_v > 0.2:
                ax.errorbar(xi, pv, yerr=pe_v, fmt="none", ecolor=INK, elinewidth=0.9, capsize=2.5, zorder=4)

        for idx, bar in enumerate(b_ans):
            if not math.isfinite(ans[idx]):
                ax.text(bar.get_x() + bar.get_width() / 2 - 0.03, 2.5, "PEND", ha="center", va="bottom", fontsize=5.3, color=MUTED, fontweight="bold", rotation=90)
                continue
            h = bar.get_height()
            top = h + (aerr[idx] if math.isfinite(aerr[idx]) and aerr[idx] > 0.2 else 0) + 1.5
            ax.text(bar.get_x() + bar.get_width() / 2 - 0.03, top, f"{h:.1f}%", ha="center", va="bottom", fontsize=5.9, color=MUTED, fontweight="bold")
        for idx, bar in enumerate(b_prf):
            if not math.isfinite(prf[idx]):
                continue
            h = bar.get_height()
            top = h + (perr[idx] if math.isfinite(perr[idx]) and perr[idx] > 0.2 else 0) + 1.6
            ax.text(bar.get_x() + bar.get_width() / 2 + 0.04, top, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.1, color=prf_cols[idx], fontweight="bold")

        lat_box_lbl = (
            f"Ours: {our_lat:,.0f} ms ({speedup:.1f}× faster)"
            if has_matched_lat
            else "Ours: A100 bs=1 timing [PENDING]"
        )
        ax.text(
            4.0, -17.5, lat_box_lbl,
            ha="center", va="top", fontsize=7.1, fontweight="bold", color=TEAL,
            bbox=dict(boxstyle="round,pad=0.20", fc=TEAL_FILL, ec=TEAL_BORDER, lw=0.8),
        )

        ax.set_xticks(x)
        ax.set_xticklabels(methods, fontsize=6.35)
        ax.set_ylim(0, 123)
        ax.set_title(title, fontsize=9.1, fontweight="bold", loc="left", pad=8)
        ax.grid(axis="y", color=GRID, lw=0.7, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    ax1.set_ylabel("Accuracy / Whole-Proof Verification (%)", fontsize=8.3, fontweight="bold")

    if not math.isfinite(lg["prontoqa"]["codi_ans"][0]):
        ax1.text(
            0.0, 24.0, "Faithful CODI\n[PENDING]",
            fontsize=6.5, fontweight="bold", color=SLATE, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.22", fc="#F1F5F9", ec="#94A3B8", lw=0.8),
        )

    mult_ps = lg["prosqa"]["rb_prf"][0] / max(lg["prosqa"]["ca_prf"][0], 1e-6)
    ax2.text(
        4 + w / 2, 31.5, f"{mult_ps:.0f}× vs. mean-pool",
        ha="center", va="center", rotation=90,
        fontsize=7.3, fontweight="bold", color="white", zorder=5,
    )

    legend_handles = [
        Patch(facecolor="#CBD5E1", edgecolor=INK, linewidth=0.6, label="Lighter Bar: Final Answer Accuracy (%)"),
        Patch(facecolor=TEAL, edgecolor=INK, linewidth=0.6, label="Darker Bar: Whole-Proof Exact Verification (%)  [colored by method]"),
    ]
    fig.legend(
        handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 1.03),
        ncol=2, frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.6,
    )

    save_fig(fig, "fig5_logic_verification")


# ==============================================================================
# FIGURE 6: Paired Verify-Then-Fallback (Full A100 BF16, 3 Seeds, n = 1,319)
# ==============================================================================
def make_fig6(data: Dict[str, object]) -> None:
    f6 = data["fig6"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.95), gridspec_kw={"width_ratios": [1.08, 1.0], "wspace": 0.28})

    # --- Panel A: Same-seed paired subsets (valid_frac == 1.00 vs flagged) ---
    groups = [
        f"Accepted Slice\n(all valid; {f6['cov_pct']:.1f}% cov.)",
        f"Flagged Slice\n(≥1 invalid; {f6['esc_pct']:.1f}% esc.)",
    ]
    x = np.arange(len(groups))
    w = 0.34

    ours = [f6["rb_acc"][0], f6["rb_flg"][0]]
    ours_sd = [f6["rb_acc"][1], f6["rb_flg"][1]]
    cot = [f6["cot_acc"][0], f6["cot_flg"][0]]
    cot_sd = [f6["cot_acc"][1], f6["cot_flg"][1]]

    ax1.axhline(f6["cot_all"][0], color=SLATE, ls="--", lw=0.95, zorder=1)
    ax1.text(
        1.48, f6["cot_all"][0] + 1.5, f"CoT avg. ({f6['cot_all'][0]:.1f}%)",
        ha="right", va="bottom", fontsize=6.8, fontweight="bold", color=SLATE,
        bbox=dict(boxstyle="round,pad=0.18", fc="#F8FAFC", ec="#CBD5E1", lw=0.65),
    )

    b_ours = ax1.bar(x - w / 2, ours, width=w, color=TEAL, edgecolor=INK, linewidth=0.55, label="Compute-Aware Codec-Gen", zorder=3)
    b_cot = ax1.bar(x + w / 2, cot, width=w, color="#94A3B8", edgecolor=INK, linewidth=0.55, label="Discrete CoT SFT (paired)", zorder=3)

    for bars, sds, col in [(b_ours, ours_sd, TEAL), (b_cot, cot_sd, SLATE)]:
        for bar, sd in zip(bars, sds):
            h = bar.get_height()
            cx = bar.get_x() + bar.get_width() / 2
            ax1.errorbar(cx, h, yerr=sd, fmt="none", ecolor=INK, elinewidth=0.95, capsize=2.8, zorder=4)
            ax1.text(cx, h + sd + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=col, zorder=5)

    ax1.text(
        0.0, 86.2, f"Δ = −{abs(f6['delta_acc']):.1f} pts",
        ha="center", va="center", fontsize=7.2, fontweight="bold", color=TEAL,
        bbox=dict(boxstyle="round,pad=0.26", fc=TEAL_FILL, ec=TEAL_BORDER, lw=0.8), zorder=6,
    )
    ax1.text(
        1.0, 49.0, f"Δ = −{abs(f6['delta_flg']):.1f} pts",
        ha="center", va="center", fontsize=7.2, fontweight="bold", color=CRIMSON,
        bbox=dict(boxstyle="round,pad=0.26", fc=CRIMSON_FILL, ec=CRIMSON, lw=0.8), zorder=6,
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, fontsize=7.9, fontweight="bold")
    ax1.set_xlim(-0.56, 1.56)
    ax1.set_ylim(0, 99)
    ax1.set_ylabel("Accuracy on Subset (%)", fontsize=8.3, fontweight="bold")
    ax1.set_title("A. Paired Accuracy: Verified vs. Flagged Slices", fontsize=9.2, fontweight="bold", loc="left", pad=8)
    ax1.grid(axis="y", color=GRID, lw=0.7, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=7.1)

    # --- Panel B: Overall GSM8K-Aug Accuracy — Empirical Cascade vs Baselines ---
    labels_b = [
        f"Compute-Aware\nCodec-Gen\n({f6['rb_speedup']:.2f}×)",
        f"Empirical\nCascade\n({f6['casc_speedup']:.2f}× meas.)",
        "Standalone\nCoT SFT\n(1.00×)",
    ]
    x2 = np.arange(len(labels_b))
    vals_b = [f6["rb_all"][0], f6["emp_casc"][0], f6["cot_all"][0]]
    sds_b = [f6["rb_all"][1], f6["emp_casc"][1], f6["cot_all"][1]]
    fcs_b = [TEAL, BLUE, "#94A3B8"]
    tcs_b = [TEAL, BLUE, SLATE]

    ax2.axhline(f6["cot_all"][0], color=SLATE, ls="--", lw=0.95, zorder=1)
    for i in range(len(labels_b)):
        ax2.bar(x2[i], vals_b[i], width=0.52, facecolor=fcs_b[i], edgecolor=INK,
                linewidth=0.55, zorder=3)
        ax2.errorbar(x2[i], vals_b[i], yerr=sds_b[i], fmt="none", ecolor=INK, elinewidth=0.95, capsize=2.8, zorder=4)
        ax2.text(x2[i], vals_b[i] + sds_b[i] + 1.5, f"{vals_b[i]:.1f}%",
                 ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=tcs_b[i], zorder=5)

    ax2.text(1.0, 27.3, f"{f6['emp_pct_of_cot']:.1f}% of\nfull CoT",
             ha="center", va="center", fontsize=6.6, fontweight="bold", color="white", zorder=5)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels_b, fontsize=7.7, fontweight="bold")
    ax2.set_xlim(-0.56, 2.56)
    ax2.set_ylim(0, 72)
    ax2.set_ylabel("Overall GSM8K-Aug Test Accuracy (%)", fontsize=8.3, fontweight="bold")
    ax2.set_title("B. Empirical Verify-Then-Fallback Cascade", fontsize=9.2, fontweight="bold", loc="left", pad=8)
    ax2.grid(axis="y", color=GRID, lw=0.7, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.text(
        0.5, -0.075,
        f"GSM8K-Aug Test (n = 1,319, 3 seeds, full A100 BF16). Zero-equation traces ({f6['zero_steps'][0]:.1f} ± {f6['zero_steps'][1]:.1f}/seed) are flagged. "
        f"Cascade speedup includes measured Stage-1 decode/check (+{f6['verify_overhead_ms']:.1f} ms/ex; {f6['casc_speedup_nover']:.2f}× without check).",
        ha="center", va="top", fontsize=6.9, color=MUTED, style="italic",
    )

    save_fig(fig, "fig6_verify_fallback")


if __name__ == "__main__":
    data = _load_latest_metrics()
    make_fig1(data)
    make_fig2()
    make_fig_b1()
    make_fig3(data)
    make_fig4(data)
    make_fig5(data)
    make_fig6(data)
    print("Regenerated all 7 figures (PDF + PNG) successfully in", OUT_DIR)
