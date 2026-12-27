"""Aggregate Track B: Gentle Scheduled Sampling (p_ss: 0.0->0.35, sw in {1.0, 1.3}) vs Route B 10ep baseline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict


def _load_json(p: Path) -> Dict[str, object]:
    return json.loads(p.read_text()) if p.exists() else {}


def _pct(v) -> str:
    return f"{float(v) * 100.0:.2f}%" if v is not None else "N/A"


def _extract_baseline_row(base_dir: Path, diag_path: Path) -> Dict[str, object]:
    g = _load_json(base_dir / "metrics_gsm8k.json")
    ood = _load_json(base_dir / "metrics_ood.json")
    eff = _load_json(base_dir / "efficiency_bs1.json")
    diag = _load_json(diag_path)
    p3 = diag.get("part3_stop_horizon", {})
    sh = {}
    if p3:
        ex_d = p3.get("exact", {})
        ea_d = p3.get("too_early", {})
        la_d = p3.get("too_late", {})
        sh = {
            "n": p3.get("n_problems"),
            "exact_count": ex_d.get("count"),
            "exact_rate": ex_d.get("fraction"),
            "exact_e2e_acc": ex_d.get("e2e_answer_acc"),
            "early_count": ea_d.get("count"),
            "early_rate": ea_d.get("fraction"),
            "early_e2e_acc": ea_d.get("e2e_answer_acc"),
            "late_count": la_d.get("count"),
            "late_rate": la_d.get("fraction"),
            "late_e2e_acc": la_d.get("e2e_answer_acc"),
            "mean_abs_delta": p3.get("mae_delta"),
        }
    return {
        "name": "m3_route_b_10ep_s0 (baseline)",
        "gsm8k_test": g,
        "ood": ood,
        "efficiency_bs1": eff,
        "stop_horizon": sh,
        "diag_overall": diag.get("overall_sanity", {}),
    }


def _format_row(label: str, blk: Dict[str, object]) -> str:
    g = blk.get("gsm8k_test", {})
    tf = g.get("teacher_forced_trace", {})
    fr = g.get("codec_decoded_trace", {})
    dec = g.get("decodability", {})
    sh = blk.get("stop_horizon", {})
    ood = blk.get("ood", {})
    eff = blk.get("efficiency_bs1", {})
    lat_str = f"{eff['ms_per_sample']:.1f} ms" if eff else "N/A"
    kv_str = (
        f"{eff['mean_kv_kb']:.1f} KB ({eff['mean_kv_tokens']:.1f} tok)"
        if eff
        else (f"{g.get('mean_kv_kb', 0.0):.1f} KB" if g else "N/A")
    )
    svamp = _pct(ood.get("svamp", {}).get("answer_accuracy")) if ood else "N/A"
    ghard = _pct(ood.get("gsm_hard", {}).get("answer_accuracy")) if ood else "N/A"
    marith = _pct(ood.get("multiarith", {}).get("answer_accuracy")) if ood else "N/A"
    gsym_seg = (
        f" | GSM-Symbolic={_pct(ood.get('gsm_symbolic', {}).get('answer_accuracy'))}"
        if ood and "gsm_symbolic" in ood
        else ""
    )
    return (
        f"{label}\n"
        f"  GSM8K Test : E2E={_pct(g.get('answer_accuracy'))} | TF={_pct(tf.get('step_exact_accuracy'))} | "
        f"FR={_pct(fr.get('step_exact_accuracy'))} | StepFull={_pct(dec.get('full_step_decodability'))} | "
        f"ProbAll={_pct(dec.get('problem_full_step_decodability'))} | Valid={_pct(dec.get('valid_step_rate'))} | "
        f"#L={g.get('mean_n_latent_forward', 0.0):.2f} | KV={kv_str} | bs=1 Lat={lat_str}\n"
        f"  Stop-Horiz : Exact={_pct(sh.get('exact_rate'))} (E2E={_pct(sh.get('exact_e2e_acc'))}) | "
        f"Early={_pct(sh.get('early_rate'))} (E2E={_pct(sh.get('early_e2e_acc'))}) | "
        f"Late={_pct(sh.get('late_rate'))} (E2E={_pct(sh.get('late_e2e_acc'))}) | "
        f"MAE(|dL|)={sh.get('mean_abs_delta', 0.0):.2f}\n"
        f"  OOD E2E    : SVAMP={svamp} | GSM-Hard={ghard} | MultiArith={marith}{gsym_seg}"
    )


def main():
    p = argparse.ArgumentParser(description="Aggregate Track B Gentle Scheduled Sampling vs Route B Baseline")
    p.add_argument("--baseline-dir", default="outputs/m3_route_b_10ep_s0")
    p.add_argument("--baseline-diag", default="outputs/m3_route_b_10ep_s0_gatekeeper_diag.json")
    p.add_argument("--ref-sw25-json", default="outputs/route_b_sched_stop_s0.json")
    p.add_argument("--sw10-json", default="outputs/route_b_sched_ss035_sw10_s0.json")
    p.add_argument("--sw13-json", default="outputs/route_b_sched_ss035_sw13_s0.json")
    p.add_argument("--out-json", default="outputs/route_b_sched_gentle_s0.json")
    p.add_argument("--out-txt", default="outputs/route_b_sched_gentle_s0.txt")
    args = p.parse_args()

    payload = {
        "baseline_m3_route_b_10ep_s0": _extract_baseline_row(Path(args.baseline_dir), Path(args.baseline_diag)),
        "ref_ss050_sw25": _load_json(Path(args.ref_sw25_json)),
        "sched_ss035_sw10_rb_s0": _load_json(Path(args.sw10_json)),
        "sched_ss035_sw13_rb_s0": _load_json(Path(args.sw13_json)),
    }

    lines = [
        "=========================================================================================",
        " Track B: Gentle Scheduled Sampling (p_ss: 0.0 -> 0.35, sw in {1.0, 1.3}) on Route B (s0, 1 ep)",
        "=========================================================================================",
    ]
    if payload["baseline_m3_route_b_10ep_s0"].get("gsm8k_test"):
        lines.append(_format_row("m3_route_b_10ep_s0 (baseline)", payload["baseline_m3_route_b_10ep_s0"]))
        lines.append("-" * 89)
    if payload["ref_ss050_sw25"]:
        lines.append(_format_row("sched_stop_rb_s0 (p_ss 0->0.50, sw=2.5 ref)", payload["ref_ss050_sw25"]))
        lines.append("-" * 89)
    if payload["sched_ss035_sw10_rb_s0"]:
        lines.append(_format_row("sched_ss035_sw10_rb_s0 (p_ss 0->0.35, sw=1.0)", payload["sched_ss035_sw10_rb_s0"]))
        lines.append("-" * 89)
    if payload["sched_ss035_sw13_rb_s0"]:
        lines.append(_format_row("sched_ss035_sw13_rb_s0 (p_ss 0->0.35, sw=1.3)", payload["sched_ss035_sw13_rb_s0"]))
    lines.append("=========================================================================================")

    txt = "\n".join(lines) + "\n"
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(payload, indent=2))
    Path(args.out_txt).write_text(txt)
    print(txt, flush=True)


if __name__ == "__main__":
    main()
