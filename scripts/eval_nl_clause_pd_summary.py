"""Aggregate Track A (Clause-Delimited R={6,20}, K=6 PeakDual on GSM8K-Aug-NL) vs CoLaR c=5 NL baseline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict


def _load_json(p: Path) -> Dict[str, object]:
    return json.loads(p.read_text()) if p.exists() else {}


def main():
    p = argparse.ArgumentParser(description="Aggregate NL Clause-Delimited PeakDual vs CoLaR c=5 NL")
    p.add_argument("--s1-dir", default="outputs/nl_clause_pd_s1_s0")
    p.add_argument("--s2-dir", default="outputs/nl_clause_pd_s2_s0")
    p.add_argument("--baseline-dir", default="outputs/colar_c5_nl_s0")
    p.add_argument("--out-json", default="outputs/nl_clause_pd_s0.json")
    p.add_argument("--out-txt", default="outputs/nl_clause_pd_s0.txt")
    args = p.parse_args()

    s1 = _load_json(Path(args.s1_dir) / "codec_metrics.json")
    s2 = _load_json(Path(args.s2_dir) / "metrics_gsm8k_nl.json")
    s2_eff = _load_json(Path(args.s2_dir) / "efficiency_bs1.json")

    base_m = _load_json(Path(args.baseline_dir) / "metrics_gsm8k_nl.json")
    base_probe = _load_json(Path(args.baseline_dir) / "probe_decomposition.json")
    base_eff = _load_json(Path(args.baseline_dir) / "efficiency_bs1.json")

    payload = {
        "nl_clause_pd": {
            "stage1": s1,
            "stage2": s2,
            "efficiency_bs1": s2_eff,
        },
        "colar_c5_nl_baseline": {
            "metrics": base_m,
            "probe_decomposition": base_probe,
            "efficiency_bs1": base_eff,
        },
    }

    def _pct(v):
        return f"{float(v) * 100.0:.2f}%" if v is not None else "N/A"

    lines = [
        "=========================================================================================",
        " Track A: Clause-Delimited R={6, 20} (K=6) PeakDual vs CoLaR c=5 on GSM8K-Aug-NL (s0, 3 ep)",
        "=========================================================================================",
    ]
    if s1:
        dev_c = s1.get("dev_ceiling", {})
        test_c = s1.get("test_ceiling", {})
        lines.append(
            f"Stage-1 Codec      : Dev={_pct(dev_c.get('step_exact_accuracy'))} | Test={_pct(test_c.get('step_exact_accuracy'))} | "
            f"mode_acc={_pct(test_c.get('mode_accuracy'))} | #L={test_c.get('mean_gold_latents', 0.0):.2f} | "
            f"Gate={'PASS' if s1.get('gate_passed') else 'FAIL'}"
        )
    if s2:
        tf = s2.get("teacher_forced_trace", {})
        fr = s2.get("codec_decoded_trace", {})
        dec = s2.get("decodability", {})
        ceil_s = s1.get("test_ceiling", {}).get("step_exact_accuracy") if s1 else None
        lat_bs1 = f"{s2_eff['ms_per_sample']:.1f} ms/ex" if s2_eff else "N/A"
        kv_str = (
            f"{s2_eff['mean_kv_kb']:.1f} KB ({s2_eff['mean_kv_tokens']:.1f} tok)"
            if s2_eff
            else f"{s2.get('mean_kv_kb', 0.0):.1f} KB ({s2.get('mean_kv_tokens', 0.0):.1f} tok)"
        )
        lines.append(
            f"nl_clause_pd (s0)  : E2E={_pct(s2.get('answer_accuracy'))} | Ceil={_pct(ceil_s)} | "
            f"TF={_pct(tf.get('step_exact_accuracy'))} | FR={_pct(fr.get('step_exact_accuracy'))} | "
            f"StepFull={_pct(dec.get('full_step_decodability'))} | ProbAllSteps={_pct(dec.get('problem_full_step_decodability'))} | "
            f"ValidStep={_pct(dec.get('valid_step_rate'))} | #L={s2.get('mean_n_latent_forward', 0.0):.2f} | "
            f"KV={kv_str} | bs=1 Lat={lat_bs1}"
        )
    if base_m:
        ceil_b = base_probe.get("reconstruction_ceiling", {}).get("step_exact_accuracy") if base_probe else None
        tf_b = base_probe.get("teacher_forced", {}).get("step_exact_accuracy") if base_probe else None
        fr_b = base_probe.get("free_running", {}).get("step_exact_accuracy") if base_probe else None
        dec_b = base_probe.get("free_running_decodability", {}) if base_probe else {}
        lat_b = f"{base_eff['ms_per_sample']:.1f} ms/ex" if base_eff else "N/A"
        kv_b = (
            f"{base_eff['mean_kv_kb']:.1f} KB ({base_eff['mean_kv_tokens']:.1f} tok)"
            if base_eff
            else f"{base_m.get('mean_kv_kb', 0.0):.1f} KB ({base_m.get('mean_kv_tokens', 0.0):.1f} tok)"
        )
        lines.append(
            f"colar_c5_nl (s0)   : E2E={_pct(base_m.get('answer_accuracy'))} | Ceil={_pct(ceil_b)} | "
            f"TF={_pct(tf_b)} | FR={_pct(fr_b)} | "
            f"StepFull={_pct(dec_b.get('full_step_decodability'))} | ProbAllSteps={_pct(dec_b.get('problem_full_step_decodability'))} | "
            f"ValidStep={_pct(dec_b.get('valid_step_rate'))} | #L={base_m.get('mean_n_latent_forward', 0.0):.2f} | "
            f"KV={kv_b} | bs=1 Lat={lat_b}"
        )
    lines.append("=========================================================================================")
    txt = "\n".join(lines) + "\n"
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(payload, indent=2))
    Path(args.out_txt).write_text(txt)
    print(txt, flush=True)


if __name__ == "__main__":
    main()
