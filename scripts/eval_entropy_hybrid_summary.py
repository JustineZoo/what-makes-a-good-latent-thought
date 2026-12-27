"""Aggregate Track 4 (Entropy-Hybrid) GSM8K-Aug + OOD + GSM8K-NL outputs into outputs/entropy_hybrid_s0.{json,txt}."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict


def _load_json(p: Path) -> Dict[str, object]:
    return json.loads(p.read_text()) if p.exists() else {}


def main():
    p = argparse.ArgumentParser(description="Aggregate Entropy-Hybrid Stage 1 + Stage 2 results")
    p.add_argument("--aug-s1", default="outputs/entropy_hybrid_s1_aug_s0")
    p.add_argument("--aug-s2", default="outputs/entropy_hybrid_s2_aug_s0")
    p.add_argument("--nl-s1", default="outputs/entropy_hybrid_s1_nl_s0")
    p.add_argument("--nl-s2", default="outputs/entropy_hybrid_s2_nl_s0")
    p.add_argument("--out-json", default="outputs/entropy_hybrid_s0.json")
    p.add_argument("--out-txt", default="outputs/entropy_hybrid_s0.txt")
    args = p.parse_args()

    payload = {
        "gsm8k_aug": {
            "stage1": _load_json(Path(args.aug_s1) / "codec_metrics.json"),
            "stage2": _load_json(Path(args.aug_s2) / "metrics_gsm8k.json"),
            "ood": _load_json(Path(args.aug_s2) / "metrics_ood.json"),
            "efficiency_bs1": _load_json(Path(args.aug_s2) / "efficiency_bs1.json"),
        },
        "gsm8k_nl": {
            "stage1": _load_json(Path(args.nl_s1) / "codec_metrics.json"),
            "stage2": _load_json(Path(args.nl_s2) / "metrics_gsm8k_nl.json"),
            "efficiency_bs1": _load_json(Path(args.nl_s2) / "efficiency_bs1.json"),
        },
    }

    lines = [
        "=========================================================================================",
        " Track 4: Entropy-Gated Hybrid Latent/Token Decoding (s0, 3 ep, 7-mod LoRA)",
        "=========================================================================================",
    ]
    for tag, blk in (("GSM8K-Aug", payload["gsm8k_aug"]), ("GSM8K-Aug-NL", payload["gsm8k_nl"])):
        s1 = blk["stage1"]
        s2 = blk["stage2"]
        eff = blk["efficiency_bs1"]
        if s1:
            lines.append(
                f"{tag} Stage-1 Codec : Dev={s1['dev_ceiling']['step_exact_accuracy']*100:.2f}% "
                f"(LatChunk={s1['dev_ceiling']['latent_chunk_exact_acc']*100:.2f}%) | "
                f"Test={s1['test_ceiling']['step_exact_accuracy']*100:.2f}% | theta_H={s1['theta_h']:.4f} | "
                f"#L={s1['test_ceiling']['mean_gold_latents']:.2f} | Disc={s1['test_ceiling']['mean_discrete_tokens']:.2f} | Gate={'PASS' if s1.get('gate_passed') else 'FAIL'}"
            )
        if s2:
            tf = s2.get("teacher_forced_trace", {})
            fr = s2.get("codec_decoded_trace", {})
            dec = s2.get("decodability", {})
            lines.append(
                f"{tag} Stage-2 Test  : E2E={s2['answer_accuracy']*100:.2f}% | TF={tf.get('step_exact_accuracy', 0.0)*100:.2f}% | "
                f"FR={fr.get('step_exact_accuracy', 0.0)*100:.2f}% | StepFull={dec.get('full_step_decodability', 0.0)*100:.2f}% | "
                f"ProbAll={dec.get('problem_full_step_decodability', 0.0)*100:.2f}% | Valid={dec.get('valid_step_rate', 0.0)*100:.2f}% | "
                f"#L={s2['mean_n_latent_forward']:.2f} | Disc={s2['mean_n_discrete_tokens']:.2f} | KV={s2['mean_kv_tokens']:.1f} tok / {s2['mean_kv_kb']:.1f} KB"
            )
        if eff:
            lines.append(
                f"{tag} bs=1 Telemetry: ms/ex={eff['ms_per_sample']:.1f} | #L={eff['mean_steps']:.2f} | "
                f"KV={eff['mean_kv_tokens']:.1f} tok / {eff['mean_kv_kb']:.1f} KB | VRAM={eff['peak_vram_mb']:.1f} MB"
            )
        if blk.get("ood"):
            ood = blk["ood"]
            gsym_seg = (
                f" | GSM-Symbolic={ood['gsm_symbolic']['answer_accuracy']*100:.2f}%"
                if "gsm_symbolic" in ood
                else ""
            )
            lines.append(
                f"{tag} OOD Math E2E  : SVAMP={ood['svamp']['answer_accuracy']*100:.2f}% | "
                f"GSM-Hard={ood['gsm_hard']['answer_accuracy']*100:.2f}% | "
                f"MultiArith={ood['multiarith']['answer_accuracy']*100:.2f}%{gsym_seg}"
            )
        lines.append("-" * 89)

    txt = "\n".join(lines) + "\n"
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(payload, indent=2))
    Path(args.out_txt).write_text(txt)
    print(txt, flush=True)


if __name__ == "__main__":
    main()
