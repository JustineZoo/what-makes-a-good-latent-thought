"""Track A: Data checks for GSM8K-Aug step counts, C1 chunking, token content, and LoRA targets."""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Dict, List

from transformers import AutoTokenizer

from dlm.data.chunking import fixed_chunk_tokens, step_aligned_chunk_tokens
from dlm.data.gsm8k_aug import load_gsm8k_aug_splits
from dlm.models.phase2_colar import build_step_chunks


def main() -> None:
    p = argparse.ArgumentParser(description="Track A data & LoRA target audits")
    p.add_argument(
        "--model-name",
        default="/mnt/beegfs/bulk/mirror/jsz45/colar/models/llms/Llama-3.2-1B-Instruct",
    )
    args = p.parse_args()
    model_path = args.model_name
    if not Path(model_path).exists() and model_path.startswith("/mnt/"):
        model_path = "meta-llama/Llama-3.2-1B-Instruct"

    tok = AutoTokenizer.from_pretrained(model_path)
    tok.add_special_tokens({"pad_token": "[PAD]"})
    sep_id = tok.convert_tokens_to_ids("###")

    splits = load_gsm8k_aug_splits(mode="cot", seed=0)
    lines: List[str] = []
    report: Dict[str, object] = {}

    # 1. Step count audit across splits and train[:5000]
    step_audit = {}
    for split_name, subset in [
        ("train_full", splits["train"]),
        ("train_5000", splits["train"][:5000]),
        ("validation", splits["validation"]),
        ("test", splits["test"]),
    ]:
        counts = [len([s for s in ex.steps if s.strip()]) for ex in subset]
        step_tok_lens = [
            len(tok.encode(s.strip(), add_special_tokens=False))
            for ex in subset
            for s in ex.steps
            if s.strip()
        ]
        step_audit[split_name] = {
            "n_examples": len(subset),
            "total_steps": sum(counts),
            "mean_steps_per_trace": sum(counts) / max(1, len(counts)),
            "median_steps_per_trace": statistics.median(counts),
            "min_steps": min(counts),
            "max_steps": max(counts),
            "mean_tokens_per_step": sum(step_tok_lens) / max(1, len(step_tok_lens)),
            "median_tokens_per_step": statistics.median(step_tok_lens),
        }
    report["step_count_audit"] = step_audit

    lines.append("=" * 88)
    lines.append(" Track A Data Check 1: GSM8K-Aug Step Count Audit")
    lines.append("=" * 88)
    for k, v in step_audit.items():
        lines.append(
            f"  {k:12s} | n={v['n_examples']:6d} | total_steps={v['total_steps']:8d} "
            f"| steps/trace={v['mean_steps_per_trace']:.2f} (med={v['median_steps_per_trace']}, min={v['min_steps']}, max={v['max_steps']}) "
            f"| tok/step={v['mean_tokens_per_step']:.2f} (med={v['median_tokens_per_step']})"
        )
    lines.append("  Sample train[0].steps:")
    for idx, st in enumerate(splits["train"][0].steps):
        lines.append(f"    [{idx}] {st!r}")

    # 2 & 3. Why C1 has fewer latents at c'=3 and c'=6, and whether C1 changes token content
    test_exs = splits["test"]
    chunk_audit = {}
    for c_base, cp in [(2, 2), (3, 3), (5, 6)]:
        tot_chunks_nl = 0
        tot_chunks_sp = 0
        tot_chunks_c1_merge = 0
        tot_chunks_c1_nomerge = 0
        tot_toks_nl = 0
        tot_toks_sp = 0
        tot_toks_c1 = 0
        tag_pairs_nl = 0
        tag_pairs_c1 = 0
        exact_tok_match_vs_sp = 0
        exact_tok_match_vs_nl = 0

        for ex in test_exs:
            steps_nl = "\n".join(s.strip() for s in ex.steps if s.strip())
            steps_sp = " ".join(s.strip() for s in ex.steps if s.strip())

            # Baseline CoLaR (\n-joined)
            ch_nl = build_step_chunks(steps_nl, tok, sep_id, use_c1=False, c=c_base)
            # Fixed chunking without \n (space-joined)
            ids_sp = tok.encode(steps_sp, add_special_tokens=False)
            ch_sp = [[sep_id]] + fixed_chunk_tokens(ids_sp, c=c_base)
            # C1 (merge_whole_steps=True vs False)
            ch_c1_m = build_step_chunks(steps_nl, tok, sep_id, use_c1=True, c=c_base, c_prime=cp, merge_whole_steps=True)
            ch_c1_nm = build_step_chunks(steps_nl, tok, sep_id, use_c1=True, c=c_base, c_prime=cp, merge_whole_steps=False)

            # Match Phase2CoLaR eval n_latent_forward (excludes Chunk 0 '###')
            tot_chunks_nl += len(ch_nl) - 1
            tot_chunks_sp += len(ch_sp) - 1
            tot_chunks_c1_merge += len(ch_c1_m) - 1
            tot_chunks_c1_nomerge += len(ch_c1_nm) - 1

            flat_nl = [t for c in ch_nl[1:] for t in c]
            flat_sp = [t for c in ch_sp[1:] for t in c]
            flat_c1 = [t for c in ch_c1_m[1:] for t in c]

            tot_toks_nl += len(flat_nl)
            tot_toks_sp += len(flat_sp)
            tot_toks_c1 += len(flat_c1)

            dec_nl = tok.decode(flat_nl, skip_special_tokens=True)
            dec_c1 = tok.decode(flat_c1, skip_special_tokens=True)
            tag_pairs_nl += min(dec_nl.count("<<"), dec_nl.count(">>"))
            tag_pairs_c1 += min(dec_c1.count("<<"), dec_c1.count(">>"))
            if flat_c1 == flat_sp:
                exact_tok_match_vs_sp += 1
            if flat_c1 == flat_nl:
                exact_tok_match_vs_nl += 1

        n = len(test_exs)
        chunk_audit[f"c{c_base}_cp{cp}"] = {
            "mean_L_colar_newline": tot_chunks_nl / n,
            "mean_L_fixed_space": tot_chunks_sp / n,
            "mean_L_c1_merge": tot_chunks_c1_merge / n,
            "mean_L_c1_nomerge": tot_chunks_c1_nomerge / n,
            "mean_toks_colar_newline": tot_toks_nl / n,
            "mean_toks_fixed_space": tot_toks_sp / n,
            "mean_toks_c1": tot_toks_c1 / n,
            "tag_pairs_colar_newline": tag_pairs_nl,
            "tag_pairs_c1": tag_pairs_c1,
            "exact_tok_match_c1_vs_nl": exact_tok_match_vs_nl / n,
            "exact_tok_match_c1_vs_sp": exact_tok_match_vs_sp / n,
        }
    report["c1_chunk_and_content_audit"] = chunk_audit

    lines.append("")
    lines.append("=" * 88)
    lines.append(" Track A Data Check 2 & 3: Why C1 Has Fewer Latents & Token Content Diff (Test n=1319)")
    lines.append("=" * 88)
    for key, v in chunk_audit.items():
        lines.append(
            f"  {key:8s} | #L: CoLaR(\\n)={v['mean_L_colar_newline']:.2f} | Fixed(sp)={v['mean_L_fixed_space']:.2f} "
            f"| C1(merge)={v['mean_L_c1_merge']:.2f} | C1(nomerge)={v['mean_L_c1_nomerge']:.2f}"
        )
        lines.append(
            f"           | Toks: CoLaR(\\n)={v['mean_toks_colar_newline']:.2f}, Fixed(sp)={v['mean_toks_fixed_space']:.2f}, "
            f"C1={v['mean_toks_c1']:.2f} | <<>> pairs: CoLaR={v['tag_pairs_colar_newline']}, C1={v['tag_pairs_c1']} "
            f"| ExactIDMatch(vs \\n)={v['exact_tok_match_c1_vs_nl']*100:.1f}%"
        )

    # 4. LoRA targets audit across scripts
    lora_audit = {
        "phase1a_cot_nocot": {
            "script": "dlm/train/train_llm_baseline.py",
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            "lora_r": 128,
            "lora_alpha": 32,
        },
        "phase1b_codec_and_gen": {
            "script": "dlm/train/train_llm_codec.py & train_llm_generator.py",
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            "lora_r": 128,
            "lora_alpha": 32,
        },
        "phase2a_colar_and_variants": {
            "script": "dlm/train/train_phase2_colar.py",
            "target_modules": ["q_proj", "v_proj"],
            "lora_r": 128,
            "lora_alpha": 32,
        },
        "phase2c_token_mtp": {
            "script": "dlm/train/train_phase2_token_mtp.py",
            "target_modules": ["q_proj", "v_proj"],
            "lora_r": 128,
            "lora_alpha": 32,
        },
        "m1_codec_colar_gen": {
            "script": "dlm/train/train_colar_codec_gen.py",
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            "lora_r": 128,
            "lora_alpha": 32,
        },
    }
    report["lora_targets_audit"] = lora_audit
    lines.append("")
    lines.append("=" * 88)
    lines.append(" Track A Data Check 4: LoRA Target Modules Across Scripts")
    lines.append("=" * 88)
    for name, info in lora_audit.items():
        lines.append(
            f"  {name:26s} | r={info['lora_r']} alpha={info['lora_alpha']} | targets={len(info['target_modules'])} modules {info['target_modules']}"
        )

    out_txt = Path("outputs/track_a_data_audit.txt")
    out_json = Path("outputs/track_a_data_audit.json")
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text("\n".join(lines) + "\n")
    out_json.write_text(json.dumps(report, indent=2))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
