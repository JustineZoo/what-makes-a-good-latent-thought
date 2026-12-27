"""Eval-only re-score of saved GSM8K-Aug CoT SFT checkpoints with fixed _FINAL_HASH_RE.

Evaluates validation, test, and OOD math (SVAMP, GSM-Hard, MultiArith) in a single load
per seed and saves raw generated text JSONLs so future regex audits never require GPU reruns.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import torch

from dlm.data.gsm8k_aug import load_gsm8k_aug_splits
from dlm.data.ood_math import load_ood_math_split, load_optional_gsm_symbolic
from dlm.train.train_llm_baseline import evaluate_split


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-name", default="meta-llama/Llama-3.2-1B-Instruct")
    p.add_argument(
        "--run-dirs",
        nargs="+",
        default=[
            "outputs/m3_cot_10ep_s0",
            "outputs/m3_cot_10ep_s1",
            "outputs/m3_cot_10ep_s2",
        ],
    )
    p.add_argument("--out-dir", default="outputs/cot_rescore_fixed_regex")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-new-tokens", type=int, default=160)
    p.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    p.add_argument("--gsm-symbolic-path", default=None, help="Optional local GSM-Symbolic main/test.jsonl path")
    args = p.parse_args()

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    dtype = dtype_map[args.dtype]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    ood_splits = {ds: load_ood_math_split(ds) for ds in ("svamp", "gsm_hard", "multiarith")}
    try:
        ood_splits["gsm_symbolic"] = load_optional_gsm_symbolic(local_path=args.gsm_symbolic_path)
    except Exception as e:
        print(f"Warning: GSM-Symbolic evaluation skipped due to {e}", flush=True)
    all_summary: Dict[str, Dict[str, object]] = {"dtype": args.dtype, "model_name": args.model_name, "runs": {}}

    for run_dir_str in args.run_dirs:
        run_dir = Path(run_dir_str)
        ckpt_dir = run_dir / "ckpt_final"
        if not ckpt_dir.exists():
            raise FileNotFoundError(f"Missing checkpoint: {ckpt_dir}")
        metrics_path = run_dir / "metrics.json"
        seed = int(json.loads(metrics_path.read_text()).get("seed", 0)) if metrics_path.exists() else 0
        splits = load_gsm8k_aug_splits(mode="cot", seed=seed)

        base = AutoModelForCausalLM.from_pretrained(args.model_name, dtype=dtype)
        model = PeftModel.from_pretrained(base, str(ckpt_dir)).to(device)
        model.eval()

        run_out = out_root / run_dir.name
        run_out.mkdir(parents=True, exist_ok=True)

        res: Dict[str, object] = {"seed": seed}
        for sp_name in ("validation", "test"):
            sp_res = evaluate_split(
                model,
                tok,
                splits[sp_name],
                device,
                batch_size=args.batch_size,
                max_new_tokens=args.max_new_tokens,
                amp_dtype=dtype,
                grad_ckpt=False,
                save_preds_path=str(run_out / f"preds_{sp_name}.jsonl"),
            )
            res[sp_name] = sp_res

        ood_res = {}
        for ods_name, exs in ood_splits.items():
            ood_res[ods_name] = evaluate_split(
                model,
                tok,
                exs,
                device,
                batch_size=args.batch_size,
                max_new_tokens=args.max_new_tokens,
                amp_dtype=dtype,
                grad_ckpt=False,
                save_preds_path=str(run_out / f"preds_ood_{ods_name}.jsonl"),
            )
        res["ood"] = ood_res
        (run_out / "metrics_fixed.json").write_text(json.dumps(res, indent=2))
        all_summary["runs"][run_dir.name] = res

        gsm_sym_seg = (
            f" | GSM-Sym={ood_res['gsm_symbolic']['answer_accuracy']*100:.2f}%"
            if "gsm_symbolic" in ood_res
            else ""
        )
        print(
            f"[{run_dir.name} s{seed}] val={res['validation']['answer_accuracy']*100:.2f}% | "
            f"test={res['test']['answer_accuracy']*100:.2f}% | "
            f"SVAMP={ood_res['svamp']['answer_accuracy']*100:.2f}% | "
            f"GSM-Hard={ood_res['gsm_hard']['answer_accuracy']*100:.2f}% | "
            f"MA={ood_res['multiarith']['answer_accuracy']*100:.2f}%{gsm_sym_seg}",
            flush=True,
        )
        del model, base
        if device.type == "cuda":
            torch.cuda.empty_cache()

    (out_root / "summary.json").write_text(json.dumps(all_summary, indent=2))
    print(f"[rescore_cot_gsm8k] wrote {out_root / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
