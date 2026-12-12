"""Precompute frozen Llama-3.2-1B-Instruct causal NLL caches and dev-calibrated tau."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from dlm.data.gsm8k_aug import load_gsm8k_aug_splits, load_gsm8k_nl_splits
from dlm.data.surprisal_chunking import (
    SurprisalChunkStore,
    calibrate_surprisal_tau,
    compute_causal_token_nlls,
    segment_by_causal_surprisal,
    surprisal_cache_filename,
)


def _eval_split_stats(store: SurprisalChunkStore, tau: float, r_min: int, r_max: int, step_aligned: bool) -> dict:
    n_ex = len(store)
    n_chunks = 0
    crossings = 0
    lens = []
    for i in range(n_ex):
        _, nlls, step_cuts = store.get_entry_by_index(i)
        spans = segment_by_causal_surprisal(
            nlls, tau=tau, r_min=r_min, r_max=r_max, step_end_cuts=(step_cuts if step_aligned else None)
        )
        n_chunks += len(spans)
        for a, b in spans:
            lens.append(b - a)
            if any(a < c < b for c in step_cuts):
                crossings += 1
    return {
        "n_examples": n_ex,
        "n_chunks": n_chunks,
        "mean_num_latents": n_chunks / max(1, n_ex),
        "mean_chunk_len": sum(lens) / max(1, len(lens)),
        "min_chunk_len": min(lens) if lens else 0,
        "max_chunk_len": max(lens) if lens else 0,
        "step_crossing_rate": crossings / max(1, n_chunks),
    }


def main():
    p = argparse.ArgumentParser(description="Precompute causal NLL cache & calibrate tau on dev split")
    p.add_argument("--model-name", default="/mnt/beegfs/bulk/mirror/jsz45/colar/models/llms/Llama-3.2-1B-Instruct")
    p.add_argument("--cache-dir", default="outputs/surprisal_cache")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--r-min", type=int, default=2)
    p.add_argument("--r-max", type=int, default=8)
    p.add_argument("--target-val-latents", type=float, default=6.312)
    p.add_argument("--datasets", nargs="+", default=["gsm8k", "gsm8k_nl"], choices=["gsm8k", "gsm8k_nl"])
    p.add_argument("--gsm8k-nl-dir", default=None)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device.type == "cuda" else torch.float32)

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = None

    def _get_model():
        nonlocal model
        if model is None:
            model = AutoModelForCausalLM.from_pretrained(args.model_name, dtype=dtype).to(device)
            model.eval()
        return model

    t0 = time.perf_counter()
    stores_by_ds = {}
    for ds_name in args.datasets:
        is_nl = ds_name == "gsm8k_nl"
        max_cot_len = 512 if is_nl else 160
        splits = (
            load_gsm8k_nl_splits(local_dir=args.gsm8k_nl_dir, mode="cot", seed=0)
            if is_nl
            else load_gsm8k_aug_splits(mode="cot", seed=0)
        )
        stores_by_ds[ds_name] = {}
        for sp_name in ("validation", "test", "train"):
            out_p = cache_dir / surprisal_cache_filename(ds_name, sp_name, max_cot_len, is_nl)
            if out_p.exists():
                print(f"[cache hit] {out_p}", flush=True)
                stores_by_ds[ds_name][sp_name] = SurprisalChunkStore.load(out_p)
            else:
                print(f"[computing] {ds_name}/{sp_name} (n={len(splits[sp_name]):,}, max_cot_len={max_cot_len})...", flush=True)
                m = _get_model()
                recs = compute_causal_token_nlls(
                    m,
                    tok,
                    splits[sp_name],
                    device=device,
                    batch_size=args.batch_size,
                    max_cot_len=max_cot_len,
                    max_q_len=512,
                    is_nl=is_nl,
                    log_every=500,
                )
                st = SurprisalChunkStore.from_records(
                    recs,
                    meta={"dataset": ds_name, "split": sp_name, "max_cot_len": max_cot_len, "is_nl": is_nl, "dtype": str(dtype)},
                )
                st.save(out_p)
                stores_by_ds[ds_name][sp_name] = st
                print(f"[saved] {out_p}", flush=True)

    summary = {"r_min": args.r_min, "r_max": args.r_max, "target_val_latents": args.target_val_latents, "wall_clock_sec": time.perf_counter() - t0}
    if "gsm8k" in stores_by_ds:
        val_st = stores_by_ds["gsm8k"]["validation"]
        val_nlls, val_cuts = [], []
        for i in range(len(val_st)):
            _, n, c = val_st.get_entry_by_index(i)
            val_nlls.append(n)
            val_cuts.append(c)

        tau_step, val_l_step = calibrate_surprisal_tau(
            val_nlls, val_cuts, target_mean_chunks=args.target_val_latents, r_min=args.r_min, r_max=args.r_max, step_aligned=True
        )
        tau_unal, val_l_unal = calibrate_surprisal_tau(
            val_nlls, val_cuts, target_mean_chunks=args.target_val_latents, r_min=args.r_min, r_max=args.r_max, step_aligned=False
        )
        summary["gsm8k"] = {
            "step_aligned_surprisal": {
                "tau": tau_step,
                "val": _eval_split_stats(val_st, tau_step, args.r_min, args.r_max, True),
                "test": _eval_split_stats(stores_by_ds["gsm8k"]["test"], tau_step, args.r_min, args.r_max, True),
            },
            "unaligned_surprisal": {
                "tau": tau_unal,
                "val": _eval_split_stats(val_st, tau_unal, args.r_min, args.r_max, False),
                "test": _eval_split_stats(stores_by_ds["gsm8k"]["test"], tau_unal, args.r_min, args.r_max, False),
            },
        }
        if "gsm8k_nl" in stores_by_ds:
            summary["gsm8k_nl_using_aug_dev_tau"] = {
                "step_aligned_surprisal": {
                    "tau": tau_step,
                    "val": _eval_split_stats(stores_by_ds["gsm8k_nl"]["validation"], tau_step, args.r_min, args.r_max, True),
                    "test": _eval_split_stats(stores_by_ds["gsm8k_nl"]["test"], tau_step, args.r_min, args.r_max, True),
                }
            }

    (cache_dir / "calibration_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
