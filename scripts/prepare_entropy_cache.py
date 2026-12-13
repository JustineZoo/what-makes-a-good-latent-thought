"""Track 4 Precompute: Compute frozen Llama-3.2-1B-Instruct causal Shannon entropies & calibrate theta_H."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict

import torch

from dlm.data.gsm8k_aug import load_gsm8k_aug_splits, load_gsm8k_nl_splits
from dlm.data.surprisal_chunking import SurprisalChunkStore, surprisal_cache_filename
from dlm.models.entropy_hybrid import (
    calibrate_entropy_threshold,
    compute_causal_token_entropies,
    segment_entropy_hybrid,
)


def _eval_entropy_split(store: SurprisalChunkStore, tokenizer, theta_h: float, r_max: int) -> Dict[str, object]:
    n_ex = len(store)
    n_lat, n_disc, crossings = 0, 0, 0
    lat_lens = []
    for i in range(n_ex):
        c_ids, ents, sc = store.get_entry_by_index(i)
        vc = store.get_atomic_cuts_by_index(i, c_ids, tokenizer)
        items = segment_entropy_hybrid(ents, c_ids, theta_h=theta_h, r_max=r_max, step_end_cuts=sc, valid_cuts=vc)
        tok_pos = 0
        for kind, toks in items:
            if kind == "latent":
                n_lat += 1
                lat_lens.append(len(toks))
                if any(tok_pos < c < tok_pos + len(toks) for c in sc):
                    crossings += 1
            else:
                n_disc += len(toks)
            tok_pos += len(toks)
    return {
        "n_examples": n_ex,
        "mean_num_latents": n_lat / max(1, n_ex),
        "mean_discrete_tokens": n_disc / max(1, n_ex),
        "mean_latent_chunk_len": (sum(lat_lens) / len(lat_lens)) if lat_lens else 0.0,
        "max_latent_chunk_len": max(lat_lens) if lat_lens else 0,
        "step_crossing_rate": crossings / max(1, n_lat),
    }


def main():
    p = argparse.ArgumentParser(description="Precompute causal token entropies and calibrate theta_H on dev splits")
    p.add_argument("--model-name", default="/mnt/beegfs/bulk/mirror/jsz45/colar/models/llms/Llama-3.2-1B-Instruct")
    p.add_argument("--cache-dir", default="outputs/entropy_cache")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--r-max", type=int, default=12)
    p.add_argument("--target-aug-latents", type=float, default=6.5)
    p.add_argument("--target-nl-latents", type=float, default=7.75)
    p.add_argument("--datasets", nargs="+", default=["gsm8k", "gsm8k_nl"], choices=["gsm8k", "gsm8k_nl"])
    p.add_argument("--gsm8k-nl-dir", default=None)
    args = p.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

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
    stores_by_ds: Dict[str, Dict[str, SurprisalChunkStore]] = {}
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
                print(f"[computing entropy] {ds_name}/{sp_name} (n={len(splits[sp_name]):,}, max_cot_len={max_cot_len})...", flush=True)
                m = _get_model()
                recs = compute_causal_token_entropies(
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
                    meta={"dataset": ds_name, "split": sp_name, "max_cot_len": max_cot_len, "is_nl": is_nl, "metric": "shannon_entropy"},
                )
                st.save(out_p)
                stores_by_ds[ds_name][sp_name] = st
                print(f"[saved] {out_p}", flush=True)

    summary: Dict[str, object] = {"r_max": args.r_max, "wall_clock_sec": time.perf_counter() - t0}
    for ds_name, target_l in (("gsm8k", args.target_aug_latents), ("gsm8k_nl", args.target_nl_latents)):
        if ds_name not in stores_by_ds:
            continue
        val_st = stores_by_ds[ds_name]["validation"]
        val_entries = [val_st.get_entry_by_index(i) for i in range(len(val_st))]
        th, ach_l, ach_d, peak_l = calibrate_entropy_threshold(
            val_entries, tokenizer=tok, target_mean_latents=target_l, r_max=args.r_max
        )
        summary[ds_name] = {
            "theta_h": th,
            "target_val_latents": target_l,
            "peak_val_latents": peak_l,
            "val": _eval_entropy_split(val_st, tok, th, args.r_max),
            "test": _eval_entropy_split(stores_by_ds[ds_name]["test"], tok, th, args.r_max),
        }
        print(
            f"[entropy cal] {ds_name}: theta_h={th:.4f} | val_#L={ach_l:.3f} (peak={peak_l:.3f}) | val_disc={ach_d:.2f}",
            flush=True,
        )

    (cache_dir / "calibration_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
