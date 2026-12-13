"""Reuse precomputed base-LM causal NLLs to calibrate and build outputs/surprisal_cache_tail/."""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Dict, List

from transformers import AutoTokenizer

from dlm.data.gsm8k_aug import load_gsm8k_aug_splits, load_gsm8k_nl_splits
from dlm.data.surprisal_chunking import (
    SurprisalChunkStore,
    calibrate_tail_surprisal_taus,
    segment_by_tail_surprisal,
    surprisal_cache_filename,
)


def _eval_tail_split_stats(
    store: SurprisalChunkStore,
    tokenizer,
    tau_tail: float,
    tau_setup: float,
    r_min: int,
    r_tail_max: int,
    r_setup_max: int,
) -> Dict[str, object]:
    n_ex = len(store)
    n_chunks = 0
    crossings = 0
    lens: List[int] = []
    for i in range(n_ex):
        c_ids, nlls, step_cuts = store.get_entry_by_index(i)
        vc = store.get_atomic_cuts_by_index(i, c_ids, tokenizer)
        spans = segment_by_tail_surprisal(
            nlls,
            tau_tail=tau_tail,
            tau_setup=tau_setup,
            r_min=r_min,
            r_tail_max=r_tail_max,
            r_setup_max=r_setup_max,
            step_end_cuts=step_cuts,
            valid_cuts=vc,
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
    p = argparse.ArgumentParser(description="Prepare standalone tail_surprisal cache & calibrate tau_tail/tau_setup")
    p.add_argument("--model-name", default="/mnt/beegfs/bulk/mirror/jsz45/colar/models/llms/Llama-3.2-1B-Instruct")
    p.add_argument("--src-cache-dir", default="outputs/surprisal_cache")
    p.add_argument("--dst-cache-dir", default="outputs/surprisal_cache_tail")
    p.add_argument("--r-min", type=int, default=2)
    p.add_argument("--r-tail-max", type=int, default=6)
    p.add_argument("--r-setup-max", type=int, default=12)
    p.add_argument("--target-val-latents", type=float, default=6.312)
    p.add_argument("--setup-target-delta", type=float, default=0.03)
    p.add_argument("--gsm8k-nl-dir", default=None)
    p.add_argument("--print-examples", action="store_true")
    args = p.parse_args()

    t0 = time.perf_counter()
    src_dir = Path(args.src_cache_dir)
    dst_dir = Path(args.dst_cache_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    stores_by_ds: Dict[str, Dict[str, SurprisalChunkStore]] = {}
    for ds_name, is_nl, max_cot_len in (("gsm8k", False, 160), ("gsm8k_nl", True, 512)):
        stores_by_ds[ds_name] = {}
        for sp_name in ("validation", "test", "train"):
            fname = surprisal_cache_filename(ds_name, sp_name, max_cot_len, is_nl)
            src_p = src_dir / fname
            dst_p = dst_dir / fname
            if not dst_p.exists():
                if not src_p.exists():
                    raise FileNotFoundError(f"Source NLL cache missing: {src_p}")
                shutil.copy2(src_p, dst_p)
                print(f"[copied NLL cache] {src_p} -> {dst_p}", flush=True)
            else:
                print(f"[cache hit] {dst_p}", flush=True)
            if sp_name in ("validation", "test"):
                stores_by_ds[ds_name][sp_name] = SurprisalChunkStore.load(dst_p)

    val_st = stores_by_ds["gsm8k"]["validation"]
    val_entries = [val_st.get_entry_by_index(i) for i in range(len(val_st))]
    tau_tail, tau_setup, ach_val_l = calibrate_tail_surprisal_taus(
        val_entries,
        tokenizer=tok,
        target_mean_chunks=args.target_val_latents,
        r_min=args.r_min,
        r_tail_max=args.r_tail_max,
        r_setup_max=args.r_setup_max,
        setup_target_delta=args.setup_target_delta,
    )

    summary = {
        "r_min": args.r_min,
        "r_tail_max": args.r_tail_max,
        "r_setup_max": args.r_setup_max,
        "target_val_latents": args.target_val_latents,
        "setup_target_delta": args.setup_target_delta,
        "wall_clock_sec": time.perf_counter() - t0,
        "gsm8k": {
            "tail_surprisal": {
                "tau": tau_tail,
                "tau_tail": tau_tail,
                "tau_setup": tau_setup,
                "val": _eval_tail_split_stats(
                    val_st, tok, tau_tail, tau_setup, args.r_min, args.r_tail_max, args.r_setup_max
                ),
                "test": _eval_tail_split_stats(
                    stores_by_ds["gsm8k"]["test"], tok, tau_tail, tau_setup, args.r_min, args.r_tail_max, args.r_setup_max
                ),
            }
        },
        "gsm8k_nl_using_aug_dev_tau": {
            "tail_surprisal": {
                "tau": tau_tail,
                "tau_tail": tau_tail,
                "tau_setup": tau_setup,
                "val": _eval_tail_split_stats(
                    stores_by_ds["gsm8k_nl"]["validation"], tok, tau_tail, tau_setup, args.r_min, args.r_tail_max, args.r_setup_max
                ),
                "test": _eval_tail_split_stats(
                    stores_by_ds["gsm8k_nl"]["test"], tok, tau_tail, tau_setup, args.r_min, args.r_tail_max, args.r_setup_max
                ),
            }
        },
    }
    cal_p = dst_dir / "calibration_summary.json"
    cal_p.write_text(json.dumps(summary, indent=2))
    print(f"[saved calibration] {cal_p} | tau_tail={tau_tail:.6f}, tau_setup={tau_setup:.6f}, val_#L={ach_val_l:.3f}")
    print(json.dumps(summary, indent=2), flush=True)

    if args.print_examples:
        aug_val = load_gsm8k_aug_splits(mode="cot", seed=0)["validation"]
        nl_val = load_gsm8k_nl_splits(local_dir=args.gsm8k_nl_dir, mode="cot", seed=0)["validation"]
        print("\n=== CPU Dry-Run: GSM8K-Aug Validation Examples 0..2 ===")
        for i in range(3):
            ex = aug_val[i]
            _, _, chunks, step_cuts, _ = val_st.get_spans_and_chunks(
                ex.prompt,
                ex.steps,
                strategy="tail_surprisal",
                tau=tau_tail,
                r_min=args.r_min,
                r_max=args.r_setup_max,
                is_nl=False,
                tokenizer=tok,
                tau_setup=tau_setup,
                r_tail_max=args.r_tail_max,
            )
            print(f"Aug Ex {i} (#L={len(chunks)}): {[tok.decode(c) for c in chunks]}")

        nl_val_st = stores_by_ds["gsm8k_nl"]["validation"]
        print("\n=== CPU Dry-Run: GSM8K-Aug-NL Validation Examples 0..2 ===")
        for i in range(3):
            ex = nl_val[i]
            _, _, chunks, step_cuts, _ = nl_val_st.get_spans_and_chunks(
                ex.prompt,
                ex.steps,
                strategy="tail_surprisal",
                tau=tau_tail,
                r_min=args.r_min,
                r_max=args.r_setup_max,
                is_nl=True,
                tokenizer=tok,
                tau_setup=tau_setup,
                r_tail_max=args.r_tail_max,
            )
            print(f"NL  Ex {i} (#L={len(chunks)}): {[tok.decode(c) for c in chunks]}")


if __name__ == "__main__":
    main()
