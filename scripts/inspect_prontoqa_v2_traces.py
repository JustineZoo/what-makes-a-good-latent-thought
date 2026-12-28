#!/usr/bin/env python3
"""Standalone read-only live trace audit for clean ProntoQA-NL v2 Route B (s0, V100 FP16).

Verifies data/prontoqa/prontoqa_test.json SHA-256 matches clean disjoint v2, confirms
INVALID_TILED_20261204 is not referenced, runs greedy rollout + Stage-1 chunk decoding,
and writes verbatim paired-sentence span traces strictly to outputs/v100_audit_20261226/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import socket
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

from dlm.data.chunking import build_codec_chunks
from dlm.data.prontoqa_nl import load_prontoqa_nl_split
from dlm.eval.gsm8k_metrics import compute_step_decodability, score_prediction

EXPECTED_TEST_SHA256 = "2149b87262bb73448ec0e59d7781b2fa29bf4021f6b800f9b2be1c5c5eaf27ad"
DEFAULT_RUN_DIR = "outputs/m3_prontoqa_v2_rb_gen_15ep_s0"
DEFAULT_TEST_PATH = "data/prontoqa/prontoqa_test.json"
DEFAULT_OUT_PREFIX = "outputs/v100_audit_20261226/prontoqa_v2_rb_traces"
DEFAULT_MODEL = "/mnt/beegfs/bulk/mirror/jsz45/colar/models/llms/Llama-3.2-1B-Instruct"


def verify_clean_v2_provenance(test_path: Path, cfg: Mapping[str, Any]) -> Dict[str, Any]:
    sha = hashlib.sha256(test_path.read_bytes()).hexdigest()
    if sha != EXPECTED_TEST_SHA256:
        raise RuntimeError(f"ProntoQA test SHA-256 mismatch: got {sha}, expected {EXPECTED_TEST_SHA256}")
    bad_refs = [f"{k}={v}" for k, v in cfg.items() if "INVALID_TILED" in str(v)]
    if bad_refs:
        raise RuntimeError(f"Checkpoint cfg references invalid tiled ProntoQA: {bad_refs}")
    return {"test_path": str(test_path), "sha256": sha, "sha256_match_clean_v2": True, "invalid_tiled_refs": bad_refs}


def classify_logic_chunk_slot(chunk_text: str, tok_len: int) -> str:
    s = chunk_text.strip()
    has_period = s.endswith(".")
    word_count = len(s.split())
    if word_count <= 2 and has_period and tok_len <= 4:
        return "R4_concl"
    if tok_len <= 12 and ("is " in s.lower() or "are " in s.lower()):
        return "R12_fact_rule"
    return "other"


def _extract_colar_ans(raw_text: str) -> str:
    s = raw_text.strip().strip("#").strip()
    if "Answer:" in s:
        s = s.split("Answer:")[-1].strip()
    elif "####" in s:
        s = s.split("####")[-1].strip()
    return s


def format_trace_report(payload: Mapping[str, Any], records: Sequence[Mapping[str, Any]]) -> str:
    lines: List[str] = [
        "=" * 100,
        " ProntoQA-NL v2 Route B (15ep s0) Live Decoded Trace Audit (V100 FP16)",
        "=" * 100,
        f"JobID={payload['slurm_job_id']} | Node={payload['hostname']} | GPU={payload['gpu_smi']} | dtype={payload['dtype']}",
        f"SHA-256={payload['provenance']['sha256']} (clean_v2={payload['provenance']['sha256_match_clean_v2']})",
        f"n_eval={payload['n_evaluated']} | E2E={payload['answer_accuracy']*100:.2f}% | ProbAllSteps={payload['prob_all_steps']*100:.2f}% "
        f"| ValidStep={payload['valid_step_rate']*100:.2f}% | #L={payload['mean_n_latent_forward']:.2f} | wall={payload['wall_clock_sec']:.1f}s",
        f"pred_dist={payload['pred_distribution']} | gold_dist={payload['gold_distribution']} | hit_max_lat={payload['n_hit_max_latent_cap']} | sep_emitted_check={payload['sep_stopped_count']}/{payload['n_evaluated']}",
        "",
    ]
    for r in records:
        lines.append("-" * 100)
        lines.append(
            f"[{r['pick_reason']}] idx={r['idx']} | gold={r['gold']} | extracted={r['extracted']} | correct={r['correct']} "
            f"| #L={r['n_latent_forward']} | hit_cap={r['hit_max_latent_cap']} | all_steps_full={r['all_steps_full_match']}"
        )
        lines.append(f"  PROMPT: {r['prompt']!r}")
        lines.append(f"  GOLD_STEPS ({len(r['gold_steps'])}):")
        for si, st in enumerate(r["gold_steps"], 1):
            lines.append(f"    G{si}: {st!r}")
        lines.append(f"  STAGE1_DECODED_CHUNKS ({len(r['chunks'])}):")
        for ch in r["chunks"]:
            lines.append(
                f"    t={ch['t']:2d} len={ch['tok_len']:2d} slot={ch['slot']:<13s} "
                f"gold_len={ch['gold_tok_len']!s:>4s} text={ch['text']!r}"
            )
        lines.append(f"  STAGE2_RAW_PRED: {r['raw_pred']!r} (stopped_by_sep={r['stopped_by_sep']}, max_lat={r['max_n_latent_forward']})")
        lines.append(f"  DECODED_FULL_TRACE: {r['decoded_trace']!r}")
    return "\n".join(lines) + "\n"


def main() -> None:
    import torch
    from torch.utils.data import DataLoader
    from dlm.train.train_colar_codec_gen import CodecCoLaRDataset
    from dlm.train.train_phase2_colar import collate_qsa
    from scripts.eval_verifier_risk_coverage import load_route_b_model

    p = argparse.ArgumentParser(description="Live decoded trace audit for clean ProntoQA-NL v2 Route B s0")
    p.add_argument("--run-dir", default=DEFAULT_RUN_DIR)
    p.add_argument("--test-path", default=DEFAULT_TEST_PATH)
    p.add_argument("--model-name", default=DEFAULT_MODEL)
    p.add_argument("--out-prefix", default=DEFAULT_OUT_PREFIX)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    run_dir = Path(args.run_dir)
    test_path = Path(args.test_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA GPU required")
    dtype = torch.float16
    try:
        gpu_smi = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,uuid,memory.total", "--format=csv,noheader"],
            text=True,
        ).strip().splitlines()[0]
    except Exception as exc:
        gpu_smi = f"unavailable:{exc}"

    print(f"[pq2_trace] Namespace={args}", flush=True)
    model, cfg = load_route_b_model(run_dir, args.model_name, device=device, dtype=dtype)
    prov = verify_clean_v2_provenance(test_path, cfg)
    exs = load_prontoqa_nl_split("test", local_path=str(test_path))
    max_lat = int(cfg.get("max_n_latent_forward", 64))

    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    ds = CodecCoLaRDataset(exs)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_qsa)

    all_rows: List[Dict[str, Any]] = []
    seen = 0
    with torch.no_grad():
        for batch in loader:
            pred_ids, n_lat, z_seq, _ = model.latent_generate(
                questions=batch["question"],
                max_n_latent_forward=max_lat,
                max_new_tokens=24,
                latent_temperature=0.0,
                do_sample_answer=False,
                greedy_eol=True,
                return_latent_info=True,
            )
            pred_strs = model.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
            n_lat_list = [int(x) for x in n_lat.squeeze(-1).cpu().tolist()]

            flat_z, counts = [], []
            for b, n_b in enumerate(n_lat_list):
                n_use = min(n_b, z_seq.shape[1])
                if n_use > 0:
                    flat_z.append(model.codec.unstandardize(z_seq[b, :n_use]))
                counts.append(n_use)
            pred_chunks_flat, _ = model.codec.decode_chunk_ids_and_text(
                torch.cat(flat_z, dim=0), model.codec_tokenizer
            ) if flat_z else ([], [])

            off = 0
            for ex, p_str, n_b, cnt in zip(batch["example"], pred_strs, n_lat_list, counts):
                idx = seen
                seen += 1
                p_chunks = pred_chunks_flat[off : off + cnt] if cnt > 0 else []
                off += cnt
                gold_chunks = build_codec_chunks(
                    list(ex.steps),
                    model.codec_tokenizer,
                    strategy=getattr(model.codec.cfg, "chunk_strategy", "compute_aware"),
                    R=int(model.codec.cfg.R),
                    c_expr=int(getattr(model.codec.cfg, "c_expr", 12)),
                    c_res=int(getattr(model.codec.cfg, "c_res", 4)),
                    max_cot_len=int(model.codec.cfg.max_cot_len),
                )
                chunk_info = []
                for t_i, ids_t in enumerate(p_chunks):
                    txt_t = model.codec_tokenizer.decode(ids_t, skip_special_tokens=True)
                    chunk_info.append({
                        "t": t_i + 1,
                        "tok_len": len(ids_t),
                        "gold_tok_len": len(gold_chunks[t_i]) if t_i < len(gold_chunks) else None,
                        "slot": classify_logic_chunk_slot(txt_t, len(ids_t)),
                        "text": txt_t,
                    })
                flat_ids = [tid for ch in p_chunks for tid in ch]
                dec_trace = model.codec_tokenizer.decode(flat_ids, skip_special_tokens=True)
                ans_ext = _extract_colar_ans(p_str)
                sc = score_prediction(f"#### {ans_ext}", ex.steps, ex.answer, answer_only=True)
                dec = compute_step_decodability(dec_trace, ex.steps)
                # Note: latent_generate does not return eol_tok_id; n_b < max_lat guarantees '###' fired,
                # whereas n_b == max_lat is ambiguous (could have hit '###' on the final step or hit the cap).
                stopped_by_sep = True if n_b < max_lat else None
                all_rows.append({
                    "idx": idx,
                    "prompt": ex.prompt,
                    "gold": ex.answer,
                    "gold_steps": list(ex.steps),
                    "raw_pred": p_str,
                    "extracted": ans_ext,
                    "correct": bool(sc.answer_correct),
                    "n_latent_forward": n_b,
                    "max_n_latent_forward": max_lat,
                    "hit_max_latent_cap": bool(n_b >= max_lat),
                    "stopped_by_sep": stopped_by_sep,
                    "n_gold_chunks": len(gold_chunks),
                    "chunks": chunk_info,
                    "decoded_trace": dec_trace,
                    "n_gold_steps": int(dec["n_gold_steps"]),
                    "n_pred_steps": int(dec["n_pred_steps"]),
                    "value_matches": int(dec["value_matches"]),
                    "full_step_matches": int(dec["full_step_matches"]),
                    "valid_pred_steps": int(dec["valid_pred_steps"]),
                    "all_steps_value_match": bool(dec["all_steps_value_match"]),
                    "all_steps_full_match": bool(dec["all_steps_full_match"]),
                })
            if seen % 160 == 0 or seen == len(exs):
                print(f"[pq2_trace] {seen}/{len(exs)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    wall = time.perf_counter() - t0
    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
    n_eval = len(all_rows)
    tot_pred = sum(r["n_pred_steps"] for r in all_rows)
    tot_valid = sum(r["valid_pred_steps"] for r in all_rows)
    tot_gold = sum(r["n_gold_steps"] for r in all_rows)
    tot_val_m = sum(r["value_matches"] for r in all_rows)
    tot_full_m = sum(r["full_step_matches"] for r in all_rows)

    # Pick first 10 + 5 random seeded + ALL incorrect + up to 5 non-ProbAllSteps (non-full)
    rng = random.Random(args.seed)
    rem_pool = [i for i in range(10, n_eval)]
    rand5 = sorted(rng.sample(rem_pool, min(5, len(rem_pool))))
    picked_map: Dict[int, str] = {}
    for i in range(min(10, n_eval)):
        picked_map[i] = "first10"
    for i in rand5:
        picked_map.setdefault(i, "random5_seed0")
    for r in all_rows:
        if not r["correct"]:
            picked_map[r["idx"]] = "INCORRECT"
    non_prob_full = [r["idx"] for r in all_rows if not r["all_steps_full_match"] and r["idx"] not in picked_map]
    for i in non_prob_full[:5]:
        picked_map[i] = "non_prob_full_match"
    selected = [{**all_rows[i], "pick_reason": picked_map[i]} for i in sorted(picked_map.keys())]

    # Check odd/even slot alignment stats across ALL examples
    odd_slots = Counter(ch["slot"] for r in all_rows for ch in r["chunks"] if ch["t"] % 2 == 1)
    even_slots = Counter(ch["slot"] for r in all_rows for ch in r["chunks"] if ch["t"] % 2 == 0)
    odd_len_le12 = sum(1 for r in all_rows for ch in r["chunks"] if ch["t"] % 2 == 1 and ch["tok_len"] <= 12)
    even_len_le4 = sum(1 for r in all_rows for ch in r["chunks"] if ch["t"] % 2 == 0 and ch["tok_len"] <= 4)
    n_odd = sum(1 for r in all_rows for ch in r["chunks"] if ch["t"] % 2 == 1)
    n_even = sum(1 for r in all_rows for ch in r["chunks"] if ch["t"] % 2 == 0)

    payload: Dict[str, Any] = {
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
        "hostname": socket.gethostname(),
        "gpu_smi": gpu_smi,
        "dtype": str(dtype),
        "run_dir": str(run_dir),
        "provenance": prov,
        "n_evaluated": n_eval,
        "answer_accuracy": sum(1 for r in all_rows if r["correct"]) / max(1, n_eval),
        "prob_all_steps": sum(1 for r in all_rows if r["all_steps_full_match"]) / max(1, n_eval),
        "prob_all_value_match": sum(1 for r in all_rows if r["all_steps_value_match"]) / max(1, n_eval),
        "step_value_decodability": tot_val_m / max(1, tot_gold),
        "step_full_decodability": tot_full_m / max(1, tot_gold),
        "valid_step_rate": tot_valid / max(1, tot_pred),
        "mean_n_latent_forward": sum(r["n_latent_forward"] for r in all_rows) / max(1, n_eval),
        "mean_n_gold_chunks": sum(r["n_gold_chunks"] for r in all_rows) / max(1, n_eval),
        "pred_distribution": dict(Counter(r["extracted"] for r in all_rows)),
        "gold_distribution": dict(Counter(r["gold"] for r in all_rows)),
        "n_incorrect": sum(1 for r in all_rows if not r["correct"]),
        "n_non_prob_full_match": sum(1 for r in all_rows if not r["all_steps_full_match"]),
        "n_hit_max_latent_cap": sum(1 for r in all_rows if r["hit_max_latent_cap"]),
        "sep_stopped_count": sum(1 for r in all_rows if r["stopped_by_sep"] is True),
        "sep_stopped_ambiguous_at_cap_count": sum(1 for r in all_rows if r["stopped_by_sep"] is None),
        "slot_stats": {
            "odd_slots": dict(odd_slots),
            "even_slots": dict(even_slots),
            "odd_tok_len_le12_rate": odd_len_le12 / max(1, n_odd),
            "even_tok_len_le4_rate": even_len_le4 / max(1, n_even),
            "n_odd_chunks": n_odd,
            "n_even_chunks": n_even,
        },
        "wall_clock_sec": wall,
        "peak_vram_mb": peak_vram_mb,
        "selected_indices": [r["idx"] for r in selected],
        "selected_traces": selected,
    }

    txt_report = format_trace_report(payload, selected)
    Path(f"{out_prefix}.json").write_text(json.dumps(payload, indent=2))
    Path(f"{out_prefix}.txt").write_text(txt_report)
    print(txt_report, flush=True)
    print(f"[pq2_trace] Saved {out_prefix}.json and {out_prefix}.txt", flush=True)


if __name__ == "__main__":
    main()
