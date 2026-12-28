#!/usr/bin/env python3
"""Standalone zero-training GSM-Symbolic OOD evaluator (V100 FP16, read-only).

Evaluates non-CODI 10-epoch GSM8K-Aug checkpoints on apple/GSM-Symbolic (main/test.jsonl)
with exact prompt parity to dlm/data/gsm8k_aug.py & dlm/data/ood_math.py and answer
extraction/comparison reusing dlm/eval/gsm8k_metrics.py & dlm/data/ood_math.py.

Writes all outputs strictly under --out-dir (default: outputs/v100_audit_20261226/gsm_symbolic_fp16).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import re
import socket
import subprocess
import sys
import time
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from dlm.data.gsm8k_aug import GSM8KExample, format_prompt
from dlm.data.ood_math import _clean_numeric_answer
from dlm.eval.gsm8k_metrics import (
    _FINAL_HASH_RE,
    extract_final_answer,
    extract_steps,
    nums_equal,
    parse_number,
    safe_eval_expr,
    score_prediction,
)

DEFAULT_DATA_PATH = "outputs/v100_audit_20261226/data_cache/gsm_symbolic/main/test.jsonl"
DEFAULT_OUT_DIR = "outputs/v100_audit_20261226/gsm_symbolic_fp16"
DEFAULT_MODEL = "/mnt/beegfs/bulk/mirror/jsz45/colar/models/llms/Llama-3.2-1B-Instruct"

MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "route_b": {
        "display": "Route B 12/4",
        "family": "route_b",
        "dir_tmpl": "outputs/m3_route_b_10ep_s{s}",
        "id_metrics_file": "metrics_gsm8k.json",
    },
    "colar_ca": {
        "display": "CoLaR+CA 12/4",
        "family": "colar",
        "dir_tmpl": "outputs/m3_colar_ca_b12_4_10ep_s{s}",
        "id_metrics_file": "metrics_gsm8k.json",
    },
    "colar_c5": {
        "display": "CoLaR c=5",
        "family": "colar",
        "dir_tmpl": "outputs/m3_colar7_10ep_s{s}",
        "id_metrics_file": "metrics_gsm8k.json",
    },
    "colar_c4": {
        "display": "CoLaR c=4",
        "family": "colar",
        "dir_tmpl": "outputs/m3_colar7_c4_10ep_s{s}",
        "id_metrics_file": "metrics_gsm8k.json",
    },
    "mtp_c5": {
        "display": "Token-MTP c=5",
        "family": "mtp",
        "dir_tmpl": "outputs/m3_mtp_c5_10ep_s{s}",
        "id_metrics_file": "metrics_gsm8k.json",
    },
    "nocot": {
        "display": "No-CoT SFT",
        "family": "baseline",
        "mode": "no_cot",
        "max_new_tokens": 32,
        "dir_tmpl": "outputs/m3_nocot_10ep_s{s}",
        "id_metrics_file": "metrics.json",
    },
    "cot": {
        "display": "CoT SFT",
        "family": "baseline",
        "mode": "cot",
        "max_new_tokens": 160,
        "dir_tmpl": "outputs/m3_cot_10ep_s{s}",
        "id_metrics_file": "metrics.json",
    },
}


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text)
    tmp.replace(path)


def extract_gsm_symbolic_gold(raw_answer: str) -> str:
    """Extract canonical exact numeric answer after final '####' using dlm extractors."""
    matches = _FINAL_HASH_RE.findall(str(raw_answer))
    if not matches:
        raise ValueError(f"No '#### <num>' found in GSM-Symbolic answer: {raw_answer!r}")
    return _clean_numeric_answer(matches[-1])


def load_gsm_symbolic_examples(path: Path) -> Tuple[List[GSM8KExample], List[Dict[str, Any]]]:
    """Load GSM-Symbolic main/test.jsonl into exact GSM8KExample objects + provenance meta."""
    examples: List[GSM8KExample] = []
    meta_rows: List[Dict[str, Any]] = []
    lines = [ln for ln in path.read_text().splitlines() if ln.strip()]
    for idx, ln in enumerate(lines):
        rec = json.loads(ln)
        question = str(rec["question"]).strip()
        ans = extract_gsm_symbolic_gold(str(rec["answer"]))
        prompt = format_prompt(question)
        # Ensure zero <<...>> or rationale leakage into prompt
        assert "<<" not in prompt and "####" not in prompt, f"Leak in prompt at idx={idx}: {prompt!r}"
        examples.append(
            GSM8KExample(
                question=question,
                steps=[],
                answer=ans,
                prompt=prompt,
                target=f"#### {ans}",
            )
        )
        meta_rows.append(
            {
                "orig_idx": idx,
                "id": rec.get("id"),
                "original_id": rec.get("original_id"),
                "instance": rec.get("instance"),
                "canary": rec.get("canary"),
            }
        )
    return examples, meta_rows


def select_stratified_subset(
    meta_rows: Sequence[Mapping[str, Any]],
    subset_n: int,
    seed: int = 0,
) -> List[int]:
    """Select stratified subset across original_id templates, returning sorted original indices."""
    total = len(meta_rows)
    if subset_n <= 0 or subset_n >= total:
        return list(range(total))
    by_tmpl: Dict[Any, List[int]] = defaultdict(list)
    for m in meta_rows:
        by_tmpl[m.get("original_id")].append(int(m["orig_idx"]))
    tmpl_keys = sorted(by_tmpl.keys(), key=lambda x: str(x))
    n_tmpls = len(tmpl_keys)
    rng = random.Random(seed)
    base_k = subset_n // n_tmpls
    rem = subset_n % n_tmpls
    picked: List[int] = []
    for pos, tk in enumerate(tmpl_keys):
        pool = list(by_tmpl[tk])
        rng.shuffle(pool)
        take = base_k + (1 if pos < rem else 0)
        picked.extend(pool[: min(take, len(pool))])
    picked.sort()
    return picked


def decimal_exact_match(pred_str: Optional[str], gold_str: str) -> bool:
    if pred_str is None:
        return False
    p = _clean_numeric_answer(pred_str)
    g = _clean_numeric_answer(gold_str)
    try:
        return Decimal(p) == Decimal(g)
    except InvalidOperation:
        return p == g


def score_decoded_route_b_trace(decoded_trace: str) -> Dict[str, Any]:
    pred_steps = extract_steps(decoded_trace)
    n_pred = len(pred_steps)
    n_valid = sum(1 for expr, _, val in pred_steps if nums_equal(safe_eval_expr(expr), val))
    return {
        "n_pred_steps": int(n_pred),
        "n_valid_steps": int(n_valid),
        "valid_step_frac": (n_valid / n_pred) if n_pred > 0 else 0.0,
        "is_all_valid": bool(n_pred > 0 and n_valid == n_pred),
        "malformed_step": bool(n_pred == 0),
    }


def _extract_colar_style_answer(raw_text: str) -> str:
    s = raw_text.strip().strip("#").strip()
    if "Answer:" in s:
        s = s.split("Answer:")[-1].strip()
    elif "####" in s:
        s = s.split("####")[-1].strip()
    return s


def _read_id_acc(run_dir: Path, metrics_file: str) -> Optional[float]:
    mp = run_dir / metrics_file
    if not mp.exists():
        return None
    data = json.loads(mp.read_text())
    if "test" in data and isinstance(data["test"], dict) and "answer_accuracy" in data["test"]:
        return float(data["test"]["answer_accuracy"])
    if "answer_accuracy" in data:
        return float(data["answer_accuracy"])
    return None


def _query_env_meta(device) -> Dict[str, Any]:
    import torch

    cap = list(torch.cuda.get_device_capability(device)) if device.type == "cuda" else [0, 0]
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    try:
        gpu_uuid = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,uuid,memory.total", "--format=csv,noheader"],
            text=True,
        ).strip().splitlines()[0]
    except Exception as exc:
        gpu_uuid = f"unavailable:{exc}"
    return {
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
        "hostname": socket.gethostname(),
        "gpu_name": gpu_name,
        "gpu_smi": gpu_uuid,
        "cuda_capability": cap,
        "torch_version": torch.__version__,
    }


def _cleanup(device) -> None:
    import torch

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _check_prompt_lengths(examples: Sequence[GSM8KExample], tokenizer, max_q_len: int) -> Dict[str, Any]:
    lens = [len(tokenizer.encode(ex.question.strip(), add_special_tokens=False)) for ex in examples]
    full_lens = [len(tokenizer.encode(ex.prompt, add_special_tokens=True)) for ex in examples]
    return {
        "max_question_tokens": max(lens) if lens else 0,
        "max_prompt_tokens_with_bos": max(full_lens) if full_lens else 0,
        "max_q_len_cfg": max_q_len,
        "n_question_over_max_q_len": sum(1 for x in lens if x > max_q_len),
    }


def _eval_one_model(
    model_key: str,
    seed: int,
    examples: Sequence[GSM8KExample],
    meta_rows: Sequence[Mapping[str, Any]],
    indices: Sequence[int],
    out_dir: Path,
    model_name: str,
    batch_size: int,
    device,
    dtype,
    data_sha256: str,
) -> Dict[str, Any]:
    import torch
    from peft import PeftModel
    from torch.utils.data import DataLoader
    from transformers import AutoModelForCausalLM, AutoTokenizer

    spec = MODEL_SPECS[model_key]
    run_dir = Path(spec["dir_tmpl"].format(s=seed))
    fam = spec["family"]
    tag = f"{model_key}_s{seed}"
    id_acc = _read_id_acc(run_dir, spec["id_metrics_file"])
    env_meta = _query_env_meta(device)
    print(
        f"[gsm_sym] START {tag} ({spec['display']}) run_dir={run_dir} n={len(examples)} "
        f"bs={batch_size} dtype={dtype} host={env_meta['hostname']} gpu={env_meta['gpu_smi']}",
        flush=True,
    )

    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    rows_out: List[Dict[str, Any]] = []
    latent_counts: List[int] = []
    nonfinite_count = 0
    len_audit: Dict[str, Any] = {}
    dec_totals = {"n_pred_steps": 0, "n_valid_steps": 0, "n_all_valid": 0, "n_malformed": 0}
    extra_note = "V100 FP16 (non-canonical vs. A100 BF16)"
    if model_key == "cot":
        extra_note = "V100 FP16 (non-canonical vs. A100 BF16 1149504)"

    if fam == "baseline":
        ckpt_dir = run_dir / "ckpt_final"
        max_new = int(spec["max_new_tokens"])
        tok = AutoTokenizer.from_pretrained(model_name)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        len_audit = _check_prompt_lengths(examples, tok, max_q_len=768)
        base = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
        model = PeftModel.from_pretrained(base, str(ckpt_dir)).to(device)
        model.eval()
        model.config.use_cache = True
        orig_side = tok.padding_side
        tok.padding_side = "left"
        try:
            for start in range(0, len(examples), batch_size):
                chunk = examples[start : start + batch_size]
                prompts = [ex.prompt for ex in chunk]
                enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=True).to(device)
                p_len = enc["input_ids"].shape[1]
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype, enabled=(device.type == "cuda")):
                    gen_ids = model.generate(
                        **enc,
                        max_new_tokens=max_new,
                        do_sample=False,
                        pad_token_id=tok.pad_token_id,
                        eos_token_id=tok.eos_token_id,
                    )
                for off, (r_ids, ex) in enumerate(zip(gen_ids[:, p_len:], chunk)):
                    i_loc = start + off
                    mr = meta_rows[i_loc]
                    pred_txt = tok.decode(r_ids, skip_special_tokens=True)
                    ext_val = extract_final_answer(pred_txt)
                    if ext_val is not None and not math.isfinite(ext_val):
                        nonfinite_count += 1
                    sc = score_prediction(pred_txt, [], ex.answer, answer_only=True)
                    hash_matches = _FINAL_HASH_RE.findall(pred_txt)
                    ext_str = _clean_numeric_answer(hash_matches[-1]) if hash_matches else (str(ext_val) if ext_val is not None else None)
                    rows_out.append({
                        "orig_idx": mr["orig_idx"],
                        "original_id": mr["original_id"],
                        "instance": mr["instance"],
                        "question": ex.question,
                        "prompt": ex.prompt,
                        "gold": ex.answer,
                        "raw_pred": pred_txt,
                        "extracted": ext_str,
                        "extracted_num": ext_val,
                        "correct": bool(sc.answer_correct),
                        "decimal_exact": decimal_exact_match(ext_str, ex.answer),
                        "empty_gen": (not pred_txt.strip()),
                    })
                if (start + len(chunk)) % (batch_size * 10) == 0 or (start + len(chunk)) == len(examples):
                    done = start + len(chunk)
                    acc = sum(1 for r in rows_out if r["correct"]) / done
                    print(f"[gsm_sym:{tag}] {done}/{len(examples)} acc={acc*100:.2f}% ({time.perf_counter()-t0:.1f}s)", flush=True)
        finally:
            tok.padding_side = orig_side
        del model, base
        _cleanup(device)

    elif fam == "route_b":
        from dlm.train.train_colar_codec_gen import CodecCoLaRDataset
        from dlm.train.train_phase2_colar import collate_qsa
        from scripts.eval_verifier_risk_coverage import load_route_b_model

        model, cfg = load_route_b_model(run_dir, model_name, device=device, dtype=dtype)
        max_lat = int(cfg.get("max_n_latent_forward", 64))
        len_audit = _check_prompt_lengths(examples, model.tokenizer, max_q_len=int(cfg.get("max_q_len", 512)))
        ds = CodecCoLaRDataset(examples)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_qsa)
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
                if z_seq.shape[1] > 0 and not bool(torch.isfinite(z_seq).all().item()):
                    nonfinite_count += int((~torch.isfinite(z_seq)).sum().item())

                dec_strs = [""] * len(pred_strs)
                if z_seq.shape[1] > 0:
                    flat_z, counts = [], []
                    for b, n_b in enumerate(n_lat_list):
                        n_use = min(n_b, z_seq.shape[1])
                        if n_use > 0:
                            flat_z.append(model.codec.unstandardize(z_seq[b, :n_use]))
                        counts.append(n_use)
                    if flat_z:
                        pred_chunks, _ = model.codec.decode_chunk_ids_and_text(
                            torch.cat(flat_z, dim=0), model.codec_tokenizer
                        )
                        off = 0
                        for b, cnt in enumerate(counts):
                            if cnt > 0:
                                ids_b = [tid for ch in pred_chunks[off : off + cnt] for tid in ch]
                                dec_strs[b] = model.codec_tokenizer.decode(ids_b, skip_special_tokens=True)
                                off += cnt

                for ex, p_str, n_b, d_str in zip(batch["example"], pred_strs, n_lat_list, dec_strs):
                    mr = meta_rows[seen]
                    seen += 1
                    latent_counts.append(n_b)
                    ans_ext = _extract_colar_style_answer(p_str)
                    ext_val = parse_number(ans_ext)
                    sc = score_prediction(f"#### {ans_ext}", [], ex.answer, answer_only=True)
                    dinfo = score_decoded_route_b_trace(d_str)
                    dec_totals["n_pred_steps"] += dinfo["n_pred_steps"]
                    dec_totals["n_valid_steps"] += dinfo["n_valid_steps"]
                    dec_totals["n_all_valid"] += int(dinfo["is_all_valid"])
                    dec_totals["n_malformed"] += int(dinfo["malformed_step"])
                    rows_out.append({
                        "orig_idx": mr["orig_idx"],
                        "original_id": mr["original_id"],
                        "instance": mr["instance"],
                        "question": ex.question,
                        "prompt": ex.prompt,
                        "gold": ex.answer,
                        "raw_pred": p_str,
                        "extracted": ans_ext,
                        "extracted_num": ext_val,
                        "correct": bool(sc.answer_correct),
                        "decimal_exact": decimal_exact_match(ans_ext if ans_ext else None, ex.answer),
                        "empty_gen": (not p_str.strip()),
                        "n_latent_forward": n_b,
                        "decoded_trace": d_str,
                        **dinfo,
                    })
                if seen % (batch_size * 10) == 0 or seen == len(examples):
                    acc = sum(1 for r in rows_out if r["correct"]) / seen
                    print(f"[gsm_sym:{tag}] {seen}/{len(examples)} acc={acc*100:.2f}% ({time.perf_counter()-t0:.1f}s)", flush=True)
        del model
        _cleanup(device)

    elif fam == "colar":
        from dlm.train.train_phase2_colar import CoLaRQSADataset, build_colar_model, collate_qsa

        ck = torch.load(run_dir / "colar_final.pt", map_location="cpu", weights_only=False)
        cfg = ck["cfg"]
        mods = [m.strip() for m in str(cfg.get("target_modules", "q_proj,v_proj")).split(",") if m.strip()]
        model = build_colar_model(
            model_name=model_name,
            system=cfg["system"],
            c=int(cfg["c"]),
            c_prime=int(cfg["c_prime"]),
            K=int(cfg["K"]),
            refine_steps=int(cfg["refine_steps"]),
            lora_r=int(cfg.get("lora_r", 128)),
            lora_alpha=int(cfg.get("lora_alpha", 32)),
            base_dtype=dtype,
            device=device,
            gradient_checkpointing=False,
            target_modules=mods,
            identical_tokens=bool(cfg.get("identical_tokens", False)),
            chunk_strategy=cfg.get("chunk_strategy"),
            c_expr=int(cfg.get("c_expr", 12)),
            c_res=int(cfg.get("c_res", 4)),
            max_cot_len=int(cfg.get("max_cot_len", 160)),
        )
        model.load_state_dict(ck["state_dict"], strict=False)
        model.eval()
        max_lat = int(cfg.get("max_n_latent_forward", 64))
        len_audit = _check_prompt_lengths(examples, model.tokenizer, max_q_len=512)
        ds = CoLaRQSADataset(examples)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_qsa)
        seen = 0
        with torch.no_grad():
            for batch in loader:
                gen_out = model.latent_generate(
                    questions=batch["question"],
                    max_n_latent_forward=max_lat,
                    max_new_tokens=24,
                    latent_temperature=0.0,
                    do_sample_answer=False,
                    greedy_eol=True,
                    return_latent_info=True,
                )
                pred_ids, n_lat = gen_out[0], gen_out[1]
                pred_strs = model.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
                n_lat_list = [int(x) for x in n_lat.squeeze(-1).cpu().tolist()]
                for ex, p_str, n_b in zip(batch["example"], pred_strs, n_lat_list):
                    mr = meta_rows[seen]
                    seen += 1
                    latent_counts.append(n_b)
                    ans_ext = _extract_colar_style_answer(p_str)
                    ext_val = parse_number(ans_ext)
                    sc = score_prediction(f"#### {ans_ext}", [], ex.answer, answer_only=True)
                    rows_out.append({
                        "orig_idx": mr["orig_idx"],
                        "original_id": mr["original_id"],
                        "instance": mr["instance"],
                        "question": ex.question,
                        "prompt": ex.prompt,
                        "gold": ex.answer,
                        "raw_pred": p_str,
                        "extracted": ans_ext,
                        "extracted_num": ext_val,
                        "correct": bool(sc.answer_correct),
                        "decimal_exact": decimal_exact_match(ans_ext if ans_ext else None, ex.answer),
                        "empty_gen": (not p_str.strip()),
                        "n_latent_forward": n_b,
                    })
                if seen % (batch_size * 10) == 0 or seen == len(examples):
                    acc = sum(1 for r in rows_out if r["correct"]) / seen
                    print(f"[gsm_sym:{tag}] {seen}/{len(examples)} acc={acc*100:.2f}% ({time.perf_counter()-t0:.1f}s)", flush=True)
        del model
        _cleanup(device)

    elif fam == "mtp":
        from dlm.train.train_phase2_token_mtp import MTPQSADataset, _collate_qsa, build_token_mtp_model

        ck = torch.load(run_dir / "mtp_final.pt", map_location="cpu", weights_only=False)
        cfg = ck["cfg"]
        mods = [m.strip() for m in str(cfg.get("target_modules", "q_proj,v_proj")).split(",") if m.strip()]
        model = build_token_mtp_model(
            model_name=model_name,
            c=int(cfg["c"]),
            mtp_hidden=int(cfg.get("mtp_hidden", 1024)),
            lora_r=int(cfg.get("lora_r", 128)),
            lora_alpha=int(cfg.get("lora_alpha", 32)),
            base_dtype=dtype,
            device=device,
            gradient_checkpointing=False,
            target_modules=mods,
        )
        model.load_state_dict(ck["state_dict"], strict=False)
        model.eval()
        len_audit = _check_prompt_lengths(examples, model.tokenizer, max_q_len=512)
        ds = MTPQSADataset(examples)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=_collate_qsa)
        seen = 0
        with torch.no_grad():
            for batch in loader:
                pred_ids, n_fwd, _ = model.mtp_generate(
                    questions=batch["question"],
                    max_n_mtp_forward=64,
                    max_new_tokens=24,
                    temperature=0.0,
                    do_sample_answer=False,
                )
                pred_strs = model.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
                n_fwd_list = [int(x) for x in n_fwd.squeeze(-1).cpu().tolist()]
                for ex, p_str, n_b in zip(batch["example"], pred_strs, n_fwd_list):
                    mr = meta_rows[seen]
                    seen += 1
                    latent_counts.append(n_b)
                    ans_ext = _extract_colar_style_answer(p_str)
                    ext_val = parse_number(ans_ext)
                    sc = score_prediction(f"#### {ans_ext}", [], ex.answer, answer_only=True)
                    rows_out.append({
                        "orig_idx": mr["orig_idx"],
                        "original_id": mr["original_id"],
                        "instance": mr["instance"],
                        "question": ex.question,
                        "prompt": ex.prompt,
                        "gold": ex.answer,
                        "raw_pred": p_str,
                        "extracted": ans_ext,
                        "extracted_num": ext_val,
                        "correct": bool(sc.answer_correct),
                        "decimal_exact": decimal_exact_match(ans_ext if ans_ext else None, ex.answer),
                        "empty_gen": (not p_str.strip()),
                        "n_latent_forward": n_b,
                    })
                if seen % (batch_size * 10) == 0 or seen == len(examples):
                    acc = sum(1 for r in rows_out if r["correct"]) / seen
                    print(f"[gsm_sym:{tag}] {seen}/{len(examples)} acc={acc*100:.2f}% ({time.perf_counter()-t0:.1f}s)", flush=True)
        del model
        _cleanup(device)
    else:
        raise ValueError(f"Unsupported family: {fam}")

    wall = time.perf_counter() - t0
    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else 0.0
    n_eval = len(rows_out)
    acc = sum(1 for r in rows_out if r["correct"]) / max(1, n_eval)
    dec_acc = sum(1 for r in rows_out if r["decimal_exact"]) / max(1, n_eval)
    empty_rate = sum(1 for r in rows_out if r["empty_gen"]) / max(1, n_eval)
    mean_l = (sum(latent_counts) / len(latent_counts)) if latent_counts else None

    preds_path = out_dir / f"preds_{tag}_n{n_eval}.jsonl"
    atomic_write_text(preds_path, "".join(json.dumps(r) + "\n" for r in rows_out))

    # Per-template accuracy stats
    by_t: Dict[Any, List[int]] = defaultdict(list)
    for r in rows_out:
        by_t[r["original_id"]].append(int(r["correct"]))
    tmpl_accs = [sum(vs) / len(vs) for vs in by_t.values()]

    res: Dict[str, Any] = {
        "model_key": model_key,
        "display": spec["display"],
        "seed": seed,
        "run_dir": str(run_dir),
        "tag_note": extra_note,
        "dataset": "apple/GSM-Symbolic (main/test.jsonl)",
        "data_sha256": data_sha256,
        "n_evaluated": n_eval,
        "n_templates": len(by_t),
        "answer_accuracy": acc,
        "decimal_exact_accuracy": dec_acc,
        "float_vs_decimal_diff_count": sum(1 for r in rows_out if bool(r["correct"]) != bool(r["decimal_exact"])),
        "template_acc_mean": sum(tmpl_accs) / max(1, len(tmpl_accs)),
        "id_gsm8k_aug_acc": id_acc,
        "delta_vs_id_pp": ((acc - id_acc) * 100.0) if id_acc is not None else None,
        "mean_n_latent_forward": mean_l,
        "empty_gen_rate": empty_rate,
        "nonfinite_count": nonfinite_count,
        "prompt_length_audit": len_audit,
        "wall_clock_sec": wall,
        "ms_per_sample": (wall / max(1, n_eval)) * 1000.0,
        "peak_vram_mb": peak_vram_mb,
        "dtype": str(dtype),
        "preds_path": str(preds_path),
        **env_meta,
    }
    if fam == "route_b":
        res["route_b_decoded"] = {
            "valid_step_rate": dec_totals["n_valid_steps"] / max(1, dec_totals["n_pred_steps"]),
            "prob_all_steps": dec_totals["n_all_valid"] / max(1, n_eval),
            "malformed_step_rate": dec_totals["n_malformed"] / max(1, n_eval),
            "n_pred_steps": dec_totals["n_pred_steps"],
            "n_valid_steps": dec_totals["n_valid_steps"],
            "n_all_valid": dec_totals["n_all_valid"],
            "n_malformed": dec_totals["n_malformed"],
        }
    atomic_write_text(out_dir / f"summary_{tag}_n{n_eval}.json", json.dumps(res, indent=2))
    print(
        f"[gsm_sym] DONE {tag}: acc={acc*100:.2f}% (dec={dec_acc*100:.2f}%, ID={id_acc*100:.2f}% if id else 'n/a', "
        f"wall={wall:.1f}s, vram={peak_vram_mb:.1f}MB, empty={empty_rate*100:.2f}%)"
        if id_acc is not None
        else f"[gsm_sym] DONE {tag}: acc={acc*100:.2f}% wall={wall:.1f}s",
        flush=True,
    )
    return res


def main() -> None:
    import torch

    p = argparse.ArgumentParser(description="Zero-training GSM-Symbolic V100 FP16 evaluator")
    p.add_argument("--data-path", default=DEFAULT_DATA_PATH)
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    p.add_argument("--model-name", default=DEFAULT_MODEL)
    p.add_argument("--models", nargs="+", choices=list(MODEL_SPECS.keys()), default=list(MODEL_SPECS.keys()))
    p.add_argument("--seeds", nargs="+", type=int, choices=[0, 1, 2], default=[0])
    p.add_argument("--subset-n", type=int, default=0, help="0 = full n=5000; >0 = stratified subset")
    p.add_argument("--subset-seed", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=32)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_path = Path(args.data_path)
    if not data_path.exists():
        raise FileNotFoundError(f"GSM-Symbolic data not found at {data_path}")
    data_sha = hashlib.sha256(data_path.read_bytes()).hexdigest()

    all_exs, all_meta = load_gsm_symbolic_examples(data_path)
    indices = select_stratified_subset(all_meta, args.subset_n, seed=args.subset_seed)
    exs = [all_exs[i] for i in indices]
    meta_rows = [all_meta[i] for i in indices]

    if args.subset_n > 0 and args.subset_n < len(all_exs):
        idx_path = out_dir / f"subset_indices_n{len(indices)}_s{args.subset_seed}.json"
        atomic_write_text(
            idx_path,
            json.dumps(
                {
                    "subset_n_requested": args.subset_n,
                    "subset_n_actual": len(indices),
                    "subset_seed": args.subset_seed,
                    "data_sha256": data_sha,
                    "indices": indices,
                },
                indent=2,
            ),
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA GPU required for V100 FP16 GSM-Symbolic eval")
    dtype = torch.float16
    print(f"[gsm_sym] Namespace={args}", flush=True)
    print(f"[gsm_sym] loaded={len(all_exs)} eval_n={len(exs)} sha256={data_sha} dtype={dtype}", flush=True)

    results: List[Dict[str, Any]] = []
    for seed in args.seeds:
        for mk in args.models:
            res = _eval_one_model(
                mk,
                seed,
                exs,
                meta_rows,
                indices,
                out_dir,
                args.model_name,
                args.batch_size,
                device,
                dtype,
                data_sha,
            )
            results.append(res)

    agg_path = out_dir / f"gsm_symbolic_summary_n{len(exs)}_s{''.join(str(s) for s in args.seeds)}.json"
    atomic_write_text(
        agg_path,
        json.dumps(
            {
                "namespace": vars(args),
                "data_sha256": data_sha,
                "n_total_file": len(all_exs),
                "n_evaluated": len(exs),
                "results": results,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
            indent=2,
        ),
    )
    print(f"[gsm_sym] Wrote summary to {agg_path}", flush=True)


if __name__ == "__main__":
    main()
