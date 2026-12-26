#!/usr/bin/env python3
"""Standalone read-only residual rescores & ProntoQA-NL v2 proof dump (2026-12-25).

Runs strictly on A100 BF16 and writes exclusively under --out-dir
(default: outputs/audit_rescores_20261225/). Never modifies checkpoints, dlm/,
outputs/m3_*/, or outputs/cot_rescore_fixed_regex/.

Phases (priority-ordered with atomic incremental summary writes):
  1. M3 No-CoT SFT s0..s2 fixed-regex ID rescore (GSM8K-Aug val n=500, test n=1,319,
     max_new_tokens=32) + GSM-Hard (n=1,319) in one load per seed.
  2. Remaining 18 required non-CODI M3 math checkpoints on GSM-Hard (n=1,319):
     m3_cot_10ep, m3_route_b_10ep, m3_colar_ca_b12_4_10ep, m3_colar7_c4_10ep,
     m3_colar7_10ep, m3_mtp_c5_10ep (s0..s2 each).
  3. 5 live decoded clean ProntoQA-NL v2 Route B proofs
     (outputs/m3_prontoqa_v2_rb_gen_15ep_s0 on data/prontoqa/prontoqa_test.json[:5]).
  4. Non-CODI Track A / M1 / M2 checkpoints from results_log.md Tables 4, 5, and 6
     tagged [PENDING: exact-Decimal rescore] (legacy CODI skipped explicitly).
"""
from __future__ import annotations

import argparse
from decimal import Decimal, InvalidOperation
import gc
import json
import math
import os
import socket
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
from torch.utils.data import DataLoader

from dlm.data.chunking import build_codec_chunks
from dlm.data.gsm8k_aug import load_gsm8k_aug_splits
from dlm.data.ood_math import load_ood_math_split
from dlm.data.prontoqa_nl import load_prontoqa_nl_split
from dlm.eval.gsm8k_metrics import (
    _FINAL_HASH_RE,
    compute_step_decodability,
    extract_final_answer,
    score_prediction,
    summarize_decodability,
    summarize_results,
)
from dlm.models.codec_colar_gen import CodecTargetCoLaR
from dlm.models.peak_dual_codec import PeakDualCodecTargetCoLaR, load_frozen_peak_dual_codec
from dlm.models.phase2_colar import get_position_ids_from_attention_mask
from dlm.train.train_colar_codec_gen import CodecCoLaRDataset, load_frozen_codec
from dlm.train.train_llm_baseline import evaluate_split
from dlm.train.train_phase2_colar import build_colar_model, collate_qsa, extract_colar_pred_answer
from dlm.train.train_phase2_token_mtp import _extract_answer_str, build_token_mtp_model
from scripts.eval_verifier_risk_coverage import load_route_b_model

DEFAULT_MODEL = "/mnt/beegfs/bulk/mirror/jsz45/colar/models/llms/Llama-3.2-1B-Instruct"
DEFAULT_OUT_DIR = "outputs/audit_rescores_20261225"


@dataclass(frozen=True)
class RunSpec:
    name: str
    family: str  # baseline_cot | baseline_nocot | codec_gen | peak_dual_gen | colar | mtp
    group: str   # m3_required | table4_track_a | table5_m1 | table6_m2
    note: str = ""


M3_NOCOT_SPECS: Tuple[RunSpec, ...] = tuple(
    RunSpec(f"m3_nocot_10ep_s{s}", "baseline_nocot", "m3_required") for s in (0, 1, 2)
)

M3_OTHER_SPECS: Tuple[RunSpec, ...] = (
    *(RunSpec(f"m3_cot_10ep_s{s}", "baseline_cot", "m3_required") for s in (0, 1, 2)),
    *(RunSpec(f"m3_route_b_10ep_s{s}", "codec_gen", "m3_required") for s in (0, 1, 2)),
    *(RunSpec(f"m3_colar_ca_b12_4_10ep_s{s}", "colar", "m3_required") for s in (0, 1, 2)),
    *(RunSpec(f"m3_colar7_c4_10ep_s{s}", "colar", "m3_required") for s in (0, 1, 2)),
    *(RunSpec(f"m3_colar7_10ep_s{s}", "colar", "m3_required") for s in (0, 1, 2)),
    *(RunSpec(f"m3_mtp_c5_10ep_s{s}", "mtp", "m3_required") for s in (0, 1, 2)),
)

TABLE456_SPECS: Tuple[RunSpec, ...] = (
    # Table 4 — Track A C1 3-seed identical-token check (c=2, c=3; q_proj,v_proj)
    *(RunSpec(f"ta_idtok_colar_c2_s{s}", "colar", "table4_track_a") for s in (0, 1, 2)),
    *(RunSpec(f"full_p2a_colar_c1_c2_cp2_s{s}", "colar", "table4_track_a") for s in (0, 1, 2)),
    *(RunSpec(f"ta_idtok_colar_c3_s{s}", "colar", "table4_track_a") for s in (0, 1, 2)),
    *(RunSpec(f"full_p2a_colar_c1_c3_cp3_s{s}", "colar", "table4_track_a") for s in (0, 1, 2)),
    # Table 5 — M1 chunk-local / causal_q R=1 Stage-2
    RunSpec("local_colar_gen_r1_s0", "codec_gen", "table5_m1"),
    RunSpec(
        "causal_q_colar_gen_r1_s0",
        "codec_gen",
        "table5_m1",
        note="trained with legacy :128 question truncation; gsm_hard eval uses latent_generate (no codec q_ids)",
    ),
    # Table 6 — M2 3-ep matched-latent Stage-2 (non-CODI)
    *(RunSpec(f"m2_compute_aware_gen_b12_4_s{s}", "codec_gen", "table6_m2") for s in (0, 1, 2)),
    *(RunSpec(f"m2_colar_7mod_c5_s{s}", "colar", "table6_m2") for s in (0, 1, 2)),
    *(RunSpec(f"m2_colar_7mod_c4_s{s}", "colar", "table6_m2") for s in (0, 1, 2)),
    *(RunSpec(f"m2_colar_ca_b12_4_s{s}", "colar", "table6_m2") for s in (0, 1, 2)),
    RunSpec("colar_surp_aug_step_s0", "colar", "table6_m2"),
    RunSpec("colar_tail_surp_aug_s0", "colar", "table6_m2"),
    RunSpec("surprisal_step_aligned_gen_s0", "codec_gen", "table6_m2"),
    RunSpec("surprisal_unaligned_gen_s0", "codec_gen", "table6_m2"),
    RunSpec("tail_surp_s2_aug_s0", "codec_gen", "table6_m2"),
    RunSpec("peak_dual_s2_aug_s0", "peak_dual_gen", "table6_m2"),
    RunSpec("m2_local_colar_gen_r5_s0", "codec_gen", "table6_m2"),
    RunSpec("m2_res_colar_gen_r5_lam0.02_s0", "codec_gen", "table6_m2"),
    RunSpec("m2_res_colar_gen_r5_lam0.1_s0", "codec_gen", "table6_m2"),
    RunSpec("m2_res_colar_gen_r5_lam0.5_s0", "codec_gen", "table6_m2"),
    RunSpec("ca_gen_b8_8_s0", "codec_gen", "table6_m2"),
    RunSpec("ca_gen_b8_3_s0", "codec_gen", "table6_m2"),
    RunSpec("ca_gen_b16_5_s0", "codec_gen", "table6_m2"),
)

SKIPPED_EXPLICIT: List[Dict[str, str]] = [
    {"name": "m3_codi_k6_10ep_s{0..2}", "reason": "legacy non-faithful CODI (skipped per instructions; faithful queued)"},
    {"name": "m2_codi_k6_3ep_s{0..2}", "reason": "legacy non-faithful CODI (skipped per instructions)"},
    {"name": "phase1a_{cot,nocot}_s0", "reason": "outside M3 math and Tables 4-6 scope"},
    {"name": "p2c_token_mtp_c{2,3,5}_s*", "reason": "outside M3 math and Tables 4-6 scope"},
    {"name": "sched_{stop,ss035_sw10,ss035_sw13}_rb_s0", "reason": "1-ep stop-horizon fine-tune pilot; outside M3 math and Tables 4-6"},
    {"name": "xiaomi-research/colar (colar_best.ckpt)", "reason": "explicitly excluded by instructions"},
]


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text)
    tmp.replace(path)


def _atomic_write_json(path: Path, obj: Mapping[str, Any]) -> None:
    _atomic_write_text(path, json.dumps(obj, indent=2) + "\n")


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tmp.replace(path)


def _cleanup(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _query_gpu_name() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        return lines[0] if lines else "unknown"
    except Exception:
        return "unknown"


def _parse_decimal(text: object) -> Optional[Decimal]:
    if text is None:
        return None
    s = str(text).strip().replace(",", "").replace("$", "")
    if not s:
        return None
    try:
        d = Decimal(s)
        return d if d.is_finite() else None
    except InvalidOperation:
        return None


def _exact_decimal_equal(pred_str: object, gold_str: object) -> Optional[bool]:
    dp = _parse_decimal(pred_str)
    dg = _parse_decimal(gold_str)
    if dp is None or dg is None:
        return None
    return dp == dg


def _resolve_max_lat_fwd(cfg: Mapping[str, Any], default_r: int) -> int:
    raw = cfg.get("max_n_latent_forward")
    if raw is not None:
        val = int(raw)
        if val > 0:
            return val
    return 160 if int(default_r) == 1 else 64


def _load_old_gsm_hard(run_dir: Path, cot_fix_summary: Mapping[str, Any]) -> Dict[str, Optional[float]]:
    old_ood = None
    mo = run_dir / "metrics_ood.json"
    if mo.exists():
        try:
            data = json.loads(mo.read_text())
            gh = data.get("gsm_hard", {})
            if isinstance(gh, dict) and "answer_accuracy" in gh:
                old_ood = float(gh["answer_accuracy"])
        except Exception:
            pass
    old_cot_fix = None
    runs_blk = cot_fix_summary.get("runs", {})
    if isinstance(runs_blk, dict) and run_dir.name in runs_blk:
        try:
            old_cot_fix = float(runs_blk[run_dir.name]["ood"]["gsm_hard"]["answer_accuracy"])
        except Exception:
            pass
    return {"metrics_ood_gsm_hard": old_ood, "cot_rescore_fixed_regex_gsm_hard": old_cot_fix}


def _score_gsm_hard_rows(
    examples: Sequence[Any],
    pred_texts: Sequence[str],
    extracted_preds: Sequence[str],
    n_latents_list: Optional[Sequence[int]] = None,
    use_answer_only_wrap: bool = True,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    results = []
    rows: List[Dict[str, Any]] = []
    n_dec_match = 0
    n_dec_diff = 0
    n_dec_parsed = 0
    for idx, (ex, p_str, ext_str) in enumerate(zip(examples, pred_texts, extracted_preds)):
        if use_answer_only_wrap:
            sc = score_prediction(f"#### {ext_str}", ex.steps, ex.answer, answer_only=True)
            ext_for_dec: object = ext_str
        else:
            sc = score_prediction(p_str, ex.steps, ex.answer)
            h_matches = _FINAL_HASH_RE.findall(p_str)
            ext_for_dec = h_matches[-1] if h_matches else extract_final_answer(p_str)
        dec_eq = _exact_decimal_equal(ext_for_dec, ex.answer)
        if dec_eq is not None:
            n_dec_parsed += 1
            if dec_eq:
                n_dec_match += 1
            if bool(dec_eq) != bool(sc.answer_correct):
                n_dec_diff += 1
        results.append(sc)
        row: Dict[str, Any] = {
            "idx": idx,
            "question": ex.question,
            "gold": ex.answer,
            "pred_text": p_str,
            "extracted_pred": str(ext_for_dec) if ext_for_dec is not None else "",
            "answer_correct": bool(sc.answer_correct),
            "exact_decimal_match": dec_eq,
            "error_type": sc.error_type,
        }
        if n_latents_list is not None:
            row["n_latents"] = int(n_latents_list[idx])
        rows.append(row)

    summary = summarize_results(results)
    summary["exact_decimal_accuracy"] = (n_dec_match / len(examples)) if examples else 0.0
    summary["exact_decimal_parsed"] = n_dec_parsed
    summary["n_float_vs_decimal_diff"] = n_dec_diff
    if n_latents_list is not None and examples:
        summary["mean_n_latent_forward"] = sum(int(x) for x in n_latents_list) / len(n_latents_list)
    return summary, rows


@torch.no_grad()
def _eval_latent_gsm_hard(
    model: Any,
    examples: Sequence[Any],
    batch_size: int,
    max_n_latent_forward: int,
    max_new_tokens: int,
    extractor,
    is_mtp: bool = False,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    model.eval()
    ds = CodecCoLaRDataset(examples)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_qsa)
    pred_texts: List[str] = []
    ext_preds: List[str] = []
    lat_counts: List[int] = []
    for batch in loader:
        if is_mtp:
            pred_ids, n_lat, _ = model.mtp_generate(
                questions=batch["question"],
                max_n_mtp_forward=max_n_latent_forward,
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                do_sample_answer=False,
            )
        else:
            pred_ids, n_lat = model.latent_generate(
                questions=batch["question"],
                max_n_latent_forward=max_n_latent_forward,
                max_new_tokens=max_new_tokens,
                latent_temperature=0.0,
                do_sample_answer=False,
                greedy_eol=True,
                return_latent_info=False,
            )
        batch_strs = model.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        pred_texts.extend(batch_strs)
        ext_preds.extend(extractor(s) for s in batch_strs)
        lat_counts.extend(int(x) for x in n_lat.squeeze(-1).cpu().tolist())
    return _score_gsm_hard_rows(
        examples, pred_texts, ext_preds, n_latents_list=lat_counts, use_answer_only_wrap=True
    )


def _eval_baseline_model_on_splits(
    spec: RunSpec,
    run_dir: Path,
    model_name: str,
    device: torch.device,
    dtype: torch.dtype,
    gsm_hard_exs: Sequence[Any],
    batch_size: int,
    eval_id_splits: bool,
    out_dir: Path,
    cot_fix_summary: Mapping[str, Any],
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ckpt_dir = run_dir / "ckpt_final"
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"Missing baseline checkpoint: {ckpt_dir}")

    meta_p = run_dir / "metrics.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    seed = int(meta.get("seed", 0))
    mode = "no_cot" if spec.family == "baseline_nocot" else "cot"
    max_gen = 32 if mode == "no_cot" else 160

    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
    model = PeftModel.from_pretrained(base, str(ckpt_dir)).to(device)
    model.eval()

    nocot_id_entry: Optional[Dict[str, Any]] = None
    if eval_id_splits:
        splits = load_gsm8k_aug_splits(mode=mode, seed=seed)
        nc_dir = out_dir / f"nocot_s{seed}"
        nc_dir.mkdir(parents=True, exist_ok=True)
        id_res: Dict[str, Any] = {"run_name": spec.name, "seed": seed, "mode": mode, "max_new_tokens": max_gen}
        for sp_name in ("validation", "test"):
            sp_metrics = evaluate_split(
                model,
                tok,
                list(splits[sp_name]),
                device,
                batch_size=batch_size,
                max_new_tokens=max_gen,
                amp_dtype=dtype,
                grad_ckpt=False,
                save_preds_path=str(nc_dir / f"preds_{sp_name}.jsonl"),
            )
            old_val = meta.get(sp_name, {}).get("answer_accuracy") if isinstance(meta.get(sp_name), dict) else None
            id_res[sp_name] = {
                "metrics": sp_metrics,
                "old_answer_accuracy": old_val,
                "delta_pp": ((sp_metrics["answer_accuracy"] - old_val) * 100.0) if old_val is not None else None,
            }
        _atomic_write_json(nc_dir / "metrics_fixed.json", id_res)
        nocot_id_entry = id_res
        def _fmt_id(sp: str) -> str:
            b = id_res[sp]
            new_p = b["metrics"]["answer_accuracy"] * 100.0
            if b["old_answer_accuracy"] is None:
                return f"{sp}={new_p:.2f}% (old=N/A)"
            return f"{sp}={new_p:.2f}% (old={b['old_answer_accuracy']*100:.2f}%, d={b['delta_pp']:+.2f}pp)"

        print(
            f"[nocot-id {spec.name}] {_fmt_id('validation')} | {_fmt_id('test')}",
            flush=True,
        )

    gh_dir = out_dir / "gsm_hard" / spec.name
    gh_dir.mkdir(parents=True, exist_ok=True)
    tmp_raw_jsonl = gh_dir / "preds_gsm_hard_eval.jsonl"
    gh_metrics = evaluate_split(
        model,
        tok,
        list(gsm_hard_exs),
        device,
        batch_size=batch_size,
        max_new_tokens=max_gen,
        amp_dtype=dtype,
        grad_ckpt=False,
        save_preds_path=str(tmp_raw_jsonl),
    )
    raw_rows = [json.loads(ln) for ln in tmp_raw_jsonl.read_text().splitlines() if ln.strip()]
    pred_texts = [r["pred_text"] for r in raw_rows]
    # Re-annotate with exact_decimal_match while keeping evaluate_split's exact metrics.
    dec_summary, annot_rows = _score_gsm_hard_rows(
        gsm_hard_exs,
        pred_texts,
        [str(r["extracted_pred"]) if r["extracted_pred"] is not None else "" for r in raw_rows],
        use_answer_only_wrap=False,
    )
    # Keep evaluate_split metrics identical and add exact-decimal diagnostics
    gh_metrics["exact_decimal_accuracy"] = dec_summary["exact_decimal_accuracy"]
    gh_metrics["exact_decimal_parsed"] = dec_summary["exact_decimal_parsed"]
    gh_metrics["n_float_vs_decimal_diff"] = dec_summary["n_float_vs_decimal_diff"]
    _write_jsonl(gh_dir / "preds_gsm_hard.jsonl", annot_rows)
    if tmp_raw_jsonl.exists():
        tmp_raw_jsonl.unlink()

    old_info = _load_old_gsm_hard(run_dir, cot_fix_summary)
    old_ref = (
        old_info["cot_rescore_fixed_regex_gsm_hard"]
        if old_info["cot_rescore_fixed_regex_gsm_hard"] is not None
        else old_info["metrics_ood_gsm_hard"]
    )
    entry = {
        "name": spec.name,
        "group": spec.group,
        "family": spec.family,
        "max_new_tokens": max_gen,
        "note": spec.note,
        "status": "ok",
        **old_info,
        "old_ref_gsm_hard": old_ref,
        "new_gsm_hard": gh_metrics["answer_accuracy"],
        "delta_pp": ((gh_metrics["answer_accuracy"] - old_ref) * 100.0) if old_ref is not None else None,
        "metrics": gh_metrics,
    }
    _atomic_write_json(gh_dir / "metrics_gsm_hard.json", entry)

    del model, base
    _cleanup(device)
    return entry, nocot_id_entry


def _build_codec_gen_model(
    run_dir: Path,
    model_name: str,
    device: torch.device,
    dtype: torch.dtype,
    is_peak_dual: bool,
) -> Tuple[Any, Dict[str, Any], int]:
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ck = torch.load(run_dir / "colar_codec_gen_final.pt", map_location="cpu", weights_only=False)
    cfg = dict(ck["cfg"])
    if is_peak_dual:
        codec = load_frozen_peak_dual_codec(cfg["codec_ckpt"], device, dtype, model_name_override=model_name)
    else:
        codec = load_frozen_codec(cfg["codec_ckpt"], device, dtype, model_name_override=model_name)

    ctok = AutoTokenizer.from_pretrained(model_name)
    if ctok.pad_token is None:
        ctok.pad_token = ctok.eos_token
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.add_special_tokens({"pad_token": "[PAD]"})

    base = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
    base.resize_token_embeddings(len(tok))
    base.config.use_cache = False
    base.generation_config.pad_token_id = tok.pad_token_id
    base.generation_config.eos_token_id = tok.eos_token_id

    mods = [
        m.strip()
        for m in str(cfg.get("target_modules", "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")).split(",")
        if m.strip()
    ]
    lcfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=int(cfg["lora_r"]),
        lora_alpha=int(cfg["lora_alpha"]),
        lora_dropout=0.05,
        target_modules=mods,
    )
    llm = get_peft_model(base, lcfg)
    max_q_len = int(cfg.get("max_q_len", 512))
    if is_peak_dual:
        model = PeakDualCodecTargetCoLaR(
            llm=llm,
            tokenizer=tok,
            codec=codec,
            codec_tokenizer=ctok,
            max_cot_len=codec.cfg.max_cot_len,
            max_q_len=max_q_len,
            peak_dual_store=None,  # unused by latent_generate on gsm_hard
        ).to(device)
    else:
        model = CodecTargetCoLaR(
            llm=llm,
            tokenizer=tok,
            codec=codec,
            codec_tokenizer=ctok,
            max_cot_len=codec.cfg.max_cot_len,
            max_q_len=max_q_len,
        ).to(device)
    model.load_state_dict(ck["state_dict"], strict=False)
    model.eval()
    max_lat_fwd = _resolve_max_lat_fwd(cfg, default_r=int(getattr(codec.cfg, "R", 5)))
    return model, cfg, max_lat_fwd


def _eval_non_baseline_gsm_hard(
    spec: RunSpec,
    run_dir: Path,
    model_name: str,
    device: torch.device,
    dtype: torch.dtype,
    gsm_hard_exs: Sequence[Any],
    batch_size: int,
    out_dir: Path,
    cot_fix_summary: Mapping[str, Any],
) -> Dict[str, Any]:
    if spec.family in ("codec_gen", "peak_dual_gen"):
        model, cfg, max_lat_fwd = _build_codec_gen_model(
            run_dir, model_name, device, dtype, is_peak_dual=(spec.family == "peak_dual_gen")
        )
        gh_metrics, rows = _eval_latent_gsm_hard(
            model,
            gsm_hard_exs,
            batch_size=batch_size,
            max_n_latent_forward=max_lat_fwd,
            max_new_tokens=24,
            extractor=extract_colar_pred_answer,
            is_mtp=False,
        )
        del model
    elif spec.family == "colar":
        ck = torch.load(run_dir / "colar_final.pt", map_location="cpu", weights_only=False)
        cfg = dict(ck["cfg"])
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
            r_min=int(cfg.get("r_min", 2)),
            r_max=int(cfg.get("r_max", 8)),
            r_tail_max=int(cfg.get("r_tail_max", 6)),
            surprisal_tau=float(cfg.get("surprisal_tau", 0.0)),
            surprisal_tau_setup=float(cfg.get("surprisal_tau_setup", 40.0)),
            surprisal_is_nl=bool(cfg.get("surprisal_is_nl", False)),
        )
        model.load_state_dict(ck["state_dict"], strict=False)
        model.eval()
        max_lat_fwd = _resolve_max_lat_fwd(cfg, default_r=int(cfg.get("c", 5)))
        gh_metrics, rows = _eval_latent_gsm_hard(
            model,
            gsm_hard_exs,
            batch_size=batch_size,
            max_n_latent_forward=max_lat_fwd,
            max_new_tokens=24,
            extractor=extract_colar_pred_answer,
            is_mtp=False,
        )
        del model
    elif spec.family == "mtp":
        ck = torch.load(run_dir / "mtp_final.pt", map_location="cpu", weights_only=False)
        cfg = dict(ck["cfg"])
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
        max_lat_fwd = 64
        gh_metrics, rows = _eval_latent_gsm_hard(
            model,
            gsm_hard_exs,
            batch_size=batch_size,
            max_n_latent_forward=max_lat_fwd,
            max_new_tokens=24,
            extractor=_extract_answer_str,
            is_mtp=True,
        )
        del model
    else:
        raise ValueError(f"Unsupported family: {spec.family!r}")

    _cleanup(device)
    gh_dir = out_dir / "gsm_hard" / spec.name
    gh_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(gh_dir / "preds_gsm_hard.jsonl", rows)

    old_info = _load_old_gsm_hard(run_dir, cot_fix_summary)
    old_ref = old_info["metrics_ood_gsm_hard"]
    entry = {
        "name": spec.name,
        "group": spec.group,
        "family": spec.family,
        "max_n_latent_forward": max_lat_fwd,
        "max_new_tokens": 24,
        "note": spec.note,
        "status": "ok",
        **old_info,
        "old_ref_gsm_hard": old_ref,
        "new_gsm_hard": gh_metrics["answer_accuracy"],
        "delta_pp": ((gh_metrics["answer_accuracy"] - old_ref) * 100.0) if old_ref is not None else None,
        "metrics": gh_metrics,
    }
    _atomic_write_json(gh_dir / "metrics_gsm_hard.json", entry)
    return entry


@torch.no_grad()
def _trace_single_route_b_rollout(
    model: CodecTargetCoLaR,
    question: str,
    max_n_latent_forward: int = 64,
    max_new_tokens: int = 24,
) -> Dict[str, Any]:
    """Read-only bs=1 rollout mirroring CodecTargetCoLaR.latent_generate with stop-token trace."""
    device = next(model.llm.parameters()).device
    emb_layer = model.llm.get_input_embeddings()
    dtype = emb_layer.weight.dtype

    suffix = model.speed_template.format(model.R) + model.thinking_separator
    q_ids, q_mask = model._prepare_texts([model.question_template.format(question) + suffix], padding_side="left")
    q_pos = get_position_ids_from_attention_mask(q_mask)
    q_embeds = emb_layer(q_ids)

    was_cache = getattr(model.llm.config, "use_cache", False)
    model.llm.config.use_cache = True
    try:
        out = model.llm(
            inputs_embeds=q_embeds,
            attention_mask=q_mask,
            position_ids=q_pos,
            use_cache=True,
            output_hidden_states=True,
        )
        all_embeds = [q_embeds]
        all_z: List[torch.Tensor] = []
        step_events: List[Dict[str, Any]] = []
        cur_mask = q_mask
        cur_pos = q_pos[:, -1:]
        past_kv = out.past_key_values
        stopped_on_sep = False
        stop_step = -1

        for step_idx in range(max_n_latent_forward):
            h_last = out.hidden_states[-1][:, -1:, :].float()
            z_next = model.latent_policy(h_last, temperature=1e-6).mean
            lat_embed = (
                (z_next * model.embeds_std).to(dtype)
                if model.residual_colar
                else model.codec_in_proj(z_next.to(model.codec_in_proj.weight.dtype)).to(dtype)
            )
            all_embeds.append(lat_embed)
            all_z.append(z_next)
            cur_mask = torch.cat([cur_mask, torch.ones((1, 1), device=device, dtype=torch.long)], dim=1)
            cur_pos = cur_pos + 1

            out = model.llm(
                inputs_embeds=lat_embed,
                attention_mask=cur_mask,
                position_ids=cur_pos,
                past_key_values=past_kv,
                use_cache=True,
                output_hidden_states=True,
            )
            past_kv = out.past_key_values
            eol_id = int(out.logits[:, -1].argmax(dim=-1)[0].item())
            eol_text = model.tokenizer.decode([eol_id], skip_special_tokens=False)
            is_sep = eol_id == int(model.thinking_separator_id)
            step_events.append({"step": step_idx, "eol_tok_id": eol_id, "eol_tok_text": eol_text, "is_stop_sep": is_sep})
            if is_sep:
                stopped_on_sep = True
                stop_step = step_idx
                break

        sep_emb = emb_layer(torch.full((1, 1), model.thinking_separator_id, device=device, dtype=torch.long))
        full_embeds = torch.cat(all_embeds + [sep_emb], dim=1)
        full_mask = torch.ones((1, full_embeds.shape[1]), device=device, dtype=torch.long)

        pred_ids = model.llm.generate(
            inputs_embeds=full_embeds,
            attention_mask=full_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=model.tokenizer.pad_token_id,
            eos_token_id=model.tokenizer.eos_token_id,
        )
        # Verify exact parity with CodecTargetCoLaR.latent_generate
        ref_ids, ref_n_lat, ref_z, _ = model.latent_generate(
            questions=[question],
            max_n_latent_forward=max_n_latent_forward,
            max_new_tokens=max_new_tokens,
            latent_temperature=0.0,
            do_sample_answer=False,
            greedy_eol=True,
            return_latent_info=True,
        )
        parity_pred = torch.equal(pred_ids.cpu(), ref_ids.cpu())
        parity_n = len(all_z) == int(ref_n_lat[0, 0].item())
        assert parity_pred and parity_n, (
            f"Rollout trace diverged from latent_generate: pred_eq={parity_pred} n_eq={parity_n} "
            f"({len(all_z)} vs {int(ref_n_lat[0, 0].item())})"
        )

        z_seq = torch.cat(all_z, dim=1) if all_z else ref_z[:, :0, :]
        pred_chunks, pred_joined = ([], "")
        if z_seq.shape[1] > 0:
            z_unstd = model.codec.unstandardize(z_seq[0])
            pred_chunks, pred_joined = model.codec.decode_chunk_ids_and_text(z_unstd, model.codec_tokenizer)
        chunk_texts = [model.codec_tokenizer.decode(ch, skip_special_tokens=True) for ch in pred_chunks]
        raw_ans_ids = pred_ids[0].cpu().tolist()
        eos_id = model.tokenizer.eos_token_id
        ans_hit_eos = (eos_id is not None) and (int(eos_id) in [int(x) for x in raw_ans_ids])
        raw_ans_str = model.tokenizer.decode(pred_ids[0], skip_special_tokens=True)
        return {
            "n_latents": len(all_z),
            "stopped_on_sep": stopped_on_sep,
            "stop_step": stop_step,
            "sep_token": model.thinking_separator,
            "sep_token_id": int(model.thinking_separator_id),
            "step_events": step_events,
            "fr_chunk_texts": chunk_texts,
            "fr_joined_trace": pred_joined,
            "raw_answer_text": raw_ans_str,
            "raw_answer_token_ids": raw_ans_ids,
            "answer_hit_eos": ans_hit_eos,
            "extracted_answer": extract_colar_pred_answer(raw_ans_str),
            "parity_with_latent_generate": True,
        }
    finally:
        model.llm.config.use_cache = was_cache


def compute_valid_step_rate(dec: Mapping[str, Any]) -> float:
    """Compute valid_step_rate from compute_step_decodability() output (safe for 0 pred steps)."""
    if "valid_step_rate" in dec and dec["valid_step_rate"] is not None:
        return float(dec["valid_step_rate"])
    n_pred = int(dec.get("n_pred_steps", 0))
    if n_pred <= 0:
        return 0.0
    return float(dec.get("valid_pred_steps", 0)) / float(n_pred)


def format_prontoqa_proof_summary_line(
    fr_step_exact_acc: float,
    fr_dec: Mapping[str, Any],
    raw_answer_text: str,
    extracted_answer: str,
    gold_answer: str,
) -> str:
    valid_rate = compute_valid_step_rate(fr_dec)
    return (
        f"FR StepExact={fr_step_exact_acc*100:.2f}% | ValidStep={valid_rate*100:.2f}% | "
        f"RawAns={raw_answer_text!r} | Extracted={extracted_answer!r} | Gold={gold_answer!r}"
    )


@torch.no_grad()
def dump_prontoqa_v2_proofs(
    run_dir: Path,
    test_path: Path,
    model_name: str,
    device: torch.device,
    dtype: torch.dtype,
    n_examples: int,
    out_dir: Path,
) -> Dict[str, Any]:
    exs = load_prontoqa_nl_split("test", local_path=str(test_path))[:n_examples]
    print(f"[prontoqa-proofs] Loading {run_dir} on {device} ({dtype}) for {len(exs)} examples...", flush=True)
    model, cfg = load_route_b_model(run_dir, model_name, device=device, dtype=dtype)
    max_lat_fwd = _resolve_max_lat_fwd(cfg, default_r=int(model.R))
    c_pad = model.codec_tokenizer.pad_token_id if model.codec_tokenizer.pad_token_id is not None else 0
    c_expr = int(getattr(model.codec.cfg, "c_expr", 12))
    c_res = int(getattr(model.codec.cfg, "c_res", 4))
    strategy = str(getattr(model.codec.cfg, "chunk_strategy", "compute_aware"))

    lines = [
        "=" * 100,
        f" Clean ProntoQA-NL v2 Route B Sample Proofs (n={len(exs)})",
        f" Checkpoint: {run_dir} | Codec: {cfg.get('codec_ckpt')}",
        f" Strategy: {strategy} (c_expr={c_expr}, c_res={c_res}) | max_n_latent_forward={max_lat_fwd}",
        f" Stop token: {model.thinking_separator!r} (tok_id={model.thinking_separator_id})",
        "=" * 100,
        "",
    ]
    records: List[Dict[str, Any]] = []
    for idx, ex in enumerate(exs):
        # Stage-1 gold-codec round-trip chunks
        gold_chunks = build_codec_chunks(
            ex.steps,
            model.codec_tokenizer,
            strategy=strategy,
            R=model.R,
            c_expr=c_expr,
            c_res=c_res,
            max_cot_len=model.max_cot_len,
        )
        z_gold = model.codec.encode_chunk_list_standardized(gold_chunks, pad_id=c_pad)
        s1_chunks, s1_joined = model.codec.decode_chunk_ids_and_text(
            model.codec.unstandardize(z_gold), model.codec_tokenizer
        )
        s1_chunk_texts = [model.codec_tokenizer.decode(ch, skip_special_tokens=True) for ch in s1_chunks]
        gold_chunk_texts = [model.codec_tokenizer.decode(ch, skip_special_tokens=True) for ch in gold_chunks]

        # Stage-2 teacher-forced chunks
        steps_str = " ".join(s.strip() for s in ex.steps if s.strip())
        _, tf_z, tf_mask = model.teacher_forced_latents(
            [ex.question.strip()], [steps_str], [ex.answer.strip()], prompts=[ex.prompt], step_lists=[ex.steps]
        )
        n_tf = int(tf_mask[0].sum().item())
        tf_chunks, tf_joined = model.codec.decode_chunk_ids_and_text(
            model.codec.unstandardize(tf_z[0, :n_tf]), model.codec_tokenizer
        )
        tf_chunk_texts = [model.codec_tokenizer.decode(ch, skip_special_tokens=True) for ch in tf_chunks]

        # Stage-2 free-running trace with exact stop-token diagnostics
        fr = _trace_single_route_b_rollout(model, ex.question.strip(), max_n_latent_forward=max_lat_fwd, max_new_tokens=24)
        e2e_sc = score_prediction(f"#### {fr['extracted_answer']}", ex.steps, ex.answer, answer_only=True)
        fr_step_sc = score_prediction(fr["fr_joined_trace"], ex.steps, ex.answer)
        fr_dec = compute_step_decodability(fr["fr_joined_trace"], ex.steps)

        rec = {
            "idx": idx,
            "question": ex.question,
            "gold_steps": ex.steps,
            "gold_answer": ex.answer,
            "stage1_gold_chunks": gold_chunk_texts,
            "stage1_decoded_chunks": s1_chunk_texts,
            "stage1_decoded_trace": s1_joined,
            "stage2_tf_chunks": tf_chunk_texts,
            "stage2_tf_trace": tf_joined,
            "stage2_fr": fr,
            "e2e_correct": bool(e2e_sc.answer_correct),
            "fr_step_exact_acc": float(fr_step_sc.step_exact_acc),
            "fr_decodability": fr_dec,
        }
        records.append(rec)

        lines.append(f"--- Example {idx} | Gold={ex.answer} | Pred={fr['extracted_answer']} | E2E_OK={e2e_sc.answer_correct} ---")
        lines.append(f"Prompt      : {ex.question}")
        lines.append(f"Gold Steps  : {ex.steps}")
        lines.append(
            f"Stop Info   : n_latents={fr['n_latents']} | stopped_on_sep={fr['stopped_on_sep']} "
            f"| stop_step={fr['stop_step']} | sep={fr['sep_token']!r} (id={fr['sep_token_id']}) "
            f"| ans_hit_eos={fr['answer_hit_eos']} | parity_ok={fr['parity_with_latent_generate']}"
        )
        lines.append(f"Stage-1 Gold->Codec Chunks ({len(s1_chunk_texts)}):")
        for j, (gc_t, dc_t) in enumerate(zip(gold_chunk_texts, s1_chunk_texts)):
            eq = "OK" if gc_t == dc_t else "DIFF"
            lines.append(f"  [S1 #{j:02d} {eq:4s}] gold={gc_t!r} -> dec={dc_t!r}")
        lines.append(f"Stage-2 TF Chunks ({len(tf_chunk_texts)}):")
        for j, tc_t in enumerate(tf_chunk_texts):
            lines.append(f"  [TF #{j:02d}] {tc_t!r}")
        lines.append(f"Stage-2 FR Chunks ({len(fr['fr_chunk_texts'])}):")
        for j, (fc_t, ev) in enumerate(zip(fr["fr_chunk_texts"], fr["step_events"])):
            stop_tag = "  <-- STOP '###'" if ev["is_stop_sep"] else ""
            lines.append(
                f"  [FR #{j:02d}] {fc_t!r} | eol_tok={ev['eol_tok_text']!r} (id={ev['eol_tok_id']}){stop_tag}"
            )
        lines.append(f"Stage-2 FR Joined : {fr['fr_joined_trace']!r}")
        lines.append(
            format_prontoqa_proof_summary_line(
                fr_step_sc.step_exact_acc,
                fr_dec,
                fr["raw_answer_text"],
                fr["extracted_answer"],
                ex.answer,
            )
        )
        lines.append("")

    payload = {
        "run_dir": str(run_dir),
        "test_path": str(test_path),
        "n_examples": len(exs),
        "n_e2e_correct": sum(1 for r in records if r["e2e_correct"]),
        "n_stopped_on_sep": sum(1 for r in records if r["stage2_fr"]["stopped_on_sep"]),
        "examples": records,
    }
    _atomic_write_text(out_dir / "prontoqa_v2_sample_proofs.txt", "\n".join(lines) + "\n")
    _atomic_write_json(out_dir / "prontoqa_v2_sample_proofs.json", payload)
    print(
        f"[prontoqa-proofs] Wrote {out_dir / 'prontoqa_v2_sample_proofs.txt'} "
        f"(E2E={payload['n_e2e_correct']}/{len(exs)}, stopped_on_sep={payload['n_stopped_on_sep']}/{len(exs)})",
        flush=True,
    )
    del model
    _cleanup(device)
    return payload


def _format_gsm_hard_txt(summary: Mapping[str, Any]) -> str:
    lines = [
        "=" * 116,
        " Exact-Decimal GSM-Hard (n=1,319) Rescore Summary (2026-12-25)",
        "=" * 116,
        f"Host: {summary['meta']['hostname']} | GPU: {summary['meta']['gpu_name']} | Dtype: {summary['meta']['dtype']}",
        "",
        f"{'Run':<36s} | {'Group':<14s} | {'Old%':>7s} | {'New%':>7s} | {'Delta':>8s} | {'Dec%':>7s} | {'F!=D':>4s} | {'Status':<8s}",
        "-" * 116,
    ]
    for r in summary["runs"]:
        if r.get("status") != "ok":
            lines.append(f"{r['name']:<36s} | {r['group']:<14s} | {'—':>7s} | {'—':>7s} | {'—':>8s} | {'—':>7s} | {'—':>4s} | {r.get('status','skip'):<8s}")
            continue
        old_s = f"{r['old_ref_gsm_hard']*100:6.2f}%" if r.get("old_ref_gsm_hard") is not None else "    N/A"
        new_s = f"{r['new_gsm_hard']*100:6.2f}%"
        dlt_s = f"{r['delta_pp']:+6.2f}pp" if r.get("delta_pp") is not None else "     N/A"
        dec_s = f"{r['metrics']['exact_decimal_accuracy']*100:6.2f}%"
        fnd = f"{r['metrics']['n_float_vs_decimal_diff']:4d}"
        lines.append(f"{r['name']:<36s} | {r['group']:<14s} | {old_s:>7s} | {new_s:>7s} | {dlt_s:>8s} | {dec_s:>7s} | {fnd:>4s} | {'ok':<8s}")

    lines.append("")
    lines.append("--- Explicitly Skipped ---")
    for sk in summary.get("skipped_explicit", []):
        lines.append(f"  - {sk['name']}: {sk['reason']}")
    lines.append("=" * 116)
    return "\n".join(lines) + "\n"


def _compute_group_means(runs: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    prefixes = [
        ("m3_cot_10ep", ("m3_cot_10ep_s0", "m3_cot_10ep_s1", "m3_cot_10ep_s2")),
        ("m3_nocot_10ep", ("m3_nocot_10ep_s0", "m3_nocot_10ep_s1", "m3_nocot_10ep_s2")),
        ("m3_route_b_10ep", ("m3_route_b_10ep_s0", "m3_route_b_10ep_s1", "m3_route_b_10ep_s2")),
        ("m3_colar_ca_b12_4_10ep", ("m3_colar_ca_b12_4_10ep_s0", "m3_colar_ca_b12_4_10ep_s1", "m3_colar_ca_b12_4_10ep_s2")),
        ("m3_colar7_c4_10ep", ("m3_colar7_c4_10ep_s0", "m3_colar7_c4_10ep_s1", "m3_colar7_c4_10ep_s2")),
        ("m3_colar7_10ep", ("m3_colar7_10ep_s0", "m3_colar7_10ep_s1", "m3_colar7_10ep_s2")),
        ("m3_mtp_c5_10ep", ("m3_mtp_c5_10ep_s0", "m3_mtp_c5_10ep_s1", "m3_mtp_c5_10ep_s2")),
        ("ta_idtok_colar_c2", ("ta_idtok_colar_c2_s0", "ta_idtok_colar_c2_s1", "ta_idtok_colar_c2_s2")),
        ("full_p2a_colar_c1_c2_cp2", ("full_p2a_colar_c1_c2_cp2_s0", "full_p2a_colar_c1_c2_cp2_s1", "full_p2a_colar_c1_c2_cp2_s2")),
        ("ta_idtok_colar_c3", ("ta_idtok_colar_c3_s0", "ta_idtok_colar_c3_s1", "ta_idtok_colar_c3_s2")),
        ("full_p2a_colar_c1_c3_cp3", ("full_p2a_colar_c1_c3_cp3_s0", "full_p2a_colar_c1_c3_cp3_s1", "full_p2a_colar_c1_c3_cp3_s2")),
        ("m2_compute_aware_gen_b12_4", ("m2_compute_aware_gen_b12_4_s0", "m2_compute_aware_gen_b12_4_s1", "m2_compute_aware_gen_b12_4_s2")),
        ("m2_colar_7mod_c5", ("m2_colar_7mod_c5_s0", "m2_colar_7mod_c5_s1", "m2_colar_7mod_c5_s2")),
        ("m2_colar_7mod_c4", ("m2_colar_7mod_c4_s0", "m2_colar_7mod_c4_s1", "m2_colar_7mod_c4_s2")),
        ("m2_colar_ca_b12_4", ("m2_colar_ca_b12_4_s0", "m2_colar_ca_b12_4_s1", "m2_colar_ca_b12_4_s2")),
    ]
    by_name = {r["name"]: r for r in runs if r.get("status") == "ok"}
    out: Dict[str, Any] = {}
    for label, names in prefixes:
        if not all(n in by_name for n in names):
            continue
        vals = [float(by_name[n]["new_gsm_hard"]) for n in names]
        mean = sum(vals) / len(vals)
        std_pop = math.sqrt(sum((v - mean) ** 2 for v in vals) / len(vals))
        std_samp = math.sqrt(sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)) if len(vals) > 1 else 0.0
        old_vals = [by_name[n]["old_ref_gsm_hard"] for n in names]
        old_mean = (sum(float(v) for v in old_vals) / len(old_vals)) if all(v is not None for v in old_vals) else None
        out[label] = {
            "n_seeds": len(vals),
            "per_seed_new": vals,
            "mean_new": mean,
            "std_ddof0_new": std_pop,
            "std_ddof1_new": std_samp,
            "mean_old": old_mean,
            "delta_mean_pp": ((mean - old_mean) * 100.0) if old_mean is not None else None,
        }
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Standalone residual rescores & ProntoQA-NL v2 proof dump")
    p.add_argument("--model-name", default=DEFAULT_MODEL)
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--prontoqa-run-dir", default="outputs/m3_prontoqa_v2_rb_gen_15ep_s0")
    p.add_argument("--prontoqa-test", default="data/prontoqa/prontoqa_test.json")
    p.add_argument("--n-proofs", type=int, default=5)
    p.add_argument("--include-tables-456", action="store_true", default=True)
    p.add_argument("--skip-tables-456", action="store_true")
    p.add_argument("--resume", action="store_true", help="Reuse existing saved nocot_id and metrics_gsm_hard.json entries without overwriting them")
    p.add_argument("--max-run-minutes", type=float, default=108.0)
    p.add_argument("--require-a100-bf16", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    wall_t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cap = torch.cuda.get_device_capability(device) if device.type == "cuda" else (0, 0)
    use_bf16 = device.type == "cuda" and cap[0] >= 8 and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device.type == "cuda" else torch.float32)
    gpu_name = _query_gpu_name()
    hostname = socket.gethostname()

    if args.require_a100_bf16 and (not use_bf16 or "A100" not in gpu_name):
        raise RuntimeError(f"Expected A100 BF16, got host={hostname} gpu={gpu_name} cap={cap} dtype={dtype}")

    print(
        f"[residual-rescores] host={hostname} gpu={gpu_name} cap={cap} dtype={dtype} "
        f"out_dir={out_dir} batch_size={args.batch_size}",
        flush=True,
    )

    gsm_hard_exs = load_ood_math_split("gsm_hard")
    print(f"[residual-rescores] Loaded GSM-Hard n={len(gsm_hard_exs)}", flush=True)
    cot_fix_p = Path("outputs/cot_rescore_fixed_regex/summary.json")
    cot_fix_summary = json.loads(cot_fix_p.read_text()) if cot_fix_p.exists() else {}

    summary: Dict[str, Any] = {
        "meta": {
            "hostname": hostname,
            "gpu_name": gpu_name,
            "cuda_capability": list(cap),
            "dtype": str(dtype),
            "model_name": args.model_name,
            "gsm_hard_n": len(gsm_hard_exs),
            "batch_size": args.batch_size,
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "runs": [],
        "group_means": {},
        "skipped_explicit": list(SKIPPED_EXPLICIT),
    }

    def _flush_summary() -> None:
        summary["group_means"] = _compute_group_means(summary["runs"])
        summary["meta"]["elapsed_sec"] = time.perf_counter() - wall_t0
        _atomic_write_json(out_dir / "gsm_hard_summary.json", summary)
        _atomic_write_text(out_dir / "gsm_hard_summary.txt", _format_gsm_hard_txt(summary))

    # Phase 1: M3 No-CoT SFT (ID val/test + GSM-Hard in one load per seed)
    saved_nocot_by_name: Dict[str, Dict[str, Any]] = {}
    if args.resume and (out_dir / "nocot_id_summary.json").exists():
        prev_nc = json.loads((out_dir / "nocot_id_summary.json").read_text())
        for r in prev_nc.get("runs", []):
            if r.get("run_name"):
                saved_nocot_by_name[str(r["run_name"])] = r
    nocot_id_runs: List[Dict[str, Any]] = []
    nocot_any_new = False
    for spec in M3_NOCOT_SPECS:
        t_s = time.perf_counter()
        saved_gh_p = out_dir / "gsm_hard" / spec.name / "metrics_gsm_hard.json"
        if args.resume and saved_gh_p.exists() and spec.name in saved_nocot_by_name:
            entry = json.loads(saved_gh_p.read_text())
            if entry.get("status") == "ok":
                summary["runs"].append(entry)
                nocot_id_runs.append(saved_nocot_by_name[spec.name])
                print(f"[resume-skip Phase 1] {spec.name} (reused saved nocot_id + metrics_gsm_hard.json)", flush=True)
                _flush_summary()
                continue
        run_dir = Path("outputs") / spec.name
        if not (run_dir / "ckpt_final").exists():
            summary["runs"].append({"name": spec.name, "group": spec.group, "status": "missing_ckpt"})
            _flush_summary()
            continue
        nocot_any_new = True
        entry, nc_entry = _eval_baseline_model_on_splits(
            spec,
            run_dir,
            args.model_name,
            device,
            dtype,
            gsm_hard_exs,
            batch_size=args.batch_size,
            eval_id_splits=True,
            out_dir=out_dir,
            cot_fix_summary=cot_fix_summary,
        )
        entry["elapsed_sec"] = time.perf_counter() - t_s
        summary["runs"].append(entry)
        if nc_entry is not None:
            nocot_id_runs.append(nc_entry)
        old_s = f"{entry['old_ref_gsm_hard']*100:.2f}%" if entry["old_ref_gsm_hard"] is not None else "N/A"
        dlt_s = f"{entry['delta_pp']:+.2f}pp" if entry["delta_pp"] is not None else "N/A"
        print(
            f"[gsm_hard {spec.name}] old={old_s} -> "
            f"new={entry['new_gsm_hard']*100:.2f}% ({dlt_s}) | "
            f"dec={entry['metrics']['exact_decimal_accuracy']*100:.2f}% "
            f"F!=D={entry['metrics']['n_float_vs_decimal_diff']} | {entry['elapsed_sec']:.1f}s",
            flush=True,
        )
        _flush_summary()

    if nocot_any_new or not (args.resume and (out_dir / "nocot_id_summary.json").exists()):
        nocot_summary: Dict[str, Any] = {"runs": nocot_id_runs}
        if len(nocot_id_runs) >= 2:
            for sp_name in ("validation", "test"):
                vals = [float(r[sp_name]["metrics"]["answer_accuracy"]) for r in nocot_id_runs]
                mean = sum(vals) / len(vals)
                std1 = math.sqrt(sum((v - mean) ** 2 for v in vals) / (len(vals) - 1))
                old_vals = [float(r[sp_name]["old_answer_accuracy"]) for r in nocot_id_runs if r[sp_name]["old_answer_accuracy"] is not None]
                old_mean = (sum(old_vals) / len(old_vals)) if len(old_vals) == len(vals) else None
                nocot_summary[f"{sp_name}_agg"] = {
                    "per_seed": vals,
                    "mean": mean,
                    "std_ddof1": std1,
                    "old_mean": old_mean,
                    "delta_mean_pp": ((mean - old_mean) * 100.0) if old_mean is not None else None,
                }
        _atomic_write_json(out_dir / "nocot_id_summary.json", nocot_summary)

    # Phase 2: Remaining 18 required M3 math checkpoints on GSM-Hard
    for spec in M3_OTHER_SPECS:
        t_s = time.perf_counter()
        saved_gh_p = out_dir / "gsm_hard" / spec.name / "metrics_gsm_hard.json"
        if args.resume and saved_gh_p.exists():
            entry = json.loads(saved_gh_p.read_text())
            if entry.get("status") == "ok":
                summary["runs"].append(entry)
                print(f"[resume-skip Phase 2] {spec.name} (reused saved metrics_gsm_hard.json)", flush=True)
                _flush_summary()
                continue
        run_dir = Path("outputs") / spec.name
        if not run_dir.exists():
            summary["runs"].append({"name": spec.name, "group": spec.group, "status": "missing_dir"})
            _flush_summary()
            continue
        if spec.family in ("baseline_cot", "baseline_nocot"):
            entry, _ = _eval_baseline_model_on_splits(
                spec,
                run_dir,
                args.model_name,
                device,
                dtype,
                gsm_hard_exs,
                batch_size=args.batch_size,
                eval_id_splits=False,
                out_dir=out_dir,
                cot_fix_summary=cot_fix_summary,
            )
        else:
            entry = _eval_non_baseline_gsm_hard(
                spec,
                run_dir,
                args.model_name,
                device,
                dtype,
                gsm_hard_exs,
                batch_size=args.batch_size,
                out_dir=out_dir,
                cot_fix_summary=cot_fix_summary,
            )
        entry["elapsed_sec"] = time.perf_counter() - t_s
        summary["runs"].append(entry)
        old_s = f"{entry['old_ref_gsm_hard']*100:.2f}%" if entry["old_ref_gsm_hard"] is not None else "N/A"
        dlt_s = f"{entry['delta_pp']:+.2f}pp" if entry["delta_pp"] is not None else "N/A"
        print(
            f"[gsm_hard {spec.name}] old={old_s} -> new={entry['new_gsm_hard']*100:.2f}% ({dlt_s}) | "
            f"dec={entry['metrics']['exact_decimal_accuracy']*100:.2f}% "
            f"F!=D={entry['metrics']['n_float_vs_decimal_diff']} | {entry['elapsed_sec']:.1f}s",
            flush=True,
        )
        _flush_summary()

    # Phase 3: 5 live decoded clean ProntoQA-NL v2 Route B proofs
    dump_prontoqa_v2_proofs(
        Path(args.prontoqa_run_dir),
        Path(args.prontoqa_test),
        args.model_name,
        device,
        dtype,
        n_examples=args.n_proofs,
        out_dir=out_dir,
    )

    # Phase 4: Non-CODI Track A / M1 / M2 checkpoints from Tables 4, 5, and 6
    if args.include_tables_456 and not args.skip_tables_456:
        for spec in TABLE456_SPECS:
            saved_gh_p = out_dir / "gsm_hard" / spec.name / "metrics_gsm_hard.json"
            if args.resume and saved_gh_p.exists():
                entry = json.loads(saved_gh_p.read_text())
                if entry.get("status") == "ok":
                    summary["runs"].append(entry)
                    print(f"[resume-skip Phase 4] {spec.name} (reused saved metrics_gsm_hard.json)", flush=True)
                    _flush_summary()
                    continue
            elapsed_min = (time.perf_counter() - wall_t0) / 60.0
            if args.max_run_minutes > 0 and elapsed_min >= args.max_run_minutes:
                print(
                    f"[residual-rescores] Soft time cap {args.max_run_minutes:.1f}m reached ({elapsed_min:.1f}m); "
                    f"marking {spec.name} skipped_time_cap",
                    flush=True,
                )
                summary["runs"].append({"name": spec.name, "group": spec.group, "status": "skipped_time_cap"})
                _flush_summary()
                continue
            run_dir = Path("outputs") / spec.name
            expected_file = (
                "colar_final.pt"
                if spec.family == "colar"
                else ("colar_codec_gen_final.pt" if spec.family in ("codec_gen", "peak_dual_gen") else "ckpt_final")
            )
            if not (run_dir / expected_file).exists():
                summary["runs"].append({"name": spec.name, "group": spec.group, "status": "missing_ckpt"})
                _flush_summary()
                continue
            t_s = time.perf_counter()
            try:
                entry = _eval_non_baseline_gsm_hard(
                    spec,
                    run_dir,
                    args.model_name,
                    device,
                    dtype,
                    gsm_hard_exs,
                    batch_size=args.batch_size,
                    out_dir=out_dir,
                    cot_fix_summary=cot_fix_summary,
                )
                entry["elapsed_sec"] = time.perf_counter() - t_s
                summary["runs"].append(entry)
                old_s = f"{entry['old_ref_gsm_hard']*100:.2f}%" if entry["old_ref_gsm_hard"] is not None else "N/A"
                dlt_s = f"{entry['delta_pp']:+.2f}pp" if entry["delta_pp"] is not None else "N/A"
                print(
                    f"[gsm_hard {spec.name}] old={old_s} -> new={entry['new_gsm_hard']*100:.2f}% ({dlt_s}) | "
                    f"dec={entry['metrics']['exact_decimal_accuracy']*100:.2f}% "
                    f"F!=D={entry['metrics']['n_float_vs_decimal_diff']} | {entry['elapsed_sec']:.1f}s",
                    flush=True,
                )
            except Exception as exc:
                _cleanup(device)
                summary["runs"].append(
                    {"name": spec.name, "group": spec.group, "status": f"error: {type(exc).__name__}: {exc}"}
                )
                print(f"[gsm_hard {spec.name}] ERROR: {type(exc).__name__}: {exc}", flush=True)
            _flush_summary()

    _flush_summary()
    print("\n" + _format_gsm_hard_txt(summary), flush=True)
    n_err = sum(1 for r in summary["runs"] if str(r.get("status", "")).startswith("error:"))
    if n_err > 0:
        raise RuntimeError(f"{n_err} Table 4-6 rescore(s) failed; inspect gsm_hard_summary.json")


if __name__ == "__main__":
    main()
