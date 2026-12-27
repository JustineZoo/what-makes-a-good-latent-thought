#!/usr/bin/env python3
"""Standalone read-only GSM-Symbolic OOD evaluator across all GSM-trained architectures.

Evaluates completed GSM8K-Aug checkpoints on apple/GSM-Symbolic (config="main", test split,
n=5,000 = 100 GSM8K templates x 50 symbolic instantiations) by reusing:
  - dlm/data/ood_math.py (load_ood_math_split_with_meta, pinned HF revision)
  - canonical evaluate_* functions from dlm/train/*.py (identical prompting/extraction/Decimal scoring)

Writes strictly under --out-dir (default: outputs/gsm_symbolic_eval/) and never modifies
existing checkpoint directories or metrics_ood.json files.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from dlm.data.ood_math import (
    DEFAULT_GSM_SYMBOLIC_LOCAL_PATH,
    _DEFAULT_HF_REVISIONS,
    load_ood_math_split_with_meta,
)
from dlm.eval.gsm8k_metrics import extract_final_answer_text, parse_decimal

DEFAULT_MODEL = "meta-llama/Llama-3.2-1B-Instruct"
DEFAULT_OUT_DIR = "outputs/gsm_symbolic_eval"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text)
    tmp.replace(path)


def _atomic_write_json(path: Path, obj: Mapping[str, Any]) -> None:
    _atomic_write_text(path, json.dumps(obj, indent=2) + "\n")


def _cleanup(device) -> None:
    import torch

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _query_env_meta(device) -> Dict[str, Any]:
    import torch

    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    cap = list(torch.cuda.get_device_capability(device)) if device.type == "cuda" else [0, 0]
    try:
        gpu_smi = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=10,
        ).strip().splitlines()[0]
    except Exception:
        gpu_smi = "unavailable"
    return {
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
        "hostname": socket.gethostname(),
        "gpu_name": gpu_name,
        "gpu_smi": gpu_smi,
        "cuda_capability": cap,
        "torch_version": torch.__version__,
    }


def _resolve_local_path(explicit_path: Optional[str]) -> Optional[str]:
    if explicit_path is not None:
        return explicit_path
    if DEFAULT_GSM_SYMBOLIC_LOCAL_PATH.exists():
        return str(DEFAULT_GSM_SYMBOLIC_LOCAL_PATH)
    return None


def load_gsm_symbolic_with_meta(
    local_path: Optional[str] = None,
    max_examples: Optional[int] = None,
    revision: Optional[str] = None,
) -> Tuple[List[Any], List[Dict[str, Any]], str]:
    """Load GSM-Symbolic (main) examples, aligned metadata rows, and data SHA/revision tag."""
    resolved = _resolve_local_path(local_path)
    if resolved is not None:
        p = Path(resolved)
        if not p.exists():
            raise FileNotFoundError(f"GSM-Symbolic data file not found: {p}")
        data_sha = hashlib.sha256(p.read_bytes()).hexdigest()
    else:
        rev = revision or _DEFAULT_HF_REVISIONS["gsm_symbolic"]
        data_sha = f"hf:apple/GSM-Symbolic:main@{rev}"

    examples, meta_rows = load_ood_math_split_with_meta(
        "gsm_symbolic",
        local_path=resolved,
        max_examples=max_examples,
        revision=revision,
    )
    if len(examples) != len(meta_rows):
        raise RuntimeError(f"GSM-Symbolic metadata misalignment: {len(examples)} examples vs {len(meta_rows)} meta rows")
    return examples, meta_rows, data_sha


def summarize_values(values: Sequence[float]) -> Dict[str, Any]:
    """Compute mean, population std (ddof=0), sample std (ddof=1), min, and max."""
    vals = [float(v) for v in values]
    n = len(vals)
    if n == 0:
        return {"n": 0, "mean": None, "std_ddof0": None, "std_ddof1": None, "min": None, "max": None, "values": []}
    mean = sum(vals) / n
    ss = sum((v - mean) ** 2 for v in vals)
    return {
        "n": n,
        "mean": mean,
        "std_ddof0": math.sqrt(ss / n),
        "std_ddof1": math.sqrt(ss / (n - 1)) if n > 1 else 0.0,
        "min": min(vals),
        "max": max(vals),
        "values": vals,
    }


def _summarize_grouped_accuracy(
    rows: Sequence[Mapping[str, Any]],
    meta_rows: Sequence[Mapping[str, Any]],
    group_key: str,
) -> Dict[str, Any]:
    by_group: Dict[Any, List[int]] = defaultdict(list)
    for r, m in zip(rows, meta_rows):
        gk = m.get(group_key)
        if gk is None:
            continue
        by_group[gk].append(int(bool(r["answer_correct"])))
    if not by_group:
        return {"group_key": group_key, "n_groups": 0, "mean": None, "std_ddof0": None, "std_ddof1": None}
    group_accs = [sum(vs) / len(vs) for _, vs in sorted(by_group.items(), key=lambda kv: str(kv[0]))]
    stats = summarize_values(group_accs)
    return {
        "group_key": group_key,
        "n_groups": stats["n"],
        "mean": stats["mean"],
        "std_ddof0": stats["std_ddof0"],
        "std_ddof1": stats["std_ddof1"],
        "min": stats["min"],
        "max": stats["max"],
    }


def summarize_gsm_symbolic_groups(
    rows: Sequence[Mapping[str, Any]],
    meta_rows: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Compute Apple GSM-Symbolic per-instance (50 sets) and per-template (100 original_id) stats."""
    if len(rows) != len(meta_rows):
        raise ValueError(f"Row/meta length mismatch: {len(rows)} vs {len(meta_rows)}")
    return {
        "per_instance": _summarize_grouped_accuracy(rows, meta_rows, "instance"),
        "per_template": _summarize_grouped_accuracy(rows, meta_rows, "original_id"),
    }


def compute_prediction_diagnostics(rows: Sequence[Mapping[str, Any]], is_baseline: bool) -> Dict[str, Any]:
    """Compute parseable-decimal count and empty generation rate from saved JSONL rows."""
    n = len(rows)
    n_parsed = 0
    n_empty = 0
    for r in rows:
        if is_baseline:
            txt = str(r.get("pred_text", ""))
            cand = extract_final_answer_text(txt)
        else:
            txt = str(r.get("raw_pred", ""))
            cand = extract_final_answer_text(f"#### {r.get('extracted', '')}")
        if not txt.strip():
            n_empty += 1
        if parse_decimal(cand) is not None:
            n_parsed += 1
    return {
        "n": n,
        "exact_decimal_parsed": n_parsed,
        "empty_gen_count": n_empty,
        "empty_gen_rate": (n_empty / n) if n > 0 else 0.0,
    }


def detect_model_family(run_dir: Path) -> str:
    """Detect checkpoint architecture family from files and cfg metadata inside run_dir."""
    if (run_dir / "codi_final.pt").exists():
        return "codi"
    if (run_dir / "colar_final.pt").exists():
        return "colar"
    if (run_dir / "mtp_final.pt").exists():
        return "mtp"
    if (run_dir / "colar_codec_gen_final.pt").exists():
        import torch

        ck = torch.load(run_dir / "colar_codec_gen_final.pt", map_location="cpu", weights_only=False)
        cfg = ck.get("cfg", {}) if isinstance(ck, dict) else {}
        if "entropy_cache_dir" in cfg or "entropy_hybrid" in run_dir.name.lower():
            return "entropy_hybrid"
        codec_ckpt = str(cfg.get("codec_ckpt", "")).lower()
        if "peak_dual" in codec_ckpt or "peak_dual" in run_dir.name.lower():
            return "peak_dual_gen"
        return "codec_gen"
    if (run_dir / "ckpt_final").exists():
        mp = run_dir / "metrics.json"
        if mp.exists():
            try:
                mode = str(json.loads(mp.read_text()).get("mode", "")).lower()
                if mode == "no_cot":
                    return "baseline_nocot"
                if mode == "cot":
                    return "baseline_cot"
            except Exception:
                pass
        return "baseline_nocot" if "nocot" in run_dir.name.lower() or "no_cot" in run_dir.name.lower() else "baseline_cot"
    raise FileNotFoundError(f"Could not detect recognized GSM checkpoint inside {run_dir}")


def _resolve_max_lat_fwd(cfg: Mapping[str, Any], default_r: int) -> int:
    raw = cfg.get("max_n_latent_forward")
    if raw is not None and int(raw) > 0:
        return int(raw)
    return 160 if int(default_r) == 1 else 64


def _resolve_max_q_len(cfg: Mapping[str, Any], default: int = 512) -> int:
    raw = cfg.get("max_q_len")
    return int(raw) if raw is not None and int(raw) > 0 else default


def _check_prompt_lengths(examples: Sequence[Any], tokenizer, max_q_len: int) -> Dict[str, Any]:
    q_lens = [len(tokenizer.encode(ex.question.strip(), add_special_tokens=False)) for ex in examples]
    p_lens = [len(tokenizer.encode(ex.prompt, add_special_tokens=True)) for ex in examples]
    return {
        "max_question_tokens": max(q_lens) if q_lens else 0,
        "max_prompt_tokens_with_bos": max(p_lens) if p_lens else 0,
        "max_q_len_cfg": max_q_len,
        "n_question_over_max_q_len": sum(1 for x in q_lens if x > max_q_len),
    }


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def _read_id_acc(run_dir: Path, family: str) -> Optional[float]:
    fname = "metrics.json" if family.startswith("baseline_") else "metrics_gsm8k.json"
    mp = run_dir / fname
    if not mp.exists():
        return None
    try:
        data = json.loads(mp.read_text())
        if isinstance(data.get("test"), dict) and "answer_accuracy" in data["test"]:
            return float(data["test"]["answer_accuracy"])
        if "answer_accuracy" in data:
            return float(data["answer_accuracy"])
    except Exception:
        return None
    return None


def _eval_one_dir(
    run_dir: Path,
    family: str,
    examples: Sequence[Any],
    meta_rows: Sequence[Mapping[str, Any]],
    out_dir: Path,
    model_name: str,
    batch_size: int,
    device,
    dtype,
    data_sha256: str,
    allow_failed_gate: bool = False,
    skip_existing: bool = False,
) -> Dict[str, Any]:
    import torch

    res_dir = out_dir / run_dir.name
    summary_path = res_dir / "metrics_gsm_symbolic.json"
    if skip_existing and summary_path.exists():
        cached = json.loads(summary_path.read_text())
        print(f"[gsm_symbolic skip] loaded {summary_path} (acc={cached['answer_accuracy']*100:.2f}%)", flush=True)
        return cached

    res_dir.mkdir(parents=True, exist_ok=True)
    preds_path = res_dir / "preds_gsm_symbolic.jsonl"
    env_meta = _query_env_meta(device)
    t0 = time.perf_counter()
    recipe_tag: Optional[str] = None
    max_q_len = 512
    len_audit: Dict[str, Any] = {}
    metrics: Dict[str, Any]

    print(
        f"[gsm_symbolic] START {run_dir.name} (family={family}, n={len(examples)}, bs={batch_size}, "
        f"dtype={dtype}, gpu={env_meta['gpu_smi']})",
        flush=True,
    )

    if family in ("baseline_cot", "baseline_nocot"):
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from dlm.train.train_llm_baseline import evaluate_split

        max_new = 160 if family == "baseline_cot" else 32
        max_q_len = 768
        tok = AutoTokenizer.from_pretrained(model_name)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        len_audit = _check_prompt_lengths(examples, tok, max_q_len=max_q_len)
        base = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
        model = PeftModel.from_pretrained(base, str(run_dir / "ckpt_final")).to(device)
        model.eval()
        metrics = evaluate_split(
            model,
            tok,
            list(examples),
            device,
            batch_size=batch_size,
            max_new_tokens=max_new,
            amp_dtype=dtype,
            grad_ckpt=False,
            save_preds_path=str(preds_path),
        )
        metrics["wall_clock_sec"] = time.perf_counter() - t0
        metrics["ms_per_sample"] = (metrics["wall_clock_sec"] / max(1, len(examples))) * 1000.0
        metrics["n_evaluated"] = len(examples)
        del model, base
        _cleanup(device)

    elif family == "colar":
        from dlm.train.train_phase2_colar import build_colar_model, evaluate_phase2_colar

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
            lora_r=int(cfg.get("lora_r") or 128),
            lora_alpha=int(cfg.get("lora_alpha") or 32),
            base_dtype=dtype,
            device=device,
            gradient_checkpointing=False,
            target_modules=mods,
            identical_tokens=bool(cfg.get("identical_tokens", False)),
            chunk_strategy=cfg.get("chunk_strategy"),
            c_expr=int(cfg.get("c_expr") or 12),
            c_res=int(cfg.get("c_res") or 4),
            max_cot_len=int(cfg.get("max_cot_len") or 160),
            r_min=int(cfg.get("r_min") or 2),
            r_max=int(cfg.get("r_max") or 8),
            r_tail_max=int(cfg.get("r_tail_max") or 6),
            surprisal_tau=float(cfg.get("surprisal_tau") or 0.0),
            surprisal_tau_setup=float(cfg.get("surprisal_tau_setup") or 40.0),
            surprisal_is_nl=bool(cfg.get("surprisal_is_nl", False)),
        )
        model.load_state_dict(ck["state_dict"], strict=False)
        max_lat_fwd = _resolve_max_lat_fwd(cfg, default_r=int(cfg.get("c", 5)))
        len_audit = _check_prompt_lengths(examples, model.tokenizer, max_q_len=max_q_len)
        metrics = evaluate_phase2_colar(
            model,
            examples,
            batch_size=batch_size,
            max_n_latent_forward=max_lat_fwd,
            save_preds_path=str(preds_path),
        )
        del model
        _cleanup(device)

    elif family in ("codec_gen", "peak_dual_gen"):
        from peft import LoraConfig, TaskType, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from dlm.models.codec_colar_gen import CodecTargetCoLaR
        from dlm.models.peak_dual_codec import PeakDualCodecTargetCoLaR, load_frozen_peak_dual_codec
        from dlm.train.train_colar_codec_gen import evaluate_codec_colar_gen
        from dlm.train.train_llm_generator import load_frozen_codec

        ck = torch.load(run_dir / "colar_codec_gen_final.pt", map_location="cpu", weights_only=False)
        cfg = dict(ck["cfg"])
        if family == "peak_dual_gen":
            codec = load_frozen_peak_dual_codec(
                cfg["codec_ckpt"], device, dtype, model_name_override=model_name, allow_failed_gate=allow_failed_gate
            )
        else:
            codec = load_frozen_codec(
                cfg["codec_ckpt"], device, dtype, model_name_override=model_name, allow_failed_gate=allow_failed_gate
            )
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
        max_q_len = int(cfg.get("max_q_len") or 512)
        if family == "peak_dual_gen":
            model = PeakDualCodecTargetCoLaR(
                llm=llm,
                tokenizer=tok,
                codec=codec,
                codec_tokenizer=ctok,
                max_cot_len=codec.cfg.max_cot_len,
                max_q_len=max_q_len,
                peak_dual_store=None,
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
        max_lat_fwd = _resolve_max_lat_fwd(cfg, default_r=int(getattr(codec.cfg, "R", 5)))
        len_audit = _check_prompt_lengths(examples, model.tokenizer, max_q_len=max_q_len)
        metrics = evaluate_codec_colar_gen(
            model,
            examples,
            batch_size=batch_size,
            max_n_latent_forward=max_lat_fwd,
            eval_teacher_forced=False,
            save_preds_path=str(preds_path),
        )
        del model, llm, base, codec
        _cleanup(device)

    elif family == "entropy_hybrid":
        from peft import LoraConfig, TaskType, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from dlm.models.entropy_hybrid import EntropyHybridGenerator, load_frozen_entropy_hybrid_codec
        from dlm.train.train_entropy_hybrid_gen import evaluate_entropy_hybrid_gen

        ck = torch.load(run_dir / "colar_codec_gen_final.pt", map_location="cpu", weights_only=False)
        cfg = dict(ck["cfg"])
        codec = load_frozen_entropy_hybrid_codec(
            cfg["codec_ckpt"], device, dtype, model_name_override=model_name, allow_failed_gate=allow_failed_gate
        )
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
        model = EntropyHybridGenerator(
            llm=llm,
            tokenizer=tok,
            codec=codec,
            codec_tokenizer=ctok,
            hybrid_store=None,
            max_cot_len=codec.cfg.max_cot_len,
        ).to(device)
        model.load_state_dict(ck["state_dict"], strict=False)
        max_steps = int(cfg.get("max_n_hybrid_steps") or 0) or 64
        len_audit = _check_prompt_lengths(examples, model.tokenizer, max_q_len=max_q_len)
        metrics = evaluate_entropy_hybrid_gen(
            model,
            examples,
            batch_size=batch_size,
            max_n_hybrid_steps=max_steps,
            eval_teacher_forced=False,
            save_preds_path=str(preds_path),
        )
        del model, llm, base, codec
        _cleanup(device)

    elif family == "mtp":
        from dlm.train.train_phase2_token_mtp import build_token_mtp_model, evaluate_phase2_token_mtp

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
        len_audit = _check_prompt_lengths(examples, model.tokenizer, max_q_len=max_q_len)
        metrics = evaluate_phase2_token_mtp(
            model,
            examples,
            batch_size=batch_size,
            save_preds_path=str(preds_path),
        )
        del model
        _cleanup(device)

    elif family == "codi":
        from dlm.train.train_codi import build_codi_model, codi_build_kwargs_from_cfg, evaluate_codi

        ck = torch.load(run_dir / "codi_final.pt", map_location="cpu", weights_only=False)
        cfg = dict(ck.get("cfg", {}))
        build_kw = codi_build_kwargs_from_cfg(cfg)
        recipe_tag = str(build_kw.get("recipe", "legacy"))
        if recipe_tag == "legacy":
            print(f"[WARN] {run_dir.name} uses CODI recipe='legacy' (non-faithful).", flush=True)
        model = build_codi_model(
            model_name=model_name,
            base_dtype=dtype,
            device=device,
            gradient_checkpointing=False,
            **build_kw,
        )
        model.load_state_dict(ck["state_dict"], strict=False)
        len_audit = _check_prompt_lengths(examples, model.tokenizer, max_q_len=max_q_len)
        metrics = evaluate_codi(
            model,
            examples,
            batch_size=batch_size,
            save_preds_path=str(preds_path),
        )
        del model
        _cleanup(device)

    else:
        raise ValueError(f"Unsupported architecture family: {family!r}")

    saved_rows = _read_jsonl(preds_path)
    group_stats = summarize_gsm_symbolic_groups(saved_rows, meta_rows)
    diag_stats = compute_prediction_diagnostics(saved_rows, is_baseline=family.startswith("baseline_"))
    id_acc = _read_id_acc(run_dir, family)
    acc = float(metrics["answer_accuracy"])

    entry: Dict[str, Any] = {
        "name": run_dir.name,
        "run_dir": str(run_dir),
        "family": family,
        "recipe": recipe_tag,
        "dataset": "apple/GSM-Symbolic (config=main, split=test)",
        "data_sha256": data_sha256,
        "n_evaluated": len(examples),
        "answer_accuracy": acc,
        "id_gsm8k_aug_acc": id_acc,
        "delta_vs_id_pp": ((acc - id_acc) * 100.0) if id_acc is not None else None,
        "group_stats": group_stats,
        "diagnostics": diag_stats,
        "prompt_length_audit": len_audit,
        "metrics": metrics,
        "preds_path": str(preds_path),
        "dtype": str(dtype),
        "batch_size": batch_size,
        **env_meta,
    }
    _atomic_write_json(summary_path, entry)

    inst = group_stats["per_instance"]
    inst_str = f"inst={inst['mean']*100:.2f}±{inst['std_ddof1']*100:.2f}% (ddof=1, k={inst['n_groups']})" if inst["mean"] is not None else "inst=N/A"
    id_str = f"ID={id_acc*100:.2f}% ({entry['delta_vs_id_pp']:+.2f}pp)" if id_acc is not None else "ID=N/A"
    print(
        f"[gsm_symbolic] DONE {run_dir.name}: acc={acc*100:.2f}% | {inst_str} | {id_str} | "
        f"parsed={diag_stats['exact_decimal_parsed']}/{diag_stats['n']} | wall={metrics['wall_clock_sec']:.1f}s",
        flush=True,
    )
    return entry


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Standalone GSM-Symbolic evaluator across all GSM-trained architectures")
    p.add_argument("--model-name", default=DEFAULT_MODEL)
    p.add_argument("--gsm-symbolic-path", default=None, help="Optional local apple/GSM-Symbolic main/test.jsonl path")
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-examples", type=int, default=None, help="Optional cap for smoke checks")
    p.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--allow-failed-gate", action="store_true")
    p.add_argument("--run-dirs", nargs="*", default=[], help="Auto-detect architecture family for each run directory")
    p.add_argument("--baseline-dirs", nargs="*", default=[])
    p.add_argument("--colar-dirs", nargs="*", default=[])
    p.add_argument("--codec-gen-dirs", nargs="*", default=[])
    p.add_argument("--peak-dual-dirs", nargs="*", default=[])
    p.add_argument("--entropy-hybrid-dirs", nargs="*", default=[])
    p.add_argument("--mtp-dirs", nargs="*", default=[])
    p.add_argument("--codi-dirs", nargs="*", default=[])
    return p.parse_args(argv)


def _resolve_dtype(dtype_arg: str, device):
    import torch

    if dtype_arg == "bf16":
        return torch.bfloat16
    if dtype_arg == "fp16":
        return torch.float16
    if dtype_arg == "fp32":
        return torch.float32
    if device.type == "cuda":
        use_bf16 = torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
        return torch.bfloat16 if use_bf16 else torch.float16
    return torch.float32


def main(argv: Optional[Sequence[str]] = None) -> None:
    import torch

    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    targets: List[Tuple[Path, str]] = []
    for d_s in args.run_dirs:
        p = Path(d_s)
        targets.append((p, detect_model_family(p)))
    for d_s in args.baseline_dirs:
        p = Path(d_s)
        fam = detect_model_family(p)
        if not fam.startswith("baseline_"):
            raise ValueError(f"Expected baseline dir for {p}, detected {fam!r}")
        targets.append((p, fam))
    for d_s in args.colar_dirs:
        targets.append((Path(d_s), "colar"))
    for d_s in args.codec_gen_dirs:
        targets.append((Path(d_s), "codec_gen"))
    for d_s in args.peak_dual_dirs:
        targets.append((Path(d_s), "peak_dual_gen"))
    for d_s in args.entropy_hybrid_dirs:
        targets.append((Path(d_s), "entropy_hybrid"))
    for d_s in args.mtp_dirs:
        targets.append((Path(d_s), "mtp"))
    for d_s in args.codi_dirs:
        targets.append((Path(d_s), "codi"))

    if not targets:
        raise ValueError("Provide at least one checkpoint directory via --run-dirs or --*-dirs")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = _resolve_dtype(args.dtype, device)
    examples, meta_rows, data_sha = load_gsm_symbolic_with_meta(
        local_path=args.gsm_symbolic_path,
        max_examples=args.max_examples,
    )
    print(f"[gsm_symbolic] Namespace={args}", flush=True)
    print(f"[gsm_symbolic] loaded={len(examples)} sha={data_sha} device={device} dtype={dtype}", flush=True)

    results: List[Dict[str, Any]] = []
    for run_dir, family in targets:
        entry = _eval_one_dir(
            run_dir=run_dir,
            family=family,
            examples=examples,
            meta_rows=meta_rows,
            out_dir=out_dir,
            model_name=args.model_name,
            batch_size=args.batch_size,
            device=device,
            dtype=dtype,
            data_sha256=data_sha,
            allow_failed_gate=args.allow_failed_gate,
            skip_existing=args.skip_existing,
        )
        results.append(entry)

    agg = {
        "namespace": vars(args),
        "data_sha256": data_sha,
        "n_evaluated": len(examples),
        "dtype": str(dtype),
        "results": results,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    _atomic_write_json(out_dir / "gsm_symbolic_summary.json", agg)

    lines = [
        "=========================================================================================",
        f" GSM-Symbolic (main/test, n={len(examples)}) Multi-Architecture Summary ({dtype})",
        "=========================================================================================",
    ]
    for r in results:
        inst = r["group_stats"]["per_instance"]
        inst_s = f"{inst['mean']*100:.2f}±{inst['std_ddof1']*100:.2f}% (ddof=1, k={inst['n_groups']})" if inst["mean"] is not None else "N/A"
        id_s = f"{r['id_gsm8k_aug_acc']*100:.2f}% ({r['delta_vs_id_pp']:+.2f}pp)" if r.get("id_gsm8k_aug_acc") is not None else "N/A"
        rec_s = f" [recipe={r['recipe']}]" if r.get("recipe") else ""
        lines.append(
            f"{r['name']:<32s} ({r['family']}{rec_s}) | Ans={r['answer_accuracy']*100:5.2f}% | "
            f"Inst={inst_s} | ID={id_s} | parsed={r['diagnostics']['exact_decimal_parsed']}/{r['diagnostics']['n']}"
        )
    txt = "\n".join(lines) + "\n"
    _atomic_write_text(out_dir / "gsm_symbolic_summary.txt", txt)
    print("\n" + txt, flush=True)


if __name__ == "__main__":
    main()
