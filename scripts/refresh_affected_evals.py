"""Refresh eval-only metrics for previously affected M3 logic (ProntoQA/ProsQA) & CODI checkpoints."""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
from typing import Dict, List

import torch

from dlm.data.gsm8k_aug import load_gsm8k_aug_splits
from dlm.data.prontoqa_nl import load_prontoqa_nl_split
from dlm.data.prosqa import load_prosqa_split
from dlm.models.codec_colar_gen import CodecTargetCoLaR
from dlm.train.train_codi import build_codi_model, evaluate_codi
from dlm.train.train_colar_codec_gen import evaluate_codec_colar_gen, load_frozen_codec
from dlm.train.train_llm_codec import evaluate_chunk_local_ceiling

DEFAULT_MODEL = "/mnt/beegfs/bulk/mirror/jsz45/colar/models/llms/Llama-3.2-1B-Instruct"


def _detect_dataset(dir_name: str, cfg: Dict[str, object]) -> str:
    ds = str(cfg.get("dataset", "")).lower()
    if ds in ("gsm8k", "prontoqa", "prosqa"):
        return ds
    low = dir_name.lower()
    if "prontoqa" in low:
        return "prontoqa"
    if "prosqa" in low:
        return "prosqa"
    return "gsm8k"


def _load_splits(dataset: str, cfg: Dict[str, object]):
    if dataset == "prontoqa":
        return {
            "validation": load_prontoqa_nl_split("valid", local_path=str(cfg.get("prontoqa_val", "data/prontoqa/prontoqa_valid.json"))),
            "test": load_prontoqa_nl_split("test", local_path=str(cfg.get("prontoqa_test", "data/prontoqa/prontoqa_test.json"))),
        }
    if dataset == "prosqa":
        return {
            "validation": load_prosqa_split("valid", local_path=str(cfg.get("prosqa_val", "data/prosqa/prosqa_valid.json"))),
            "test": load_prosqa_split("test", local_path=str(cfg.get("prosqa_test", "data/prosqa/prosqa_test.json"))),
        }
    return load_gsm8k_aug_splits(mode="cot", seed=int(cfg.get("seed", 0)))


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text)
    tmp.replace(path)


def _cleanup(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def refresh_stage1_codec(d: Path, device: torch.device, base_dtype, amp_dtype, model_name: str = DEFAULT_MODEL) -> None:
    from transformers import AutoTokenizer

    ckpt_p = d / "codec_final.pt"
    metrics_p = d / "codec_metrics.json"
    if not ckpt_p.exists():
        print(f"[skip] missing {ckpt_p}")
        return
    codec = load_frozen_codec(str(ckpt_p), device, base_dtype, model_name_override=model_name)
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    prev = json.loads(metrics_p.read_text()) if metrics_p.exists() else {}
    ds_name = _detect_dataset(d.name, prev)
    splits = _load_splits(ds_name, prev)

    dev_m = evaluate_chunk_local_ceiling(codec, tok, splits["validation"], device, 16, amp_dtype)
    test_m = evaluate_chunk_local_ceiling(codec, tok, splits["test"], device, 16, amp_dtype)
    prev["dev_ceiling"] = dev_m
    prev["test_ceiling"] = test_m
    prev["gate_passed"] = bool(dev_m["step_exact_accuracy"] >= float(prev.get("gate_threshold", 0.95)))
    _atomic_write_text(metrics_p, json.dumps(prev, indent=2))
    dec = test_m["decodability"]
    print(
        f"[stage1 {d.name}] Dev StepExact={dev_m['step_exact_accuracy']*100:.2f}% | "
        f"Test StepExact={test_m['step_exact_accuracy']*100:.2f}% | "
        f"ValidStep={dec['valid_step_rate']*100:.2f}% | StepVal={dec['step_value_decodability']*100:.2f}%",
        flush=True,
    )
    del codec
    _cleanup(device)


def refresh_stage2_gen(d: Path, device: torch.device, base_dtype, model_name: str = DEFAULT_MODEL) -> None:
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ckpt_p = d / "colar_codec_gen_final.pt"
    if not ckpt_p.exists():
        print(f"[skip] missing {ckpt_p}")
        return
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    ds_name = _detect_dataset(d.name, cfg)
    splits = _load_splits(ds_name, cfg)
    metrics_p = d / f"metrics_{ds_name}.json"
    prev = json.loads(metrics_p.read_text()) if metrics_p.exists() else {}

    codec = load_frozen_codec(cfg["codec_ckpt"], device, base_dtype, model_name_override=model_name)
    ctok = AutoTokenizer.from_pretrained(model_name)
    if ctok.pad_token is None:
        ctok.pad_token = ctok.eos_token
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.add_special_tokens({"pad_token": "[PAD]"})

    base = AutoModelForCausalLM.from_pretrained(model_name, dtype=base_dtype)
    base.resize_token_embeddings(len(tok))
    base.config.use_cache = False
    base.generation_config.pad_token_id = tok.pad_token_id
    base.generation_config.eos_token_id = tok.eos_token_id

    mods_str = str(cfg.get("target_modules", "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"))
    mods = [m.strip() for m in mods_str.split(",") if m.strip()]
    lcfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=int(cfg["lora_r"]),
        lora_alpha=int(cfg["lora_alpha"]),
        lora_dropout=0.05,
        target_modules=mods,
    )
    llm = get_peft_model(base, lcfg)
    model = CodecTargetCoLaR(
        llm=llm,
        tokenizer=tok,
        codec=codec,
        codec_tokenizer=ctok,
        max_cot_len=codec.cfg.max_cot_len,
        max_q_len=int(cfg.get("max_q_len", 512)),
    ).to(device)
    model.load_state_dict(ck["state_dict"], strict=False)

    max_lat_fwd = int(cfg.get("max_n_latent_forward", 160 if codec.cfg.R == 1 else 64))
    res = evaluate_codec_colar_gen(
        model,
        splits["test"],
        batch_size=int(cfg.get("eval_batch_size", 16)),
        max_n_latent_forward=max_lat_fwd,
        eval_teacher_forced=True,
    )
    for k in ("updates", "batch_size", "tokens_seen"):
        if k in prev:
            res[k] = prev[k]
    _atomic_write_text(metrics_p, json.dumps(res, indent=2))

    tf_step = res["teacher_forced_trace"]["step_exact_accuracy"] * 100.0
    fr_trace = res["codec_decoded_trace"]
    dec_m = res.get("decodability", {})
    c_strat = getattr(codec.cfg, "chunk_strategy", "fixed")
    causal_q = getattr(codec.cfg, "causal_with_question", False)
    scope = (
        f"compute_aware({getattr(codec.cfg, 'c_expr', 12)},{getattr(codec.cfg, 'c_res', 4)})"
        if c_strat == "compute_aware"
        else ("chunk_local" if codec.cfg.chunk_local else ("causal_with_q" if causal_q else "causal"))
    )
    ds_label = {"prosqa": "ProsQA", "prontoqa": "ProntoQA"}.get(ds_name, "GSM8K")
    summary = (
        f"Codec ({scope}) + CoLaR Generator (R={codec.cfg.R}, ds={ds_name}, seed={cfg.get('seed', 0)}, mods={mods_str})\n"
        f"Budget             : Updates={res.get('updates', 0)} | Batch={res.get('batch_size', 256)} | Tokens={res.get('tokens_seen', 0):,}\n"
        f"{ds_label} Test E2E Ans: {res['answer_accuracy']*100:.2f}% (#L={res['mean_n_latent_forward']:.2f}, KV={res['mean_kv_tokens']:.1f} tok / {res['mean_kv_kb']:.1f} KB, Lat={res['ms_per_sample']:.1f} ms/ex)\n"
        f"{ds_label} Trace Steps : TF Step={tf_step:.2f}% | FR Step={fr_trace['step_exact_accuracy']*100:.2f}% | StepFullDecod={dec_m.get('full_step_decodability', 0.0)*100:.2f}% | ProbAllSteps={dec_m.get('problem_full_step_decodability', 0.0)*100:.2f}% | ValidStep={dec_m.get('valid_step_rate', 0.0)*100:.2f}% | FR Errors={fr_trace['error_type_counts']}\n"
        f"Pass Gate (~>=50%) : {'PASS' if res['answer_accuracy'] >= 0.48 else 'FAIL'}\n"
    )
    _atomic_write_text(d / "summary.txt", summary)
    if d.parent.name == "outputs":
        _atomic_write_text(d.parent / f"{d.name}.txt", summary)
    print(f"[stage2 {d.name}] {ds_label} E2E={res['answer_accuracy']*100:.2f}% | ValidStep={dec_m.get('valid_step_rate', 0.0)*100:.2f}% | StepVal={dec_m.get('step_value_decodability', 0.0)*100:.2f}%", flush=True)
    del model, llm, base, codec
    _cleanup(device)


def refresh_codi(d: Path, device: torch.device, base_dtype, model_name: str = DEFAULT_MODEL) -> None:
    ckpt_p = d / "codi_final.pt"
    if not ckpt_p.exists():
        print(f"[skip] missing {ckpt_p}")
        return
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    ds_name = _detect_dataset(d.name, cfg)
    if ds_name not in ("prontoqa", "prosqa"):
        print(f"[skip] refresh_codi supports prontoqa/prosqa logic checkpoints (got {ds_name} for {d.name})")
        return
    splits = _load_splits(ds_name, cfg)

    mods = [m.strip() for m in str(cfg.get("target_modules", "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")).split(",") if m.strip()]
    model = build_codi_model(
        model_name=model_name,
        device=device,
        base_dtype=base_dtype,
        n_latents=int(cfg.get("n_latents", 6)),
        student_weight=float(cfg.get("student_weight", 1.0)),
        teacher_weight=float(cfg.get("teacher_weight", 1.0)),
        kd_weight=float(cfg.get("kd_weight", 20.0)),
        lora_r=int(cfg.get("lora_r", 128)),
        lora_alpha=int(cfg.get("lora_alpha", 32)),
        gradient_checkpointing=False,
        target_modules=mods,
        use_proj=not bool(cfg.get("no_proj", False)),
    )
    model.load_state_dict(ck["state_dict"], strict=False)
    res = evaluate_codi(model, splits["test"], batch_size=int(cfg.get("eval_batch_size", 16)))
    (d / f"metrics_{ds_name}.json").write_text(json.dumps(res, indent=2))
    ds_label = "ProsQA" if ds_name == "prosqa" else "ProntoQA"
    summary = (
        f"M3 CODI {ds_label} (k={cfg.get('n_latents', 6)}, ep={cfg.get('epochs', 15)}, s={cfg.get('seed', 0)})\n"
        f"{ds_label} Test Ans Acc : {res['answer_accuracy']*100:.2f}% (#L={res['mean_n_latent_forward']:.2f}, KV={res['mean_kv_kb']:.1f} KB)\n"
    )
    (d / "summary.txt").write_text(summary)
    print(f"[codi {d.name}] {ds_label} E2E={res['answer_accuracy']*100:.2f}% | KV={res['mean_kv_tokens']:.1f} tok / {res['mean_kv_kb']:.1f} KB", flush=True)
    del model
    _cleanup(device)


def main():
    p = argparse.ArgumentParser(description="Refresh eval-only outputs affected by fixed bugs.")
    p.add_argument("--model-name", default=DEFAULT_MODEL)
    p.add_argument("--stage1-dirs", nargs="*", default=[])
    p.add_argument("--stage2-dirs", nargs="*", default=[])
    p.add_argument("--codi-dirs", nargs="*", default=[])
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    base_dtype = amp_dtype if device.type == "cuda" else torch.float32

    for path_s in args.stage1_dirs:
        refresh_stage1_codec(Path(path_s), device, base_dtype, amp_dtype, model_name=args.model_name)
    for path_s in args.stage2_dirs:
        refresh_stage2_gen(Path(path_s), device, base_dtype, model_name=args.model_name)
    for path_s in args.codi_dirs:
        refresh_codi(Path(path_s), device, base_dtype, model_name=args.model_name)


if __name__ == "__main__":
    main()
