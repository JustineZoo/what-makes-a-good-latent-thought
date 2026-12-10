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
from dlm.data.ood_math import load_ood_math_split
from dlm.data.prontoqa_nl import load_prontoqa_nl_split
from dlm.data.prosqa import load_prosqa_split
from dlm.models.codec_colar_gen import CodecTargetCoLaR
from dlm.models.llm_codec import LLMLatentGenerator
from dlm.train.train_codi import build_codi_model, evaluate_codi
from dlm.train.train_colar_codec_gen import evaluate_codec_colar_gen, load_frozen_codec
from dlm.train.train_llm_codec import evaluate_chunk_local_ceiling
from dlm.train.train_llm_generator import evaluate_generator
from dlm.train.train_phase2_colar import build_colar_model, evaluate_phase2_colar

DEFAULT_MODEL = "meta-llama/Llama-3.2-1B-Instruct"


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


def refresh_stage2_gen(
    d: Path,
    device: torch.device,
    base_dtype,
    model_name: str = DEFAULT_MODEL,
    include_ood: bool = True,
) -> None:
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

    ood_res = {}
    if include_ood and ds_name == "gsm8k":
        for ood_name in ["svamp", "gsm_hard", "multiarith"]:
            ood_res[ood_name] = evaluate_codec_colar_gen(
                model,
                load_ood_math_split(ood_name),
                batch_size=int(cfg.get("eval_batch_size", 16)),
                max_n_latent_forward=max_lat_fwd,
                eval_teacher_forced=False,
            )
        _atomic_write_text(d / "metrics_ood.json", json.dumps(ood_res, indent=2))

    tf_step = res["teacher_forced_trace"]["step_exact_accuracy"] * 100.0
    fr_trace = res["codec_decoded_trace"]
    dec_m = res.get("decodability", {})
    c_strat = getattr(codec.cfg, "chunk_strategy", "fixed")
    causal_q = getattr(codec.cfg, "causal_with_question", False)
    res_c = getattr(codec.cfg, "residual_colar", False)
    scope = (
        f"residual_colar lam={getattr(codec.cfg, 'lambda_res', 0.0)}"
        if res_c
        else (
            f"compute_aware({getattr(codec.cfg, 'c_expr', 12)},{getattr(codec.cfg, 'c_res', 4)})"
            if c_strat == "compute_aware"
            else ("chunk_local" if codec.cfg.chunk_local else ("causal_with_q" if causal_q else "causal"))
        )
    )
    ds_label = {"prosqa": "ProsQA", "prontoqa": "ProntoQA"}.get(ds_name, "GSM8K")
    ood_block = (
        f"SVAMP E2E Ans      : {ood_res['svamp']['answer_accuracy']*100:.2f}%\n"
        f"GSM-Hard E2E Ans   : {ood_res['gsm_hard']['answer_accuracy']*100:.2f}%\n"
        f"MultiArith E2E Ans : {ood_res['multiarith']['answer_accuracy']*100:.2f}%\n"
        if ood_res
        else ""
    )
    summary = (
        f"Codec ({scope}) + CoLaR Generator (R={codec.cfg.R}, ds={ds_name}, seed={cfg.get('seed', 0)}, mods={mods_str})\n"
        f"Budget             : Updates={res.get('updates', 0)} | Batch={res.get('batch_size', 256)} | Tokens={res.get('tokens_seen', 0):,}\n"
        f"{ds_label} Test E2E Ans: {res['answer_accuracy']*100:.2f}% (#L={res['mean_n_latent_forward']:.2f}, KV={res['mean_kv_tokens']:.1f} tok / {res['mean_kv_kb']:.1f} KB, Lat={res['ms_per_sample']:.1f} ms/ex)\n"
        f"{ds_label} Trace Steps : TF Step={tf_step:.2f}% | FR Step={fr_trace['step_exact_accuracy']*100:.2f}% | StepFullDecod={dec_m.get('full_step_decodability', 0.0)*100:.2f}% | ProbAllSteps={dec_m.get('problem_full_step_decodability', 0.0)*100:.2f}% | ValidStep={dec_m.get('valid_step_rate', 0.0)*100:.2f}% | FR Errors={fr_trace['error_type_counts']}\n"
        f"{ood_block}"
        f"Pass Gate (~>=50%) : {'PASS' if res['answer_accuracy'] >= 0.48 else 'FAIL'}\n"
    )
    _atomic_write_text(d / "summary.txt", summary)
    if d.parent.name == "outputs":
        _atomic_write_text(d.parent / f"{d.name}.txt", summary)
    ood_msg = (
        f" | OOD=({ood_res['svamp']['answer_accuracy']*100:.2f}/{ood_res['gsm_hard']['answer_accuracy']*100:.2f}/{ood_res['multiarith']['answer_accuracy']*100:.2f})"
        if ood_res
        else ""
    )
    print(f"[stage2 {d.name}] {ds_label} E2E={res['answer_accuracy']*100:.2f}% | ValidStep={dec_m.get('valid_step_rate', 0.0)*100:.2f}% | StepVal={dec_m.get('step_value_decodability', 0.0)*100:.2f}%{ood_msg}", flush=True)
    del model, llm, base, codec
    _cleanup(device)


def refresh_colar(
    d: Path,
    device: torch.device,
    base_dtype,
    model_name: str = DEFAULT_MODEL,
    include_ood: bool = True,
) -> None:
    ckpt_p = d / "colar_final.pt"
    if not ckpt_p.exists():
        print(f"[skip] missing {ckpt_p}")
        return
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    ds_name = _detect_dataset(d.name, cfg)
    splits = _load_splits(ds_name, cfg)
    eval_bs = int(cfg.get("eval_batch_size", 16))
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
        base_dtype=base_dtype,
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
    res = evaluate_phase2_colar(model, splits["test"], batch_size=eval_bs)
    _atomic_write_text(d / f"metrics_{ds_name}.json", json.dumps(res, indent=2))

    if ds_name in ("prontoqa", "prosqa"):
        ds_label = "ProsQA" if ds_name == "prosqa" else "ProntoQA"
        summary = (
            f"Phase 2a CoLaR {ds_label}: {cfg['system']} (Seed={cfg.get('seed', 0)}, mods={','.join(mods)})\n"
            f"{ds_label} Test Ans Acc : {res['answer_accuracy']*100:.2f}% (#L={res['mean_n_latent_forward']:.2f})\n"
        )
        _atomic_write_text(d / "summary.txt", summary)
        print(f"[colar {d.name}] {ds_label} E2E={res['answer_accuracy']*100:.2f}% (#L={res['mean_n_latent_forward']:.2f})", flush=True)
    elif include_ood:
        ood_res = {}
        for ood_name in ["svamp", "gsm_hard", "multiarith"]:
            ood_res[ood_name] = evaluate_phase2_colar(model, load_ood_math_split(ood_name), batch_size=eval_bs)
        try:
            prosqa_path = "data/prosqa/prosqa_test.json" if Path("data/prosqa/prosqa_test.json").exists() else None
            ood_res["prosqa"] = evaluate_phase2_colar(model, load_prosqa_split("test", local_path=prosqa_path), batch_size=eval_bs)
        except Exception as e:
            print(f"Warning: ProsQA evaluation skipped due to {e}")
        _atomic_write_text(d / "metrics_ood.json", json.dumps(ood_res, indent=2))
        prosqa_acc = f"{ood_res['prosqa']['answer_accuracy']*100:.2f}%" if "prosqa" in ood_res else "N/A"
        summary = (
            f"True Phase 2a System: {cfg['system']} (Seed={cfg.get('seed', 0)})\n"
            f"GSM8K Test Ans Acc  : {res['answer_accuracy']*100:.2f}% (#L={res['mean_n_latent_forward']:.2f})\n"
            f"SVAMP Ans Acc       : {ood_res['svamp']['answer_accuracy']*100:.2f}% (#L={ood_res['svamp']['mean_n_latent_forward']:.2f})\n"
            f"GSM-Hard Ans Acc    : {ood_res['gsm_hard']['answer_accuracy']*100:.2f}% (#L={ood_res['gsm_hard']['mean_n_latent_forward']:.2f})\n"
            f"MultiArith Ans Acc  : {ood_res['multiarith']['answer_accuracy']*100:.2f}% (#L={ood_res['multiarith']['mean_n_latent_forward']:.2f})\n"
            f"ProsQA Ans Acc      : {prosqa_acc}\n"
        )
        _atomic_write_text(d / "summary.txt", summary)
        print(
            f"[colar {d.name}] GSM8K={res['answer_accuracy']*100:.2f}% | "
            f"OOD=({ood_res['svamp']['answer_accuracy']*100:.2f}/{ood_res['gsm_hard']['answer_accuracy']*100:.2f}/{ood_res['multiarith']['answer_accuracy']*100:.2f})",
            flush=True,
        )
    else:
        print(f"[colar {d.name}] GSM8K={res['answer_accuracy']*100:.2f}% (#L={res['mean_n_latent_forward']:.2f})", flush=True)
    del model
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


def refresh_flow_gen(
    d: Path,
    codec_ckpt: str,
    device: torch.device,
    base_dtype,
    amp_dtype,
    model_name: str = DEFAULT_MODEL,
    head_inner_steps: int = 4,
    max_q_len: int = 128,
    max_cot_len: int = 160,
    seed: int = 0,
) -> None:
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ckpt_3x = d / "gen_3x.pt"
    if not ckpt_3x.exists():
        print(f"[skip] missing {ckpt_3x}")
        return
    codec = load_frozen_codec(codec_ckpt, device, base_dtype, model_name_override=model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    splits = load_gsm8k_aug_splits(mode="cot", seed=seed)

    base_llm = AutoModelForCausalLM.from_pretrained(model_name, dtype=base_dtype)
    base_llm.config.use_cache = False
    gen_mods = getattr(codec.cfg, "target_modules", None) or [
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"
    ]
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=codec.cfg.lora_r,
        lora_alpha=codec.cfg.lora_alpha,
        lora_dropout=0.05,
        target_modules=gen_mods,
    )
    backbone = get_peft_model(base_llm, lora_cfg)
    gen = LLMLatentGenerator(backbone, d_z=codec.cfg.d_z, head_inner_steps=head_inner_steps).to(device)

    ckpt_1x = d / "gen_1x.pt"
    if ckpt_1x.exists():
        ck1 = torch.load(ckpt_1x, map_location="cpu", weights_only=False)
        gen.load_state_dict(ck1["state_dict"], strict=True)
        m_1x = evaluate_generator(gen, codec, tokenizer, splits["test"], device, 16, max_q_len, max_cot_len, amp_dtype)
        _atomic_write_text(d / "metrics_1x.json", json.dumps(m_1x, indent=2))
        print(
            f"[flow 1x {d.name}] FR Ans={m_1x['free_running']['answer_accuracy']*100:.2f}% | "
            f"FR Step={m_1x['free_running']['step_exact_accuracy']*100:.2f}%",
            flush=True,
        )

    ck3 = torch.load(ckpt_3x, map_location="cpu", weights_only=False)
    gen.load_state_dict(ck3["state_dict"], strict=True)
    m_3x = evaluate_generator(gen, codec, tokenizer, splits["test"], device, 16, max_q_len, max_cot_len, amp_dtype)
    _atomic_write_text(d / "metrics_3x.json", json.dumps(m_3x, indent=2))

    R = codec.cfg.R
    tf, fr = m_3x["teacher_forced"], m_3x["free_running"]
    old_sum = (d / "summary.txt").read_text() if (d / "summary.txt").exists() else ""
    first_line = old_sum.splitlines()[0] if old_sum.strip() else f"Phase 1b Generator R={R} (3x Budget)"
    summary = (
        f"{first_line}\n"
        f"First-Emission Probe (z_0): {m_3x['first_emission_step0_acc']*100:.2f}%\n"
        f"Teacher-Forced Step Acc   : {tf['step_exact_accuracy']*100:.2f}% | Answer Acc = {tf['answer_accuracy']*100:.2f}%\n"
        f"Free-Running Accuracy     : {fr['answer_accuracy']*100:.2f}% | Step Exact = {fr['step_exact_accuracy']*100:.2f}% | "
        f"First-Err = {fr['mean_first_error_pos']:.2f} | Errors = {fr['error_type_counts']}\n"
    )
    _atomic_write_text(d / "summary.txt", summary)
    if d.parent.name == "outputs":
        prefix = "local_flow_gen" if getattr(codec.cfg, "chunk_local", False) else "phase1b_gen"
        _atomic_write_text(d.parent / f"{prefix}_r{R}_s{seed}.txt", summary)
    print(
        f"[flow 3x {d.name}] TF Step={tf['step_exact_accuracy']*100:.2f}% (Ans={tf['answer_accuracy']*100:.2f}%) | "
        f"FR Ans={fr['answer_accuracy']*100:.2f}% | FR Step={fr['step_exact_accuracy']*100:.2f}%",
        flush=True,
    )
    del gen, backbone, base_llm, codec
    _cleanup(device)


def main():
    p = argparse.ArgumentParser(description="Refresh eval-only outputs affected by fixed bugs.")
    p.add_argument("--model-name", default=DEFAULT_MODEL)
    p.add_argument("--stage1-dirs", nargs="*", default=[])
    p.add_argument("--stage2-dirs", nargs="*", default=[])
    p.add_argument("--colar-dirs", nargs="*", default=[])
    p.add_argument("--codi-dirs", nargs="*", default=[])
    p.add_argument("--flow-dirs", nargs="*", default=[])
    p.add_argument("--flow-codec-ckpt", default=None)
    p.add_argument("--skip-ood", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    base_dtype = amp_dtype if device.type == "cuda" else torch.float32

    for path_s in args.stage1_dirs:
        refresh_stage1_codec(Path(path_s), device, base_dtype, amp_dtype, model_name=args.model_name)
    for path_s in args.stage2_dirs:
        refresh_stage2_gen(Path(path_s), device, base_dtype, model_name=args.model_name, include_ood=(not args.skip_ood))
    for path_s in args.colar_dirs:
        refresh_colar(Path(path_s), device, base_dtype, model_name=args.model_name, include_ood=(not args.skip_ood))
    for path_s in args.codi_dirs:
        refresh_codi(Path(path_s), device, base_dtype, model_name=args.model_name)
    for path_s in args.flow_dirs:
        if not args.flow_codec_ckpt:
            raise ValueError("--flow-codec-ckpt is required when using --flow-dirs")
        refresh_flow_gen(Path(path_s), args.flow_codec_ckpt, device, base_dtype, amp_dtype, model_name=args.model_name)


if __name__ == "__main__":
    main()
