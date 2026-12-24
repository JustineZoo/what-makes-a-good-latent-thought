"""Evaluate OOD math splits and synchronized bs=1 latency/KV on completed M3/M2 checkpoints."""
from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path
from typing import Dict, List

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from dlm.data.ood_math import load_ood_math_split
from dlm.eval.eval_phase2_suite import benchmark_bs1_latency, eval_colar_with_kv, load_splits_for_dataset
from dlm.models.codec_colar_gen import CodecTargetCoLaR
from dlm.train.train_codi import benchmark_codi_bs1_latency, build_codi_model
from dlm.train.train_colar_codec_gen import load_frozen_codec
from dlm.train.train_llm_baseline import evaluate_split
from dlm.train.train_phase2_colar import build_colar_model
from dlm.train.train_phase2_token_mtp import build_token_mtp_model, compute_kv_cache_kb

DEFAULT_MODEL = "meta-llama/Llama-3.2-1B-Instruct"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text)
    tmp.replace(path)


def _get_splits(splits_cache: Dict[str, dict], ds_name: str) -> dict:
    if ds_name not in splits_cache:
        splits_cache[ds_name] = load_splits_for_dataset(ds_name)
    return splits_cache[ds_name]


def _cleanup(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _detect_dataset(dir_name: str, cfg: Dict[str, object]) -> str:
    ds = str(cfg.get("dataset", "")).lower()
    if ds in ("gsm8k", "prontoqa", "prosqa"):
        return ds
    low = dir_name.lower()
    if "prontoqa" in low or "pronto" in low:
        return "prontoqa"
    if "prosqa" in low:
        return "prosqa"
    return "gsm8k"


def _detect_baseline_cfg(d: Path) -> Dict[str, object]:
    metrics_p = d / "metrics.json"
    if metrics_p.exists():
        try:
            data = json.loads(metrics_p.read_text())
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {}


def eval_baseline_dir(
    d: Path,
    splits_cache: Dict[str, dict],
    ood_splits_cache: Dict[str, dict],
    device: torch.device,
    dtype,
    model_name: str = DEFAULT_MODEL,
) -> None:
    ckpt_dir = d / "ckpt_final"
    if not ckpt_dir.exists():
        print(f"[skip] missing {ckpt_dir}")
        return
    meta = _detect_baseline_cfg(d)
    ds_name = _detect_dataset(d.name, meta)
    summary_p = d / "summary.txt"
    mode_meta = str(meta.get("mode", "")).lower()
    if mode_meta in ("cot", "no_cot"):
        mode = mode_meta
    else:
        mode = "no_cot" if ("nocot" in d.name.lower() or "no_cot" in (summary_p.read_text() if summary_p.exists() else "")) else "cot"
    max_gen = 160 if mode == "cot" else 32

    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
    model = PeftModel.from_pretrained(base, str(ckpt_dir)).to(device)
    model.eval()

    ood_res = None
    if ds_name == "gsm8k":
        if not ood_splits_cache:
            for ods in ("svamp", "gsm_hard", "multiarith"):
                ood_splits_cache[ods] = load_ood_math_split(ods)
        ood_res = {
            ds: evaluate_split(
                model,
                tok,
                exs,
                device,
                32,
                max_gen,
                dtype,
                save_preds_path=str(d / f"preds_ood_{ds}.jsonl"),
            )
            for ds, exs in ood_splits_cache.items()
        }
        _atomic_write_text(d / "metrics_ood.json", json.dumps(ood_res, indent=2))

    test_200 = _get_splits(splits_cache, ds_name)["test"][:200]
    orig_side = tok.padding_side
    tok.padding_side = "left"
    model.config.use_cache = True
    try:
        for ex in test_200[:2]:
            enc = tok([ex.prompt], return_tensors="pt", add_special_tokens=True).to(device)
            with torch.amp.autocast("cuda", dtype=dtype, enabled=(device.type == "cuda")):
                model.generate(**enc, max_new_tokens=max_gen, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        kv_tot = 0
        pre_ans_kv_tot = 0
        for ex in test_200:
            enc = tok([ex.prompt], return_tensors="pt", add_special_tokens=True).to(device)
            p_len = int(enc["input_ids"].shape[1])
            with torch.amp.autocast("cuda", dtype=dtype, enabled=(device.type == "cuda")):
                gen_ids = model.generate(**enc, max_new_tokens=max_gen, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            kv_tot += int(gen_ids.shape[1])
            gen_txt = tok.decode(gen_ids[0, p_len:], skip_special_tokens=True)
            if mode == "no_cot":
                pre_txt = ""
            elif "####" in gen_txt:
                pre_txt = gen_txt.split("####")[0] + "####"
            else:
                pre_txt = gen_txt
            pre_ans_kv_tot += p_len + len(tok.encode(pre_txt, add_special_tokens=False))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - t0
    finally:
        tok.padding_side = orig_side

    mean_kv = kv_tot / max(1, len(test_200))
    mean_pre_kv = pre_ans_kv_tot / max(1, len(test_200))
    eff = {
        "dataset": ds_name,
        "n_samples": len(test_200),
        "wall_clock_sec": elapsed,
        "ms_per_sample": (elapsed / max(1, len(test_200))) * 1000.0,
        "mean_kv_tokens": mean_kv,
        "mean_kv_kb": compute_kv_cache_kb(model, mean_kv),
        "mean_pre_answer_kv_tokens": mean_pre_kv,
        "mean_pre_answer_kv_kb": compute_kv_cache_kb(model, mean_pre_kv),
        "peak_vram_mb": torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else 0.0,
    }
    _atomic_write_text(d / "efficiency_bs1.json", json.dumps(eff, indent=2))
    if ood_res is not None:
        print(
            f"[baseline {d.name} ({ds_name})] SVAMP={ood_res['svamp']['answer_accuracy']*100:.2f}% | "
            f"GSM-Hard={ood_res['gsm_hard']['answer_accuracy']*100:.2f}% | "
            f"MA={ood_res['multiarith']['answer_accuracy']*100:.2f}% | "
            f"bs1={eff['ms_per_sample']:.1f}ms | KV={eff['mean_kv_kb']:.1f}KB",
            flush=True,
        )
    else:
        print(
            f"[baseline {d.name} ({ds_name})] bs1={eff['ms_per_sample']:.1f}ms | KV={eff['mean_kv_kb']:.1f}KB "
            f"(pre-ans={eff['mean_pre_answer_kv_kb']:.1f}KB)",
            flush=True,
        )
    del model, base
    _cleanup(device)


def eval_colar_dir(d: Path, splits_cache: Dict[str, dict], device: torch.device, dtype, model_name: str = DEFAULT_MODEL) -> None:
    ckpt_p = d / "colar_final.pt"
    if not ckpt_p.exists():
        print(f"[skip] missing {ckpt_p}")
        return
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    ds_name = _detect_dataset(d.name, cfg)
    if ds_name not in splits_cache:
        splits_cache[ds_name] = load_splits_for_dataset(ds_name)
    ds_splits = splits_cache[ds_name]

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

    mp = d / f"metrics_{ds_name}.json"
    if mp.exists():
        mdata = json.loads(mp.read_text())
        if "mean_kv_kb" not in mdata:
            kv_res = eval_colar_with_kv(model, ds_splits["test"], batch_size=16)
            mdata["mean_kv_tokens"] = kv_res["mean_kv_tokens"]
            mdata["mean_kv_kb"] = kv_res["mean_kv_kb"]
            mp.write_text(json.dumps(mdata, indent=2))

    max_lat_fwd = int(cfg.get("max_n_latent_forward", 160 if int(cfg.get("c", 5)) == 1 else 64))
    eff = benchmark_bs1_latency(model, ds_splits["test"][:200], is_mtp=False, max_n_latent_forward=max_lat_fwd)
    (d / "efficiency_bs1.json").write_text(json.dumps(eff, indent=2))
    print(f"[colar {d.name} ({ds_name})] bs1={eff['ms_per_sample']:.1f}ms | #L={eff['mean_steps']:.2f} | KV={eff['mean_kv_kb']:.1f}KB", flush=True)
    del model
    _cleanup(device)


def eval_codec_gen_dir(d: Path, splits_cache: Dict[str, dict], device: torch.device, dtype, model_name: str = DEFAULT_MODEL) -> None:
    ckpt_p = d / "colar_codec_gen_final.pt"
    if not ckpt_p.exists():
        print(f"[skip] missing {ckpt_p}")
        return
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    ds_name = _detect_dataset(d.name, cfg)
    if ds_name not in splits_cache:
        splits_cache[ds_name] = load_splits_for_dataset(ds_name)
    ds_splits = splits_cache[ds_name]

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
    mods = [m.strip() for m in str(cfg["target_modules"]).split(",") if m.strip()]
    lcfg = LoraConfig(task_type=TaskType.CAUSAL_LM, r=int(cfg["lora_r"]), lora_alpha=int(cfg["lora_alpha"]), lora_dropout=0.05, target_modules=mods)
    llm = get_peft_model(base, lcfg)
    model = CodecTargetCoLaR(llm=llm, tokenizer=tok, codec=codec, codec_tokenizer=ctok, max_cot_len=codec.cfg.max_cot_len).to(device)
    model.load_state_dict(ck["state_dict"], strict=False)

    max_lat_fwd = int(cfg.get("max_n_latent_forward", 160 if int(cfg.get("c", 5)) == 1 else 64))
    eff = benchmark_bs1_latency(model, ds_splits["test"][:200], is_mtp=False, max_n_latent_forward=max_lat_fwd)
    (d / "efficiency_bs1.json").write_text(json.dumps(eff, indent=2))
    print(f"[codec-gen {d.name} ({ds_name})] bs1={eff['ms_per_sample']:.1f}ms | #L={eff['mean_steps']:.2f} | KV={eff['mean_kv_kb']:.1f}KB", flush=True)
    del model, llm, base, codec
    _cleanup(device)


def eval_mtp_dir(d: Path, splits_cache: Dict[str, dict], device: torch.device, dtype, model_name: str = DEFAULT_MODEL) -> None:
    ckpt_p = d / "mtp_final.pt"
    if not ckpt_p.exists():
        print(f"[skip] missing {ckpt_p}")
        return
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    ds_name = _detect_dataset(d.name, cfg)
    ds_splits = _get_splits(splits_cache, ds_name)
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
    eff = benchmark_bs1_latency(model, ds_splits["test"][:200], is_mtp=True)
    _atomic_write_text(d / "efficiency_bs1.json", json.dumps(eff, indent=2))
    print(f"[mtp {d.name} ({ds_name})] bs1={eff['ms_per_sample']:.1f}ms | #L={eff['mean_steps']:.2f} | KV={eff['mean_kv_kb']:.1f}KB", flush=True)
    del model
    _cleanup(device)


def eval_codi_dir(d: Path, splits_cache: Dict[str, dict], device: torch.device, dtype, model_name: str = DEFAULT_MODEL) -> None:
    ckpt_p = d / "codi_final.pt"
    if not ckpt_p.exists():
        print(f"[skip] missing {ckpt_p}")
        return
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    cfg = dict(ck.get("cfg", {}))
    ds_name = _detect_dataset(d.name, cfg)
    ds_splits = _get_splits(splits_cache, ds_name)
    mods = [m.strip() for m in str(cfg.get("target_modules", "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")).split(",") if m.strip()]
    model = build_codi_model(
        model_name=model_name,
        n_latents=int(cfg.get("n_latents", 6)),
        student_weight=float(cfg.get("student_weight", 1.0)),
        teacher_weight=float(cfg.get("teacher_weight", 1.0)),
        kd_weight=float(cfg.get("kd_weight", 20.0)),
        use_proj=not bool(cfg.get("no_proj", False)),
        lora_r=int(cfg.get("lora_r", 128)),
        lora_alpha=int(cfg.get("lora_alpha", 32)),
        base_dtype=dtype,
        device=device,
        gradient_checkpointing=False,
        target_modules=mods,
    )
    model.load_state_dict(ck["state_dict"], strict=False)
    eff = benchmark_codi_bs1_latency(model, ds_splits["test"][:200])
    _atomic_write_text(d / "efficiency_bs1.json", json.dumps(eff, indent=2))
    print(f"[codi {d.name} ({ds_name})] bs1={eff['ms_per_sample']:.1f}ms | #L={eff['mean_steps']:.2f} | KV={eff['mean_kv_kb']:.1f}KB", flush=True)
    del model
    _cleanup(device)


def main():
    p = argparse.ArgumentParser(description="Evaluate OOD math & bs=1 latency/KV telemetry")
    p.add_argument("--model-name", default=DEFAULT_MODEL)
    p.add_argument("--baseline-dirs", nargs="*", default=[])
    p.add_argument("--colar-dirs", nargs="*", default=[])
    p.add_argument("--codec-gen-dirs", nargs="*", default=[])
    p.add_argument("--mtp-dirs", nargs="*", default=[])
    p.add_argument("--codi-dirs", nargs="*", default=[])
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
    dtype = (torch.bfloat16 if use_bf16 else torch.float16) if device.type == "cuda" else torch.float32

    splits_cache: Dict[str, dict] = {}
    ood_splits_cache: Dict[str, dict] = {}

    for d_s in args.baseline_dirs:
        eval_baseline_dir(Path(d_s), splits_cache, ood_splits_cache, device, dtype, model_name=args.model_name)
    for d_s in args.colar_dirs:
        eval_colar_dir(Path(d_s), splits_cache, device, dtype, model_name=args.model_name)
    for d_s in args.codec_gen_dirs:
        eval_codec_gen_dir(Path(d_s), splits_cache, device, dtype, model_name=args.model_name)
    for d_s in args.mtp_dirs:
        eval_mtp_dir(Path(d_s), splits_cache, device, dtype, model_name=args.model_name)
    for d_s in args.codi_dirs:
        eval_codi_dir(Path(d_s), splits_cache, device, dtype, model_name=args.model_name)


if __name__ == "__main__":
    main()
