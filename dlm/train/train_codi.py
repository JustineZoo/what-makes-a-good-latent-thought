"""M3 Baseline: Train and evaluate CODI on Llama-3.2-1B-Instruct (7-module LoRA).

Defaults to `--recipe faithful` matching Shen et al. (2025, arXiv:2502.21074v3) and official
`zhenyi4/codi` (`2c23146`), while retaining `recipe="legacy"` in `build_codi_model` for
backward-compatible loading of earlier checkpoints.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
from torch.utils.data import DataLoader

from dlm.data.gsm8k_aug import load_gsm8k_aug_splits
from dlm.data.ood_math import load_ood_math_split, load_optional_gsm_symbolic
from dlm.data.prontoqa_nl import assert_disjoint_splits, load_prontoqa_nl_split
from dlm.data.prosqa import load_prosqa_split
from dlm.eval.gsm8k_metrics import score_prediction, summarize_results
from dlm.models.codi import CODI
from dlm.train.resume_utils import (
    load_epoch_resume,
    save_epoch_resume,
    should_skip_completed,
    time_budget_exceeded,
)
from dlm.train.train_phase2_colar import CoLaRQSADataset, collate_qsa
from dlm.train.train_phase2_token_mtp import compute_kv_cache_kb


def should_stop_for_time_budget(
    wall_elapsed_sec: float,
    max_run_minutes: float,
    max_epoch_sec: float,
    safety_factor: float = 1.15,
) -> Tuple[bool, str, float]:
    """Return `(stop, reason, remaining_sec)` for epoch-boundary slicing with next-epoch projection."""
    if max_run_minutes <= 0.0:
        return False, "", float("inf")
    remaining_sec = float(max_run_minutes) * 60.0 - float(wall_elapsed_sec)
    if remaining_sec <= 0.0:
        return True, "budget_reached", remaining_sec
    if max_epoch_sec > 0.0 and remaining_sec < float(safety_factor) * float(max_epoch_sec):
        return True, "projected_next_epoch", remaining_sec
    return False, "", remaining_sec


def format_codi_startup_banner(
    args: argparse.Namespace,
    resolved_cfg: Mapping[str, Any],
    total_updates: int,
    eff_bs: int,
    amp_dtype: torch.dtype,
    device: torch.device,
) -> str:
    """Format startup banner including Namespace(...), GPU/device name, and resolved dtype."""
    if device.type == "cuda" and torch.cuda.is_available():
        dev_label = f"{torch.cuda.get_device_name(device)} ({device})"
    else:
        dev_label = str(device)
    return "\n".join(
        [
            "=================================================================",
            (
                f" M3 CODI ({args.recipe}): k={args.n_latents} kd={args.kd_weight} "
                f"incl_last_cot={resolved_cfg['include_last_cot']} bos={resolved_cfg['use_bos']} "
                f"per_layer_std={resolved_cfg['per_layer_std']} (seed={args.seed})"
            ),
            (
                f" Updates={total_updates} | Micro={args.micro_batch_size} | Eff={eff_bs} "
                f"| LR={args.lr} | WD={resolved_cfg['weight_decay']} | Clip={resolved_cfg['max_grad_norm']} "
                f"| LoRADrop={resolved_cfg['lora_dropout']} | GradCkpt={not args.no_grad_ckpt} | dtype={amp_dtype}"
            ),
            f" Device: {dev_label}",
            f" {args}",
            "=================================================================",
        ]
    )


def init_best_val_tracking(
    extra: Mapping[str, Any],
    epoch_history: Sequence[Mapping[str, Any]],
) -> Tuple[float, int]:
    """Initialize `(best_val_acc, best_val_epoch)` backward-compatibly from resume `extra` or `epoch_history`."""
    if "best_val_acc" in extra and extra["best_val_acc"] is not None:
        return float(extra["best_val_acc"]), int(extra.get("best_val_epoch", 0) or 0)
    best_acc = -1.0
    best_ep = 0
    for row in epoch_history:
        acc = float(row.get("val_answer_accuracy", -1.0))
        if acc > best_acc:
            best_acc = acc
            best_ep = int(row.get("epoch", 0) or 0)
    return best_acc, best_ep


def maybe_save_best_val_ckpt(
    best_path: Path,
    model: torch.nn.Module,
    save_names: set[str],
    resolved_cfg: Mapping[str, Any],
    update_step: int,
    epoch: int,
    val_acc: float,
    best_val_acc: float,
    best_val_epoch: int,
) -> Tuple[float, int, bool]:
    """Atomically write `best_val.pt` only on strict validation improvement (`val_acc > best_val_acc`)."""
    val_f = float(val_acc)
    if not (val_f > best_val_acc):
        return best_val_acc, best_val_epoch, False
    best_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items() if k in save_names},
        "cfg": dict(resolved_cfg),
        "step": update_step,
        "epoch": epoch,
        "val_answer_accuracy": val_f,
    }
    tmp = best_path.with_name(f"{best_path.name}.tmp.{os.getpid()}")
    torch.save(payload, tmp)
    # Keep the old inode, including peaks written before versioned snapshots.
    if best_path.exists():
        old = best_path.with_name(f"peak_e{best_val_epoch}_before_step{update_step}.pt")
        os.link(best_path, old)
    tmp.replace(best_path)
    return val_f, int(epoch), True


def extract_codi_pred_answer(raw_text: str) -> str:
    """Parse CODI output ('The answer is: 42', 'The answer is: True', 'Answer:18', or '#### 18')."""
    s = raw_text.strip().strip("#").strip()
    if "The answer is:" in s:
        s = s.split("The answer is:")[-1].strip()
    elif "Answer:" in s:
        s = s.split("Answer:")[-1].strip()
    elif "####" in s:
        s = s.split("####")[-1].strip()
    return s


def codi_build_kwargs_from_cfg(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    """Extract backward-compatible `build_codi_model` kwargs from a saved checkpoint `cfg` dict."""
    mods_raw = cfg.get("target_modules", "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    mods = [m.strip() for m in str(mods_raw).split(",") if m.strip()]
    recipe = str(cfg.get("recipe", "legacy"))
    kw: Dict[str, Any] = {
        "n_latents": int(cfg.get("n_latents", 6)),
        "student_weight": float(cfg.get("student_weight", 1.0)),
        "teacher_weight": float(cfg.get("teacher_weight", 1.0)),
        "kd_weight": float(cfg.get("kd_weight", 20.0)),
        "use_proj": not bool(cfg.get("no_proj", False)),
        "lora_r": int(cfg.get("lora_r", 128)),
        "lora_alpha": int(cfg.get("lora_alpha", 32)),
        "target_modules": mods,
        "recipe": recipe,
    }
    for key in (
        "protocol",
        "answer_prefix",
        "include_last_cot",
        "use_bos",
        "per_layer_std",
        "include_embed_layer_kd",
        "prj_dim",
        "prj_dropout",
        "prj_no_ln",
        "freeze_special_embeds",
        "use_newline_delims",
        "leading_space_answer",
        "generate_from_eot",
        "lora_dropout",
    ):
        if key in cfg and cfg[key] is not None:
            kw[key] = cfg[key]
    return kw


def faithful_codi_kwargs(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    """Evaluation must never infer a recipe from the directory name."""
    if cfg.get("recipe") != "faithful":
        raise ValueError("Expected an explicitly faithful CODI checkpoint")
    return codi_build_kwargs_from_cfg(cfg)


def accumulation_weight(index: int, n: int, micro: int, effective: int) -> float:
    """Sample share of a one-based microbatch in its actual optimizer window."""
    if micro <= 0 or effective <= 0 or effective % micro:
        raise ValueError("effective batch must be a positive multiple of micro batch")
    offset = (index - 1) * micro
    if not 0 <= offset < n:
        raise ValueError("microbatch outside dataset")
    return min(micro, n - offset) / min(effective, n - offset // effective * effective)


def save_once(payload, path: Path) -> None:
    """Publish a complete snapshot atomically, with no replacement race."""
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        torch.save(payload, tmp)
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def filter_codi_train_examples(
    examples: Sequence[object],
    tokenizer,
    max_token_num: int = 0,
    skip_non_digit_answer: bool = False,
    use_newline_delims: bool = False,
    historical_prefix: bool = False,
) -> List[object]:
    """Match official `zhenyi4/codi` train.py filtering (`max_token_num`, non-digit-start answers)."""
    if max_token_num <= 0 and not skip_non_digit_answer:
        return list(examples)
    kept: List[object] = []
    n_non_digit = 0
    n_too_long = 0
    sep = " " if use_newline_delims else ""
    for ex in examples:
        ans = str(ex.answer).strip()
        if skip_non_digit_answer and (not ans or not ans[0].isdigit()):
            n_non_digit += 1
            continue
        if max_token_num > 0:
            cot = "\n".join(s.strip() for s in ex.steps if s.strip()) if use_newline_delims else " ".join(s.strip() for s in ex.steps if s.strip())
            if use_newline_delims:
                text = f"{ex.question.strip()}\n{sep}{cot}\n{sep}The answer is: {ans}"
            else:
                prefix = "The answer is: " if historical_prefix else ""
                text = f"{ex.question.strip()}{cot}{prefix}{ans}"
            if len(tokenizer.encode(text)) > max_token_num:
                n_too_long += 1
                continue
        kept.append(ex)
    print(
        f"[codi-filter] kept {len(kept)}/{len(examples)} "
        f"(dropped non_digit={n_non_digit}, max_token_num={max_token_num}: {n_too_long})",
        flush=True,
    )
    return kept


def build_codi_model(
    model_name: str,
    n_latents: int = 6,
    student_weight: float = 1.0,
    teacher_weight: float = 1.0,
    kd_weight: float = 20.0,
    use_proj: bool = True,
    lora_r: int = 128,
    lora_alpha: int = 32,
    lora_dropout: Optional[float] = None,
    base_dtype: torch.dtype = torch.bfloat16,
    device: torch.device = torch.device("cpu"),
    gradient_checkpointing: bool = False,
    target_modules: Optional[List[str]] = None,
    recipe: str = "legacy",
    answer_prefix: Optional[str] = None,
    include_last_cot: Optional[bool] = None,
    use_bos: Optional[bool] = None,
    per_layer_std: Optional[bool] = None,
    include_embed_layer_kd: Optional[bool] = None,
    prj_dim: Optional[int] = None,
    prj_dropout: float = 0.0,
    prj_no_ln: bool = False,
    freeze_special_embeds: Optional[bool] = None,
    use_newline_delims: Optional[bool] = None,
    leading_space_answer: Optional[bool] = None,
    generate_from_eot: Optional[bool] = None,
    protocol: str = "v1",
) -> CODI:
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if recipe not in ("legacy", "faithful"):
        raise ValueError(f"Unsupported CODI recipe: {recipe!r}")
    faithful = recipe == "faithful"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    base_llm = AutoModelForCausalLM.from_pretrained(model_name, dtype=base_dtype)
    orig_vocab_size: Optional[int] = None
    explicit_pad_id: Optional[int] = None

    if faithful:
        orig_vocab_size = int(base_llm.config.vocab_size)
        base_llm.resize_token_embeddings(orig_vocab_size + 3)  # pad, bot, eot (official src/model.py)
        explicit_pad_id = orig_vocab_size
        if tokenizer.pad_token_id is None:
            tokenizer.add_special_tokens({"pad_token": "[PAD]"})
        tokenizer.pad_token_id = orig_vocab_size
    else:
        tokenizer.add_special_tokens({"pad_token": "[PAD]"})
        base_llm.resize_token_embeddings(len(tokenizer))

    base_llm.config.use_cache = False
    base_llm.generation_config.pad_token_id = tokenizer.pad_token_id
    base_llm.generation_config.eos_token_id = tokenizer.eos_token_id

    eff_lora_dropout = (0.1 if faithful else 0.05) if lora_dropout is None else float(lora_dropout)
    mods = target_modules or ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=eff_lora_dropout,
        target_modules=mods,
    )
    llm = get_peft_model(base_llm, lora_cfg)
    for p in llm.parameters():
        if p.requires_grad:
            p.data = p.data.to(torch.float32)

    if gradient_checkpointing:
        llm.enable_input_require_grads()
        llm.gradient_checkpointing_enable()

    return CODI(
        llm=llm,
        tokenizer=tokenizer,
        n_latents=n_latents,
        student_weight=student_weight,
        teacher_weight=teacher_weight,
        kd_weight=kd_weight,
        use_proj=use_proj,
        answer_prefix=answer_prefix,
        recipe=recipe,
        include_last_cot=include_last_cot,
        use_bos=use_bos,
        per_layer_std=per_layer_std,
        include_embed_layer_kd=include_embed_layer_kd,
        prj_dim=prj_dim,
        prj_dropout=prj_dropout,
        prj_no_ln=prj_no_ln,
        freeze_special_embeds=freeze_special_embeds,
        use_newline_delims=use_newline_delims,
        leading_space_answer=leading_space_answer,
        generate_from_eot=generate_from_eot,
        protocol=protocol,
        orig_vocab_size=orig_vocab_size,
        pad_token_id=explicit_pad_id,
    ).to(device)


@torch.no_grad()
def evaluate_codi(
    model: CODI,
    examples: Sequence[object],
    batch_size: int = 32,
    max_new_tokens: Optional[int] = None,
    save_preds_path: Optional[str] = None,
) -> Dict[str, object]:
    if max_new_tokens is None:
        max_new_tokens = getattr(model, "decode_budget", 24)
    model.eval()
    ds = CoLaRQSADataset(examples)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_qsa)

    all_res = []
    lat_counts: List[int] = []
    kv_lens: List[int] = []
    raw_samples = []
    raw_rows = []
    t0 = time.perf_counter()

    for batch in loader:
        pred_ids, n_lat, kv_tok = model.codi_generate(
            questions=batch["question"],
            max_new_tokens=max_new_tokens,
        )
        pred_strs = model.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        lat_counts.extend(int(x) for x in n_lat.squeeze(-1).cpu().tolist())
        kv_lens.extend(int(x) for x in kv_tok.cpu().tolist())

        for ex, p_str in zip(batch["example"], pred_strs):
            idx = len(all_res)
            ans_extracted = extract_codi_pred_answer(p_str)
            res = score_prediction(f"#### {ans_extracted}", ex.steps, ex.answer, answer_only=True)
            all_res.append(res)
            if save_preds_path is not None:
                raw_rows.append(
                    {
                        "idx": idx,
                        "question": ex.question,
                        "gold": ex.answer,
                        "raw_pred": p_str,
                        "extracted": ans_extracted,
                        "answer_correct": bool(res.answer_correct),
                        "n_latent_forward": lat_counts[idx],
                    }
                )
            if len(raw_samples) < 5:
                raw_samples.append(
                    {"gold": ex.answer, "raw_pred": p_str, "extracted": ans_extracted, "correct": res.answer_correct}
                )

    if save_preds_path is not None:
        import os as _os

        sp = Path(save_preds_path)
        sp.parent.mkdir(parents=True, exist_ok=True)
        tmp = sp.with_name(f"{sp.name}.tmp.{_os.getpid()}")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in raw_rows))
        tmp.replace(sp)

    elapsed = time.perf_counter() - t0
    summary = summarize_results(all_res)
    mean_kv_tokens = sum(kv_lens) / max(1, len(kv_lens))
    summary["mean_n_latent_forward"] = sum(lat_counts) / max(1, len(lat_counts))
    summary["mean_kv_tokens"] = mean_kv_tokens
    summary["mean_kv_kb"] = compute_kv_cache_kb(model.llm, mean_kv_tokens)
    summary["wall_clock_sec"] = elapsed
    summary["ms_per_sample"] = (elapsed / max(1, len(examples))) * 1000.0
    summary["n_evaluated"] = len(examples)
    summary["sample_predictions"] = raw_samples
    model.train()
    return summary


@torch.no_grad()
def benchmark_codi_bs1_latency(model: CODI, examples: Sequence[object]) -> Dict[str, float]:
    max_new = getattr(model, "decode_budget", 24)
    model.eval()
    device = next(model.llm.parameters()).device
    for ex in examples[:2]:
        model.codi_generate([ex.question], max_new_tokens=max_new)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    steps_tot, kv_tot = 0, 0
    t0 = time.perf_counter()
    for ex in examples:
        _, n_lat, kv_tok = model.codi_generate([ex.question], max_new_tokens=max_new)
        steps_tot += int(n_lat[0, 0].item())
        kv_tot += int(kv_tok[0].item())

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else 0.0
    mean_kv = kv_tot / max(1, len(examples))
    model.train()
    return {
        "n_samples": len(examples),
        "wall_clock_sec": elapsed,
        "ms_per_sample": (elapsed / max(1, len(examples))) * 1000.0,
        "mean_steps": steps_tot / max(1, len(examples)),
        "mean_kv_tokens": mean_kv,
        "mean_kv_kb": compute_kv_cache_kb(model.llm, mean_kv),
        "peak_vram_mb": peak_mb,
    }


def _compute_lr(step: int, total_updates: int, base_lr: float, warmup_frac: float, cosine_decay: bool) -> float:
    warmup_steps = max(0, int(round(total_updates * warmup_frac)))
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    if not cosine_decay or total_updates <= warmup_steps:
        return base_lr
    progress = float(step - warmup_steps) / float(max(1, total_updates - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def build_argparser():
    p = argparse.ArgumentParser(description="M3 CODI Reproduction (Self-Distilled Continuous CoT)")
    p.add_argument("--recipe", choices=["faithful", "legacy"], default="faithful")
    p.add_argument("--model-name", default="meta-llama/Llama-3.2-1B-Instruct")
    p.add_argument("--n-latents", type=int, default=6)
    p.add_argument("--student-weight", type=float, default=1.0)
    p.add_argument("--teacher-weight", type=float, default=1.0)
    p.add_argument("--kd-weight", type=float, default=20.0)
    p.add_argument("--no-proj", action="store_true")
    p.add_argument("--prj-dim", type=int, default=None, help="Defaults to 2048 (faithful) or hidden_size (legacy)")
    p.add_argument("--prj-dropout", type=float, default=0.0)
    p.add_argument("--prj-no-ln", action="store_true")
    p.add_argument("--include-last-cot", action="store_true", help="Keep last CoT step (paper Table 2 shows -12 pp drop)")
    p.add_argument("--lora-r", type=int, default=128)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=None, help="Defaults to 0.1 (faithful) or 0.05 (legacy)")
    p.add_argument(
        "--target-modules",
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
        help="Comma-separated LoRA target modules",
    )
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=None, help="Defaults to 128 (faithful) or 256 (legacy)")
    p.add_argument("--micro-batch-size", type=int, default=8)
    p.add_argument("--eval-batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--weight-decay", type=float, default=None, help="Defaults to 0.1 (faithful) or 0.01 (legacy)")
    p.add_argument("--max-grad-norm", type=float, default=None, help="Defaults to 2.0 (faithful) or 1.0 (legacy)")
    p.add_argument("--warmup-frac", type=float, default=0.03)
    p.add_argument("--no-cosine-decay", action="store_true")
    p.add_argument("--max-token-num", type=int, default=None, help="Defaults to 200 (faithful gsm8k), 1000 (faithful logic), 0 (legacy)")
    p.add_argument("--keep-non-digit-answer", action="store_true", help="Disable official GSM8K non-digit-start answer filter")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--dataset", choices=["gsm8k", "prosqa", "prontoqa"], default="gsm8k")
    p.add_argument("--prosqa-train", default="data/prosqa/prosqa_train.json")
    p.add_argument("--prosqa-val", default="data/prosqa/prosqa_valid.json")
    p.add_argument("--prosqa-test", default="data/prosqa/prosqa_test.json")
    p.add_argument("--prontoqa-train", default="data/prontoqa/prontoqa_train.json")
    p.add_argument("--prontoqa-val", default="data/prontoqa/prontoqa_valid.json")
    p.add_argument("--prontoqa-test", default="data/prontoqa/prontoqa_test.json")
    p.add_argument("--gsm-symbolic-path", default=None, help="Optional local GSM-Symbolic main/test.jsonl path")
    p.add_argument("--no-grad-ckpt", action="store_true", help="Recommended on A100 for fast Student KV cache")
    p.add_argument("--protocol", choices=["v1", "v2"], help="Explicit historical replay or corrected training/decoding")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-run-minutes", type=float, default=0.0)
    p.add_argument("--one-epoch-slice", action="store_true", help="Stop after one complete epoch with restart state")
    p.add_argument("--n-eff-samples", type=int, default=200)
    p.add_argument("--out-dir", default=None)
    return p


def _resolve_train_defaults(args: argparse.Namespace) -> Dict[str, Any]:
    faithful = args.recipe == "faithful"
    is_logic = args.dataset in ("prosqa", "prontoqa")
    eff_bs = (128 if faithful else 256) if args.batch_size is None else int(args.batch_size)
    weight_decay = (0.1 if faithful else 0.01) if args.weight_decay is None else float(args.weight_decay)
    max_grad_norm = (2.0 if faithful else 1.0) if args.max_grad_norm is None else float(args.max_grad_norm)
    lora_dropout = (0.1 if faithful else 0.05) if args.lora_dropout is None else float(args.lora_dropout)
    prj_dim = 2048 if (faithful and args.prj_dim is None) else args.prj_dim
    include_last_cot = True if (not faithful) else bool(args.include_last_cot)
    use_newline_delims = bool(faithful and is_logic)
    if args.max_token_num is not None:
        max_token_num = int(args.max_token_num)
    elif faithful:
        max_token_num = 1000 if is_logic else 200
    else:
        max_token_num = 0
    skip_non_digit = bool(faithful and not is_logic and not args.keep_non_digit_answer)

    cfg = dict(vars(args))
    cfg.update(
        {
            "batch_size": eff_bs,
            "weight_decay": weight_decay,
            "max_grad_norm": max_grad_norm,
            "lora_dropout": lora_dropout,
            "prj_dim": prj_dim,
            "include_last_cot": include_last_cot,
            "use_bos": faithful,
            "per_layer_std": faithful,
            "include_embed_layer_kd": faithful,
            "freeze_special_embeds": faithful,
            "use_newline_delims": use_newline_delims,
            "leading_space_answer": faithful,
            "generate_from_eot": faithful,
            "answer_prefix": "The answer is:" if faithful else "Answer:",
            "max_token_num": max_token_num,
            "skip_non_digit_answer": skip_non_digit,
        }
    )
    return cfg


def main(argv=None):
    args = build_argparser().parse_args(argv)
    resolved_cfg = _resolve_train_defaults(args)
    random.seed(args.seed)
    if args.one_epoch_slice and not args.resume:
        raise ValueError("--one-epoch-slice requires --resume")
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
    if args.recipe == "faithful" and device.type == "cuda" and not use_bf16:
        print(
            "[WARN] Official CODI uses --bf16, but this GPU lacks BF16; falling back to FP16 + GradScaler.",
            flush=True,
        )
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    base_dtype = amp_dtype if device.type == "cuda" else torch.float32

    suffix = "_faithful" if args.recipe == "faithful" else ""
    out_dir = Path(args.out_dir or f"outputs/m3_codi{suffix}_k{args.n_latents}_{args.epochs}ep_s{args.seed}")
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.resume and should_skip_completed(out_dir):
        print(f"[resume] {out_dir}/summary.txt already exists; skipping completed run.")
        return
    if (out_dir / "codi_final.pt").exists():
        raise FileExistsError("Final weights already exist. Use evaluation-only recovery or a fresh directory.")
    # Existing resume files predate v2. Never switch algorithms mid-chain.
    marker = out_dir / "codi_protocol.txt"
    continuing = (out_dir / "resume_latest.pt").exists()
    if continuing and not args.resume:
        raise FileExistsError("Existing resume checkpoint requires --resume")
    prior = marker.read_text().strip() if marker.exists() else ("v1" if continuing else None)
    protocol = args.protocol or prior or "v2"
    if protocol not in ("v1", "v2") or (prior and prior != protocol):
        raise ValueError("CODI protocol mismatch. Use a fresh output directory.")
    if not marker.exists():
        with marker.open("x") as f:
            f.write(protocol)
    args.protocol = resolved_cfg["protocol"] = protocol
    historical = protocol == "v1"
    print(f"[CODI] protocol={protocol}, historical_tail_and_filter={historical}", flush=True)
    wall_t0 = time.time()
    wall_mono_t0 = time.monotonic()
    max_epoch_sec = 0.0

    build_kw = codi_build_kwargs_from_cfg(resolved_cfg)
    model = build_codi_model(
        model_name=args.model_name,
        base_dtype=base_dtype,
        device=device,
        gradient_checkpointing=(not args.no_grad_ckpt),
        **build_kw,
    )

    if args.dataset == "prosqa":
        splits = {
            "train": load_prosqa_split("train", local_path=args.prosqa_train),
            "validation": load_prosqa_split("valid", local_path=args.prosqa_val),
            "test": load_prosqa_split("test", local_path=args.prosqa_test),
        }
        assert_disjoint_splits(splits)
    elif args.dataset == "prontoqa":
        splits = {
            "train": load_prontoqa_nl_split("train", local_path=args.prontoqa_train),
            "validation": load_prontoqa_nl_split("valid", local_path=args.prontoqa_val),
            "test": load_prontoqa_nl_split("test", local_path=args.prontoqa_test),
        }
        assert_disjoint_splits(splits)
    else:
        splits = load_gsm8k_aug_splits(mode="cot", seed=args.seed)
        assert_disjoint_splits(splits)

    train_examples = filter_codi_train_examples(
        splits["train"],
        model.tokenizer,
        max_token_num=int(resolved_cfg["max_token_num"]),
        skip_non_digit_answer=bool(resolved_cfg["skip_non_digit_answer"]),
        use_newline_delims=bool(resolved_cfg["use_newline_delims"]),
        historical_prefix=historical,
    )
    train_ds = CoLaRQSADataset(train_examples)
    loader = DataLoader(train_ds, batch_size=args.micro_batch_size, shuffle=True, collate_fn=collate_qsa, drop_last=historical)
    eff_bs = int(resolved_cfg["batch_size"])
    accumulation_weight(1, len(train_ds), args.micro_batch_size, eff_bs)
    grad_accum = eff_bs // args.micro_batch_size
    total_updates = math.ceil(len(loader) / grad_accum) * args.epochs
    snap_1, snap_2 = max(1, total_updates // 3), max(1, (2 * total_updates) // 3)

    trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
    save_names = trainable_names | {"bot_embed", "eot_embed"}
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert len(trainable) > 0, "No trainable parameters found!"
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=float(resolved_cfg["weight_decay"]))
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    update_step, log_window, run_loss, run_stu, run_tea, run_kd = 0, 0, 0.0, 0.0, 0.0, 0.0
    tokens_seen = 0
    epoch_history = []
    extra: Dict[str, Any] = {}
    start_epoch = 1
    resume_path = out_dir / "resume_latest.pt"
    if args.resume:
        start_epoch, update_step, tokens_seen, extra = load_epoch_resume(resume_path, model, optimizer, scaler)
        epoch_history = list(extra.get("epoch_history", []))
    best_val_acc, best_val_epoch = init_best_val_tracking(extra, epoch_history)
    t0 = time.time()
    optimizer.zero_grad(set_to_none=True)

    print(format_codi_startup_banner(args, resolved_cfg, total_updates, eff_bs, amp_dtype, device), flush=True)

    for epoch in range(start_epoch, args.epochs + 1):
        epoch_t0 = time.monotonic()
        for micro_idx, batch in enumerate(loader, start=1):
            # Historical key name `tokens_seen` kept for resume_latest.pt compatibility; counts examples seen.
            tokens_seen += len(batch["question"])
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                loss_dict = model(batch["question"], batch["steps"], batch["answer"])
                weight = 1 / grad_accum if historical else accumulation_weight(
                    micro_idx, len(train_ds), args.micro_batch_size, eff_bs
                )
                loss = loss_dict["total_loss"] * weight

            scaler.scale(loss).backward()
            run_loss += float(loss.detach())
            run_stu += float(loss_dict["student_loss"]) * weight
            run_tea += float(loss_dict["teacher_loss"]) * weight
            run_kd += float(loss_dict["kd_loss"]) * weight

            if micro_idx % grad_accum == 0 or micro_idx == len(loader):
                cur_lr = _compute_lr(update_step, total_updates, args.lr, args.warmup_frac, not args.no_cosine_decay)
                for g in optimizer.param_groups:
                    g["lr"] = cur_lr
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, float(resolved_cfg["max_grad_norm"]))
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if scaler.get_scale() < old_scale:
                    print("[CODI] nonfinite gradients, optimizer step skipped", flush=True)
                    run_loss, run_stu, run_tea, run_kd, log_window = 0., 0., 0., 0., 0
                    continue
                update_step += 1
                log_window += 1

                if update_step % args.log_every == 0 or update_step == 1:
                    denom = max(1, log_window)
                    print(
                        f"  [codi k={args.n_latents}] update {update_step:5d}/{total_updates} "
                        f"| loss={run_loss/denom:.4f} (stu={run_stu/denom:.4f}, tea={run_tea/denom:.4f}, kd={run_kd/denom:.4f}) "
                        f"| lr={cur_lr:.2e} | {(time.time()-t0)/60:.1f}m",
                        flush=True,
                    )
                    run_loss, run_stu, run_tea, run_kd, log_window = 0.0, 0.0, 0.0, 0.0, 0

                if update_step in (snap_1, snap_2):
                    save_once(
                        {"state_dict": {k: v.cpu() for k, v in model.state_dict().items() if k in save_names}, "cfg": resolved_cfg, "step": update_step},
                        out_dir / f"ckpt_step_{update_step}.pt",
                    )

        val_res = evaluate_codi(model, splits["validation"], batch_size=args.eval_batch_size)
        epoch_history.append(
            {
                "epoch": epoch,
                "step": update_step,
                "val_answer_accuracy": val_res["answer_accuracy"],
                "val_mean_n_latent": val_res["mean_n_latent_forward"],
                "val_mean_kv_kb": val_res["mean_kv_kb"],
            }
        )
        print(
            f"  [epoch {epoch}] Validation (n={val_res['n']}): "
            f"Ans Acc={val_res['answer_accuracy']*100:.2f}% | #L={val_res['mean_n_latent_forward']:.2f} | KV={val_res['mean_kv_kb']:.1f} KB",
            flush=True,
        )
        best_val_acc, best_val_epoch, is_best = maybe_save_best_val_ckpt(
            out_dir / "best_val.pt",
            model,
            save_names,
            resolved_cfg,
            update_step,
            epoch,
            float(val_res["answer_accuracy"]),
            best_val_acc,
            best_val_epoch,
        )
        if is_best:
            print(f"  [best_val] Saved best_val.pt (epoch={best_val_epoch}, val_acc={best_val_acc*100:.2f}%)", flush=True)
        if args.resume or args.max_run_minutes > 0:
            save_epoch_resume(
                resume_path,
                model,
                save_names,
                optimizer,
                scaler,
                epoch,
                update_step,
                tokens_seen,
                extra={
                    "epoch_history": epoch_history,
                    "best_val_acc": best_val_acc,
                    "best_val_epoch": best_val_epoch,
                },
            )
            max_epoch_sec = max(max_epoch_sec, time.monotonic() - epoch_t0)
            if args.one_epoch_slice and epoch < args.epochs:
                print(f"[resume] Saved epoch {epoch}, one-epoch slice complete.", flush=True)
                return
            if epoch < args.epochs and args.max_run_minutes > 0:
                stop_for_budget, stop_reason, remaining_sec = should_stop_for_time_budget(
                    time.monotonic() - wall_mono_t0,
                    args.max_run_minutes,
                    max_epoch_sec,
                )
                if time_budget_exceeded(wall_t0, args.max_run_minutes) or stop_for_budget:
                    print(
                        f"[resume] Time budget stop ({stop_reason or 'budget_reached'}): "
                        f"max_run_minutes={args.max_run_minutes}m, remaining={remaining_sec/60:.1f}m, "
                        f"max_epoch={max_epoch_sec/60:.1f}m, threshold={1.15*max_epoch_sec/60:.1f}m "
                        f"after epoch {epoch}; exiting 0 for next slice.",
                        flush=True,
                    )
                    return

    (out_dir / "epoch_history.json").write_text(json.dumps(epoch_history, indent=2))
    save_once(
        {"state_dict": {k: v.cpu() for k, v in model.state_dict().items() if k in save_names}, "cfg": resolved_cfg, "step": update_step},
        out_dir / "codi_final.pt",
    )

    if args.dataset in ("prosqa", "prontoqa"):
        ds_label = "ProsQA" if args.dataset == "prosqa" else "ProntoQA"
        logic_res = evaluate_codi(model, splits["test"], batch_size=args.eval_batch_size)
        (out_dir / f"metrics_{args.dataset}.json").write_text(json.dumps(logic_res, indent=2))
        summary = (
            f"M3 CODI {ds_label} ({args.recipe}, k={args.n_latents}, ep={args.epochs}, s={args.seed})\n"
            f"{ds_label} Test Ans Acc : {logic_res['answer_accuracy']*100:.2f}% (#L={logic_res['mean_n_latent_forward']:.2f}, KV={logic_res['mean_kv_kb']:.1f} KB)\n"
            f"Checkpoints         : primary=codi_final.pt (fixed-epoch); diagnostic_best=best_val.pt (ep={best_val_epoch}, val={best_val_acc*100:.2f}%)\n"
        )
        print("\n" + summary)
        (out_dir / "summary.txt").write_text(summary)
        return

    gsm8k_res = evaluate_codi(model, splits["test"], batch_size=args.eval_batch_size,
                             save_preds_path=str(out_dir / "preds_test.jsonl") if not historical else None)
    (out_dir / "metrics_gsm8k.json").write_text(json.dumps(gsm8k_res, indent=2))

    ood_res = {}
    for ds_name in ["svamp", "gsm_hard", "multiarith"]:
        ood_res[ds_name] = evaluate_codi(model, load_ood_math_split(ds_name), batch_size=args.eval_batch_size)
    try:
        prosqa_path = "data/prosqa/prosqa_test.json" if Path("data/prosqa/prosqa_test.json").exists() else None
        ood_res["prosqa"] = evaluate_codi(model, load_prosqa_split("test", local_path=prosqa_path), batch_size=args.eval_batch_size)
    except Exception as e:
        print(f"Warning: ProsQA evaluation skipped due to {e}")
    try:
        ood_res["gsm_symbolic"] = evaluate_codi(
            model,
            load_optional_gsm_symbolic(local_path=args.gsm_symbolic_path),
            batch_size=args.eval_batch_size,
        )
    except Exception as e:
        print(f"Warning: GSM-Symbolic evaluation skipped due to {e}")
    (out_dir / "metrics_ood.json").write_text(json.dumps(ood_res, indent=2))

    bs1_eff = benchmark_codi_bs1_latency(model, splits["test"][: args.n_eff_samples])
    (out_dir / "efficiency_bs1.json").write_text(json.dumps(bs1_eff, indent=2))

    prosqa_acc = f"{ood_res['prosqa']['answer_accuracy']*100:.2f}%" if "prosqa" in ood_res else "N/A"
    gsm_sym_acc = f"{ood_res['gsm_symbolic']['answer_accuracy']*100:.2f}%" if "gsm_symbolic" in ood_res else "N/A"
    summary = (
        f"M3 CODI Baseline ({args.recipe}): k={args.n_latents}, kd={args.kd_weight}, ep={args.epochs}, seed={args.seed}\n"
        f"GSM8K Test Ans Acc  : {gsm8k_res['answer_accuracy']*100:.2f}% (#L={gsm8k_res['mean_n_latent_forward']:.2f}, KV={gsm8k_res['mean_kv_tokens']:.1f} tok / {gsm8k_res['mean_kv_kb']:.1f} KB)\n"
        f"bs=1 Eff (n={bs1_eff['n_samples']}): Lat={bs1_eff['ms_per_sample']:.1f} ms/ex | KV={bs1_eff['mean_kv_kb']:.1f} KB\n"
        f"SVAMP Ans Acc       : {ood_res['svamp']['answer_accuracy']*100:.2f}%\n"
        f"GSM-Hard Ans Acc    : {ood_res['gsm_hard']['answer_accuracy']*100:.2f}%\n"
        f"MultiArith Ans Acc  : {ood_res['multiarith']['answer_accuracy']*100:.2f}%\n"
        f"GSM-Symbolic Ans Acc: {gsm_sym_acc}\n"
        f"ProsQA Ans Acc      : {prosqa_acc}\n"
        f"Checkpoints         : primary=codi_final.pt (fixed-epoch); diagnostic_best=best_val.pt (ep={best_val_epoch}, val={best_val_acc*100:.2f}%)\n"
    )
    print("\n" + summary)
    (out_dir / "summary.txt").write_text(summary)


if __name__ == "__main__":
    main()
