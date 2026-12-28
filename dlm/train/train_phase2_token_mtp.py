"""Phase 2c: Train and evaluate Discrete Token-MTP on Llama-3.2-1B-Instruct.

Matched 1-to-1 against Phase 2a CoLaR (train_phase2_colar.py) on dataset splits,
LoRA adapters, effective batch size (256), updates (4,521), snapshots, and evals.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch
from torch.utils.data import DataLoader, Dataset

from dlm.data.gsm8k_aug import load_gsm8k_aug_splits
from dlm.data.ood_math import load_ood_math_split, load_optional_gsm_symbolic
from dlm.data.prontoqa_nl import assert_disjoint_splits, load_prontoqa_nl_split
from dlm.data.prosqa import load_prosqa_split
from dlm.eval.gsm8k_metrics import score_prediction, summarize_results
from dlm.models.phase2_token_mtp import Phase2TokenMTP
from dlm.train.resume_utils import (
    load_epoch_resume,
    save_epoch_resume,
    should_skip_completed,
    time_budget_exceeded,
)


class MTPQSADataset(Dataset):
    """Dataset wrapper converting GSM8KExample / ProsQAExample to Q/Steps/Answer fields."""

    def __init__(self, examples: Sequence[object]):
        self.examples = list(examples)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        ex = self.examples[idx]
        steps_str = "\n".join(s.strip() for s in ex.steps if s.strip()) if ex.steps else ""
        return {
            "question": ex.question.strip(),
            "steps": steps_str,
            "answer": str(ex.answer).strip(),
            "example": ex,
        }


def _collate_qsa(batch: List[Dict[str, object]]) -> Dict[str, object]:
    return {
        "question": [b["question"] for b in batch],
        "steps": [b["steps"] for b in batch],
        "answer": [b["answer"] for b in batch],
        "example": [b["example"] for b in batch],
    }


def _extract_answer_str(raw_text: str) -> str:
    s = raw_text.strip().strip("#").strip()
    if "Answer:" in s:
        s = s.split("Answer:")[-1].strip()
    elif "####" in s:
        s = s.split("####")[-1].strip()
    return s


def compute_kv_cache_kb(
    llm: torch.nn.Module,
    mean_seq_len: float,
    dtype_bytes: int = 2,
) -> float:
    """Compute theoretical KV-cache footprint (KB) from model config and sequence length."""
    cfg = getattr(llm, "config", None)
    n_layers = int(getattr(cfg, "num_hidden_layers", 16))
    n_kv_heads = int(getattr(cfg, "num_key_value_heads", getattr(cfg, "num_attention_heads", 8)))
    hidden = int(getattr(cfg, "hidden_size", 2048))
    n_heads = int(getattr(cfg, "num_attention_heads", 32))
    head_dim = int(getattr(cfg, "head_dim", hidden // max(1, n_heads)))
    bytes_total = 2.0 * n_layers * n_kv_heads * head_dim * mean_seq_len * dtype_bytes
    return bytes_total / 1024.0


@torch.no_grad()
def evaluate_phase2_token_mtp(
    model: Phase2TokenMTP,
    examples: Sequence[object],
    batch_size: int = 32,
    max_n_mtp_forward: int = 64,
    max_new_tokens: int = 24,
    save_preds_path: Optional[str] = None,
) -> Dict[str, object]:
    model.eval()
    ds = MTPQSADataset(examples)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=_collate_qsa)

    all_res = []
    forward_counts: List[int] = []
    kv_cot_lens: List[int] = []
    raw_samples = []
    raw_rows = []
    t0 = time.perf_counter()

    for batch in loader:
        pred_ids, n_fwd, kv_lens = model.mtp_generate(
            questions=batch["question"],
            max_n_mtp_forward=max_n_mtp_forward,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            do_sample_answer=False,
        )
        pred_strs = model.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        forward_counts.extend(int(x) for x in n_fwd.squeeze(-1).cpu().tolist())
        kv_cot_lens.extend(int(x) for x in kv_lens.cpu().tolist())

        for ex, p_str in zip(batch["example"], pred_strs):
            idx = len(all_res)
            ans_extracted = _extract_answer_str(p_str)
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
                        "n_latent_forward": forward_counts[idx],
                    }
                )
            if len(raw_samples) < 5:
                raw_samples.append(
                    {
                        "gold": ex.answer,
                        "raw_pred": p_str,
                        "extracted": ans_extracted,
                        "correct": res.answer_correct,
                    }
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
    mean_kv_tokens = sum(kv_cot_lens) / max(1, len(kv_cot_lens))
    summary["mean_n_latent_forward"] = sum(forward_counts) / max(1, len(forward_counts))
    summary["mean_kv_tokens"] = mean_kv_tokens
    summary["mean_kv_kb"] = compute_kv_cache_kb(model.llm, mean_kv_tokens)
    summary["wall_clock_sec"] = elapsed
    summary["ms_per_sample"] = (elapsed / max(1, len(examples))) * 1000.0
    summary["n_evaluated"] = len(examples)
    summary["sample_predictions"] = raw_samples
    model.train()
    return summary


def build_token_mtp_model(
    model_name: str,
    c: int,
    mtp_hidden: int,
    lora_r: int,
    lora_alpha: int,
    base_dtype: torch.dtype,
    device: torch.device,
    gradient_checkpointing: bool = True,
    target_modules: Optional[List[str]] = None,
) -> Phase2TokenMTP:
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.add_special_tokens({"pad_token": "[PAD]"})

    base_llm = AutoModelForCausalLM.from_pretrained(model_name, dtype=base_dtype)
    base_llm.resize_token_embeddings(len(tokenizer))
    base_llm.config.use_cache = False
    base_llm.generation_config.pad_token_id = tokenizer.pad_token_id
    base_llm.generation_config.eos_token_id = tokenizer.eos_token_id

    mods = target_modules or ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        target_modules=mods,
    )
    llm = get_peft_model(base_llm, lora_cfg)
    for p in llm.parameters():
        if p.requires_grad:
            p.data = p.data.to(torch.float32)

    if gradient_checkpointing:
        llm.enable_input_require_grads()
        llm.gradient_checkpointing_enable()

    return Phase2TokenMTP(
        llm=llm,
        tokenizer=tokenizer,
        c=c,
        mtp_hidden=mtp_hidden,
    ).to(device)


def parse_args():
    p = argparse.ArgumentParser(description="Phase 2c: Discrete Token-MTP on Llama-3.2-1B-Instruct")
    p.add_argument("--model-name", default="meta-llama/Llama-3.2-1B-Instruct")
    p.add_argument("--c", type=int, default=5, help="Discrete tokens predicted per forward pass")
    p.add_argument("--mtp-hidden", type=int, default=1024)
    p.add_argument("--lora-r", type=int, default=128)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--target-modules", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--micro-batch-size", type=int, default=4)
    p.add_argument("--eval-batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup-steps", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--eval-only-ckpt", default=None)
    p.add_argument("--no-grad-ckpt", action="store_true", help="Disable gradient checkpointing (faster on A100)")
    p.add_argument("--resume", action="store_true", help="Resume from resume_latest.pt and skip if summary.txt exists")
    p.add_argument("--max-run-minutes", type=float, default=0.0, help="Gracefully checkpoint & exit 0 after N minutes")
    p.add_argument("--dataset", choices=["gsm8k", "prosqa", "prontoqa"], default="gsm8k")
    p.add_argument("--prosqa-train", default="data/prosqa/prosqa_train.json")
    p.add_argument("--prosqa-val", default="data/prosqa/prosqa_valid.json")
    p.add_argument("--prosqa-test", default="data/prosqa/prosqa_test.json")
    p.add_argument("--prontoqa-train", default="data/prontoqa/prontoqa_train.json")
    p.add_argument("--prontoqa-val", default="data/prontoqa/prontoqa_valid.json")
    p.add_argument("--prontoqa-test", default="data/prontoqa/prontoqa_test.json")
    p.add_argument("--gsm-symbolic-path", default=None, help="Optional local GSM-Symbolic main/test.jsonl path")
    p.add_argument("--out-dir", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = (
        device.type == "cuda"
        and torch.cuda.get_device_capability(device)[0] >= 8
        and torch.cuda.is_bf16_supported()
    )
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    base_dtype = amp_dtype if device.type == "cuda" else torch.float32

    out_dir = Path(args.out_dir or f"outputs/p2c_token_mtp_c{args.c}_s{args.seed}")
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.resume and should_skip_completed(out_dir):
        print(f"[resume] {out_dir}/summary.txt already exists; skipping completed run.")
        return
    wall_t0 = time.time()

    mods = [m.strip() for m in args.target_modules.split(",") if m.strip()]
    model = build_token_mtp_model(
        model_name=args.model_name,
        c=args.c,
        mtp_hidden=args.mtp_hidden,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        base_dtype=base_dtype,
        device=device,
        gradient_checkpointing=(args.eval_only_ckpt is None and not args.no_grad_ckpt),
        target_modules=mods,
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

    if args.eval_only_ckpt:
        payload = torch.load(args.eval_only_ckpt, map_location="cpu", weights_only=False)
        sd = payload["state_dict"] if "state_dict" in payload else payload
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"[eval-only] Loaded {args.eval_only_ckpt} (missing={len(missing)}, unexpected={len(unexpected)})")
    else:
        train_ds = MTPQSADataset(splits["train"])
        loader = DataLoader(
            train_ds,
            batch_size=args.micro_batch_size,
            shuffle=True,
            collate_fn=_collate_qsa,
            drop_last=True,
        )
        grad_accum = max(1, args.batch_size // args.micro_batch_size)
        total_updates = math.ceil(len(loader) / grad_accum) * args.epochs
        snap_1 = max(1, total_updates // 3)
        snap_2 = max(1, (2 * total_updates) // 3)
        trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
        trainable = [p for p in model.parameters() if p.requires_grad]
        assert len(trainable) > 0, "No trainable parameters found!"
        n_params = sum(p.numel() for p in trainable)

        optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

        update_step, log_window, run_loss, run_ans, run_mtp = 0, 0, 0.0, 0.0, 0.0
        tokens_seen = 0
        epoch_history = []
        start_epoch = 1
        resume_path = out_dir / "resume_latest.pt"
        if args.resume:
            start_epoch, update_step, tokens_seen, extra = load_epoch_resume(resume_path, model, optimizer, scaler)
            epoch_history = list(extra.get("epoch_history", []))
        t0 = time.time()
        optimizer.zero_grad(set_to_none=True)

        print("=================================================================")
        print(f" Starting Phase 2c Discrete Token-MTP: c={args.c} (seed={args.seed})")
        print(f" TrainableParams={n_params:,} | Updates={total_updates} (snaps={snap_1},{snap_2})")
        print(f" Device={device} | Micro-Batch={args.micro_batch_size} | Eff-Batch={args.batch_size} | GradCkpt={not args.no_grad_ckpt} | Out={out_dir}")
        print("=================================================================")

        for epoch in range(start_epoch, args.epochs + 1):
            for micro_idx, batch in enumerate(loader, start=1):
                # Historical key name `tokens_seen` kept for resume_latest.pt compatibility; counts examples seen.
                tokens_seen += len(batch["question"])
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    loss_dict = model(batch["question"], batch["steps"], batch["answer"])
                    loss = loss_dict["total_loss"] / grad_accum

                scaler.scale(loss).backward()
                run_loss += float(loss.detach())
                run_ans += float(loss_dict["ce_loss"]) / grad_accum
                run_mtp += float(loss_dict["mtp_loss"]) / grad_accum

                if micro_idx % grad_accum == 0 or micro_idx == len(loader):
                    if args.warmup_steps > 0 and update_step < args.warmup_steps:
                        lr_scale = float(update_step + 1) / float(args.warmup_steps)
                        for g in optimizer.param_groups:
                            g["lr"] = args.lr * lr_scale
                    elif args.warmup_steps > 0 and update_step == args.warmup_steps:
                        for g in optimizer.param_groups:
                            g["lr"] = args.lr

                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    update_step += 1
                    log_window += 1

                    if update_step % args.log_every == 0 or update_step == 1:
                        denom = max(1, log_window)
                        print(
                            f"  [token_mtp c={args.c}] update {update_step:5d}/{total_updates} "
                            f"| loss={run_loss/denom:.4f} (ans={run_ans/denom:.4f}, mtp={run_mtp/denom:.4f}) "
                            f"| {(time.time()-t0)/60:.1f}m",
                            flush=True,
                        )
                        run_loss, run_ans, run_mtp, log_window = 0.0, 0.0, 0.0, 0

                    if update_step in (snap_1, snap_2):
                        torch.save(
                            {
                                "system": f"token_mtp_c{args.c}",
                                "state_dict": {k: v.cpu() for k, v in model.state_dict().items() if k in trainable_names},
                                "cfg": vars(args),
                                "step": update_step,
                            },
                            out_dir / f"ckpt_step_{update_step}.pt",
                        )
                        print(f"  [snapshot] saved ckpt_step_{update_step}.pt", flush=True)

                    if update_step % 500 == 0:
                        torch.save(
                            {
                                "system": f"token_mtp_c{args.c}",
                                "state_dict": {k: v.cpu() for k, v in model.state_dict().items() if k in trainable_names},
                                "cfg": vars(args),
                                "step": update_step,
                            },
                            out_dir / "mtp_latest.pt",
                        )

            val_res = evaluate_phase2_token_mtp(model, splits["validation"], batch_size=args.eval_batch_size)
            epoch_history.append(
                {
                    "epoch": epoch,
                    "step": update_step,
                    "val_answer_accuracy": val_res["answer_accuracy"],
                    "val_mean_n_latent": val_res["mean_n_latent_forward"],
                    "val_mean_kv_tokens": val_res["mean_kv_tokens"],
                }
            )
            print(
                f"  [epoch {epoch}] Validation (n={val_res['n']}): "
                f"Ans Acc={val_res['answer_accuracy']*100:.2f}% | #L={val_res['mean_n_latent_forward']:.2f} "
                f"| KV={val_res['mean_kv_tokens']:.1f} tok",
                flush=True,
            )
            if args.resume or args.max_run_minutes > 0:
                save_epoch_resume(
                    resume_path,
                    model,
                    trainable_names,
                    optimizer,
                    scaler,
                    epoch,
                    update_step,
                    tokens_seen,
                    extra={"epoch_history": epoch_history},
                )
                if epoch < args.epochs and time_budget_exceeded(wall_t0, args.max_run_minutes):
                    print(
                        f"[resume] Time budget {args.max_run_minutes}m reached after epoch {epoch}; exiting 0 for next slice.",
                        flush=True,
                    )
                    return

        (out_dir / "epoch_history.json").write_text(json.dumps(epoch_history, indent=2))
        torch.save(
            {
                "system": f"token_mtp_c{args.c}",
                "state_dict": {k: v.cpu() for k, v in model.state_dict().items() if k in trainable_names},
                "cfg": vars(args),
            },
            out_dir / "mtp_final.pt",
        )

    if args.dataset in ("prosqa", "prontoqa"):
        ds_label = "ProsQA" if args.dataset == "prosqa" else "ProntoQA"
        print(f"\n--- Running Official {ds_label} Test Evaluation ---")
        logic_res = evaluate_phase2_token_mtp(model, splits["test"], batch_size=args.eval_batch_size)
        (out_dir / f"metrics_{args.dataset}.json").write_text(json.dumps(logic_res, indent=2))
        summary = (
            f"Phase 2c System: token_mtp {ds_label} c={args.c} (Seed={args.seed})\n"
            f"{ds_label} Test Ans Acc : {logic_res['answer_accuracy']*100:.2f}% (#L={logic_res['mean_n_latent_forward']:.2f}, KV={logic_res['mean_kv_tokens']:.1f} tok / {logic_res['mean_kv_kb']:.1f} KB)\n"
        )
        print("\n" + summary)
        (out_dir / "summary.txt").write_text(summary)
        return

    print("\n--- Running Official GSM8K-Aug Test Evaluation (n=1,319) ---")
    gsm8k_res = evaluate_phase2_token_mtp(model, splits["test"], batch_size=args.eval_batch_size)
    (out_dir / "metrics_gsm8k.json").write_text(json.dumps(gsm8k_res, indent=2))

    print("\n--- Running Out-of-Distribution Evaluations (SVAMP, GSM-Hard, MultiArith, GSM-Symbolic, ProsQA) ---")
    ood_res = {}
    for ds_name in ["svamp", "gsm_hard", "multiarith"]:
        exs = load_ood_math_split(ds_name)
        ood_res[ds_name] = evaluate_phase2_token_mtp(model, exs, batch_size=args.eval_batch_size)
    try:
        ood_res["gsm_symbolic"] = evaluate_phase2_token_mtp(
            model,
            load_optional_gsm_symbolic(local_path=args.gsm_symbolic_path),
            batch_size=args.eval_batch_size,
        )
    except Exception as e:
        print(f"Warning: GSM-Symbolic evaluation skipped due to {e}")
    try:
        prosqa_path = "data/prosqa/prosqa_test.json" if Path("data/prosqa/prosqa_test.json").exists() else None
        prosqa_exs = load_prosqa_split("test", local_path=prosqa_path)
        ood_res["prosqa"] = evaluate_phase2_token_mtp(model, prosqa_exs, batch_size=args.eval_batch_size)
    except Exception as e:
        print(f"Warning: ProsQA evaluation skipped due to {e}")
    (out_dir / "metrics_ood.json").write_text(json.dumps(ood_res, indent=2))

    prosqa_acc = f"{ood_res['prosqa']['answer_accuracy']*100:.2f}%" if "prosqa" in ood_res else "N/A"
    gsm_sym_line = (
        f"GSM-Symbolic Ans Acc: {ood_res['gsm_symbolic']['answer_accuracy']*100:.2f}% (#L={ood_res['gsm_symbolic']['mean_n_latent_forward']:.2f})\n"
        if "gsm_symbolic" in ood_res
        else "GSM-Symbolic Ans Acc: N/A\n"
    )
    summary = (
        f"Phase 2c System: token_mtp c={args.c} (Seed={args.seed})\n"
        f"GSM8K Test Ans Acc  : {gsm8k_res['answer_accuracy']*100:.2f}% (#L={gsm8k_res['mean_n_latent_forward']:.2f}, KV={gsm8k_res['mean_kv_tokens']:.1f} tok / {gsm8k_res['mean_kv_kb']:.1f} KB)\n"
        f"SVAMP Ans Acc       : {ood_res['svamp']['answer_accuracy']*100:.2f}% (#L={ood_res['svamp']['mean_n_latent_forward']:.2f})\n"
        f"GSM-Hard Ans Acc    : {ood_res['gsm_hard']['answer_accuracy']*100:.2f}% (#L={ood_res['gsm_hard']['mean_n_latent_forward']:.2f})\n"
        f"MultiArith Ans Acc  : {ood_res['multiarith']['answer_accuracy']*100:.2f}% (#L={ood_res['multiarith']['mean_n_latent_forward']:.2f})\n"
        f"{gsm_sym_line}"
        f"ProsQA Ans Acc      : {prosqa_acc}\n"
    )
    print("\n" + summary)
    (out_dir / "summary.txt").write_text(summary)


if __name__ == "__main__":
    main()
