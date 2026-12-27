"""Train and evaluate a CoLaR-recipe generator targeting a frozen chunk-local codec."""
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

from dlm.data.gsm8k_aug import load_gsm8k_aug_splits, load_gsm8k_nl_splits
from dlm.data.ood_math import load_ood_math_split, load_optional_gsm_symbolic
from dlm.data.prontoqa_nl import assert_disjoint_splits, load_prontoqa_nl_split
from dlm.data.prosqa import load_prosqa_split
from dlm.data.surprisal_chunking import SurprisalChunkStore, surprisal_cache_filename
from dlm.eval.eval_phase2_suite import benchmark_bs1_latency
from dlm.eval.gsm8k_metrics import compute_step_decodability, score_prediction, summarize_decodability, summarize_results
from dlm.models.codec_colar_gen import CodecTargetCoLaR
from dlm.train.train_llm_generator import load_frozen_codec
from dlm.train.resume_utils import (
    load_epoch_resume,
    save_epoch_resume,
    should_skip_completed,
    time_budget_exceeded,
)
from dlm.train.train_phase2_colar import collate_qsa, extract_colar_pred_answer
from dlm.train.train_phase2_token_mtp import compute_kv_cache_kb


class CodecCoLaRDataset(Dataset):
    """Q/Steps/Answer dataset using space-joined steps matching CodecGSM8KDataset tokenization."""

    def __init__(self, examples: Sequence[object]):
        self.examples = list(examples)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        ex = self.examples[idx]
        steps_str = " ".join(s.strip() for s in ex.steps if s.strip()) if ex.steps else ""
        return {
            "question": ex.question.strip(),
            "steps": steps_str,
            "answer": str(ex.answer).strip(),
            "example": ex,
        }


def _decode_until_eos(token_ids: Sequence[int], tokenizer) -> str:
    eos_id = getattr(tokenizer, "eos_token_id", None)
    kept: List[int] = []
    for tid in token_ids:
        t = int(tid)
        if eos_id is not None and t == eos_id:
            break
        kept.append(t)
    return tokenizer.decode(kept, skip_special_tokens=True)


@torch.no_grad()
def evaluate_codec_colar_gen(
    model: CodecTargetCoLaR,
    examples: Sequence[object],
    batch_size: int = 32,
    max_n_latent_forward: int = 160,
    max_new_tokens: int = 24,
    latent_temperature: float = 0.0,
    eval_teacher_forced: bool = False,
    save_preds_path: Optional[str] = None,
) -> Dict[str, object]:
    """Evaluate CoLaR E2E answer accuracy, codec-decoded FR trace, and optional TF trace."""
    model.eval()
    ds = CodecCoLaRDataset(examples)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_qsa)

    e2e_res, decoded_res, tf_decoded_res, dec_records = [], [], [], []
    latent_counts: List[int] = []
    kv_lens: List[int] = []
    raw_samples = []
    raw_rows = []
    c_strat = getattr(model.codec.cfg, "chunk_strategy", "fixed")
    use_var_decode = bool(
        getattr(model.codec.cfg, "chunk_local_decode", False)
        or getattr(model.codec.cfg, "residual_colar", False)
        or getattr(model.codec.cfg, "use_eoc_codec", False)
        or c_strat in ("compute_aware", "step_aligned_surprisal", "unaligned_surprisal", "tail_surprisal")
    )
    t0 = time.perf_counter()

    for batch in loader:
        pred_ids, n_lat, z_seq, kv_cot = model.latent_generate(
            questions=batch["question"],
            max_n_latent_forward=max_n_latent_forward,
            max_new_tokens=max_new_tokens,
            latent_temperature=latent_temperature,
            do_sample_answer=False,
            greedy_eol=True,
            return_latent_info=True,
        )
        pred_strs = model.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        n_lat_list = [int(x) for x in n_lat.squeeze(-1).cpu().tolist()]
        latent_counts.extend(n_lat_list)
        kv_lens.extend(int(x) for x in kv_cot.cpu().tolist())

        # Decode active rolled-out latents and (when enabled) teacher-forced latents via frozen codec.
        dec_strs = [""] * len(pred_strs)
        tf_dec_strs = [""] * len(pred_strs)
        q_codec_texts = [ex.prompt for ex in batch["example"]]
        step_lists = [ex.steps for ex in batch["example"]]

        if use_var_decode:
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

            if eval_teacher_forced:
                _, tf_z, tf_mask = model.teacher_forced_latents(
                    batch["question"], batch["steps"], batch["answer"], prompts=q_codec_texts, step_lists=step_lists
                )
                flat_tf, tf_counts = [], []
                for b in range(len(pred_strs)):
                    n_gold = int(tf_mask[b].sum().item())
                    if n_gold > 0:
                        flat_tf.append(model.codec.unstandardize(tf_z[b, :n_gold]))
                    tf_counts.append(n_gold)
                if flat_tf:
                    tf_chunks, _ = model.codec.decode_chunk_ids_and_text(
                        torch.cat(flat_tf, dim=0), model.codec_tokenizer
                    )
                    off = 0
                    for b, cnt in enumerate(tf_counts):
                        if cnt > 0:
                            ids_b = [tid for ch in tf_chunks[off : off + cnt] for tid in ch]
                            tf_dec_strs[b] = model.codec_tokenizer.decode(ids_b, skip_special_tokens=True)
                            off += cnt
        else:
            orig_side = getattr(model.codec_tokenizer, "padding_side", "right")
            model.codec_tokenizer.padding_side = "left"
            try:
                qc_enc = model.codec_tokenizer(
                    q_codec_texts, return_tensors="pt", add_special_tokens=True, padding=True
                )
            finally:
                model.codec_tokenizer.padding_side = orig_side
            device = z_seq.device
            qc_ids = qc_enc["input_ids"].to(device)
            qc_mask = qc_enc["attention_mask"].to(device)

            if z_seq.shape[1] > 0:
                for b, n_b in enumerate(n_lat_list):
                    if n_b <= 0:
                        continue
                    z_b = model.codec.unstandardize(z_seq[b : b + 1, :n_b])
                    out_len_b = min(model.max_cot_len, n_b * model.R)
                    dec_logits = model.codec.decode_logits(z_b, qc_ids[b : b + 1], qc_mask[b : b + 1], out_len=out_len_b)
                    dec_ids = dec_logits.argmax(dim=-1).cpu()[0].tolist()
                    dec_strs[b] = _decode_until_eos(dec_ids, model.codec_tokenizer)

            if eval_teacher_forced:
                _, tf_z, tf_mask = model.teacher_forced_latents(
                    batch["question"], batch["steps"], batch["answer"], prompts=q_codec_texts, step_lists=step_lists
                )
                for b in range(len(pred_strs)):
                    n_gold = int(tf_mask[b].sum().item())
                    if n_gold <= 0:
                        continue
                    z_tf_b = model.codec.unstandardize(tf_z[b : b + 1, :n_gold])
                    out_len_b = min(model.max_cot_len, n_gold * model.R)
                    tf_logits = model.codec.decode_logits(z_tf_b, qc_ids[b : b + 1], qc_mask[b : b + 1], out_len=out_len_b)
                    tf_ids = tf_logits.argmax(dim=-1).cpu()[0].tolist()
                    tf_dec_strs[b] = _decode_until_eos(tf_ids, model.codec_tokenizer)

        for b, (ex, p_str, d_str) in enumerate(zip(batch["example"], pred_strs, dec_strs)):
            idx = len(e2e_res)
            ans_extracted = extract_colar_pred_answer(p_str)
            res = score_prediction(f"#### {ans_extracted}", ex.steps, ex.answer, answer_only=True)
            e2e_res.append(res)
            decoded_res.append(score_prediction(d_str, ex.steps, ex.answer))
            dec_records.append(compute_step_decodability(d_str, ex.steps))
            if save_preds_path is not None:
                raw_rows.append(
                    {
                        "idx": idx,
                        "question": ex.question,
                        "gold": ex.answer,
                        "raw_pred": p_str,
                        "extracted": ans_extracted,
                        "answer_correct": bool(res.answer_correct),
                        "n_latent_forward": n_lat_list[b],
                        "decoded_trace": d_str,
                    }
                )
            if eval_teacher_forced:
                tf_decoded_res.append(score_prediction(tf_dec_strs[b], ex.steps, ex.answer))
            if len(raw_samples) < 5:
                raw_samples.append({"gold": ex.answer, "raw_pred": p_str, "extracted": ans_extracted, "correct": res.answer_correct})

    if save_preds_path is not None:
        import os as _os

        sp = Path(save_preds_path)
        sp.parent.mkdir(parents=True, exist_ok=True)
        tmp = sp.with_name(f"{sp.name}.tmp.{_os.getpid()}")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in raw_rows))
        tmp.replace(sp)

    elapsed = time.perf_counter() - t0
    summary = summarize_results(e2e_res)
    summary["codec_decoded_trace"] = summarize_results(decoded_res)
    summary["decodability"] = summarize_decodability(dec_records)
    if eval_teacher_forced:
        summary["teacher_forced_trace"] = summarize_results(tf_decoded_res)
    mean_kv_tokens = sum(kv_lens) / max(1, len(kv_lens))
    summary["mean_n_latent_forward"] = sum(latent_counts) / max(1, len(latent_counts))
    summary["mean_kv_tokens"] = mean_kv_tokens
    summary["mean_kv_kb"] = compute_kv_cache_kb(model.llm, mean_kv_tokens)
    summary["wall_clock_sec"] = elapsed
    summary["ms_per_sample"] = (elapsed / max(1, len(examples))) * 1000.0
    summary["n_evaluated"] = len(examples)
    summary["sample_predictions"] = raw_samples
    model.train()
    return summary


def build_argparser():
    p = argparse.ArgumentParser(description="CoLaR-Recipe Stage-2 Generator over Frozen Chunk-Local Codec")
    p.add_argument("--codec-ckpt", required=True)
    p.add_argument("--model-name", default="meta-llama/Llama-3.2-1B-Instruct")
    p.add_argument("--lora-r", type=int, default=128)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument(
        "--target-modules",
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
        help="Comma-separated LoRA target modules",
    )
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--micro-batch-size", type=int, default=4)
    p.add_argument("--eval-batch-size", type=int, default=32)
    p.add_argument("--max-n-latent-forward", type=int, default=160)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--dataset", choices=["gsm8k", "gsm8k_nl", "prosqa", "prontoqa"], default="gsm8k")
    p.add_argument("--gsm8k-nl-dir", default=None, help="Optional local directory with gsm8k-nl JSON splits")
    p.add_argument("--surprisal-cache-dir", default="outputs/surprisal_cache", help="Directory containing precomputed causal NLL caches")
    p.add_argument("--run-bs1-eff", action="store_true", help="Benchmark bs=1 latency (n=200) and save efficiency_bs1.json")
    p.add_argument("--prosqa-train", default="data/prosqa/prosqa_train.json")
    p.add_argument("--prosqa-val", default="data/prosqa/prosqa_valid.json")
    p.add_argument("--prosqa-test", default="data/prosqa/prosqa_test.json")
    p.add_argument("--prontoqa-train", default="data/prontoqa/prontoqa_train.json")
    p.add_argument("--prontoqa-val", default="data/prontoqa/prontoqa_valid.json")
    p.add_argument("--prontoqa-test", default="data/prontoqa/prontoqa_test.json")
    p.add_argument("--gsm-symbolic-path", default=None, help="Optional local GSM-Symbolic main/test.jsonl path")
    p.add_argument("--no-grad-ckpt", action="store_true", help="Disable gradient checkpointing for faster A100 training")
    p.add_argument("--resume", action="store_true", help="Resume from resume_latest.pt if present")
    p.add_argument("--max-run-minutes", type=float, default=0.0, help="Gracefully checkpoint & exit 0 after N minutes")
    p.add_argument("--allow-failed-gate", action="store_true", help="Allow loading a codec checkpoint with gate_passed=False")
    p.add_argument("--out-dir", required=True)
    return p


def main(argv=None):
    args = build_argparser().parse_args(argv)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    base_dtype = amp_dtype if device.type == "cuda" else torch.float32

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.resume and should_skip_completed(out_dir):
        print(f"[resume] {out_dir}/summary.txt already exists; skipping completed run.")
        return
    wall_t0 = time.time()

    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    codec = load_frozen_codec(
        args.codec_ckpt,
        device,
        base_dtype,
        model_name_override=args.model_name,
        allow_failed_gate=args.allow_failed_gate,
    )
    codec_tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if codec_tokenizer.pad_token is None:
        codec_tokenizer.pad_token = codec_tokenizer.eos_token

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    tokenizer.add_special_tokens({"pad_token": "[PAD]"})

    base_llm = AutoModelForCausalLM.from_pretrained(args.model_name, dtype=base_dtype)
    base_llm.resize_token_embeddings(len(tokenizer))
    base_llm.config.use_cache = False
    base_llm.generation_config.pad_token_id = tokenizer.pad_token_id
    base_llm.generation_config.eos_token_id = tokenizer.eos_token_id

    mods = [m.strip() for m in args.target_modules.split(",") if m.strip()]
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        target_modules=mods,
    )
    llm = get_peft_model(base_llm, lora_cfg)
    for p in llm.parameters():
        if p.requires_grad:
            p.data = p.data.to(torch.float32)
    if not args.no_grad_ckpt:
        llm.enable_input_require_grads()
        llm.gradient_checkpointing_enable()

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
    elif args.dataset == "gsm8k_nl":
        splits = load_gsm8k_nl_splits(local_dir=args.gsm8k_nl_dir, mode="cot", seed=args.seed)
    else:
        splits = load_gsm8k_aug_splits(mode="cot", seed=args.seed)

    surprisal_store = None
    if getattr(codec.cfg, "chunk_strategy", "fixed") in ("step_aligned_surprisal", "unaligned_surprisal", "tail_surprisal"):
        cache_dir = Path(args.surprisal_cache_dir)
        is_nl_s = bool(getattr(codec.cfg, "surprisal_is_nl", False))
        ds_tag = str(args.dataset)
        if ds_tag == "gsm8k" and is_nl_s:
            ds_tag = "gsm8k_nl"
        stores = []
        for sp_name in ("train", "validation", "test"):
            c_path = cache_dir / surprisal_cache_filename(ds_tag, sp_name, int(codec.cfg.max_cot_len), is_nl_s)
            if not c_path.exists():
                raise FileNotFoundError(
                    f"Missing surprisal cache {c_path}; run scripts/precompute_surprisal_cache.py or Stage 1 first."
                )
            stores.append(SurprisalChunkStore.load(c_path))
        surprisal_store = SurprisalChunkStore.merge(stores)

    model = CodecTargetCoLaR(
        llm=llm,
        tokenizer=tokenizer,
        codec=codec,
        codec_tokenizer=codec_tokenizer,
        max_cot_len=codec.cfg.max_cot_len,
        surprisal_store=surprisal_store,
    ).to(device)
    train_ds = CodecCoLaRDataset(splits["train"])
    loader = DataLoader(train_ds, batch_size=args.micro_batch_size, shuffle=True, collate_fn=collate_qsa, drop_last=True)

    grad_accum = max(1, args.batch_size // args.micro_batch_size)
    total_updates = math.ceil(len(loader) / grad_accum) * args.epochs
    snap_1, snap_2 = max(1, total_updates // 3), max(1, (2 * total_updates) // 3)

    trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    update_step, log_window, tokens_seen, run_loss, run_ce, run_lat = 0, 0, 0, 0.0, 0.0, 0.0
    resume_path = out_dir / "resume_latest.pt"
    start_epoch = 1
    if args.resume:
        start_epoch, update_step, tokens_seen, _ = load_epoch_resume(resume_path, model, optimizer, scaler)
    t0 = time.time()
    optimizer.zero_grad(set_to_none=True)

    print("=================================================================")
    print(
        f" CoLaR-Recipe Generator on Frozen Codec: R={codec.cfg.R} "
        f"chunk_local={codec.cfg.chunk_local} causal_with_q={getattr(codec.cfg, 'causal_with_question', False)}"
    )
    print(f" Updates={total_updates} (snaps={snap_1},{snap_2}) | Micro={args.micro_batch_size} | Eff={args.batch_size} | GradCkpt={not args.no_grad_ckpt}")
    print("=================================================================")

    for epoch in range(start_epoch, args.epochs + 1):
        for micro_idx, batch in enumerate(loader, start=1):
            prompts = [ex.prompt for ex in batch["example"]]
            step_lists = [ex.steps for ex in batch["example"]]
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                loss_dict = model(
                    batch["question"], batch["steps"], batch["answer"], prompts=prompts, step_lists=step_lists
                )
                loss = loss_dict["total_loss"] / grad_accum

            scaler.scale(loss).backward()
            tokens_seen += int(loss_dict.get("n_tokens", 0))
            run_loss += float(loss.detach())
            run_ce += float(loss_dict["ce_loss"]) / grad_accum
            run_lat += float(loss_dict["embed_modeling_loss"]) / grad_accum

            if micro_idx % grad_accum == 0 or micro_idx == len(loader):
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
                        f"  [codec_colar R={codec.cfg.R}] update {update_step:5d}/{total_updates} | tokens={tokens_seen:,} "
                        f"| loss={run_loss/denom:.4f} (ce={run_ce/denom:.4f}, lat={run_lat/denom:.4f}) "
                        f"| {(time.time()-t0)/60:.1f}m",
                        flush=True,
                    )
                    run_loss, run_ce, run_lat, log_window = 0.0, 0.0, 0.0, 0

                if update_step in (snap_1, snap_2):
                    torch.save(
                        {"state_dict": {k: v.cpu() for k, v in model.state_dict().items() if k in trainable_names}, "cfg": vars(args)},
                        out_dir / f"ckpt_step_{update_step}.pt",
                    )

        val_res = evaluate_codec_colar_gen(
            model, splits["validation"], batch_size=args.eval_batch_size, max_n_latent_forward=args.max_n_latent_forward
        )
        print(
            f"  [epoch {epoch}] Val (n={val_res['n']}): E2E Ans={val_res['answer_accuracy']*100:.2f}% "
            f"| CodecStep={val_res['codec_decoded_trace']['step_exact_accuracy']*100:.2f}% | #L={val_res['mean_n_latent_forward']:.2f}",
            flush=True,
        )
        if args.resume or args.max_run_minutes > 0:
            save_epoch_resume(resume_path, model, trainable_names, optimizer, scaler, epoch, update_step, tokens_seen)
            if epoch < args.epochs and time_budget_exceeded(wall_t0, args.max_run_minutes):
                print(f"[resume] Time budget {args.max_run_minutes}m reached after epoch {epoch}; exiting 0 for next slice.", flush=True)
                return

    torch.save(
        {"state_dict": {k: v.cpu() for k, v in model.state_dict().items() if k in trainable_names}, "cfg": vars(args)},
        out_dir / "colar_codec_gen_final.pt",
    )

    test_res = evaluate_codec_colar_gen(
        model,
        splits["test"],
        batch_size=args.eval_batch_size,
        max_n_latent_forward=args.max_n_latent_forward,
        eval_teacher_forced=True,
    )
    test_res["updates"] = update_step
    test_res["batch_size"] = args.batch_size
    test_res["tokens_seen"] = tokens_seen
    metrics_name = f"metrics_{args.dataset}.json" if args.dataset in ("prosqa", "prontoqa", "gsm8k_nl") else "metrics_gsm8k.json"
    (out_dir / metrics_name).write_text(json.dumps(test_res, indent=2))

    if args.run_bs1_eff:
        eff_bs1 = benchmark_bs1_latency(
            model, splits["test"][:200], is_mtp=False, max_n_latent_forward=args.max_n_latent_forward
        )
        (out_dir / "efficiency_bs1.json").write_text(json.dumps(eff_bs1, indent=2))

    ood_res = {}
    if args.dataset == "gsm8k":
        for ds_name in ["svamp", "gsm_hard", "multiarith"]:
            ood_res[ds_name] = evaluate_codec_colar_gen(
                model, load_ood_math_split(ds_name), batch_size=args.eval_batch_size, max_n_latent_forward=args.max_n_latent_forward
            )
        try:
            ood_res["gsm_symbolic"] = evaluate_codec_colar_gen(
                model,
                load_optional_gsm_symbolic(local_path=args.gsm_symbolic_path),
                batch_size=args.eval_batch_size,
                max_n_latent_forward=args.max_n_latent_forward,
            )
        except Exception as e:
            print(f"Warning: GSM-Symbolic evaluation skipped due to {e}")
        (out_dir / "metrics_ood.json").write_text(json.dumps(ood_res, indent=2))

    tf_step = test_res["teacher_forced_trace"]["step_exact_accuracy"] * 100.0
    fr_trace = test_res["codec_decoded_trace"]
    dec_m = test_res.get("decodability", {})
    causal_q = getattr(codec.cfg, "causal_with_question", False)
    res_c = getattr(codec.cfg, "residual_colar", False)
    c_strat = getattr(codec.cfg, "chunk_strategy", "fixed")
    scope = (
        f"residual_colar lam={getattr(codec.cfg, 'lambda_res', 0.0)}"
        if res_c
        else (
            f"{c_strat}(tau={getattr(codec.cfg, 'surprisal_tau', 0.0):.4f},r=[{getattr(codec.cfg, 'r_min', 2)},{getattr(codec.cfg, 'r_max', 8)}],K={getattr(codec.cfg, 'k_pool_queries', 4)})"
            if c_strat in ("step_aligned_surprisal", "unaligned_surprisal", "tail_surprisal")
            else (
                f"compute_aware({getattr(codec.cfg, 'c_expr', 12)},{getattr(codec.cfg, 'c_res', 4)})"
                if c_strat == "compute_aware"
                else ("chunk_local" if codec.cfg.chunk_local else ("causal_with_q" if causal_q else "causal_trace"))
            )
        )
    )
    ds_label = {"prosqa": "ProsQA", "prontoqa": "ProntoQA", "gsm8k_nl": "GSM8K-NL"}.get(args.dataset, "GSM8K")
    gsm_sym_line = (
        f"GSM-Symbolic E2E Ans: {ood_res['gsm_symbolic']['answer_accuracy']*100:.2f}%\n"
        if "gsm_symbolic" in ood_res
        else "GSM-Symbolic E2E Ans: N/A\n"
    )
    ood_block = (
        f"SVAMP E2E Ans      : {ood_res['svamp']['answer_accuracy']*100:.2f}%\n"
        f"GSM-Hard E2E Ans   : {ood_res['gsm_hard']['answer_accuracy']*100:.2f}%\n"
        f"MultiArith E2E Ans : {ood_res['multiarith']['answer_accuracy']*100:.2f}%\n"
        f"{gsm_sym_line}"
        if ood_res
        else ""
    )
    summary = (
        f"Codec ({scope}) + CoLaR Generator (R={codec.cfg.R}, ds={args.dataset}, seed={args.seed}, mods={args.target_modules})\n"
        f"Budget             : Updates={update_step} | Batch={args.batch_size} | Tokens={tokens_seen:,}\n"
        f"{ds_label} Test E2E Ans: {test_res['answer_accuracy']*100:.2f}% (#L={test_res['mean_n_latent_forward']:.2f}, KV={test_res['mean_kv_tokens']:.1f} tok / {test_res['mean_kv_kb']:.1f} KB, Lat={test_res['ms_per_sample']:.1f} ms/ex)\n"
        f"{ds_label} Trace Steps : TF Step={tf_step:.2f}% | FR Step={fr_trace['step_exact_accuracy']*100:.2f}% | StepFullDecod={dec_m.get('full_step_decodability', 0.0)*100:.2f}% | ProbAllSteps={dec_m.get('problem_full_step_decodability', 0.0)*100:.2f}% | ValidStep={dec_m.get('valid_step_rate', 0.0)*100:.2f}% | FR Errors={fr_trace['error_type_counts']}\n"
        f"{ood_block}"
        f"Pass Gate (~>=50%) : {'PASS' if test_res['answer_accuracy'] >= 0.48 else 'FAIL'}\n"
    )
    print("\n" + summary)
    (out_dir / "summary.txt").write_text(summary)
    if out_dir.parent.name == "outputs":
        legacy_txt = Path(f"outputs/{out_dir.name}.txt")
        legacy_txt.parent.mkdir(parents=True, exist_ok=True)
        legacy_txt.write_text(summary)


if __name__ == "__main__":
    main()
