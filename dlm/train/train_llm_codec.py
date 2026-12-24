"""Phase 1b Stage 1: Train LoRA LLM codec at compression R and check >= 0.95 dev gate."""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List

import torch
from torch.utils.data import DataLoader, Dataset

from dlm.data.chunking import build_codec_chunks
from dlm.data.gsm8k_aug import GSM8KExample, load_gsm8k_aug_splits, load_gsm8k_nl_splits
from dlm.data.prontoqa_nl import assert_disjoint_splits, load_prontoqa_nl_split
from dlm.data.prosqa import load_prosqa_split
from dlm.data.surprisal_chunking import (
    SurprisalChunkStore,
    calibrate_surprisal_tau,
    calibrate_tail_surprisal_taus,
    compute_causal_token_nlls,
    surprisal_cache_filename,
)
from dlm.eval.gsm8k_metrics import compute_step_decodability, score_prediction, summarize_decodability, summarize_results
from dlm.models.llm_codec import LLMCodecConfig, LLMLatentCodec


class ChunkListDataset(Dataset):
    """Dataset of `(chunks, example)` for Route A / Route B / Surprisal chunk-local codecs."""

    def __init__(
        self,
        examples: List[GSM8KExample],
        tokenizer,
        strategy: str = "fixed",
        R: int = 5,
        c_expr: int = 12,
        c_res: int = 4,
        max_cot_len: int = 160,
        keep_empty: bool = False,
        surprisal_store: SurprisalChunkStore = None,
        surprisal_tau: float = 0.0,
        surprisal_tau_setup: float = 40.0,
        r_min: int = 2,
        r_max: int = 8,
        r_tail_max: int = 6,
        surprisal_is_nl: bool = False,
    ):
        self.items = []
        is_surp = strategy in ("step_aligned_surprisal", "unaligned_surprisal", "tail_surprisal")
        for ex in examples:
            if is_surp:
                if surprisal_store is None:
                    raise ValueError(f"surprisal_store is required for strategy={strategy!r}")
                chunks = surprisal_store.get_chunks(
                    ex.prompt,
                    ex.steps,
                    strategy=strategy,
                    tau=surprisal_tau,
                    r_min=r_min,
                    r_max=r_max,
                    is_nl=surprisal_is_nl,
                    tokenizer=tokenizer,
                    tau_setup=surprisal_tau_setup,
                    r_tail_max=r_tail_max,
                )
            else:
                chunks = build_codec_chunks(
                    ex.steps,
                    tokenizer,
                    strategy=strategy,
                    R=R,
                    c_expr=c_expr,
                    c_res=c_res,
                    max_cot_len=max_cot_len,
                )
            if chunks or keep_empty:
                self.items.append((chunks, ex))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        return self.items[idx]


def collate_chunk_lists(batch):
    return {
        "chunks_per_ex": [b[0] for b in batch],
        "examples": [b[1] for b in batch],
    }


@torch.no_grad()
def calibrate_chunk_local_stats(
    codec: LLMLatentCodec, loader: DataLoader, device: torch.device, amp_dtype, max_batches: int = 16
):
    if codec.cfg.residual_colar:
        codec.z_mean.zero_()
        codec.z_std.fill_(codec.cfg.embeds_std)
        return
    codec.eval()
    pad_id = getattr(codec.encoder.config, "pad_token_id", 0) or 0
    mus = []
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        flat = [ch for chs in batch["chunks_per_ex"] for ch in chs]
        if not flat:
            continue
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            _, mu, _ = codec.encode_chunk_list(flat, pad_id=pad_id)
        mus.append(mu.float().cpu())
    all_mu = torch.cat(mus, dim=0)
    codec.z_mean.copy_(all_mu.mean(dim=0).to(device))
    codec.z_std.copy_(all_mu.std(dim=0).clamp(min=1e-4).to(device))


@torch.no_grad()
def evaluate_chunk_local_ceiling(
    codec: LLMLatentCodec,
    tokenizer,
    examples: List[GSM8KExample],
    device: torch.device,
    batch_size: int = 16,
    amp_dtype=torch.float16,
    surprisal_store: SurprisalChunkStore = None,
) -> Dict[str, object]:
    codec.eval()
    ds = ChunkListDataset(
        examples,
        tokenizer,
        strategy=codec.cfg.chunk_strategy,
        R=codec.cfg.R,
        c_expr=codec.cfg.c_expr,
        c_res=codec.cfg.c_res,
        max_cot_len=codec.cfg.max_cot_len,
        keep_empty=True,
        surprisal_store=surprisal_store,
        surprisal_tau=float(getattr(codec.cfg, "surprisal_tau", 0.0)),
        surprisal_tau_setup=float(getattr(codec.cfg, "surprisal_tau_setup", 40.0)),
        r_min=int(getattr(codec.cfg, "r_min", 2)),
        r_max=int(getattr(codec.cfg, "r_max", 8)),
        r_tail_max=int(getattr(codec.cfg, "r_tail_max", 6)),
        surprisal_is_nl=bool(getattr(codec.cfg, "surprisal_is_nl", False)),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_chunk_lists)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    results, dec_records, chunk_counts, res_ratios = [], [], [], []

    for batch in loader:
        chunks_per_ex = batch["chunks_per_ex"]
        flat = [ch for chs in chunks_per_ex for ch in chs]
        pred_chunks: List[List[int]] = []
        if flat:
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                z_flat, _, stats = codec.encode_chunk_list(flat, pad_id=pad_id)
                pred_chunks, _ = codec.decode_chunk_ids_and_text(z_flat, tokenizer)
                if codec.cfg.residual_colar:
                    res_ratios.append(float(stats["res_ratio"].item()))

        offset = 0
        for chs, ex in zip(chunks_per_ex, batch["examples"]):
            n_ch = len(chs)
            chunk_counts.append(n_ch)
            ex_pred_ids = [tid for ch in pred_chunks[offset : offset + n_ch] for tid in ch]
            offset += n_ch
            pred_text = tokenizer.decode(ex_pred_ids, skip_special_tokens=True) if ex_pred_ids else ""
            results.append(score_prediction(pred_text, ex.steps, ex.answer))
            dec_records.append(compute_step_decodability(pred_text, ex.steps))

    codec.train()
    summary = summarize_results(results)
    summary["mean_gold_latents"] = sum(chunk_counts) / max(1, len(chunk_counts))
    summary["mean_res_ratio"] = sum(res_ratios) / max(1, len(res_ratios)) if res_ratios else 0.0
    summary["decodability"] = summarize_decodability(dec_records)
    return summary


class CodecGSM8KDataset(Dataset):
    def __init__(self, examples: List[GSM8KExample], tokenizer, max_q_len: int = 128, max_cot_len: int = 160):
        self.items = []
        eos_id = tokenizer.eos_token_id
        for ex in examples:
            q_ids = tokenizer.encode(ex.prompt, add_special_tokens=True)[:max_q_len]
            t_ids = (tokenizer.encode(ex.target, add_special_tokens=False) + [eos_id])[:max_cot_len]
            if q_ids and t_ids:
                self.items.append((q_ids, t_ids, ex))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        return self.items[idx]


def make_codec_collate(pad_id: int, R: int):
    def collate(batch):
        max_q = max(len(x[0]) for x in batch)
        raw_t = max(len(x[1]) for x in batch)
        max_t = ((raw_t + R - 1) // R) * R

        q_ids, q_mask, cot_ids, cot_mask, labels, exs = [], [], [], [], [], []
        for q, t, ex in batch:
            qp = max_q - len(q)
            q_ids.append(q + [pad_id] * qp)
            q_mask.append([1] * len(q) + [0] * qp)

            tp = max_t - len(t)
            cot_ids.append(t + [pad_id] * tp)
            cot_mask.append([1] * len(t) + [0] * tp)
            labels.append(t + [-100] * tp)
            exs.append(ex)

        return {
            "q_ids": torch.tensor(q_ids, dtype=torch.long),
            "q_mask": torch.tensor(q_mask, dtype=torch.long),
            "cot_ids": torch.tensor(cot_ids, dtype=torch.long),
            "cot_mask": torch.tensor(cot_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "examples": exs,
        }
    return collate


@torch.no_grad()
def calibrate_latent_stats(codec: LLMLatentCodec, loader: DataLoader, device: torch.device, amp_dtype, max_batches: int = 16):
    codec.eval()
    mus = []
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        q_ids = batch["q_ids"].to(device)
        q_mask = batch["q_mask"].to(device)
        cot_ids = batch["cot_ids"].to(device)
        cot_mask = batch["cot_mask"].to(device)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            mu, _ = codec.encode_posterior(cot_ids, cot_mask, q_ids=q_ids, q_mask=q_mask)
        active = cot_mask.view(cot_mask.shape[0], -1, codec.cfg.R).sum(dim=-1) > 0
        mus.append(mu.float()[active].cpu())
    all_mu = torch.cat(mus, dim=0)
    codec.z_mean.copy_(all_mu.mean(dim=0).to(device))
    codec.z_std.copy_(all_mu.std(dim=0).clamp(min=1e-4).to(device))


@torch.no_grad()
def evaluate_codec_ceiling(
    codec: LLMLatentCodec,
    tokenizer,
    examples: List[GSM8KExample],
    device: torch.device,
    batch_size: int = 16,
    max_q_len: int = 128,
    max_cot_len: int = 160,
    amp_dtype=torch.float16,
) -> Dict[str, object]:
    codec.eval()
    ds = CodecGSM8KDataset(examples, tokenizer, max_q_len=max_q_len, max_cot_len=max_cot_len)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=make_codec_collate(tokenizer.pad_token_id, codec.cfg.R))
    results = []
    for batch in loader:
        q_ids = batch["q_ids"].to(device)
        q_mask = batch["q_mask"].to(device)
        cot_ids = batch["cot_ids"].to(device)
        cot_mask = batch["cot_mask"].to(device)
        out_len = batch["labels"].shape[1]

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            mu, _ = codec.encode_posterior(cot_ids, cot_mask, q_ids=q_ids, q_mask=q_mask)
            logits = codec.decode_logits(mu, q_ids, q_mask, out_len=out_len)
        pred_ids = logits.argmax(dim=-1).cpu()
        for row_ids, lab_ids, ex in zip(pred_ids, batch["labels"], batch["examples"]):
            valid_len = int((lab_ids != -100).sum().item())
            pred_text = tokenizer.decode(row_ids[:valid_len], skip_special_tokens=True)
            results.append(score_prediction(pred_text, ex.steps, ex.answer))
    codec.train()
    return summarize_results(results)


def build_argparser():
    p = argparse.ArgumentParser()
    p.add_argument("--model-name", default="meta-llama/Llama-3.2-1B-Instruct")
    p.add_argument("--R", type=int, required=True)
    p.add_argument("--d-z", type=int, default=256)
    p.add_argument("--lora-r", type=int, default=128)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--micro-batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--beta", type=float, default=0.05)
    p.add_argument("--free-bits", type=float, default=0.25)
    p.add_argument("--gate-threshold", type=float, default=0.95)
    p.add_argument("--allow-gate-fail", action="store_true", help="Exit 0 even if dev reconstruction gate (<threshold) fails")
    p.add_argument("--max-q-len", type=int, default=512)
    p.add_argument("--max-cot-len", type=int, default=160)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--chunk-local", action="store_true", help="Encode each R-token chunk independently with zero cross-chunk context")
    p.add_argument("--causal-with-question", action="store_true", help="Causal encoder conditioned on question + previous CoT tokens (never future)")
    p.add_argument("--residual-colar", action="store_true", help="Route A: CoLaR sqrt-mean embedding + chunk-local residual trained to reconstruct chunks")
    p.add_argument("--lambda-res", type=float, default=0.0, help="Norm penalty lambda on unit-normalized residual ||delta / embeds_std||^2")
    p.add_argument("--embeds-std", type=float, default=0.018)
    p.add_argument(
        "--chunk-strategy",
        choices=["fixed", "compute_aware", "step_aligned_surprisal", "unaligned_surprisal", "tail_surprisal"],
        default="fixed",
    )
    p.add_argument("--c-expr", type=int, default=12, help="Route B max tokens per expression chunk")
    p.add_argument("--c-res", type=int, default=4, help="Route B max tokens per result chunk")
    p.add_argument("--chunk-local-decode", action="store_true", help="Reconstruct each chunk locally without question or future latents")
    p.add_argument("--use-eoc-codec", action="store_true", help="Use variable-length <EOC> + K-query cross-attention pooling codec")
    p.add_argument("--k-pool-queries", type=int, default=4, help="Number of learned cross-attention pooling queries")
    p.add_argument("--r-min", type=int, default=2, help="Minimum chunk length before surprisal cut")
    p.add_argument("--r-max", type=int, default=8, help="Maximum chunk length cap for surprisal segmentation")
    p.add_argument("--r-tail-max", type=int, default=6, help="Maximum tail chunk length for tail_surprisal")
    p.add_argument("--surprisal-tau", type=float, default=0.0, help="Dev-calibrated cumulative surprisal cut threshold (<=0 calibrates on dev)")
    p.add_argument("--surprisal-tau-setup", type=float, default=0.0, help="Dev-calibrated setup surprisal cut threshold for tail_surprisal")
    p.add_argument("--surprisal-cache-dir", default="outputs/surprisal_cache", help="Directory containing precomputed causal NLL caches")
    p.add_argument("--dataset", choices=["gsm8k", "gsm8k_nl", "prosqa", "prontoqa"], default="gsm8k")
    p.add_argument("--gsm8k-nl-dir", default=None, help="Optional local directory with gsm8k-nl JSON splits")
    p.add_argument("--prosqa-train", default="data/prosqa/prosqa_train.json")
    p.add_argument("--prosqa-val", default="data/prosqa/prosqa_valid.json")
    p.add_argument("--prosqa-test", default="data/prosqa/prosqa_test.json")
    p.add_argument("--prontoqa-train", default="data/prontoqa/prontoqa_train.json")
    p.add_argument("--prontoqa-val", default="data/prontoqa/prontoqa_valid.json")
    p.add_argument("--prontoqa-test", default="data/prontoqa/prontoqa_test.json")
    p.add_argument("--out-dir", required=True)
    return p


def main(argv=None):
    args = build_argparser().parse_args(argv)
    is_surprisal = args.chunk_strategy in ("step_aligned_surprisal", "unaligned_surprisal", "tail_surprisal")
    use_eoc_codec = bool(args.use_eoc_codec or is_surprisal)
    use_chunk_local_decode = bool(
        args.chunk_local_decode or args.residual_colar or args.chunk_strategy == "compute_aware" or use_eoc_codec
    )
    if args.residual_colar:
        args.chunk_local = True
    if args.chunk_strategy == "compute_aware" or is_surprisal or use_eoc_codec:
        args.chunk_local = True
    if args.chunk_local and args.causal_with_question:
        raise ValueError("--chunk-local and --causal-with-question are mutually exclusive")
    if args.dataset == "gsm8k_nl" and args.max_cot_len < 300:
        raise ValueError(f"gsm8k_nl has traces up to 267 tokens; pass --max-cot-len >= 384 (got {args.max_cot_len})")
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

    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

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
    surprisal_is_nl = args.dataset == "gsm8k_nl"
    surprisal_tau = float(args.surprisal_tau)
    surprisal_tau_setup = float(args.surprisal_tau_setup)
    if is_surprisal:
        cache_dir = Path(args.surprisal_cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        stores = {}
        missing_splits = []
        for sp_name in ("train", "validation", "test"):
            c_path = cache_dir / surprisal_cache_filename(args.dataset, sp_name, args.max_cot_len, surprisal_is_nl)
            if c_path.exists():
                stores[sp_name] = SurprisalChunkStore.load(c_path)
            else:
                missing_splits.append((sp_name, c_path))
        if missing_splits:
            print(f"[surprisal] Building missing causal NLL cache for {[s for s, _ in missing_splits]}...", flush=True)
            frozen_lm = AutoModelForCausalLM.from_pretrained(args.model_name, dtype=base_dtype).to(device)
            frozen_lm.eval()
            for sp_name, c_path in missing_splits:
                recs = compute_causal_token_nlls(
                    frozen_lm,
                    tokenizer,
                    splits[sp_name],
                    device=device,
                    batch_size=16,
                    max_cot_len=args.max_cot_len,
                    max_q_len=args.max_q_len,
                    is_nl=surprisal_is_nl,
                    log_every=500,
                )
                st = SurprisalChunkStore.from_records(recs, meta={"dataset": args.dataset, "split": sp_name, "max_cot_len": args.max_cot_len})
                st.save(c_path)
                stores[sp_name] = st
            del frozen_lm
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if args.chunk_strategy == "tail_surprisal":
            if surprisal_tau <= 0.0 or surprisal_tau_setup <= 0.0:
                cal_p = cache_dir / "calibration_summary.json"
                if cal_p.exists():
                    cal = json.loads(cal_p.read_text())
                    if "gsm8k" in cal and "tail_surprisal" in cal["gsm8k"]:
                        blk = cal["gsm8k"]["tail_surprisal"]
                        if surprisal_tau <= 0.0:
                            surprisal_tau = float(blk["tau_tail"])
                        if surprisal_tau_setup <= 0.0:
                            surprisal_tau_setup = float(blk["tau_setup"])
                if surprisal_tau <= 0.0 or surprisal_tau_setup <= 0.0:
                    val_st = stores["validation"]
                    val_entries = [val_st.get_entry_by_index(idx_v) for idx_v in range(len(val_st))]
                    surprisal_tau, surprisal_tau_setup, ach_l = calibrate_tail_surprisal_taus(
                        val_entries,
                        tokenizer=tokenizer,
                        target_mean_chunks=6.312,
                        r_min=args.r_min,
                        r_tail_max=args.r_tail_max,
                        r_setup_max=args.r_max,
                    )
                    print(
                        f"[tail_surprisal] Calibrated tau_tail={surprisal_tau:.6f}, tau_setup={surprisal_tau_setup:.6f} "
                        f"on {args.dataset} validation (mean #L={ach_l:.3f})",
                        flush=True,
                    )
        elif surprisal_tau <= 0.0:
            val_st = stores["validation"]
            val_nlls, val_cuts = [], []
            for idx_v in range(len(val_st)):
                _, nlls_v, cuts_v = val_st.get_entry_by_index(idx_v)
                val_nlls.append(nlls_v)
                val_cuts.append(cuts_v)
            surprisal_tau, ach_l = calibrate_surprisal_tau(
                val_nlls,
                val_cuts,
                target_mean_chunks=6.312,
                r_min=args.r_min,
                r_max=args.r_max,
                step_aligned=(args.chunk_strategy == "step_aligned_surprisal"),
            )
            print(
                f"[surprisal] Calibrated tau={surprisal_tau:.6f} on {args.dataset} validation "
                f"(mean #L={ach_l:.3f}, r_min={args.r_min}, r_max={args.r_max})",
                flush=True,
            )
        surprisal_store = SurprisalChunkStore.merge([stores["train"], stores["validation"], stores["test"]])

    if use_chunk_local_decode:
        train_ds = ChunkListDataset(
            splits["train"],
            tokenizer,
            strategy=args.chunk_strategy,
            R=args.R,
            c_expr=args.c_expr,
            c_res=args.c_res,
            max_cot_len=args.max_cot_len,
            keep_empty=False,
            surprisal_store=surprisal_store,
            surprisal_tau=surprisal_tau,
            surprisal_tau_setup=surprisal_tau_setup,
            r_min=args.r_min,
            r_max=args.r_max,
            r_tail_max=args.r_tail_max,
            surprisal_is_nl=surprisal_is_nl,
        )
        loader = DataLoader(
            train_ds,
            batch_size=args.micro_batch_size,
            shuffle=True,
            collate_fn=collate_chunk_lists,
            drop_last=True,
        )
    else:
        train_ds = CodecGSM8KDataset(splits["train"], tokenizer, args.max_q_len, args.max_cot_len)
        loader = DataLoader(
            train_ds,
            batch_size=args.micro_batch_size,
            shuffle=True,
            collate_fn=make_codec_collate(tokenizer.pad_token_id, args.R),
            drop_last=True,
        )

    grad_accum = max(1, args.batch_size // args.micro_batch_size)
    total_updates = math.ceil(len(loader) / grad_accum) * args.epochs
    snap_1, snap_2 = max(1, total_updates // 3), max(1, (2 * total_updates) // 3)

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    def _build_lora_llm():
        m = AutoModelForCausalLM.from_pretrained(args.model_name, dtype=base_dtype)
        m.config.use_cache = False
        m = get_peft_model(m, lora_cfg)
        for p in m.parameters():
            if p.requires_grad:
                p.data = p.data.to(torch.float32)
        m.enable_input_require_grads()
        m.gradient_checkpointing_enable()
        return m

    enc_llm = _build_lora_llm()
    dec_llm = _build_lora_llm()
    eff_d_z = enc_llm.config.hidden_size if args.residual_colar else args.d_z
    cfg = LLMCodecConfig(
        model_name=args.model_name,
        R=args.R,
        d_z=eff_d_z,
        max_cot_len=args.max_cot_len,
        beta=args.beta,
        free_bits=args.free_bits,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        chunk_local=args.chunk_local,
        causal_with_question=args.causal_with_question,
        residual_colar=args.residual_colar,
        lambda_res=args.lambda_res,
        embeds_std=args.embeds_std,
        chunk_strategy=args.chunk_strategy,
        c_expr=args.c_expr,
        c_res=args.c_res,
        chunk_local_decode=use_chunk_local_decode,
        use_eoc_codec=use_eoc_codec,
        k_pool_queries=args.k_pool_queries,
        r_min=args.r_min,
        r_max=args.r_max,
        r_tail_max=args.r_tail_max,
        surprisal_tau=surprisal_tau,
        surprisal_tau_setup=surprisal_tau_setup,
        surprisal_is_nl=surprisal_is_nl,
    )
    codec = LLMLatentCodec(enc_llm, dec_llm, cfg).to(device)
    optimizer = torch.optim.AdamW(codec.parameters(), lr=args.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    update_step, log_window, tokens_seen, run_loss, run_rec, run_res = 0, 0, 0, 0.0, 0.0, 0.0
    t0 = time.time()
    optimizer.zero_grad(set_to_none=True)

    for _ in range(1, args.epochs + 1):
        for micro_idx, batch in enumerate(loader, start=1):
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                if use_chunk_local_decode:
                    flat_chunks = [ch for chs in batch["chunks_per_ex"] for ch in chs]
                    tokens_seen += sum(len(ch) for ch in flat_chunks)
                    loss, rec_l, stats = codec.compute_chunk_local_loss(
                        flat_chunks, eos_id=tokenizer.eos_token_id, pad_id=pad_id
                    )
                    res_r = float(stats["res_ratio"])
                else:
                    q_ids, q_mask = batch["q_ids"].to(device), batch["q_mask"].to(device)
                    cot_ids, cot_mask = batch["cot_ids"].to(device), batch["cot_mask"].to(device)
                    labels = batch["labels"].to(device)
                    tokens_seen += int(cot_mask.sum().item())
                    loss, rec_l, _ = codec.compute_loss(q_ids, q_mask, cot_ids, cot_mask, labels)
                    res_r = 0.0
                loss = loss / grad_accum

            scaler.scale(loss).backward()
            run_loss += float(loss.detach())
            run_rec += float(rec_l) / grad_accum
            run_res += res_r / grad_accum

            if micro_idx % grad_accum == 0 or micro_idx == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(codec.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                update_step += 1
                log_window += 1

                if update_step % args.log_every == 0 or update_step == 1:
                    denom = max(1, log_window)
                    extra = f" | res_ratio={run_res/denom:.3f}" if args.residual_colar else ""
                    print(
                        f"  [codec R={args.R} {args.chunk_strategy}] update {update_step:5d}/{total_updates} "
                        f"| tokens={tokens_seen:,} | loss={run_loss/denom:.4f} | recon={run_rec/denom:.4f}{extra} "
                        f"| {(time.time()-t0)/60:.1f}m"
                    )
                    run_loss, run_rec, run_res, log_window = 0.0, 0.0, 0.0, 0

                if update_step in (snap_1, snap_2):
                    torch.save(
                        {"cfg": asdict(cfg), "state_dict": codec.state_dict(), "gate_passed": False},
                        out_dir / f"codec_step_{update_step}.pt",
                    )

    if use_chunk_local_decode:
        calibrate_chunk_local_stats(codec, loader, device, amp_dtype)
        dev_metrics = evaluate_chunk_local_ceiling(
            codec, tokenizer, splits["validation"], device, 16, amp_dtype, surprisal_store=surprisal_store
        )
        test_metrics = evaluate_chunk_local_ceiling(
            codec, tokenizer, splits["test"], device, 16, amp_dtype, surprisal_store=surprisal_store
        )
    else:
        calibrate_latent_stats(codec, loader, device, amp_dtype)
        dev_metrics = evaluate_codec_ceiling(codec, tokenizer, splits["validation"], device, 16, args.max_q_len, args.max_cot_len, amp_dtype)
        test_metrics = evaluate_codec_ceiling(codec, tokenizer, splits["test"], device, 16, args.max_q_len, args.max_cot_len, amp_dtype)

    gate_passed = dev_metrics["step_exact_accuracy"] >= args.gate_threshold
    ckpt_path = out_dir / "codec_final.pt"
    torch.save({"cfg": asdict(cfg), "state_dict": codec.state_dict(), "gate_passed": gate_passed}, ckpt_path)

    report = {
        "R": args.R,
        "d_z": cfg.d_z,
        "dataset": args.dataset,
        "residual_colar": args.residual_colar,
        "lambda_res": args.lambda_res,
        "chunk_strategy": args.chunk_strategy,
        "c_expr": args.c_expr,
        "c_res": args.c_res,
        "chunk_local_decode": use_chunk_local_decode,
        "use_eoc_codec": use_eoc_codec,
        "k_pool_queries": args.k_pool_queries,
        "r_min": args.r_min,
        "r_max": args.r_max,
        "r_tail_max": args.r_tail_max,
        "surprisal_tau": surprisal_tau,
        "surprisal_tau_setup": surprisal_tau_setup,
        "surprisal_is_nl": surprisal_is_nl,
        "updates": update_step,
        "batch_size": args.batch_size,
        "tokens_seen": tokens_seen,
        "gate_threshold": args.gate_threshold,
        "gate_passed": gate_passed,
        "dev_ceiling": dev_metrics,
        "test_ceiling": test_metrics,
    }
    (out_dir / "codec_metrics.json").write_text(json.dumps(report, indent=2))
    scope = (
        f"residual_colar lam={args.lambda_res}"
        if args.residual_colar
        else (
            f"{args.chunk_strategy}(tau={surprisal_tau:.3f},r=[{args.r_min},{args.r_max}],K={args.k_pool_queries})"
            if is_surprisal
            else (
                f"compute_aware({args.c_expr},{args.c_res})"
                if args.chunk_strategy == "compute_aware"
                else ("chunk-local" if args.chunk_local else ("causal+question" if args.causal_with_question else "causal-trace"))
            )
        )
    )
    lat_note = f" | #L={test_metrics['mean_gold_latents']:.2f}" if "mean_gold_latents" in test_metrics else ""
    res_note = f" | res_ratio={test_metrics['mean_res_ratio']:.3f}" if args.residual_colar else ""
    summary = (
        f"Codec R={args.R} ({scope}, d_z={cfg.d_z}) | Updates={update_step} | Tokens={tokens_seen:,}\n"
        f"Dev Ceiling : Step Exact = {dev_metrics['step_exact_accuracy']*100:.2f}% | Answer Acc = {dev_metrics['answer_accuracy']*100:.2f}% | Gate (>=95%): {'PASS' if gate_passed else 'FAIL'}\n"
        f"Test Ceiling: Step Exact = {test_metrics['step_exact_accuracy']*100:.2f}% | Answer Acc = {test_metrics['answer_accuracy']*100:.2f}%{lat_note}{res_note}\n"
    )
    print("\n" + summary)
    (out_dir / "summary.txt").write_text(summary)
    if out_dir.parent.name == "outputs":
        Path("outputs").mkdir(parents=True, exist_ok=True)
        if use_chunk_local_decode:
            Path(f"outputs/{out_dir.name}.txt").write_text(summary)
        else:
            suffix = "_local" if args.chunk_local else ("_causal_q" if args.causal_with_question else "")
            Path(f"outputs/phase1b_codec_r{args.R}{suffix}_s{args.seed}.txt").write_text(summary)
    if not gate_passed and not args.allow_gate_fail:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
