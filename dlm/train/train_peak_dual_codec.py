"""Track 3 Stage 1: Train Peak-Dual Quantized {4, 12/16} Slot Codec and verify >= 95% gate."""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch
from torch.utils.data import DataLoader, Dataset

from dlm.data.gsm8k_aug import GSM8KExample, load_gsm8k_aug_splits, load_gsm8k_nl_splits
from dlm.data.peak_dual import MODE_COMMIT, PeakDualChunkStore, calibrate_peak_dual_taus
from dlm.data.surprisal_chunking import SurprisalChunkStore, compute_causal_token_nlls, surprisal_cache_filename
from dlm.eval.gsm8k_metrics import compute_step_decodability, score_prediction, summarize_decodability, summarize_results
from dlm.models.peak_dual_codec import PeakDualCodecConfig, PeakDualLatentCodec
from dlm.train.resume_utils import load_epoch_resume, save_epoch_resume, should_skip_completed, time_budget_exceeded


class PeakDualDataset(Dataset):
    def __init__(
        self,
        examples: List[GSM8KExample],
        tokenizer,
        store: PeakDualChunkStore,
        tau_tail: float,
        tau_setup: float,
        r_min: int,
        r_commit_max: int,
        r_setup_max: int,
        is_nl: bool,
        keep_empty: bool = False,
        clause_delimited: bool = False,
        clause_min_comma: int = 12,
    ):
        self.items: List[Tuple[List[List[int]], List[int], GSM8KExample]] = []
        for ex in examples:
            chunks, modes = store.get_chunks_and_modes(
                ex.prompt,
                ex.steps,
                tokenizer=tokenizer,
                tau_tail=tau_tail,
                tau_setup=tau_setup,
                r_min=r_min,
                r_commit_max=r_commit_max,
                r_setup_max=r_setup_max,
                is_nl=is_nl,
                clause_delimited=clause_delimited,
                clause_min_comma=clause_min_comma,
            )
            if chunks or keep_empty:
                self.items.append((chunks, modes, ex))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        return self.items[idx]


def collate_peak_dual(batch):
    return {
        "chunks_per_ex": [b[0] for b in batch],
        "modes_per_ex": [b[1] for b in batch],
        "examples": [b[2] for b in batch],
    }


@torch.no_grad()
def calibrate_peak_dual_stats(
    codec: PeakDualLatentCodec,
    loader: DataLoader,
    device: torch.device,
    amp_dtype,
    max_batches: int = 16,
) -> None:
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
def evaluate_peak_dual_ceiling(
    codec: PeakDualLatentCodec,
    tokenizer,
    examples: List[GSM8KExample],
    store: PeakDualChunkStore,
    device: torch.device,
    batch_size: int = 16,
    amp_dtype=torch.float16,
) -> Dict[str, object]:
    codec.eval()
    ds = PeakDualDataset(
        examples,
        tokenizer,
        store=store,
        tau_tail=float(codec.cfg.surprisal_tau),
        tau_setup=float(codec.cfg.surprisal_tau_setup),
        r_min=int(codec.cfg.r_min),
        r_commit_max=int(codec.cfg.r_commit_max),
        r_setup_max=int(codec.cfg.r_setup_max),
        is_nl=bool(codec.cfg.surprisal_is_nl),
        keep_empty=True,
        clause_delimited=bool(getattr(codec.cfg, "clause_delimited", False)),
        clause_min_comma=int(getattr(codec.cfg, "clause_min_comma", 12)),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_peak_dual)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    results, gold_mode_results, dec_records = [], [], []
    chunk_counts: List[int] = []
    mode_hits, mode_tot = 0, 0
    commit_cnt, setup_cnt = 0, 0

    for batch in loader:
        chunks_per_ex = batch["chunks_per_ex"]
        modes_per_ex = batch["modes_per_ex"]
        flat = [ch for chs in chunks_per_ex for ch in chs]
        flat_modes = [m for ms in modes_per_ex for m in ms]
        pred_chunks: List[List[int]] = []
        gold_mode_chunks: List[List[int]] = []
        if flat:
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                z_flat, _, _ = codec.encode_chunk_list(flat, pad_id=pad_id)
                pred_modes = codec.predict_modes(z_flat).cpu().tolist()
                mode_hits += sum(int(p == g) for p, g in zip(pred_modes, flat_modes))
                mode_tot += len(flat_modes)
                commit_cnt += sum(1 for g in flat_modes if g == 0)
                setup_cnt += sum(1 for g in flat_modes if g == 1)
                pred_chunks, _ = codec.decode_chunk_ids_and_text(z_flat, tokenizer, modes=None)
                gold_mode_chunks, _ = codec.decode_chunk_ids_and_text(z_flat, tokenizer, modes=flat_modes)

        offset = 0
        for chs, ex in zip(chunks_per_ex, batch["examples"]):
            n_ch = len(chs)
            chunk_counts.append(n_ch)
            ex_pred_ids = [tid for ch in pred_chunks[offset : offset + n_ch] for tid in ch]
            ex_gold_m_ids = [tid for ch in gold_mode_chunks[offset : offset + n_ch] for tid in ch]
            offset += n_ch
            pred_text = tokenizer.decode(ex_pred_ids, skip_special_tokens=True) if ex_pred_ids else ""
            gm_text = tokenizer.decode(ex_gold_m_ids, skip_special_tokens=True) if ex_gold_m_ids else ""
            results.append(score_prediction(pred_text, ex.steps, ex.answer))
            gold_mode_results.append(score_prediction(gm_text, ex.steps, ex.answer))
            dec_records.append(compute_step_decodability(pred_text, ex.steps))

    codec.train()
    summary = summarize_results(results)
    gm_sum = summarize_results(gold_mode_results)
    summary["gold_mode_step_exact"] = gm_sum["step_exact_accuracy"]
    summary["mode_accuracy"] = (mode_hits / mode_tot) if mode_tot > 0 else 1.0
    summary["commit_fraction"] = (commit_cnt / mode_tot) if mode_tot > 0 else 0.0
    summary["mean_gold_latents"] = sum(chunk_counts) / max(1, len(chunk_counts))
    summary["decodability"] = summarize_decodability(dec_records)
    return summary


def build_argparser():
    p = argparse.ArgumentParser(description="Track 3 Stage 1: Peak-Dual Quantized {4, 12/16} Codec")
    p.add_argument("--model-name", default="/mnt/beegfs/bulk/mirror/jsz45/colar/models/llms/Llama-3.2-1B-Instruct")
    p.add_argument("--dataset", choices=["gsm8k", "gsm8k_nl"], default="gsm8k")
    p.add_argument("--gsm8k-nl-dir", default=None)
    p.add_argument("--surprisal-cache-dir", default="outputs/surprisal_cache_tail")
    p.add_argument("--d-z", type=int, default=256)
    p.add_argument("--lora-r", type=int, default=128)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--k-pool-queries", type=int, default=4)
    p.add_argument("--r-min", type=int, default=2)
    p.add_argument("--r-commit-max", type=int, default=4)
    p.add_argument("--r-setup-max", type=int, default=0, help="<=0 defaults to 12 for gsm8k, 16 for gsm8k_nl")
    p.add_argument("--target-val-latents", type=float, default=0.0, help="<=0 defaults to 6.4 for gsm8k, 7.8 for gsm8k_nl")
    p.add_argument("--tau-tail", type=float, default=0.0)
    p.add_argument("--tau-setup", type=float, default=0.0)
    p.add_argument("--max-q-len", type=int, default=512)
    p.add_argument("--max-cot-len", type=int, default=0, help="<=0 defaults to 160 for gsm8k, 512 for gsm8k_nl")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--micro-batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--beta", type=float, default=0.05)
    p.add_argument("--free-bits", type=float, default=0.25)
    p.add_argument("--mode-loss-weight", type=float, default=0.1)
    p.add_argument("--gate-threshold", type=float, default=0.95)
    p.add_argument("--allow-gate-fail", action="store_true")
    p.add_argument("--clause-delimited", action="store_true")
    p.add_argument("--clause-min-comma", type=int, default=12)
    p.add_argument("--calibrate-only", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-run-minutes", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--out-dir", required=True)
    return p


def log_calibration_sanity(
    examples: Sequence[GSM8KExample],
    peak_store: PeakDualChunkStore,
    tokenizer,
    tau_tail: float,
    tau_setup: float,
    r_min: int,
    r_commit_max: int,
    r_setup_max: int,
    is_nl: bool,
    clause_delimited: bool,
    clause_min_comma: int,
    n_print: int = 5,
) -> Dict[str, object]:
    """Audit dev split segmentation stats (zero >r_setup_max overflow, 0 step crossing) and print sample traces."""
    tot_chunks = 0
    max_len = 0
    overflows = 0
    step_crossings = 0
    commit_cnt = 0
    sample_traces = []
    for idx, ex in enumerate(examples):
        c_ids, spans, chunks, modes, step_cuts, _ = peak_store.get_spans_chunks_modes(
            ex.prompt,
            ex.steps,
            tokenizer=tokenizer,
            tau_tail=tau_tail,
            tau_setup=tau_setup,
            r_min=r_min,
            r_commit_max=r_commit_max,
            r_setup_max=r_setup_max,
            is_nl=is_nl,
            clause_delimited=clause_delimited,
            clause_min_comma=clause_min_comma,
        )
        tot_chunks += len(spans)
        for (sa, sb), m in zip(spans, modes):
            L = sb - sa
            if L > max_len:
                max_len = L
            if L > r_setup_max:
                overflows += 1
            if any(sa < sc < sb for sc in step_cuts):
                step_crossings += 1
            if m == MODE_COMMIT:
                commit_cnt += 1
        if idx < n_print:
            parts = []
            for (sa, sb), m in zip(spans, modes):
                tag = "C" if m == MODE_COMMIT else "S"
                parts.append(f"[{tag}:{sb - sa}] {tokenizer.decode(c_ids[sa:sb])!r}")
            sample_traces.append({"idx": idx, "n_chunks": len(spans), "formatted": " | ".join(parts)})
    n_ex = max(1, len(examples))
    stats = {
        "n_examples": len(examples),
        "mean_latents": tot_chunks / n_ex,
        "max_chunk_len": max_len,
        "overflow_gt_r_setup": overflows,
        "step_crossings": step_crossings,
        "step_crossing_rate": step_crossings / max(1, tot_chunks),
        "commit_fraction": commit_cnt / max(1, tot_chunks),
    }
    print(
        f"[peak_dual_cal] n={len(examples)} | #L={stats['mean_latents']:.3f} | max_len={max_len} "
        f"| overflow(>{r_setup_max})={overflows} | step_cross={step_crossings} | commit_frac={stats['commit_fraction']*100:.1f}%",
        flush=True,
    )
    for tr in sample_traces:
        print(f"  [dev trace {tr['idx']} (#L={tr['n_chunks']})] {tr['formatted']}", flush=True)
    return {**stats, "sample_traces": sample_traces}


def main(argv=None):
    args = build_argparser().parse_args(argv)
    is_nl = args.dataset == "gsm8k_nl"
    r_setup_max = args.r_setup_max if args.r_setup_max > 0 else (16 if is_nl else 12)
    target_val_l = args.target_val_latents if args.target_val_latents > 0.0 else (7.8 if is_nl else 6.4)
    max_cot_len = args.max_cot_len if args.max_cot_len > 0 else (512 if is_nl else 160)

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
    if args.resume and should_skip_completed(out_dir, ("codec_final.pt", "codec_metrics.json", "summary.txt")):
        print(f"[resume] {out_dir}/summary.txt already exists; skipping completed Stage-1 run.")
        return
    wall_t0 = time.time()

    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    splits = (
        load_gsm8k_nl_splits(local_dir=args.gsm8k_nl_dir, mode="cot", seed=args.seed)
        if is_nl
        else load_gsm8k_aug_splits(mode="cot", seed=args.seed)
    )

    cache_dir = Path(args.surprisal_cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    stores: Dict[str, SurprisalChunkStore] = {}
    missing_splits = []
    for sp_name in ("train", "validation", "test"):
        c_path = cache_dir / surprisal_cache_filename(args.dataset, sp_name, max_cot_len, is_nl)
        if c_path.exists():
            stores[sp_name] = SurprisalChunkStore.load(c_path)
        else:
            missing_splits.append((sp_name, c_path))
    if missing_splits:
        print(f"[peak_dual] Building missing NLL cache for {[s for s, _ in missing_splits]}...", flush=True)
        frozen_lm = AutoModelForCausalLM.from_pretrained(args.model_name, dtype=base_dtype).to(device)
        frozen_lm.eval()
        for sp_name, c_path in missing_splits:
            recs = compute_causal_token_nlls(
                frozen_lm,
                tokenizer,
                splits[sp_name],
                device=device,
                batch_size=16,
                max_cot_len=max_cot_len,
                max_q_len=args.max_q_len,
                is_nl=is_nl,
                log_every=500,
            )
            st = SurprisalChunkStore.from_records(recs, meta={"dataset": args.dataset, "split": sp_name, "max_cot_len": max_cot_len})
            st.save(c_path)
            stores[sp_name] = st
        del frozen_lm
        if device.type == "cuda":
            torch.cuda.empty_cache()

    tau_tail = float(args.tau_tail)
    tau_setup = float(args.tau_setup)
    if tau_tail <= 0.0 or tau_setup <= 0.0:
        val_st = stores["validation"]
        val_entries = [val_st.get_entry_by_index(i) for i in range(len(val_st))]
        tau_tail, tau_setup, ach_val_l = calibrate_peak_dual_taus(
            val_entries,
            tokenizer=tokenizer,
            target_mean_chunks=target_val_l,
            r_min=args.r_min,
            r_commit_max=args.r_commit_max,
            r_setup_max=r_setup_max,
            clause_delimited=args.clause_delimited,
            clause_min_comma=args.clause_min_comma,
        )
        print(
            f"[peak_dual] Dev calibrated on {args.dataset}: tau_tail={tau_tail:.6f}, tau_setup={tau_setup:.6f}, "
            f"val_#L={ach_val_l:.3f} (target={target_val_l:.2f}, r_commit={args.r_commit_max}, r_setup={r_setup_max}, "
            f"K={args.k_pool_queries}, clause_delimited={args.clause_delimited})",
            flush=True,
        )

    merged_base = SurprisalChunkStore.merge([stores["train"], stores["validation"], stores["test"]])
    peak_store = PeakDualChunkStore(merged_base)

    if args.clause_delimited or args.calibrate_only:
        cal_stats = log_calibration_sanity(
            splits["validation"],
            peak_store=peak_store,
            tokenizer=tokenizer,
            tau_tail=tau_tail,
            tau_setup=tau_setup,
            r_min=args.r_min,
            r_commit_max=args.r_commit_max,
            r_setup_max=r_setup_max,
            is_nl=is_nl,
            clause_delimited=args.clause_delimited,
            clause_min_comma=args.clause_min_comma,
            n_print=5,
        )
        if args.calibrate_only:
            (out_dir / "calibration_summary.json").write_text(
                json.dumps(
                    {
                        "dataset": args.dataset,
                        "r_min": args.r_min,
                        "r_commit_max": args.r_commit_max,
                        "r_setup_max": r_setup_max,
                        "k_pool_queries": args.k_pool_queries,
                        "clause_delimited": args.clause_delimited,
                        "clause_min_comma": args.clause_min_comma,
                        "tau_tail": tau_tail,
                        "tau_setup": tau_setup,
                        **cal_stats,
                    },
                    indent=2,
                )
            )
            return

    train_ds = PeakDualDataset(
        splits["train"],
        tokenizer,
        store=peak_store,
        tau_tail=tau_tail,
        tau_setup=tau_setup,
        r_min=args.r_min,
        r_commit_max=args.r_commit_max,
        r_setup_max=r_setup_max,
        is_nl=is_nl,
        keep_empty=False,
        clause_delimited=args.clause_delimited,
        clause_min_comma=args.clause_min_comma,
    )
    loader = DataLoader(train_ds, batch_size=args.micro_batch_size, shuffle=True, collate_fn=collate_peak_dual, drop_last=True)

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

    cfg = PeakDualCodecConfig(
        model_name=args.model_name,
        R=5,
        d_z=args.d_z,
        max_cot_len=max_cot_len,
        beta=args.beta,
        free_bits=args.free_bits,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        k_pool_queries=args.k_pool_queries,
        r_min=args.r_min,
        r_commit_max=args.r_commit_max,
        r_setup_max=r_setup_max,
        r_max=r_setup_max,
        surprisal_tau=tau_tail,
        surprisal_tau_setup=tau_setup,
        surprisal_is_nl=is_nl,
        mode_loss_weight=args.mode_loss_weight,
        clause_delimited=args.clause_delimited,
        clause_min_comma=args.clause_min_comma,
    )
    codec = PeakDualLatentCodec(_build_lora_llm(), _build_lora_llm(), cfg).to(device)
    trainable_names = {n for n, p in codec.named_parameters() if p.requires_grad}
    optimizer = torch.optim.AdamW(codec.parameters(), lr=args.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    update_step, log_window, tokens_seen, run_loss, run_rec, run_macc = 0, 0, 0, 0.0, 0.0, 0.0
    resume_path = out_dir / "resume_latest.pt"
    start_epoch = 1
    if args.resume:
        start_epoch, update_step, tokens_seen, _ = load_epoch_resume(resume_path, codec, optimizer, scaler)
    t0 = time.time()
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(start_epoch, args.epochs + 1):
        for micro_idx, batch in enumerate(loader, start=1):
            flat_chunks = [ch for chs in batch["chunks_per_ex"] for ch in chs]
            flat_modes = [m for ms in batch["modes_per_ex"] for m in ms]
            tokens_seen += sum(len(ch) for ch in flat_chunks)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                loss, rec_l, stats = codec.compute_peak_dual_loss(flat_chunks, flat_modes, pad_id=pad_id)
                loss = loss / grad_accum
            scaler.scale(loss).backward()
            run_loss += float(loss.detach())
            run_rec += float(rec_l) / grad_accum
            run_macc += float(stats["mode_acc"]) / grad_accum

            if micro_idx % grad_accum == 0 or micro_idx == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(codec.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                update_step += 1
                log_window += 1

                if update_step % args.log_every == 0 or update_step == 1 or update_step == total_updates:
                    denom = max(1, log_window)
                    print(
                        f"  [peak_dual ds={args.dataset} {args.r_commit_max}/{r_setup_max}] upd {update_step:4d}/{total_updates} "
                        f"| tokens={tokens_seen:,} | loss={run_loss/denom:.4f} | recon={run_rec/denom:.4f} | mode_acc={run_macc/denom*100:.2f}% "
                        f"| {(time.time()-t0)/60:.1f}m",
                        flush=True,
                    )
                    run_loss, run_rec, run_macc, log_window = 0.0, 0.0, 0.0, 0

                if update_step in (snap_1, snap_2):
                    torch.save(
                        {"cfg": asdict(cfg), "state_dict": codec.state_dict(), "gate_passed": False},
                        out_dir / f"codec_step_{update_step}.pt",
                    )

        if args.resume or args.max_run_minutes > 0:
            save_epoch_resume(resume_path, codec, trainable_names, optimizer, scaler, epoch, update_step, tokens_seen)
            if epoch < args.epochs and time_budget_exceeded(wall_t0, args.max_run_minutes):
                print(f"[resume] Time budget {args.max_run_minutes}m reached after epoch {epoch}; exiting 0 for next slice.", flush=True)
                return

    calibrate_peak_dual_stats(codec, loader, device, amp_dtype)
    dev_metrics = evaluate_peak_dual_ceiling(codec, tokenizer, splits["validation"], peak_store, device, 16, amp_dtype)
    test_metrics = evaluate_peak_dual_ceiling(codec, tokenizer, splits["test"], peak_store, device, 16, amp_dtype)

    gate_passed = dev_metrics["step_exact_accuracy"] >= args.gate_threshold
    torch.save({"cfg": asdict(cfg), "state_dict": codec.state_dict(), "gate_passed": gate_passed}, out_dir / "codec_final.pt")

    report = {
        "dataset": args.dataset,
        "r_min": args.r_min,
        "r_commit_max": args.r_commit_max,
        "r_setup_max": r_setup_max,
        "k_pool_queries": cfg.k_pool_queries,
        "clause_delimited": cfg.clause_delimited,
        "clause_min_comma": cfg.clause_min_comma,
        "tau_tail": tau_tail,
        "tau_setup": tau_setup,
        "d_z": cfg.d_z,
        "updates": update_step,
        "batch_size": args.batch_size,
        "tokens_seen": tokens_seen,
        "gate_threshold": args.gate_threshold,
        "gate_passed": gate_passed,
        "dev_ceiling": dev_metrics,
        "test_ceiling": test_metrics,
    }
    (out_dir / "codec_metrics.json").write_text(json.dumps(report, indent=2))
    summary = (
        f"PeakDual Codec ({args.dataset}, R={args.r_commit_max}/{r_setup_max}, tau_t={tau_tail:.4f}, tau_s={tau_setup:.2f}) | Updates={update_step} | Tokens={tokens_seen:,}\n"
        f"Dev Ceiling : Step Exact = {dev_metrics['step_exact_accuracy']*100:.2f}% (gold_mode={dev_metrics['gold_mode_step_exact']*100:.2f}%, mode_acc={dev_metrics['mode_accuracy']*100:.2f}%) | #L={dev_metrics['mean_gold_latents']:.2f} | Gate (>=95%): {'PASS' if gate_passed else 'FAIL'}\n"
        f"Test Ceiling: Step Exact = {test_metrics['step_exact_accuracy']*100:.2f}% (gold_mode={test_metrics['gold_mode_step_exact']*100:.2f}%, mode_acc={test_metrics['mode_accuracy']*100:.2f}%) | #L={test_metrics['mean_gold_latents']:.2f} | commit_frac={test_metrics['commit_fraction']*100:.1f}%\n"
    )
    print("\n" + summary, flush=True)
    (out_dir / "summary.txt").write_text(summary)
    if not gate_passed and not args.allow_gate_fail:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
