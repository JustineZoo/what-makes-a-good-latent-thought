"""True Phase 2a: Train and evaluate C1/C2 inside Native CoLaR on Llama-3.2-1B-Instruct.

Systems:
  - colar       : Vanilla CoLaR (fixed chunk c=5, single Gaussian LatentPolicy)
  - colar_c1    : + C1 (Step-aligned, load-capped chunking <= c')
  - colar_c2    : + C2 (Factorized K sub-slot Gaussian policy)
  - colar_c1_c2 : + C1 + C2 (Gate B candidate)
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

from dlm.data.gsm8k_aug import GSM8KExample, load_gsm8k_aug_splits, load_gsm8k_nl_splits
from dlm.data.ood_math import load_ood_math_split, load_optional_gsm_symbolic
from dlm.data.prontoqa_nl import assert_disjoint_splits, load_prontoqa_nl_split
from dlm.data.prosqa import load_prosqa_split
from dlm.data.surprisal_chunking import (
    SurprisalChunkStore,
    calibrate_surprisal_tau,
    surprisal_cache_filename,
)
from dlm.eval.gsm8k_metrics import score_prediction, summarize_results
from dlm.models.phase2_colar import Phase2CoLaR
from dlm.train.resume_utils import (
    load_epoch_resume,
    save_epoch_resume,
    should_skip_completed,
    time_budget_exceeded,
)
from dlm.train.train_phase2_token_mtp import compute_kv_cache_kb


class CoLaRQSADataset(Dataset):
    """Dataset wrapper converting GSM8KExample / ProsQAExample to CoLaR fields."""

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


def collate_qsa(batch: List[Dict[str, object]]) -> Dict[str, object]:
    return {
        "question": [b["question"] for b in batch],
        "steps": [b["steps"] for b in batch],
        "answer": [b["answer"] for b in batch],
        "example": [b["example"] for b in batch],
    }


def extract_colar_pred_answer(raw_text: str) -> str:
    """Parse CoLaR generated output ('Answer:18' or '###Answer:18') to canonical string."""
    s = raw_text.strip().strip("#").strip()
    if "Answer:" in s:
        s = s.split("Answer:")[-1].strip()
    elif "####" in s:
        s = s.split("####")[-1].strip()
    return s


@torch.no_grad()
def evaluate_phase2_colar(
    model: Phase2CoLaR,
    examples: Sequence[object],
    batch_size: int = 32,
    max_n_latent_forward: int = 64,
    max_new_tokens: int = 24,
    latent_temperature: float = 0.0,
    do_sample_answer: bool = False,
    save_preds_path: Optional[str] = None,
) -> Dict[str, object]:
    model.eval()
    ds = CoLaRQSADataset(examples)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_qsa)

    all_res = []
    latent_counts: List[int] = []
    kv_lens: List[int] = []
    raw_samples = []
    raw_rows = []
    t0 = time.perf_counter()

    for batch in loader:
        gen_out = model.latent_generate(
            questions=batch["question"],
            max_n_latent_forward=max_n_latent_forward,
            max_new_tokens=max_new_tokens,
            latent_temperature=latent_temperature,
            do_sample_answer=do_sample_answer,
            greedy_eol=True,
            return_latent_info=True,
        )
        pred_ids, n_lat = gen_out[0], gen_out[1]
        if len(gen_out) >= 4:
            kv_lens.extend(int(x) for x in gen_out[3].cpu().tolist())
        pred_strs = model.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        n_lat_list = n_lat.squeeze(-1).cpu().tolist()
        latent_counts.extend(int(x) for x in n_lat_list)

        for ex, p_str in zip(batch["example"], pred_strs):
            idx = len(all_res)
            ans_extracted = extract_colar_pred_answer(p_str)
            # Pass extracted answer in canonical #### format for exact grading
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
                        "n_latent_forward": latent_counts[idx],
                    }
                )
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
    summary = summarize_results(all_res)
    summary["mean_n_latent_forward"] = sum(latent_counts) / max(1, len(latent_counts))
    if kv_lens:
        mean_kv_tokens = sum(kv_lens) / len(kv_lens)
        summary["mean_kv_tokens"] = mean_kv_tokens
        summary["mean_kv_kb"] = compute_kv_cache_kb(model.llm, mean_kv_tokens)
    summary["wall_clock_sec"] = elapsed
    summary["ms_per_sample"] = (elapsed / max(1, len(examples))) * 1000.0
    summary["n_evaluated"] = len(examples)
    summary["sample_predictions"] = raw_samples
    model.train()
    return summary


def load_surprisal_for_colar(
    dataset: str,
    cache_dir: str | Path,
    max_cot_len: int,
    surprisal_tau: float = 0.0,
    r_min: int = 2,
    r_max: int = 8,
) -> tuple[SurprisalChunkStore, float, bool]:
    """Load merged precomputed SurprisalChunkStore and resolve calibrated tau."""
    is_nl = dataset == "gsm8k_nl"
    ds_tag = "gsm8k_nl" if is_nl else "gsm8k"
    root = Path(cache_dir)
    stores: Dict[str, SurprisalChunkStore] = {}
    for sp_name in ("train", "validation", "test"):
        c_path = root / surprisal_cache_filename(ds_tag, sp_name, max_cot_len, is_nl)
        if not c_path.exists():
            raise FileNotFoundError(
                f"Missing precomputed surprisal cache {c_path}; run scripts/precompute_surprisal_cache.py first."
            )
        stores[sp_name] = SurprisalChunkStore.load(c_path)

    tau = float(surprisal_tau)
    if tau <= 0.0:
        if is_nl:
            cal_path = root / "calibration_summary.json"
            if cal_path.exists():
                cal = json.loads(cal_path.read_text())
                tau = float(cal["gsm8k"]["step_aligned_surprisal"]["tau"])
            else:
                raise ValueError("Pass --surprisal-tau > 0 for gsm8k_nl when calibration_summary.json is absent.")
        else:
            val_st = stores["validation"]
            val_nlls, val_cuts = [], []
            for idx_v in range(len(val_st)):
                _, nlls_v, cuts_v = val_st.get_entry_by_index(idx_v)
                val_nlls.append(nlls_v)
                val_cuts.append(cuts_v)
            tau, ach_l = calibrate_surprisal_tau(
                val_nlls,
                val_cuts,
                target_mean_chunks=6.312,
                r_min=r_min,
                r_max=r_max,
                step_aligned=True,
            )
            print(
                f"[surprisal] Calibrated tau={tau:.6f} on {dataset} validation (mean #L={ach_l:.3f})",
                flush=True,
            )

    merged = SurprisalChunkStore.merge([stores["train"], stores["validation"], stores["test"]])
    return merged, tau, is_nl


def load_tail_surprisal_for_colar(
    dataset: str,
    cache_dir: str | Path,
    max_cot_len: int,
    surprisal_tau: float = 0.0,
    surprisal_tau_setup: float = 0.0,
    r_min: int = 2,
    r_tail_max: int = 6,
    r_max: int = 12,
    tokenizer=None,
) -> tuple[SurprisalChunkStore, float, float, bool]:
    """Load merged precomputed SurprisalChunkStore and resolve calibrated (tau_tail, tau_setup)."""
    is_nl = dataset == "gsm8k_nl"
    ds_tag = "gsm8k_nl" if is_nl else "gsm8k"
    root = Path(cache_dir)
    stores: Dict[str, SurprisalChunkStore] = {}
    for sp_name in ("train", "validation", "test"):
        c_path = root / surprisal_cache_filename(ds_tag, sp_name, max_cot_len, is_nl)
        if not c_path.exists():
            raise FileNotFoundError(
                f"Missing precomputed surprisal cache {c_path}; run scripts/prepare_tail_surprisal_cache.py first."
            )
        stores[sp_name] = SurprisalChunkStore.load(c_path)

    tau = float(surprisal_tau)
    tau_setup = float(surprisal_tau_setup)
    if tau <= 0.0 or tau_setup <= 0.0:
        cal_path = root / "calibration_summary.json"
        if cal_path.exists():
            cal = json.loads(cal_path.read_text())
            if "gsm8k" in cal and "tail_surprisal" in cal["gsm8k"]:
                blk = cal["gsm8k"]["tail_surprisal"]
                if tau <= 0.0:
                    tau = float(blk["tau_tail"])
                if tau_setup <= 0.0:
                    tau_setup = float(blk["tau_setup"])
        if tau <= 0.0 or tau_setup <= 0.0:
            if is_nl or tokenizer is None:
                raise ValueError(
                    "Pass --surprisal-tau > 0 and --surprisal-tau-setup > 0 (or provide calibration_summary.json) for tail_surprisal."
                )
            from dlm.data.surprisal_chunking import calibrate_tail_surprisal_taus

            val_st = stores["validation"]
            val_entries = [val_st.get_entry_by_index(idx_v) for idx_v in range(len(val_st))]
            tau, tau_setup, ach_l = calibrate_tail_surprisal_taus(
                val_entries,
                tokenizer=tokenizer,
                target_mean_chunks=6.312,
                r_min=r_min,
                r_tail_max=r_tail_max,
                r_setup_max=r_max,
            )
            print(
                f"[tail_surprisal] Calibrated tau_tail={tau:.6f}, tau_setup={tau_setup:.6f} on {dataset} val (mean #L={ach_l:.3f})",
                flush=True,
            )

    merged = SurprisalChunkStore.merge([stores["train"], stores["validation"], stores["test"]])
    return merged, tau, tau_setup, is_nl


def build_colar_model(
    model_name: str,
    system: str,
    c: int,
    c_prime: int,
    K: int,
    refine_steps: int,
    lora_r: int,
    lora_alpha: int,
    base_dtype: torch.dtype,
    device: torch.device,
    gradient_checkpointing: bool = True,
    target_modules: Optional[List[str]] = None,
    identical_tokens: bool = False,
    chunk_strategy: Optional[str] = None,
    c_expr: int = 12,
    c_res: int = 4,
    max_cot_len: int = 160,
    surprisal_store: Optional[object] = None,
    surprisal_tau: float = 0.0,
    surprisal_tau_setup: float = 40.0,
    r_min: int = 2,
    r_max: int = 8,
    r_tail_max: int = 6,
    surprisal_is_nl: bool = False,
) -> Phase2CoLaR:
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

    model = Phase2CoLaR(
        llm=llm,
        tokenizer=tokenizer,
        system=system,
        c=c,
        c_prime=c_prime,
        K=K,
        refine_steps=refine_steps,
        identical_tokens=identical_tokens,
        chunk_strategy=chunk_strategy,
        c_expr=c_expr,
        c_res=c_res,
        max_cot_len=max_cot_len,
        surprisal_store=surprisal_store,
        surprisal_tau=surprisal_tau,
        surprisal_tau_setup=surprisal_tau_setup,
        r_min=r_min,
        r_max=r_max,
        r_tail_max=r_tail_max,
        surprisal_is_nl=surprisal_is_nl,
    ).to(device)
    return model


def parse_args():
    p = argparse.ArgumentParser(description="True Phase 2a: Native CoLaR Ablations")
    p.add_argument(
        "--system",
        choices=[
            "colar",
            "colar_compute_aware",
            "colar_step_surprisal",
            "colar_tail_surprisal",
            "colar_c1",
            "colar_c2",
            "colar_c1_c2",
            "colar_c3a",
            "colar_c1_c3a",
            "colar_c2_c3a",
            "colar_c1_c2_c3a",
        ],
        required=True,
    )
    p.add_argument("--model-name", default="meta-llama/Llama-3.2-1B-Instruct")
    p.add_argument("--c", type=int, default=5)
    p.add_argument("--c-prime", type=int, default=6, help="Step-aligned cap calibrated to match baseline c")
    p.add_argument("--K", type=int, default=4)
    p.add_argument("--refine-steps", type=int, default=4, help="T refinement steps for C3a")
    p.add_argument("--lora-r", type=int, default=128)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--micro-batch-size", type=int, default=4)
    p.add_argument("--eval-batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--eval-only-ckpt", default=None, help="Load checkpoint and run evaluation only")
    p.add_argument("--skip-gsm8k", action="store_true", help="Reuse existing metrics_gsm8k.json in eval-only mode")
    p.add_argument("--identical-tokens", action="store_true", help="Match C1 per-step tokenization without newline merges when use_c1=False")
    p.add_argument("--chunk-strategy", choices=["fixed", "compute_aware", "step_aligned_surprisal", "tail_surprisal"], default=None)
    p.add_argument("--c-expr", type=int, default=12)
    p.add_argument("--c-res", type=int, default=4)
    p.add_argument("--max-cot-len", type=int, default=160)
    p.add_argument("--max-n-latent-forward", type=int, default=None)
    p.add_argument("--r-min", type=int, default=2)
    p.add_argument("--r-max", type=int, default=8)
    p.add_argument("--r-tail-max", type=int, default=6)
    p.add_argument("--surprisal-tau", type=float, default=0.0)
    p.add_argument("--surprisal-tau-setup", type=float, default=0.0)
    p.add_argument("--surprisal-cache-dir", default="outputs/surprisal_cache")
    p.add_argument("--run-bs1-eff", action="store_true", help="Benchmark bs=1 latency (n=200) and save efficiency_bs1.json")
    p.add_argument(
        "--target-modules",
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
        help="Comma-separated LoRA target modules",
    )
    p.add_argument("--dataset", choices=["gsm8k", "gsm8k_nl", "prosqa", "prontoqa"], default="gsm8k")
    p.add_argument("--gsm8k-nl-dir", default=None, help="Optional local directory with gsm8k-nl JSON splits")
    p.add_argument("--prosqa-train", default="data/prosqa/prosqa_train.json")
    p.add_argument("--prosqa-val", default="data/prosqa/prosqa_valid.json")
    p.add_argument("--prosqa-test", default="data/prosqa/prosqa_test.json")
    p.add_argument("--prontoqa-train", default="data/prontoqa/prontoqa_train.json")
    p.add_argument("--prontoqa-val", default="data/prontoqa/prontoqa_valid.json")
    p.add_argument("--prontoqa-test", default="data/prontoqa/prontoqa_test.json")
    p.add_argument("--gsm-symbolic-path", default=None, help="Optional local GSM-Symbolic main/test.jsonl path")
    p.add_argument("--no-grad-ckpt", action="store_true", help="Disable gradient checkpointing (faster on A100)")
    p.add_argument("--resume", action="store_true", help="Resume from resume_latest.pt and skip if summary.txt exists")
    p.add_argument("--max-run-minutes", type=float, default=0.0, help="Gracefully checkpoint & exit 0 after N minutes")
    p.add_argument("--out-dir", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    if args.dataset == "gsm8k_nl" and args.max_cot_len < 300:
        raise ValueError(f"gsm8k_nl has traces up to 371 tokens; pass --max-cot-len >= 384 (got {args.max_cot_len})")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    base_dtype = amp_dtype if device.type == "cuda" else torch.float32

    out_dir = Path(args.out_dir or f"outputs/true_p2a_{args.system}_c{args.c}_s{args.seed}")
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.resume and should_skip_completed(out_dir):
        print(f"[resume] {out_dir}/summary.txt already exists; skipping completed run.")
        return
    wall_t0 = time.time()

    use_tail_surprisal = (
        args.system == "colar_tail_surprisal" or args.chunk_strategy == "tail_surprisal"
    )
    use_step_surprisal = (
        args.system == "colar_step_surprisal" or args.chunk_strategy == "step_aligned_surprisal"
    )
    surprisal_store = None
    surprisal_tau = float(args.surprisal_tau)
    surprisal_tau_setup = float(args.surprisal_tau_setup) if float(args.surprisal_tau_setup) > 0.0 else 40.0
    surprisal_is_nl = args.dataset == "gsm8k_nl"
    if use_tail_surprisal:
        surprisal_store, surprisal_tau, surprisal_tau_setup, surprisal_is_nl = load_tail_surprisal_for_colar(
            dataset=args.dataset,
            cache_dir=args.surprisal_cache_dir,
            max_cot_len=args.max_cot_len,
            surprisal_tau=surprisal_tau,
            surprisal_tau_setup=args.surprisal_tau_setup,
            r_min=args.r_min,
            r_tail_max=args.r_tail_max,
            r_max=args.r_max,
        )
        args.surprisal_tau = surprisal_tau
        args.surprisal_tau_setup = surprisal_tau_setup
    elif use_step_surprisal:
        surprisal_store, surprisal_tau, surprisal_is_nl = load_surprisal_for_colar(
            dataset=args.dataset,
            cache_dir=args.surprisal_cache_dir,
            max_cot_len=args.max_cot_len,
            surprisal_tau=surprisal_tau,
            r_min=args.r_min,
            r_max=args.r_max,
        )
        args.surprisal_tau = surprisal_tau

    target_mods = [m.strip() for m in args.target_modules.split(",") if m.strip()]
    model = build_colar_model(
        model_name=args.model_name,
        system=args.system,
        c=args.c,
        c_prime=args.c_prime,
        K=args.K,
        refine_steps=args.refine_steps,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        base_dtype=base_dtype,
        device=device,
        gradient_checkpointing=(args.eval_only_ckpt is None and not args.no_grad_ckpt),
        target_modules=target_mods,
        identical_tokens=args.identical_tokens,
        chunk_strategy=args.chunk_strategy,
        c_expr=args.c_expr,
        c_res=args.c_res,
        max_cot_len=args.max_cot_len,
        surprisal_store=surprisal_store,
        surprisal_tau=surprisal_tau,
        surprisal_tau_setup=surprisal_tau_setup,
        r_min=args.r_min,
        r_max=args.r_max,
        r_tail_max=args.r_tail_max,
        surprisal_is_nl=surprisal_is_nl,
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
    elif args.dataset == "gsm8k_nl":
        splits = load_gsm8k_nl_splits(local_dir=args.gsm8k_nl_dir, mode="cot", seed=args.seed)
    else:
        splits = load_gsm8k_aug_splits(mode="cot", seed=args.seed)

    max_lat_fwd = (
        int(args.max_n_latent_forward)
        if args.max_n_latent_forward is not None
        else (96 if args.dataset == "gsm8k_nl" else 64)
    )
    update_step, tokens_seen = 0, 0

    if args.eval_only_ckpt:
        payload = torch.load(args.eval_only_ckpt, map_location="cpu", weights_only=False)
        sd = payload["state_dict"] if "state_dict" in payload else payload
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"[eval-only] Loaded {args.eval_only_ckpt} (missing={len(missing)}, unexpected={len(unexpected)})")
    else:
        train_ds = CoLaRQSADataset(splits["train"])
        loader = DataLoader(
            train_ds,
            batch_size=args.micro_batch_size,
            shuffle=True,
            collate_fn=collate_qsa,
            drop_last=True,
        )
        grad_accum = max(1, args.batch_size // args.micro_batch_size)
        total_updates = math.ceil(len(loader) / grad_accum) * args.epochs
        snap_1 = max(1, total_updates // 3)
        snap_2 = max(1, (2 * total_updates) // 3)
        trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
        trainable = [p for p in model.parameters() if p.requires_grad]
        assert len(trainable) > 0, "No trainable parameters found!"
        optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

        update_step, log_window, run_loss, run_ce, run_lat = 0, 0, 0.0, 0.0, 0.0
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
        print(f" Starting True Phase 2a CoLaR Training: {args.system} (seed={args.seed})")
        print(f" Updates={total_updates} (snaps={snap_1},{snap_2}) | Micro-Batch={args.micro_batch_size} | Eff-Batch={args.batch_size} | GradCkpt={not args.no_grad_ckpt}")
        print(f" Device={device} | c={args.c} | c_prime={args.c_prime} | K={args.K} | T={args.refine_steps} | Out={out_dir}")
        print("=================================================================")

        for epoch in range(start_epoch, args.epochs + 1):
            for micro_idx, batch in enumerate(loader, start=1):
                # Historical key name kept for resume_latest.pt compatibility; tracks examples seen
                # (true token count is computed by eval_phase2_suite.estimate_colar_tokens_seen).
                tokens_seen += len(batch["question"])
                prompts = [ex.prompt for ex in batch["example"]]
                step_lists = [ex.steps for ex in batch["example"]]
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    loss_dict = model(
                        batch["question"],
                        batch["steps"],
                        batch["answer"],
                        prompts=prompts,
                        step_lists=step_lists,
                    )
                    loss = loss_dict["total_loss"] / grad_accum

                scaler.scale(loss).backward()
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
                            f"  [{args.system}] update {update_step:5d}/{total_updates} "
                            f"| loss={run_loss/denom:.4f} (ce={run_ce/denom:.4f}, lat={run_lat/denom:.4f}) "
                            f"| {(time.time()-t0)/60:.1f}m",
                            flush=True,
                        )
                        run_loss, run_ce, run_lat, log_window = 0.0, 0.0, 0.0, 0

                    if update_step in (snap_1, snap_2):
                        torch.save(
                            {
                                "system": args.system,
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
                                "system": args.system,
                                "state_dict": {k: v.cpu() for k, v in model.state_dict().items() if k in trainable_names},
                                "cfg": vars(args),
                                "step": update_step,
                            },
                            out_dir / "colar_latest.pt",
                        )

            # End-of-epoch validation accuracy check
            val_res = evaluate_phase2_colar(
                model,
                splits["validation"],
                batch_size=args.eval_batch_size,
                max_n_latent_forward=max_lat_fwd,
            )
            epoch_history.append(
                {
                    "epoch": epoch,
                    "step": update_step,
                    "val_answer_accuracy": val_res["answer_accuracy"],
                    "val_mean_n_latent": val_res["mean_n_latent_forward"],
                }
            )
            print(
                f"  [epoch {epoch}] Validation (n={val_res['n']}): "
                f"Ans Acc={val_res['answer_accuracy']*100:.2f}% | #L={val_res['mean_n_latent_forward']:.2f}",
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
                "system": args.system,
                "state_dict": {k: v.cpu() for k, v in model.state_dict().items() if k in trainable_names},
                "cfg": vars(args),
            },
            out_dir / "colar_final.pt",
        )

    if args.dataset in ("prosqa", "prontoqa", "gsm8k_nl"):
        ds_label = {"prosqa": "ProsQA", "prontoqa": "ProntoQA", "gsm8k_nl": "GSM8K-NL"}[args.dataset]
        print(f"\n--- Running Official {ds_label} Test Evaluation (n={len(splits['test']):,}) ---")
        ds_res = evaluate_phase2_colar(
            model,
            splits["test"],
            batch_size=args.eval_batch_size,
            max_n_latent_forward=max_lat_fwd,
        )
        ds_res["updates"] = update_step
        ds_res["batch_size"] = args.batch_size
        ds_res["tokens_seen"] = tokens_seen
        ds_res["examples_seen"] = tokens_seen
        (out_dir / f"metrics_{args.dataset}.json").write_text(json.dumps(ds_res, indent=2))
        eff_line = ""
        if args.run_bs1_eff:
            from dlm.eval.eval_phase2_suite import benchmark_bs1_latency

            eff_bs1 = benchmark_bs1_latency(
                model, splits["test"][:200], is_mtp=False, max_n_latent_forward=max_lat_fwd
            )
            (out_dir / "efficiency_bs1.json").write_text(json.dumps(eff_bs1, indent=2))
            eff_line = (
                f"bs=1 Efficiency     : {eff_bs1['ms_per_sample']:.1f} ms/ex | "
                f"#L={eff_bs1['mean_steps']:.2f} | KV={eff_bs1['mean_kv_tokens']:.1f} tok / {eff_bs1['mean_kv_kb']:.1f} KB\n"
            )
        kv_str = (
            f", KV={ds_res['mean_kv_tokens']:.1f} tok / {ds_res['mean_kv_kb']:.1f} KB"
            if "mean_kv_kb" in ds_res
            else ""
        )
        summary = (
            f"Phase 2a CoLaR {ds_label}: {args.system} (Seed={args.seed}, mods={args.target_modules})\n"
            f"{ds_label} Test Ans Acc : {ds_res['answer_accuracy']*100:.2f}% (#L={ds_res['mean_n_latent_forward']:.2f}{kv_str})\n"
            f"{eff_line}"
        )
        print("\n" + summary)
        (out_dir / "summary.txt").write_text(summary)
        return

    # Full Test Evaluations (GSM8K-Aug + OOD Suite + ProsQA)
    if args.skip_gsm8k and (out_dir / "metrics_gsm8k.json").exists():
        gsm8k_res = json.loads((out_dir / "metrics_gsm8k.json").read_text())
        print("\n--- Reusing existing GSM8K-Aug metrics_gsm8k.json ---")
    else:
        print("\n--- Running Official GSM8K-Aug Test Evaluation (n=1,319) ---")
        gsm8k_res = evaluate_phase2_colar(
            model,
            splits["test"],
            batch_size=args.eval_batch_size,
            max_n_latent_forward=max_lat_fwd,
        )
        gsm8k_res["updates"] = update_step
        gsm8k_res["batch_size"] = args.batch_size
        gsm8k_res["tokens_seen"] = tokens_seen
        gsm8k_res["examples_seen"] = tokens_seen
        (out_dir / "metrics_gsm8k.json").write_text(json.dumps(gsm8k_res, indent=2))

    eff_line = ""
    if args.run_bs1_eff:
        from dlm.eval.eval_phase2_suite import benchmark_bs1_latency

        eff_bs1 = benchmark_bs1_latency(
            model, splits["test"][:200], is_mtp=False, max_n_latent_forward=max_lat_fwd
        )
        (out_dir / "efficiency_bs1.json").write_text(json.dumps(eff_bs1, indent=2))
        eff_line = (
            f"bs=1 Efficiency     : {eff_bs1['ms_per_sample']:.1f} ms/ex | "
            f"#L={eff_bs1['mean_steps']:.2f} | KV={eff_bs1['mean_kv_tokens']:.1f} tok / {eff_bs1['mean_kv_kb']:.1f} KB\n"
        )

    print("\n--- Running Out-of-Distribution Evaluations (SVAMP, GSM-Hard, MultiArith, GSM-Symbolic, ProsQA) ---")
    ood_res = {}
    for ds_name in ["svamp", "gsm_hard", "multiarith"]:
        exs = load_ood_math_split(ds_name)
        ood_res[ds_name] = evaluate_phase2_colar(
            model, exs, batch_size=args.eval_batch_size, max_n_latent_forward=max_lat_fwd
        )
    try:
        ood_res["gsm_symbolic"] = evaluate_phase2_colar(
            model,
            load_optional_gsm_symbolic(local_path=args.gsm_symbolic_path),
            batch_size=args.eval_batch_size,
            max_n_latent_forward=max_lat_fwd,
        )
    except Exception as e:
        print(f"Warning: GSM-Symbolic evaluation skipped due to {e}")
    try:
        prosqa_path = "data/prosqa/prosqa_test.json" if Path("data/prosqa/prosqa_test.json").exists() else None
        prosqa_exs = load_prosqa_split("test", local_path=prosqa_path)
        ood_res["prosqa"] = evaluate_phase2_colar(
            model, prosqa_exs, batch_size=args.eval_batch_size, max_n_latent_forward=max_lat_fwd
        )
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
        f"True Phase 2a System: {args.system} (Seed={args.seed})\n"
        f"GSM8K Test Ans Acc  : {gsm8k_res['answer_accuracy']*100:.2f}% (#L={gsm8k_res['mean_n_latent_forward']:.2f})\n"
        f"{eff_line}"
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
