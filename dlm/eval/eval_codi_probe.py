"""Unified 4-layer tied-embedding step-decodability probe for trained CODI models.

Trains a 4-layer `CoLaRProbeDecoder` (matching Phase 1c / Phase 2a) to reconstruct gold CoT step
traces from CODI's rolled-out continuous student thoughts `(B, n_latents, H)` and reports
`step_exact_accuracy` (FR), `StepFullDecod`, `ProbAllSteps`, `ProbVal`, and `ValidStep`.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
from typing import Dict, Sequence

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dlm.eval.colar_probe import (
    CoLaRProbeDecoder,
    ProbeTraceDataset,
    has_trailing_junk,
    make_probe_collate,
    truncate_at_first_eos,
)
from dlm.eval.eval_phase2_suite import load_splits_for_dataset
from dlm.eval.gsm8k_metrics import (
    compute_step_decodability,
    score_prediction,
    summarize_decodability,
    summarize_results,
)
from dlm.models.codi import CODI
from dlm.train.train_codi import build_codi_model, faithful_codi_kwargs

DEFAULT_MODEL = "meta-llama/Llama-3.2-1B-Instruct"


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


def train_codi_probe(
    model: CODI,
    train_examples: Sequence[object],
    probe_ckpt_path: Path,
    probe_steps: int = 4000,
    batch_size: int = 16,
    lr: float = 3e-4,
    max_cot_len: int = 192,
) -> CoLaRProbeDecoder:
    """Train (or load) the unified 4-layer probe over CODI's continuous student thought sequence."""
    model.eval()
    device = next(model.llm.parameters()).device
    tok = model.tokenizer
    hidden_size = model.llm.config.hidden_size
    emb_weight = model.get_input_embeddings().weight
    vocab_size = getattr(model.get_input_embeddings(), "num_embeddings", None) or len(tok)

    probe = CoLaRProbeDecoder(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        d_probe=min(512, hidden_size * 2),
        max_tokens=max_cot_len + 32,
        n_layers=4,
        frozen_embed_weight=emb_weight,
    ).to(device)

    if probe_ckpt_path.exists():
        probe.load_state_dict(torch.load(probe_ckpt_path, map_location=device, weights_only=True))
        return probe

    probe_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    ds = ProbeTraceDataset(list(train_examples), tok, max_cot_len=max_cot_len)
    drop_last = len(ds) >= batch_size
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, collate_fn=make_probe_collate(tok.pad_token_id), drop_last=drop_last)
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=0.01)

    step = 0
    probe.train()
    while step < probe_steps:
        for batch in loader:
            questions = [ex.question.strip() for ex in batch["examples"]]
            labels = batch["labels"].to(device)
            with torch.no_grad():
                latents = model.extract_student_latents(questions)
            logits = probe(latents, out_len=labels.shape[1])
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=-100)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
            opt.step()
            step += 1
            if step == 1 or step % 1000 == 0:
                print(f"  [{probe_ckpt_path.parent.name}] step {step:4d}/{probe_steps} | loss={float(loss.detach()):.4f}", flush=True)
            if step >= probe_steps:
                break

    probe_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_ckpt = probe_ckpt_path.with_name(f"{probe_ckpt_path.name}.tmp.{os.getpid()}")
    torch.save(probe.state_dict(), tmp_ckpt)
    tmp_ckpt.replace(probe_ckpt_path)
    return probe


@torch.no_grad()
def evaluate_codi_probe(
    model: CODI,
    probe: CoLaRProbeDecoder,
    examples: Sequence[object],
    batch_size: int = 16,
    max_cot_len: int = 192,
    eos_stop: bool = False,
    fixed_out_len: int | None = None,
) -> Dict[str, object]:
    """Evaluate unified 4L step decodability (`StepFull`, `ProbAll`, `Valid`, `FR`) on CODI latents."""
    model.eval()
    probe.eval()
    device = next(model.llm.parameters()).device
    tok = model.tokenizer
    eos_id = getattr(tok, "eos_token_id", None)
    bos_id = getattr(tok, "bos_token_id", None)
    ds = ProbeTraceDataset(list(examples), tok, max_cot_len=max_cot_len)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=make_probe_collate(tok.pad_token_id))

    fr_res, fr_dec = [], []
    n_hit_eos = 0
    trailing_junk_count = 0
    for batch in loader:
        exs = batch["examples"]
        questions = [ex.question.strip() for ex in exs]
        out_len = int(fixed_out_len or max_cot_len) if eos_stop else batch["labels"].shape[1]
        latents = model.extract_student_latents(questions)
        pred_ids = probe(latents, out_len=out_len).argmax(dim=-1).cpu()
        for row, ex in zip(pred_ids, exs):
            if eos_stop:
                raw_len = int(row.numel())
                trunc = truncate_at_first_eos(row, eos_id, bos_id=bos_id)
                if len(trunc) < raw_len:
                    n_hit_eos += 1
                txt = tok.decode(trunc, skip_special_tokens=True)
            else:
                txt = tok.decode(row, skip_special_tokens=True)
            if has_trailing_junk(txt, ex.steps):
                trailing_junk_count += 1
            fr_res.append(score_prediction(txt, ex.steps, ex.answer))
            fr_dec.append(compute_step_decodability(txt, ex.steps))

    fr_sum = summarize_results(fr_res)
    fdec = summarize_decodability(fr_dec)
    n_gold = int(fdec.get("n_gold_steps", 0))
    n_pred = int(fdec.get("n_pred_steps", 0))
    return {
        "n_latents": model.n_latents,
        "eos_stop": eos_stop,
        "fixed_out_len": int(fixed_out_len or max_cot_len) if eos_stop else None,
        "n_hit_eos": n_hit_eos,
        "n_examples": len(fr_res),
        "n_pred_over_n_gold": (n_pred / n_gold) if n_gold > 0 else 0.0,
        "trailing_junk_count": trailing_junk_count,
        "reconstruction_ceiling": None,
        "teacher_forced": None,
        "free_running": fr_sum,
        "free_running_decodability": fdec,
    }


def parse_args():
    p = argparse.ArgumentParser(description="Run unified 4L CoLaRProbeDecoder on saved CODI checkpoints")
    p.add_argument("--model-name", default=DEFAULT_MODEL)
    p.add_argument("--run-dirs", nargs="+", required=True)
    p.add_argument("--probe-steps", type=int, default=4000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-cot-len", type=int, default=192)
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--eos-fixed", action="store_true", help="Decode fixed max_cot_len and truncate at first predicted EOS; write probe_decomposition_eos_fixed.json")
    p.add_argument("--prontoqa-dir", default="data/prontoqa")
    p.add_argument("--prosqa-dir", default="data/prosqa")
    return p.parse_args()


def main():
    args = parse_args()
    print(args, flush=True)
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
    base_dtype = (torch.bfloat16 if use_bf16 else torch.float16) if device.type == "cuda" else torch.float32
    splits_cache: Dict[str, Dict[str, Sequence]] = {}

    for rdir in args.run_dirs:
        d = Path(rdir)
        ckpt_p = d / "codi_final.pt"
        if not ckpt_p.exists():
            raise FileNotFoundError(ckpt_p)
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        cfg = dict(ck.get("cfg", {}))
        model_kwargs = faithful_codi_kwargs(cfg)
        out_probe_name = "probe_decomposition_eos_fixed.json" if args.eos_fixed else "probe_decomposition.json"
        if args.skip_existing and (d / out_probe_name).exists():
            print(f"[skip] {d / out_probe_name} exists")
            continue

        ds_name = _detect_dataset(d.name, cfg)
        if ds_name not in splits_cache:
            splits_cache[ds_name] = load_splits_for_dataset(
                ds_name, prontoqa_dir=args.prontoqa_dir, prosqa_dir=args.prosqa_dir
            )
        ds_splits = splits_cache[ds_name]

        model = build_codi_model(
            model_name=args.model_name,
            base_dtype=base_dtype,
            device=device,
            gradient_checkpointing=False,
            **model_kwargs,
        )
        model.load_state_dict(ck["state_dict"], strict=False)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

        probe_ckpt = d / "codi_probe_4l.pt"
        probe = train_codi_probe(
            model,
            ds_splits["train"],
            probe_ckpt,
            probe_steps=args.probe_steps,
            batch_size=args.batch_size,
            max_cot_len=args.max_cot_len,
        )
        res = evaluate_codi_probe(
            model,
            probe,
            ds_splits["test"],
            batch_size=args.batch_size,
            max_cot_len=args.max_cot_len,
            eos_stop=args.eos_fixed,
            fixed_out_len=args.max_cot_len if args.eos_fixed else None,
        )
        out_probe_json = d / out_probe_name
        tmp_json = out_probe_json.with_name(f"{out_probe_json.name}.tmp.{os.getpid()}")
        tmp_json.write_text(json.dumps(res, indent=2))
        tmp_json.replace(out_probe_json)
        fdec = res["free_running_decodability"]
        extra = (
            f" | n_pred/n_gold={res['n_pred_over_n_gold']:.3f} ({fdec['n_pred_steps']}/{fdec['n_gold_steps']})"
            f" | hit_eos={res['n_hit_eos']}/{res['n_examples']}"
            f" | junk={res['trailing_junk_count']}"
            if args.eos_fixed else ""
        )
        print(
            f"[codi-probe {d.name} ({ds_name})] FR={res['free_running']['step_exact_accuracy']*100:.2f}% "
            f"| StepFull={fdec['full_step_decodability']*100:.2f}% "
            f"| ProbAll={fdec['problem_full_step_decodability']*100:.2f}% "
            f"| ProbVal={fdec['problem_value_decodability']*100:.2f}% "
            f"| Valid={fdec['valid_step_rate']*100:.2f}%{extra}",
            flush=True,
        )
        del model, probe
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
