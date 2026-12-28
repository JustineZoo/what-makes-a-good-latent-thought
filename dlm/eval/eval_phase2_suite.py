"""Unified Post-Run Evaluation Suite for Phase 2a & Phase 2c.

Completes all remaining readouts required by the 2026-11-22 Next-Phase Plan:
  1. 1/3 and 2/3 checkpoint snapshot evaluations (`sample_efficiency.json` + exact `tokens_seen`).
  2. 1b Probe Decomposition (`reconstruction_ceiling`, `teacher_forced`, `free_running` step
     accuracy, `first_error_pos`, and `error_type_counts`) for Phase 2a models.
  3. Fresh efficiency benchmark (`bs=1` latency, peak VRAM, KV-cache tokens/KB) across
     Token-CoT, Phase 2a CoLaR variants, and Phase 2c Token-MTP.
  4. Aggregated multi-seed mean ± std table (`outputs/phase2_plan_audit_summary.txt`).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from dlm.data.gsm8k_aug import GSM8KExample, load_gsm8k_aug_splits, load_gsm8k_nl_splits
from dlm.data.prontoqa_nl import load_prontoqa_nl_split
from dlm.data.prosqa import load_prosqa_split
from dlm.eval.colar_probe import (
    CoLaRProbeDecoder,
    ProbeTraceDataset,
    has_trailing_junk,
    make_probe_collate,
    truncate_at_first_eos,
)
from dlm.eval.gsm8k_metrics import (
    compute_step_decodability,
    score_prediction,
    summarize_decodability,
    summarize_results,
)
from dlm.models.phase2_colar import Phase2CoLaR, build_step_chunks
from dlm.models.phase2_token_mtp import Phase2TokenMTP
from dlm.train.train_phase2_token_mtp import (
    MTPQSADataset,
    _collate_qsa,
    _extract_answer_str,
    compute_kv_cache_kb,
)


def estimate_colar_tokens_seen(
    examples: Sequence[GSM8KExample],
    model: Phase2CoLaR,
    epochs: int = 3,
    batch_size: int = 256,
    max_sample: int = 4000,
) -> int:
    """Estimate total compressed sequence tokens seen over training epochs."""
    tok = model.tokenizer
    n_tot = len(examples)
    sub = examples[: min(n_tot, max_sample)]
    per_ex_tokens = 0
    for ex in sub:
        q_str = f"{model.question_template.format(ex.question)}{model.speed_template.format(model.c)}"
        a_str = f"{model.thinking_separator}{model.answer_template.format(ex.answer)}{tok.eos_token or ''}"
        steps_str = "\n".join(s.strip() for s in ex.steps if s.strip()) if ex.steps else ""
        q_len = len(tok.encode(q_str, add_special_tokens=False))
        a_len = len(tok.encode(a_str, add_special_tokens=False))
        s_chunks = len(
            model.build_chunks_for_batch(
                [steps_str],
                questions=[ex.question.strip()],
                prompts=[ex.prompt],
                step_lists=[ex.steps],
            )[0]
        )
        per_ex_tokens += q_len + s_chunks + a_len
    mean_len = per_ex_tokens / max(1, len(sub))
    effective_examples = (n_tot // batch_size) * batch_size
    return int(round(mean_len * effective_examples * epochs))


def estimate_mtp_tokens_seen(
    examples: Sequence[GSM8KExample],
    model: Phase2TokenMTP,
    epochs: int = 3,
    batch_size: int = 256,
    max_sample: int = 4000,
) -> int:
    """Estimate total token length seen over training epochs for Token-MTP."""
    tok = model.tokenizer
    sub = examples[: min(len(examples), max_sample)]
    eos_len = 1 if tok.eos_token_id is not None else 0
    tot = 0
    for ex in sub:
        q_len = len(model._encode_prompt_ids(ex.question))
        steps_str = "\n".join(s.strip() for s in ex.steps if s.strip()) if ex.steps else ""
        s_len = len(tok.encode(steps_str, add_special_tokens=False)) if steps_str else 0
        a_len = len(tok.encode(model.answer_template.format(ex.answer), add_special_tokens=False)) + eos_len
        tot += q_len + s_len + 1 + a_len
    mean_len = tot / max(1, len(sub))
    effective_examples = (len(examples) // batch_size) * batch_size
    return int(round(mean_len * effective_examples * epochs))


@torch.no_grad()
def eval_colar_with_kv(
    model: Phase2CoLaR,
    examples: Sequence[GSM8KExample],
    batch_size: int = 32,
    max_n_latent_forward: int = 64,
    max_new_tokens: int = 24,
) -> Dict[str, object]:
    """Evaluate Phase2CoLaR while collecting exact `#L`, KV tokens/KB, and latency."""
    model.eval()
    ds = MTPQSADataset(examples)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=_collate_qsa)
    all_res = []
    lat_counts: List[int] = []
    kv_lens: List[int] = []
    t0 = time.perf_counter()

    for batch in loader:
        pred_ids, n_lat, _, kv_cot = model.latent_generate(
            questions=batch["question"],
            max_n_latent_forward=max_n_latent_forward,
            max_new_tokens=max_new_tokens,
            latent_temperature=0.0,
            do_sample_answer=False,
            greedy_eol=True,
            return_latent_info=True,
        )
        pred_strs = model.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        lat_counts.extend(int(x) for x in n_lat.squeeze(-1).cpu().tolist())
        kv_lens.extend(int(x) for x in kv_cot.cpu().tolist())
        for ex, p_str in zip(batch["example"], pred_strs):
            ans_extracted = _extract_answer_str(p_str)
            all_res.append(score_prediction(f"#### {ans_extracted}", ex.steps, ex.answer, answer_only=True))

    elapsed = time.perf_counter() - t0
    summary = summarize_results(all_res)
    mean_kv_tokens = sum(kv_lens) / max(1, len(kv_lens))
    summary["mean_n_latent_forward"] = sum(lat_counts) / max(1, len(lat_counts))
    summary["mean_kv_tokens"] = mean_kv_tokens
    summary["mean_kv_kb"] = compute_kv_cache_kb(model.llm, mean_kv_tokens)
    summary["wall_clock_sec"] = elapsed
    summary["ms_per_sample"] = (elapsed / max(1, len(examples))) * 1000.0
    summary["n_evaluated"] = len(examples)
    return summary


def _resolve_single_eos_id(tok) -> int:
    eos_id = getattr(tok, "eos_token_id", None)
    if isinstance(eos_id, (list, tuple)):
        eos_id = eos_id[0] if eos_id else None
    if eos_id is None:
        raise ValueError("Tokenizer eos_token_id is None; cannot enable EOS-supervised probe mode")
    return int(eos_id)


def _build_aligned_probe_batch(
    model: Phase2CoLaR,
    examples: Sequence[GSM8KExample],
    max_cot_len: int,
    device: torch.device,
    append_eos: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Compress each example's CoT steps and align probe target token IDs 1-to-1 with chunks[1:].

    When `append_eos=True`, reserves 1 slot for `eos_id` inside `max_cot_len` and pads tails
    by **position** with `-100` (never masking by `tid == pad_id`), so the appended `eos_id`
    label is preserved even if `eos_id == pad_id`.
    """
    tok = model.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    eos_id = _resolve_single_eos_id(tok) if append_eos else None
    emb_layer = model.get_input_embeddings()
    sep_stub = emb_layer(torch.tensor([[model.thinking_separator_id]], device=device))

    questions = [ex.question.strip() for ex in examples]
    prompts = [ex.prompt for ex in examples]
    step_lists = [ex.steps for ex in examples]
    steps_strs = ["\n".join(s.strip() for s in ex.steps if s.strip()) for ex in examples]
    steps_embeds, steps_mask, _, _ = model.compress_steps_batch(
        steps_strs,
        answer_sep_embed=sep_stub.expand(len(steps_strs), 1, -1),
        questions=questions,
        prompts=prompts,
        step_lists=step_lists,
    )
    hidden_size = steps_embeds.shape[-1]
    gold_rows = []
    max_real = max(1, steps_embeds.shape[1] - 1)
    for b in range(len(steps_strs)):
        v_idx = (steps_mask[b] == 1).nonzero(as_tuple=True)[0]
        r_idx = v_idx[1:] if v_idx.numel() > 1 else v_idx[:0]
        pad_r = max_real - r_idx.numel()
        g_b = torch.cat(
            [steps_embeds[b, r_idx], torch.zeros((pad_r, hidden_size), device=device, dtype=steps_embeds.dtype)],
            dim=0,
        )
        gold_rows.append(g_b)
    gold_comp = torch.stack(gold_rows, dim=0)

    per_ex_chunks = model.build_chunks_for_batch(
        steps_strs, questions=questions, prompts=prompts, step_lists=step_lists
    )
    tgt_seqs = []
    content_cap = max(1, max_cot_len - 1) if append_eos else max_cot_len
    for ch in per_ex_chunks:
        t_ids = [tid for chunk in ch[1:] for tid in chunk][:content_cap]
        if append_eos:
            t_ids = t_ids + [eos_id]
        elif not t_ids:
            t_ids = [pad_id]
        tgt_seqs.append(t_ids)

    max_l = max(len(t) for t in tgt_seqs)
    # Position-based padding with -100 (NEVER `tid == pad_id`) preserves EOS even when eos_id == pad_id.
    labels = torch.tensor(
        [t + [-100] * (max_l - len(t)) for t in tgt_seqs],
        device=device,
        dtype=torch.long,
    )
    return gold_comp, labels, max_l


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text)
    tmp.replace(path)


def _atomic_torch_save(obj: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    torch.save(obj, tmp)
    tmp.replace(path)


def train_probe_for_scheme(
    model: Phase2CoLaR,
    train_examples: Sequence[GSM8KExample],
    probe_ckpt_path: Path,
    probe_steps: int = 4000,
    batch_size: int = 16,
    lr: float = 3e-4,
    max_cot_len: int = 192,
    append_eos: bool = False,
) -> CoLaRProbeDecoder:
    """Train (or load) a 1b CoLaRProbeDecoder matching `model`'s exact chunking rule."""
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
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, collate_fn=make_probe_collate(tok.pad_token_id), drop_last=True)
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=0.01)

    step = 0
    probe.train()
    while step < probe_steps:
        for batch in loader:
            with torch.no_grad():
                gold_comp, labels, out_len = _build_aligned_probe_batch(
                    model, batch["examples"], max_cot_len=max_cot_len, device=device, append_eos=append_eos
                )

            logits = probe(gold_comp, out_len=out_len)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=-100)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
            opt.step()
            step += 1
            if step == 1 or step % 1000 == 0:
                print(f"  [{probe_ckpt_path.stem}] step {step:4d}/{probe_steps} | loss={float(loss.detach()):.4f}", flush=True)
            if step >= probe_steps:
                break

    _atomic_torch_save(probe.state_dict(), probe_ckpt_path)
    return probe


@torch.no_grad()
def evaluate_colar_probe_on_model(
    model: Phase2CoLaR,
    probe: CoLaRProbeDecoder,
    examples: Sequence[GSM8KExample],
    batch_size: int = 16,
    max_cot_len: int = 192,
    max_n_latent_forward: int = 64,
    eos_stop: bool = False,
    probe_out_len: int | None = None,
) -> Dict[str, object]:
    """Run 1b probe decomposition: reconstruction ceiling, teacher-forced, free-running.

    When `eos_stop=True`:
      - Decodes up to a fixed `probe_out_len` (default `max_cot_len`, NEVER batch-max gold length).
      - Truncates Recon, TF, and FR strictly at the first predicted `eos_id` (zero gold-length leakage).
      - Also computes gold-conditioned `[:valid_len]` diagnostics for Recon/TF ONLY
        (`recon_gold_len_diag`, `tf_gold_len_diag`) for comparison against unmasked baselines.
    """
    model.eval()
    probe.eval()
    device = next(model.llm.parameters()).device
    tok = model.tokenizer
    eos_id = _resolve_single_eos_id(tok) if eos_stop else getattr(tok, "eos_token_id", None)
    bos_id = getattr(tok, "bos_token_id", None)
    fixed_len = int(probe_out_len or max_cot_len) if eos_stop else None
    ds = ProbeTraceDataset(list(examples), tok, max_cot_len=max_cot_len)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=make_probe_collate(tok.pad_token_id))

    recon_res, tf_res, fr_res = [], [], []
    recon_dec, tf_dec, fr_dec = [], [], []
    recon_gl_dec, tf_gl_dec = [], []
    hit_eos = {"recon": 0, "tf": 0, "fr": 0}
    junk = {"recon": 0, "tf": 0, "fr": 0}
    for batch in loader:
        exs = batch["examples"]
        questions = [ex.question.strip() for ex in exs]
        prompts = [ex.prompt for ex in exs]
        step_lists = [ex.steps for ex in exs]
        steps_strs = ["\n".join(s.strip() for s in ex.steps if s.strip()) for ex in exs]
        answers = [str(ex.answer).strip() for ex in exs]

        gold_comp, tf_comp, _ = model.teacher_forced_latents(
            questions, steps_strs, answers, prompts=prompts, step_lists=step_lists
        )
        _, aligned_labels, _ = _build_aligned_probe_batch(
            model, exs, max_cot_len=max_cot_len, device=device, append_eos=eos_stop
        )
        out_len = fixed_len if eos_stop else aligned_labels.shape[1]
        _, n_lat, fr_comp, _ = model.latent_generate(
            questions=questions,
            max_n_latent_forward=max_n_latent_forward,
            max_new_tokens=1,
            latent_temperature=0.0,
            greedy_eol=True,
            return_latent_info=True,
        )

        recon_ids = probe(gold_comp, out_len=out_len).argmax(dim=-1).cpu()
        tf_ids = probe(tf_comp, out_len=out_len).argmax(dim=-1).cpu()

        for b_idx, (r_row, t_row, ex) in enumerate(zip(recon_ids, tf_ids, exs)):
            if eos_stop:
                r_trunc = truncate_at_first_eos(r_row, eos_id, bos_id=bos_id)
                t_trunc = truncate_at_first_eos(t_row, eos_id, bos_id=bos_id)
                if len(r_trunc) < int(r_row.numel()):
                    hit_eos["recon"] += 1
                if len(t_trunc) < int(t_row.numel()):
                    hit_eos["tf"] += 1
                r_txt = tok.decode(r_trunc, skip_special_tokens=True)
                t_txt = tok.decode(t_trunc, skip_special_tokens=True)
                # Gold-conditioned Recon/TF-only [:valid_len] diagnostic (excludes appended EOS slot)
                v_len = int((aligned_labels[b_idx] != -100).sum().item())
                v_content = max(0, v_len - 1)
                r_gl_txt = tok.decode(r_row[:v_content], skip_special_tokens=True)
                t_gl_txt = tok.decode(t_row[:v_content], skip_special_tokens=True)
                recon_gl_dec.append(compute_step_decodability(r_gl_txt, ex.steps))
                tf_gl_dec.append(compute_step_decodability(t_gl_txt, ex.steps))
            else:
                r_txt = tok.decode(r_row, skip_special_tokens=True)
                t_txt = tok.decode(t_row, skip_special_tokens=True)
            n_valid = min(int(n_lat[b_idx].item()), fr_comp.shape[1])
            if n_valid > 0:
                f_row = probe(fr_comp[b_idx : b_idx + 1, :n_valid, :], out_len=out_len).argmax(dim=-1).cpu()[0]
                if eos_stop:
                    f_trunc = truncate_at_first_eos(f_row, eos_id, bos_id=bos_id)
                    if len(f_trunc) < int(f_row.numel()):
                        hit_eos["fr"] += 1
                    f_txt = tok.decode(f_trunc, skip_special_tokens=True)
                else:
                    f_txt = tok.decode(f_row, skip_special_tokens=True)
            else:
                f_txt = ""
            if has_trailing_junk(r_txt, ex.steps):
                junk["recon"] += 1
            if has_trailing_junk(t_txt, ex.steps):
                junk["tf"] += 1
            if has_trailing_junk(f_txt, ex.steps):
                junk["fr"] += 1
            recon_res.append(score_prediction(r_txt, ex.steps, ex.answer))
            tf_res.append(score_prediction(t_txt, ex.steps, ex.answer))
            fr_res.append(score_prediction(f_txt, ex.steps, ex.answer))
            recon_dec.append(compute_step_decodability(r_txt, ex.steps))
            tf_dec.append(compute_step_decodability(t_txt, ex.steps))
            fr_dec.append(compute_step_decodability(f_txt, ex.steps))

    recon_sum = summarize_results(recon_res)
    tf_sum = summarize_results(tf_res)
    fr_sum = summarize_results(fr_res)
    r_d = summarize_decodability(recon_dec)
    t_d = summarize_decodability(tf_dec)
    f_d = summarize_decodability(fr_dec)
    c_step = recon_sum["step_exact_accuracy"]
    fr_step = fr_sum["step_exact_accuracy"]
    out: Dict[str, object] = {
        "eos_stop": eos_stop,
        "fixed_out_len": fixed_len,
        "reconstruction_ceiling": recon_sum,
        "teacher_forced": tf_sum,
        "free_running": fr_sum,
        "reconstruction_decodability": r_d,
        "teacher_forced_decodability": t_d,
        "free_running_decodability": f_d,
        "error_decomposition": {
            "reconstruction_drop": max(0.0, 1.0 - c_step),
            "generation_drop": max(0.0, c_step - fr_step),
            "total_step_drop": max(0.0, 1.0 - fr_step),
        },
        "tail_diagnostics": {
            "n_examples": len(fr_res),
            "n_hit_eos": hit_eos,
            "trailing_junk_count": junk,
            "n_pred_over_n_gold": {
                "recon": (r_d["n_pred_steps"] / r_d["n_gold_steps"]) if r_d["n_gold_steps"] > 0 else 0.0,
                "tf": (t_d["n_pred_steps"] / t_d["n_gold_steps"]) if t_d["n_gold_steps"] > 0 else 0.0,
                "fr": (f_d["n_pred_steps"] / f_d["n_gold_steps"]) if f_d["n_gold_steps"] > 0 else 0.0,
            },
        },
    }
    if eos_stop:
        out["recon_gold_len_diag"] = summarize_decodability(recon_gl_dec)
        out["tf_gold_len_diag"] = summarize_decodability(tf_gl_dec)
    return out


@torch.no_grad()
def benchmark_bs1_latency(
    model: torch.nn.Module,
    examples: Sequence[GSM8KExample],
    is_mtp: bool = False,
    max_n_latent_forward: int = 64,
) -> Dict[str, float]:
    """Measure synchronized single-sample (`bs=1`) wall-clock latency, VRAM, and KV footprint."""
    model.eval()
    device = next(model.llm.parameters()).device
    for ex in examples[:2]:
        if is_mtp:
            model.mtp_generate([ex.question], max_n_mtp_forward=max_n_latent_forward, max_new_tokens=24)
        else:
            model.latent_generate([ex.question], max_n_latent_forward=max_n_latent_forward, max_new_tokens=24, return_latent_info=True)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    steps_tot, kv_tot = 0, 0
    t0 = time.perf_counter()
    for ex in examples:
        if is_mtp:
            _, n_fwd, kv_cot = model.mtp_generate([ex.question], max_n_mtp_forward=max_n_latent_forward, max_new_tokens=24)
        else:
            _, n_fwd, _, kv_cot = model.latent_generate([ex.question], max_n_latent_forward=max_n_latent_forward, max_new_tokens=24, return_latent_info=True)
        steps_tot += int(n_fwd[0, 0].item())
        kv_tot += int(kv_cot[0].item())

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else 0.0
    mean_kv = kv_tot / max(1, len(examples))
    return {
        "n_samples": len(examples),
        "wall_clock_sec": elapsed,
        "ms_per_sample": (elapsed / max(1, len(examples))) * 1000.0,
        "mean_steps": steps_tot / max(1, len(examples)),
        "mean_kv_tokens": mean_kv,
        "mean_kv_kb": compute_kv_cache_kb(model.llm, mean_kv),
        "peak_vram_mb": peak_mb,
    }


def _load_dir_cfg(run_dir: Path) -> Optional[Dict[str, object]]:
    candidates = [
        run_dir / "colar_final.pt",
        run_dir / "mtp_final.pt",
        run_dir / "colar_codec_gen_final.pt",
    ] + sorted(run_dir.glob("ckpt_step_*.pt"), reverse=True)
    for p in candidates:
        if p.exists():
            payload = torch.load(p, map_location="cpu", weights_only=False)
            if "cfg" in payload:
                return dict(payload["cfg"])
    return None


def _collect_snapshot_ckpts(run_dir: Path, final_name: str) -> List[Tuple[int, Path]]:
    snaps: List[Tuple[int, Path]] = []
    for p in sorted(
        run_dir.glob("ckpt_step_*.pt"),
        key=lambda x: int(x.stem.split("_")[-1]) if x.stem.split("_")[-1].isdigit() else 0,
    ):
        stem_num = p.stem.split("_")[-1]
        if stem_num.isdigit():
            snaps.append((int(stem_num), p))
    final_p = run_dir / final_name
    if final_p.exists():
        payload = torch.load(final_p, map_location="cpu", weights_only=False)
        final_step = int(payload.get("step") or (4521 if any(s == 1507 for s, _ in snaps) else (snaps[-1][0] + 1 if snaps else 1)))
        snaps.append((final_step, final_p))
    return snaps


def aggregate_plan_report(outputs_root: Path) -> str:
    """Aggregate 3-seed mean ± std tables across all full_p2a_* and p2c_token_mtp_* runs."""
    grouped: Dict[Tuple[str, int], List[Dict[str, object]]] = defaultdict(list)
    for d in sorted(outputs_root.iterdir()):
        if not d.is_dir() or not (d.name.startswith("full_p2a_") or d.name.startswith("p2c_token_mtp_")):
            continue
        mg = d / "metrics_gsm8k.json"
        if not mg.exists():
            continue
        cfg = _load_dir_cfg(d) or {}
        sys_name = str(cfg.get("system") or (f"token_mtp" if d.name.startswith("p2c_") else d.name))
        c_val = int(cfg.get("c", 5))
        g = json.loads(mg.read_text())
        mo = d / "metrics_ood.json"
        o = json.loads(mo.read_text()) if mo.exists() else {}
        pr = d / "probe_decomposition.json"
        p_dec = json.loads(pr.read_text()) if pr.exists() else {}
        se = d / "sample_efficiency.json"
        s_eff = json.loads(se.read_text()) if se.exists() else {}

        grouped[(sys_name, c_val)].append({
            "dir": d.name,
            "seed": cfg.get("seed", 0),
            "acc": g["answer_accuracy"] * 100.0,
            "n_lat": g.get("mean_n_latent_forward", 0.0),
            "svamp": o["svamp"]["answer_accuracy"] * 100.0 if "svamp" in o else None,
            "gsm_hard": o["gsm_hard"]["answer_accuracy"] * 100.0 if "gsm_hard" in o else None,
            "multiarith": o["multiarith"]["answer_accuracy"] * 100.0 if "multiarith" in o else None,
            "gsm_symbolic": o["gsm_symbolic"]["answer_accuracy"] * 100.0 if "gsm_symbolic" in o else None,
            "kv_kb": s_eff.get("final_kv_kb", g.get("mean_kv_kb")),
            "recon_step": p_dec.get("reconstruction_ceiling", {}).get("step_exact_accuracy"),
            "tf_step": p_dec.get("teacher_forced", {}).get("step_exact_accuracy"),
            "fr_step": p_dec.get("free_running", {}).get("step_exact_accuracy"),
        })

    lines = [
        "=========================================================================================",
        " Phase 2 Aggregated Plan Summary (Training-Seed Mean ± Std, Official GSM8K n=1,319)",
        "=========================================================================================",
    ]
    summary_json: Dict[str, object] = {}
    for (sys_name, c_val), rows in sorted(grouped.items(), key=lambda x: (x[0][1], x[0][0])):
        accs = [r["acc"] for r in rows]
        lats = [r["n_lat"] for r in rows]
        mean_a = statistics.mean(accs)
        std_a = statistics.stdev(accs) if len(accs) > 1 else 0.0
        mean_l = statistics.mean(lats)
        svamp_vals = [r["svamp"] for r in rows if r["svamp"] is not None]
        gh_vals = [r["gsm_hard"] for r in rows if r["gsm_hard"] is not None]
        ma_vals = [r["multiarith"] for r in rows if r["multiarith"] is not None]
        gsym_vals = [r["gsm_symbolic"] for r in rows if r["gsm_symbolic"] is not None]
        svamp_str = f"{statistics.mean(svamp_vals):5.2f}%" if svamp_vals else "  N/A "
        gh_str = f"{statistics.mean(gh_vals):5.2f}%" if gh_vals else "  N/A "
        ma_str = f"{statistics.mean(ma_vals):5.2f}%" if ma_vals else "  N/A "
        seed_tag = f"n={len(rows)} seeds" if len(rows) > 1 else "single-seed"
        extra = ""
        if gsym_vals:
            extra += f" | GSM-Sym={statistics.mean(gsym_vals):5.2f}%"
        if rows[0]["recon_step"] is not None:
            extra += f" | Probe(Ceil/TF/FR)={rows[0]['recon_step']*100:.1f}/{rows[0]['tf_step']*100:.1f}/{rows[0]['fr_step']*100:.1f}%"
        if rows[0]["kv_kb"] is not None:
            extra += f" | KV={rows[0]['kv_kb']:.0f}KB"
        lines.append(
            f"{sys_name:<18s} c={c_val} ({seed_tag:<11s}) | GSM8K={mean_a:5.2f} ± {std_a:4.2f}% "
            f"| #L={mean_l:5.2f} | SVAMP={svamp_str} | GSM-Hard={gh_str} "
            f"| MA={ma_str}{extra}"
        )
        summary_json[f"{sys_name}_c{c_val}"] = {
            "n_seeds": len(rows),
            "gsm8k_mean": mean_a,
            "gsm8k_std": std_a,
            "mean_n_latent": mean_l,
            "svamp_mean": statistics.mean(svamp_vals) if svamp_vals else None,
            "gsm_hard_mean": statistics.mean(gh_vals) if gh_vals else None,
            "multiarith_mean": statistics.mean(ma_vals) if ma_vals else None,
            "gsm_symbolic_mean": statistics.mean(gsym_vals) if gsym_vals else None,
            "runs": rows,
        }

    report = "\n".join(lines) + "\n"
    _atomic_write_text(outputs_root / "phase2_plan_audit_summary.txt", report)
    _atomic_write_text(outputs_root / "phase2_plan_audit_summary.json", json.dumps(summary_json, indent=2))
    return report


def load_splits_for_dataset(
    dataset: str,
    prontoqa_dir: str = "data/prontoqa",
    prosqa_dir: str = "data/prosqa",
):
    ds = dataset.lower()
    if ds == "prontoqa":
        return {
            "train": load_prontoqa_nl_split("train", local_path=f"{prontoqa_dir}/prontoqa_train.json"),
            "test": load_prontoqa_nl_split("test", local_path=f"{prontoqa_dir}/prontoqa_test.json"),
        }
    if ds == "prosqa":
        return {
            "train": load_prosqa_split("train", local_path=f"{prosqa_dir}/prosqa_train.json"),
            "test": load_prosqa_split("test", local_path=f"{prosqa_dir}/prosqa_test.json"),
        }
    if ds == "gsm8k_nl":
        return load_gsm8k_nl_splits(mode="cot", seed=0)
    return load_gsm8k_aug_splits(mode="cot", seed=0)


def parse_args():
    p = argparse.ArgumentParser(description="Run Snapshot, 1b Probe, KV-Efficiency, and Summary Aggregation")
    p.add_argument("--model-name", default="meta-llama/Llama-3.2-1B-Instruct")
    p.add_argument("--outputs-root", default="outputs")
    p.add_argument("--dataset", choices=["gsm8k", "gsm8k_nl", "prontoqa", "prosqa"], default="gsm8k")
    p.add_argument("--probe-steps", type=int, default=4000)
    p.add_argument("--eval-batch-size", type=int, default=32)
    p.add_argument("--n-eff-samples", type=int, default=100)
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--skip-snapshots", action="store_true")
    p.add_argument("--skip-probe", action="store_true")
    p.add_argument("--skip-efficiency", action="store_true")
    p.add_argument("--skip-aggregate", action="store_true", help="Do not rewrite outputs/phase2_plan_audit_summary.*")
    p.add_argument("--probe-eos-stop", action="store_true", help="Opt-in EOS-supervised 4L probe mode; uses *_eos.pt cache and writes probe_decomposition_eos_fixed.json")
    p.add_argument("--probe-out-name", default=None, help="Optional output filename inside each run dir (basename only, no path separators)")
    p.add_argument("--run-dirs", nargs="*", default=None, help="Explicit CoLaR run directories to evaluate instead of full_p2a_*")
    return p.parse_args()


def resolve_probe_out_name(probe_eos_stop: bool, probe_out_name: str | None = None) -> str:
    """Resolve the per-run probe JSON basename safely (preventing path traversal or overwrites)."""
    if probe_out_name is None:
        return "probe_decomposition_eos_fixed.json" if probe_eos_stop else "probe_decomposition.json"
    name = str(probe_out_name).strip()
    if not name or "/" in name or "\\" in name or name in (".", "..") or ".." in Path(name).parts:
        raise ValueError(f"Invalid --probe-out-name {probe_out_name!r}; expected a safe basename")
    return name


def main():
    from dlm.train.train_phase2_colar import build_colar_model, load_surprisal_for_colar
    from dlm.train.train_phase2_token_mtp import build_token_mtp_model

    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
    base_dtype = (torch.bfloat16 if use_bf16 else torch.float16) if device.type == "cuda" else torch.float32
    root = Path(args.outputs_root)
    splits_cache: Dict[str, Dict[str, Sequence]] = {}

    if args.run_dirs:
        colar_dirs = [Path(d) for d in args.run_dirs if (Path(d) / "colar_final.pt").exists()]
        mtp_dirs = []
    else:
        colar_dirs = sorted(p for p in root.glob("full_p2a_*") if p.is_dir() and (p / "colar_final.pt").exists())
        mtp_dirs = sorted(p for p in root.glob("p2c_token_mtp_*") if p.is_dir() and (p / "mtp_final.pt").exists())

    # Cache exact tokens_seen by (scheme_type, dataset, system_flags, c, cp)
    tokens_cache: Dict[Tuple, int] = {}
    efficiency_rows: Dict[str, object] = {}

    # 1. Process Phase 2a CoLaR directories
    for d in colar_dirs:
        cfg = _load_dir_cfg(d)
        if cfg is None:
            continue
        ds_name = str(cfg.get("dataset") or args.dataset or "gsm8k").lower()
        probe_out_name = resolve_probe_out_name(args.probe_eos_stop, args.probe_out_name)
        need_snap = (not args.skip_snapshots) and not (args.skip_existing and (d / "sample_efficiency.json").exists())
        need_probe = (not args.skip_probe) and not (args.skip_existing and (d / probe_out_name).exists())
        seed_zero = int(cfg.get("seed", 0)) == 0
        need_eff = (not args.skip_efficiency) and ds_name == "gsm8k" and seed_zero and (int(cfg.get("c", 5)) in (2, 3, 5))

        if not (need_snap or need_probe or need_eff):
            continue
        if ds_name not in splits_cache:
            splits_cache[ds_name] = load_splits_for_dataset(ds_name)
        ds_splits = splits_cache[ds_name]

        print(f"\n[suite] Loading Phase2CoLaR for {d.name} (ds={ds_name}) ...")
        mods = [m.strip() for m in str(cfg.get("target_modules", "q_proj,v_proj")).split(",") if m.strip()]
        use_tail = (
            cfg.get("system") == "colar_tail_surprisal"
            or cfg.get("chunk_strategy") == "tail_surprisal"
        )
        use_surp = use_tail or (
            cfg.get("system") == "colar_step_surprisal"
            or cfg.get("chunk_strategy") == "step_aligned_surprisal"
        )
        surp_store = None
        surp_tau = float(cfg.get("surprisal_tau", 0.0))
        surp_tau_setup = float(cfg.get("surprisal_tau_setup", 0.0))
        surp_r_min = int(cfg.get("r_min", 2))
        surp_r_max = int(cfg.get("r_max", 8))
        surp_r_tail_max = int(cfg.get("r_tail_max", 6))
        surp_is_nl = ds_name == "gsm8k_nl"
        if use_tail:
            from dlm.train.train_phase2_colar import load_tail_surprisal_for_colar

            surp_store, surp_tau, surp_tau_setup, surp_is_nl = load_tail_surprisal_for_colar(
                dataset=ds_name,
                cache_dir=str(cfg.get("surprisal_cache_dir", "outputs/surprisal_cache_tail")),
                max_cot_len=int(cfg.get("max_cot_len", 160)),
                surprisal_tau=surp_tau,
                surprisal_tau_setup=surp_tau_setup,
                r_min=surp_r_min,
                r_tail_max=surp_r_tail_max,
                r_max=surp_r_max,
            )
        elif use_surp:
            surp_store, surp_tau, surp_is_nl = load_surprisal_for_colar(
                dataset=ds_name,
                cache_dir=str(cfg.get("surprisal_cache_dir", "outputs/surprisal_cache")),
                max_cot_len=int(cfg.get("max_cot_len", 160)),
                surprisal_tau=surp_tau,
                r_min=surp_r_min,
                r_max=surp_r_max,
            )
        model = build_colar_model(
            model_name=args.model_name,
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
            surprisal_store=surp_store,
            surprisal_tau=surp_tau,
            surprisal_tau_setup=surp_tau_setup,
            r_min=surp_r_min,
            r_max=surp_r_max,
            r_tail_max=surp_r_tail_max,
            surprisal_is_nl=surp_is_nl,
        )

        max_lat_fwd = int(cfg.get("max_n_latent_forward") or (96 if ds_name == "gsm8k_nl" else 64))
        probe_max_cot_len = max(192, int(cfg.get("max_cot_len", 160)))

        if need_snap:
            tok_key = (
                "colar",
                ds_name,
                model.use_c1,
                model.c,
                model.c_prime,
                model.chunk_strategy,
                model.c_expr,
                model.c_res,
                getattr(model, "identical_tokens", False),
                int(cfg.get("epochs", 3)),
            )
            if tok_key not in tokens_cache:
                tokens_cache[tok_key] = estimate_colar_tokens_seen(ds_splits["train"], model, epochs=int(cfg.get("epochs", 3)))
            tok_3ep = tokens_cache[tok_key]
            snaps = []
            snap_ckpts = _collect_snapshot_ckpts(d, "colar_final.pt")
            max_step = max((s for s, _ in snap_ckpts), default=4521)
            for step_idx, ckpt_p in snap_ckpts:
                payload = torch.load(ckpt_p, map_location="cpu", weights_only=False)
                model.load_state_dict(payload["state_dict"], strict=False)
                res = eval_colar_with_kv(
                    model, ds_splits["test"], batch_size=args.eval_batch_size, max_n_latent_forward=max_lat_fwd
                )
                snaps.append({
                    "step": step_idx,
                    "tokens_seen": int(round(tok_3ep * (step_idx / max(1, max_step)))),
                    "answer_accuracy": res["answer_accuracy"],
                    "mean_n_latent_forward": res["mean_n_latent_forward"],
                    "mean_kv_tokens": res["mean_kv_tokens"],
                    "mean_kv_kb": res["mean_kv_kb"],
                    "wall_clock_sec": res["wall_clock_sec"],
                })
                print(f"  [{d.name}] step={step_idx} | acc={res['answer_accuracy']*100:.2f}% | KV={res['mean_kv_kb']:.1f}KB")
            eff_out = {"tokens_seen_total": tok_3ep, "snapshots": snaps}
            if snaps:
                eff_out["final_kv_tokens"] = snaps[-1]["mean_kv_tokens"]
                eff_out["final_kv_kb"] = snaps[-1]["mean_kv_kb"]
            _atomic_write_text(d / "sample_efficiency.json", json.dumps(eff_out, indent=2))

        final_payload = torch.load(d / "colar_final.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(final_payload["state_dict"], strict=False)

        if need_probe:
            id_tag = "_idtok" if getattr(model, "identical_tokens", False) else ""
            if model.chunk_strategy == "compute_aware":
                scheme = f"ca_b{model.c_expr}_{model.c_res}{id_tag}"
            elif model.chunk_strategy == "tail_surprisal":
                scheme = f"tail_surp_tt{model.surprisal_tau:.4f}_ts{model.surprisal_tau_setup:.2f}_r{model.r_min}_{model.r_tail_max}_{model.r_max}"
            elif model.chunk_strategy == "step_aligned_surprisal":
                scheme = f"surp_step_tau{model.surprisal_tau:.4f}_r{model.r_min}_{model.r_max}"
            else:
                scheme = f"{'c1' if model.use_c1 else 'fixed'}_c{model.c}_cp{model.c_prime}{id_tag}"
            import hashlib
            m_hash = hashlib.sha1(str(args.model_name).encode("utf-8")).hexdigest()[:8]
            eos_tag = "_eos" if args.probe_eos_stop else ""
            probe_dir = root / ("phase2_probes_v2" if ds_name == "gsm8k" else f"phase2_probes_{ds_name}")
            probe_path = probe_dir / f"probe_{scheme}_L{probe_max_cot_len}_s{args.probe_steps}_nl4_{m_hash}{eos_tag}.pt"
            probe = train_probe_for_scheme(
                model, ds_splits["train"], probe_path, probe_steps=args.probe_steps,
                max_cot_len=probe_max_cot_len, append_eos=args.probe_eos_stop,
            )
            probe_res = evaluate_colar_probe_on_model(
                model,
                probe,
                ds_splits["test"],
                batch_size=min(32, args.eval_batch_size),
                max_cot_len=probe_max_cot_len,
                max_n_latent_forward=max_lat_fwd,
                eos_stop=args.probe_eos_stop,
                probe_out_len=probe_max_cot_len if args.probe_eos_stop else None,
            )
            _atomic_write_text(d / probe_out_name, json.dumps(probe_res, indent=2))
            dec = probe_res["error_decomposition"]
            fdec = probe_res["free_running_decodability"]
            rdec = probe_res["reconstruction_decodability"]
            td = probe_res["tail_diagnostics"]
            print(
                f"  [{d.name}{' (EOS)' if args.probe_eos_stop else ''}] Probe Ceil={probe_res['reconstruction_ceiling']['step_exact_accuracy']*100:.2f}% "
                f"| TF={probe_res['teacher_forced']['step_exact_accuracy']*100:.2f}% "
                f"| FR={probe_res['free_running']['step_exact_accuracy']*100:.2f}% "
                f"| StepFullDecod={fdec['full_step_decodability']*100:.2f}% "
                f"| ProbAllSteps={fdec.get('problem_full_step_decodability', 0.0)*100:.2f}% "
                f"| ValidStep={fdec['valid_step_rate']*100:.2f}% "
                f"| n_pred/n_gold(R/FR)={td['n_pred_over_n_gold']['recon']:.3f}/{td['n_pred_over_n_gold']['fr']:.3f} "
                f"| junk(R/FR)={td['trailing_junk_count']['recon']}/{td['trailing_junk_count']['fr']} "
                f"| hit_eos(R/FR)={td['n_hit_eos']['recon']}/{td['n_hit_eos']['fr']} "
                f"| R_probAll={rdec['problem_full_step_decodability']*100:.2f}% "
                f"(ReconDrop={dec['reconstruction_drop']*100:.2f}%, GenDrop={dec['generation_drop']*100:.2f}%)"
            )

        if need_eff:
            eff_key = f"{cfg['system']}_c{cfg['c']}"
            efficiency_rows[eff_key] = benchmark_bs1_latency(model, ds_splits["test"][: args.n_eff_samples], is_mtp=False)

        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 2. Process Phase 2c Token-MTP directories
    for d in mtp_dirs:
        cfg = _load_dir_cfg(d)
        if cfg is None:
            continue
        ds_name = str(cfg.get("dataset") or args.dataset or "gsm8k").lower()
        need_snap = (not args.skip_snapshots) and not (args.skip_existing and (d / "sample_efficiency.json").exists())
        seed_zero = int(cfg.get("seed", 0)) == 0
        need_eff = (not args.skip_efficiency) and ds_name == "gsm8k" and seed_zero
        if not (need_snap or need_eff):
            continue
        if ds_name not in splits_cache:
            splits_cache[ds_name] = load_splits_for_dataset(ds_name)
        ds_splits = splits_cache[ds_name]

        print(f"\n[suite] Loading Phase2TokenMTP for {d.name} (ds={ds_name}) ...")
        mods = [m.strip() for m in str(cfg.get("target_modules", "q_proj,v_proj")).split(",") if m.strip()]
        model = build_token_mtp_model(
            model_name=args.model_name,
            c=int(cfg["c"]),
            mtp_hidden=int(cfg.get("mtp_hidden", 1024)),
            lora_r=int(cfg.get("lora_r", 128)),
            lora_alpha=int(cfg.get("lora_alpha", 32)),
            base_dtype=base_dtype,
            device=device,
            gradient_checkpointing=False,
            target_modules=mods,
        )
        from dlm.train.train_phase2_token_mtp import evaluate_phase2_token_mtp

        tok_key = ("mtp", ds_name, int(cfg["c"]), int(cfg.get("epochs", 3)))
        if tok_key not in tokens_cache:
            tokens_cache[tok_key] = estimate_mtp_tokens_seen(ds_splits["train"], model, epochs=int(cfg.get("epochs", 3)))
        tok_3ep = tokens_cache[tok_key]

        if need_snap:
            snaps = []
            snap_ckpts = _collect_snapshot_ckpts(d, "mtp_final.pt")
            max_step = max((s for s, _ in snap_ckpts), default=4521)
            for step_idx, ckpt_p in snap_ckpts:
                payload = torch.load(ckpt_p, map_location="cpu", weights_only=False)
                model.load_state_dict(payload["state_dict"], strict=False)
                res = evaluate_phase2_token_mtp(model, ds_splits["test"], batch_size=args.eval_batch_size)
                snaps.append({
                    "step": step_idx,
                    "tokens_seen": int(round(tok_3ep * (step_idx / max(1, max_step)))),
                    "answer_accuracy": res["answer_accuracy"],
                    "mean_n_latent_forward": res["mean_n_latent_forward"],
                    "mean_kv_tokens": res["mean_kv_tokens"],
                    "mean_kv_kb": res["mean_kv_kb"],
                    "wall_clock_sec": res["wall_clock_sec"],
                })
            eff_out = {"tokens_seen_total": tok_3ep, "snapshots": snaps}
            if snaps:
                eff_out["final_kv_tokens"] = snaps[-1]["mean_kv_tokens"]
                eff_out["final_kv_kb"] = snaps[-1]["mean_kv_kb"]
            _atomic_write_text(d / "sample_efficiency.json", json.dumps(eff_out, indent=2))

        if need_eff:
            final_payload = torch.load(d / "mtp_final.pt", map_location="cpu", weights_only=False)
            model.load_state_dict(final_payload["state_dict"], strict=False)
            efficiency_rows[f"token_mtp_c{cfg['c']}"] = benchmark_bs1_latency(
                model, ds_splits["test"][: args.n_eff_samples], is_mtp=True
            )

        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if efficiency_rows:
        _atomic_write_text(root / "efficiency_profile_p2.json", json.dumps(efficiency_rows, indent=2))
        eff_lines = [
            "=====================================================================================",
            f" Phase 2 Efficiency Telemetry (bs=1, N={args.n_eff_samples} GSM8K Test Examples)",
            "=====================================================================================",
            f"{'System':<24} | {'Steps (#L)':<10} | {'Latency (ms)':<12} | {'KV (tok)':<10} | {'KV (KB)':<10} | {'VRAM (MB)'}",
            "-" * 85,
        ]
        for k, row in sorted(efficiency_rows.items()):
            eff_lines.append(
                f"{k:<24} | {row['mean_steps']:<10.2f} | {row['ms_per_sample']:<12.1f} | "
                f"{row['mean_kv_tokens']:<10.1f} | {row['mean_kv_kb']:<10.1f} | {row['peak_vram_mb']:.1f}"
            )
        eff_lines.append("=====================================================================================")
        _atomic_write_text(root / "efficiency_profile_p2.txt", "\n".join(eff_lines) + "\n")
        print("\n" + "\n".join(eff_lines))

    if not args.run_dirs and not args.skip_aggregate:
        report = aggregate_plan_report(root)
        print("\n" + report)


if __name__ == "__main__":
    main()
