#!/usr/bin/env python3
"""Read-only V100 FP16/FP32 verification script reproducing two interactive srun diagnostics (2026-12-27).

Writes exclusively under --out-dir (default: outputs/v100_diag_verify_20261227/).
Never modifies checkpoints, dlm/, or canonical outputs/.

Checks:
  1. Reproduces interactive srun 1157543: read-only teacher & student eval of
     outputs/m3_prontoqa_codi_faithful_k6_15ep_s0/{ckpt_step_355.pt,codi_final.pt}
     on clean ProntoQA-NL v2 test (Gold-CoT Teacher n=800, FR Teacher n=200, Student n=200).
  2. Reproduces interactive srun 1156754: read-only TF-drop diagnostic on
     outputs/m3_prosqa_colar_ca_b12_4_15ep_s0/colar_final.pt comparing old probe
     (probe_ca_b12_4.pt) vs EOS probe (probe_ca_b12_4_L192_s4000_nl4_09a3e243_eos.pt)
     on ProsQA test (n=500).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import socket
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dlm.data.prontoqa_nl import load_prontoqa_nl_split
from dlm.data.prosqa import load_prosqa_split
from dlm.eval.colar_probe import (
    CoLaRProbeDecoder,
    ProbeTraceDataset,
    make_probe_collate,
    truncate_at_first_eos,
)
from dlm.eval.eval_phase2_suite import _build_aligned_probe_batch, _resolve_single_eos_id
from dlm.eval.gsm8k_metrics import score_prediction
from dlm.models.phase2_colar import get_position_ids_from_attention_mask
from dlm.train.train_codi import (
    build_codi_model,
    codi_build_kwargs_from_cfg,
    extract_codi_pred_answer,
)
from dlm.train.train_phase2_colar import build_colar_model

DEFAULT_MODEL = "/mnt/beegfs/bulk/mirror/jsz45/colar/models/llms/Llama-3.2-1B-Instruct"
DEFAULT_OUT_DIR = "outputs/v100_diag_verify_20261227"
DEFAULT_PQ2_DIR = "outputs/m3_prontoqa_codi_faithful_k6_15ep_s0"
DEFAULT_PROSQA_CA_DIR = "outputs/m3_prosqa_colar_ca_b12_4_15ep_s0"
DEFAULT_OLD_PROBE = "outputs/phase2_probes_prosqa/probe_ca_b12_4.pt"
DEFAULT_EOS_PROBE = "outputs/phase2_probes_prosqa/probe_ca_b12_4_L192_s4000_nl4_09a3e243_eos.pt"


def _atomic_write_json(path: Path, obj: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def _cleanup(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def bucket_bool_pred(raw_text: str) -> str:
    """Bucket extracted CODI boolean prediction into 'True', 'False', or 'other'."""
    ext = extract_codi_pred_answer(raw_text)
    low = ext.strip().rstrip(".").lower()
    if low == "true":
        return "True"
    if low == "false":
        return "False"
    return f"other:{ext.strip()[:32]}"


def summarize_bool_preds(preds: Sequence[str], golds: Sequence[str]) -> Dict[str, Any]:
    counts: Counter[str] = Counter()
    correct = 0
    for p, g in zip(preds, golds):
        b = bucket_bool_pred(p)
        counts["other" if b.startswith("other:") else b] += 1
        if b.lower() == str(g).strip().lower():
            correct += 1
    n = len(golds)
    return {
        "n": n,
        "correct": correct,
        "accuracy": (correct / n) if n else 0.0,
        "pred_counts": dict(counts),
    }


@torch.no_grad()
def _greedy_generate_from_id_seqs(
    model,
    id_seqs: Sequence[Sequence[int]],
    max_new_tokens: int,
    device: torch.device,
) -> List[str]:
    pad_id = model._pad_id()
    eos_id = model._eos_id()
    logit_limit = model.orig_vocab_size if (model.generate_from_eot and model.orig_vocab_size is not None) else None
    B = len(id_seqs)
    max_l = max(len(s) for s in id_seqs)
    ids = torch.full((B, max_l), pad_id, device=device, dtype=torch.long)
    mask = torch.zeros((B, max_l), device=device, dtype=torch.long)
    for b, s in enumerate(id_seqs):
        n = len(s)
        ids[b, max_l - n :] = torch.tensor(s, device=device, dtype=torch.long)
        mask[b, max_l - n :] = 1
    pos = get_position_ids_from_attention_mask(mask)

    emb_layer = model.get_input_embeddings()
    was_cache = getattr(model.llm.config, "use_cache", False)
    model.llm.config.use_cache = True
    try:
        out = model.llm(
            inputs_embeds=emb_layer(ids),
            attention_mask=mask,
            position_ids=pos,
            use_cache=True,
        )
        past_kv = out.past_key_values
        cur_pos = pos[:, -1:]
        cur_mask = mask

        def _pick(step_logits: torch.Tensor) -> torch.Tensor:
            sl = step_logits[:, :logit_limit] if logit_limit is not None else step_logits
            return sl.argmax(dim=-1, keepdim=True)

        gen: List[torch.Tensor] = []
        finished = torch.zeros((B, 1), device=device, dtype=torch.bool)
        nxt = _pick(out.logits[:, -1])
        gen.append(nxt)
        finished = finished | (nxt == eos_id)
        for _ in range(max_new_tokens - 1):
            if finished.all():
                break
            cur_mask = torch.cat([cur_mask, torch.ones((B, 1), device=device, dtype=torch.long)], dim=1)
            cur_pos = cur_pos + 1
            out = model.llm(
                inputs_embeds=emb_layer(nxt),
                attention_mask=cur_mask,
                position_ids=cur_pos,
                past_key_values=past_kv,
                use_cache=True,
            )
            past_kv = out.past_key_values
            nxt = _pick(out.logits[:, -1])
            nxt = torch.where(finished, torch.full_like(nxt, pad_id), nxt)
            gen.append(nxt)
            finished = finished | (nxt == eos_id)
    finally:
        model.llm.config.use_cache = was_cache

    toks = torch.cat(gen, dim=1) if gen else torch.empty((B, 0), device=device, dtype=torch.long)
    return model.tokenizer.batch_decode(toks, skip_special_tokens=True)


def run_pq2_teacher_check(
    model_name: str,
    pq2_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    out_dir: Path,
    batch_size: int = 16,
    n_fr: int = 200,
) -> Dict[str, Any]:
    test_exs = load_prontoqa_nl_split("test", local_path="data/prontoqa/prontoqa_test.json")
    golds_all = [str(ex.answer).strip() for ex in test_exs]
    golds_fr = golds_all[:n_fr]

    results: Dict[str, Any] = {}
    for ckpt_name in ("ckpt_step_355.pt", "codi_final.pt"):
        ckpt_p = pq2_dir / ckpt_name
        if not ckpt_p.exists():
            raise FileNotFoundError(f"Missing checkpoint: {ckpt_p}")
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        cfg = dict(ck.get("cfg", {}))
        model = build_codi_model(
            model_name=model_name,
            base_dtype=dtype,
            device=device,
            gradient_checkpointing=False,
            **codi_build_kwargs_from_cfg(cfg),
        )
        model.load_state_dict(ck["state_dict"], strict=False)
        model.eval()

        # (a) Gold-CoT Teacher (n=800)
        gold_preds: List[str] = []
        for start in range(0, len(test_exs), batch_size):
            chunk = test_exs[start : start + batch_size]
            seqs = []
            for ex in chunk:
                q_ids = model._encode_question(ex.question.strip())
                s_clean = model._format_cot_text("\n".join(s.strip() for s in ex.steps if s.strip()))
                s_ids = list(model.tokenizer.encode(s_clean, add_special_tokens=False)) if s_clean else []
                seqs.append(q_ids + s_ids + model.prefix_ids)
            gold_preds.extend(_greedy_generate_from_id_seqs(model, seqs, max_new_tokens=8, device=device))

        # (b) Free-Running Teacher (n=200)
        fr_preds: List[str] = []
        for start in range(0, n_fr, batch_size):
            chunk = test_exs[start : min(n_fr, start + batch_size)]
            seqs = [model._encode_question(ex.question.strip()) for ex in chunk]
            fr_preds.extend(_greedy_generate_from_id_seqs(model, seqs, max_new_tokens=200, device=device))

        # (c) Student (n=200)
        stu_preds: List[str] = []
        for start in range(0, n_fr, batch_size):
            chunk = test_exs[start : min(n_fr, start + batch_size)]
            p_ids, _, _ = model.codi_generate([ex.question.strip() for ex in chunk], max_new_tokens=32)
            stu_preds.extend(model.tokenizer.batch_decode(p_ids, skip_special_tokens=True))

        entry = {
            "ckpt": ckpt_name,
            "step": int(ck.get("step", -1)),
            "gold_cot_teacher": summarize_bool_preds(gold_preds, golds_all),
            "fr_teacher": summarize_bool_preds(fr_preds, golds_fr),
            "student": summarize_bool_preds(stu_preds, golds_fr),
            "sample_fr_teacher_proofs": [
                {
                    "idx": i,
                    "gold": golds_fr[i],
                    "bucket": bucket_bool_pred(fr_preds[i]),
                    "gold_steps": test_exs[i].steps,
                    "fr_teacher_full": fr_preds[i],
                }
                for i in range(min(3, len(fr_preds)))
            ],
        }
        results[ckpt_name] = entry
        print(
            f"[pq2-teacher {ckpt_name} step={entry['step']}] "
            f"GoldTea={entry['gold_cot_teacher']['correct']}/{entry['gold_cot_teacher']['n']} "
            f"({entry['gold_cot_teacher']['accuracy']*100:.2f}% {entry['gold_cot_teacher']['pred_counts']}) | "
            f"FRTea={entry['fr_teacher']['correct']}/{entry['fr_teacher']['n']} "
            f"({entry['fr_teacher']['accuracy']*100:.2f}% {entry['fr_teacher']['pred_counts']}) | "
            f"Stu={entry['student']['correct']}/{entry['student']['n']} "
            f"({entry['student']['accuracy']*100:.2f}% {entry['student']['pred_counts']})",
            flush=True,
        )
        del model
        _cleanup(device)

    payload = {
        "check": "pq2_codif_s0_teacher_eval_repro_1157543",
        "pq2_dir": str(pq2_dir),
        "dtype": str(dtype),
        "host": socket.gethostname(),
        "results": results,
    }
    _atomic_write_json(out_dir / "pq2_codif_s0_teacher_eval.json", payload)
    return payload


@torch.no_grad()
def run_prosqa_ca_tf_diag(
    model_name: str,
    run_dir: Path,
    old_probe_path: Path,
    eos_probe_path: Path,
    device: torch.device,
    dtype: torch.dtype,
    out_dir: Path,
    batch_size: int = 16,
    max_cot_len: int = 192,
) -> Dict[str, Any]:
    for p in (run_dir / "colar_final.pt", old_probe_path, eos_probe_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing required file: {p}")

    ck = torch.load(run_dir / "colar_final.pt", map_location="cpu", weights_only=False)
    cfg = dict(ck["cfg"])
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
    model.eval()

    tok = model.tokenizer
    emb_weight = model.get_input_embeddings().weight
    hidden_size = model.llm.config.hidden_size
    vocab_size = getattr(model.get_input_embeddings(), "num_embeddings", None) or len(tok)

    def _load_probe(path: Path) -> CoLaRProbeDecoder:
        pr = CoLaRProbeDecoder(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            d_probe=min(512, hidden_size * 2),
            max_tokens=max_cot_len + 32,
            n_layers=4,
            frozen_embed_weight=emb_weight,
        ).to(device)
        pr.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        pr.eval()
        return pr

    old_probe = _load_probe(old_probe_path)
    eos_probe = _load_probe(eos_probe_path)

    test_exs = load_prosqa_split("test", local_path="data/prosqa/prosqa_test.json")
    eos_id = _resolve_single_eos_id(tok)
    bos_id = getattr(tok, "bos_token_id", None)
    ds = ProbeTraceDataset(list(test_exs), tok, max_cot_len=max_cot_len)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=make_probe_collate(tok.pad_token_id))

    max_abs_gold_diff = 0.0
    cos_vals: List[float] = []
    l2_vals: List[float] = []
    old_ce_sum = 0.0
    eos_ce_sum = 0.0
    tok_cnt = 0
    old_step_ok = 0
    eos_step_ok = 0
    gl_step_ok = 0
    old_gt_new = 0
    new_gt_old = 0
    n_ex = 0

    for batch in loader:
        exs = batch["examples"]
        questions = [ex.question.strip() for ex in exs]
        prompts = [ex.prompt for ex in exs]
        step_lists = [ex.steps for ex in exs]
        steps_strs = ["\n".join(s.strip() for s in ex.steps if s.strip()) for ex in exs]
        answers = [str(ex.answer).strip() for ex in exs]

        gold_comp, tf_comp, mask = model.teacher_forced_latents(
            questions, steps_strs, answers, prompts=prompts, step_lists=step_lists
        )
        gold_comp_a, aligned_eos_lbls, _ = _build_aligned_probe_batch(
            model, exs, max_cot_len=max_cot_len, device=device, append_eos=True
        )
        _, aligned_old_lbls, _ = _build_aligned_probe_batch(
            model, exs, max_cot_len=max_cot_len, device=device, append_eos=False
        )
        if gold_comp.shape == gold_comp_a.shape:
            diff = float((gold_comp.float() - gold_comp_a.float()).abs().max().item())
            max_abs_gold_diff = max(max_abs_gold_diff, diff)

        valid_m = mask == 1
        gf = gold_comp.float()[valid_m]
        tf = tf_comp.float()[valid_m]
        if gf.numel() > 0:
            cos_vals.extend(F.cosine_similarity(gf, tf, dim=-1).cpu().tolist())
            l2_vals.extend((gf - tf).norm(dim=-1).cpu().tolist())

        content_len = aligned_old_lbls.shape[1]
        old_logits = old_probe(tf_comp, out_len=content_len)
        eos_logits = eos_probe(tf_comp, out_len=max_cot_len)
        eos_logits_c = eos_logits[:, :content_len, :]

        old_ce = F.cross_entropy(
            old_logits.reshape(-1, old_logits.shape[-1]),
            aligned_old_lbls.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
        eos_ce = F.cross_entropy(
            eos_logits_c.reshape(-1, eos_logits_c.shape[-1]),
            aligned_old_lbls.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
        n_tok = int((aligned_old_lbls != -100).sum().item())
        old_ce_sum += float(old_ce.item())
        eos_ce_sum += float(eos_ce.item())
        tok_cnt += n_tok

        old_ids = old_logits.argmax(dim=-1).cpu()
        eos_ids = eos_logits.argmax(dim=-1).cpu()
        for b_idx, ex in enumerate(exs):
            old_txt = tok.decode(old_ids[b_idx], skip_special_tokens=True)
            eos_trunc = truncate_at_first_eos(eos_ids[b_idx], eos_id, bos_id=bos_id)
            eos_txt = tok.decode(eos_trunc, skip_special_tokens=True)
            v_len = int((aligned_eos_lbls[b_idx] != -100).sum().item())
            v_content = max(0, v_len - 1)
            gl_txt = tok.decode(eos_ids[b_idx][:v_content], skip_special_tokens=True)

            s_old = score_prediction(old_txt, ex.steps, ex.answer).step_exact_acc
            s_eos = score_prediction(eos_txt, ex.steps, ex.answer).step_exact_acc
            s_gl = score_prediction(gl_txt, ex.steps, ex.answer).step_exact_acc
            old_step_ok += s_old
            eos_step_ok += s_eos
            gl_step_ok += s_gl
            if s_old > s_eos + 1e-12:
                old_gt_new += 1
            elif s_eos > s_old + 1e-12:
                new_gt_old += 1
            n_ex += 1

    payload = {
        "check": "prosqa_ca_s0_tf_drop_diag_repro_1156754",
        "run_dir": str(run_dir),
        "old_probe": str(old_probe_path),
        "eos_probe": str(eos_probe_path),
        "dtype": str(dtype),
        "host": socket.gethostname(),
        "n_examples": n_ex,
        "max_abs_gold_comp_diff": max_abs_gold_diff,
        "gold_vs_tf_cos_mean": (sum(cos_vals) / len(cos_vals)) if cos_vals else None,
        "gold_vs_tf_l2_mean": (sum(l2_vals) / len(l2_vals)) if l2_vals else None,
        "n_content_tokens": tok_cnt,
        "old_probe_tf_mean_ce": (old_ce_sum / tok_cnt) if tok_cnt else None,
        "eos_probe_tf_mean_ce": (eos_ce_sum / tok_cnt) if tok_cnt else None,
        "old_probe_tf_step_exact": (old_step_ok / n_ex) if n_ex else None,
        "eos_probe_tf_eos_step_exact": (eos_step_ok / n_ex) if n_ex else None,
        "eos_probe_tf_gl_step_exact": (gl_step_ok / n_ex) if n_ex else None,
        "old_gt_new_examples": old_gt_new,
        "new_gt_old_examples": new_gt_old,
    }
    _atomic_write_json(out_dir / "prosqa_ca_s0_tf_diag.json", payload)
    print(
        f"[prosqa-tf-diag] max_gold_diff={max_abs_gold_diff:.3e} | "
        f"cos={payload['gold_vs_tf_cos_mean']:.4f} | l2={payload['gold_vs_tf_l2_mean']:.4f} | "
        f"CE old={payload['old_probe_tf_mean_ce']:.4f} -> eos={payload['eos_probe_tf_mean_ce']:.4f} | "
        f"TF_step old={payload['old_probe_tf_step_exact']*100:.2f}% "
        f"eos={payload['eos_probe_tf_eos_step_exact']*100:.2f}% "
        f"gl={payload['eos_probe_tf_gl_step_exact']*100:.2f}% | "
        f"old>new={old_gt_new} new>old={new_gt_old}",
        flush=True,
    )
    del model, old_probe, eos_probe
    _cleanup(device)
    return payload


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Reproduce srun diagnostics 1157543 & 1156754 with saved logs/JSONs")
    p.add_argument("--model-name", default=DEFAULT_MODEL)
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--only", choices=["all", "pq2_teacher", "prosqa_tf"], default="all")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
    dtype = (torch.bfloat16 if use_bf16 else torch.float16) if device.type == "cuda" else torch.float32
    t0 = time.monotonic()
    print(f"[diag_v100_verify] args={args} | device={device} | dtype={dtype}", flush=True)
    if args.only in ("all", "pq2_teacher"):
        run_pq2_teacher_check(args.model_name, Path(DEFAULT_PQ2_DIR), device, dtype, out_dir, batch_size=args.batch_size)
    if args.only in ("all", "prosqa_tf"):
        run_prosqa_ca_tf_diag(
            args.model_name,
            Path(DEFAULT_PROSQA_CA_DIR),
            Path(DEFAULT_OLD_PROBE),
            Path(DEFAULT_EOS_PROBE),
            device,
            dtype,
            out_dir,
            batch_size=args.batch_size,
        )
    print(f"[diag_v100_verify] DONE in {time.monotonic() - t0:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
