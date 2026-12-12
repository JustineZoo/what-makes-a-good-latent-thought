"""Gatekeeper diagnostic for Route B compute_aware(12,4) on GSM8K-Aug test (n=1,319).

Evaluates a saved Route B checkpoint (default: outputs/m3_route_b_10ep_s0) WITHOUT
modifying any model code, measuring:
  1. Chunk-level Teacher-Forced (TF) vs. Free-Running (FR) vs. Codec-Ceiling accuracy
     separately on R=12 expression chunks and R=4 result chunks, bucketed by token length L in [1, 12].
  2. Causal surprisal correlation: frozen Llama-3.2-1B-Instruct NLL s_t = -log p_base(x_t | x_<t)
     summed inside each chunk vs. TF and FR failure.
  3. Stop-horizon error check (#L_pred vs. #L_gold): early/exact/late '###' stopping counts,
     error-delta distribution, E2E impact, and TF stop-horizon check.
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

from dlm.data.chunking import (
    build_codec_chunks,
    split_logic_step_conclusion,
    split_step_expr_result,
)
from dlm.data.gsm8k_aug import load_gsm8k_aug_splits
from dlm.eval.gsm8k_metrics import nums_equal, parse_number, score_prediction
from dlm.models.codec_colar_gen import CodecTargetCoLaR
from dlm.models.phase2_colar import get_position_ids_from_attention_mask
from dlm.train.train_colar_codec_gen import CodecCoLaRDataset, load_frozen_codec
from dlm.train.train_phase2_colar import collate_qsa, extract_colar_pred_answer

DEFAULT_MODEL = "meta-llama/Llama-3.2-1B-Instruct"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text)
    tmp.replace(path)


def build_compute_aware_chunks_with_meta(
    steps: Sequence[str],
    tokenizer,
    c_expr: int = 12,
    c_res: int = 4,
    max_cot_len: int = 160,
) -> List[Dict[str, object]]:
    """Mirror `compute_aware_chunk_tokens` exactly while recording per-chunk type/length metadata."""
    clean_steps = [s.strip() for s in steps if s and s.strip()]
    chunks_meta: List[Dict[str, object]] = []
    total_toks = 0
    chunk_idx = 0

    for step_idx, step in enumerate(clean_steps):
        if total_toks >= max_cot_len:
            break
        prefix = " " if step_idx > 0 else ""
        parts = split_step_expr_result(step) or split_logic_step_conclusion(step)
        if parts is not None:
            sub_specs = [(prefix + parts[0], c_expr, "expr"), (parts[1], c_res, "res")]
        else:
            sub_specs = [(prefix + step, c_expr, "fallback")]

        for text_piece, cap, ctype in sub_specs:
            ids = list(tokenizer.encode(text_piece, add_special_tokens=False))
            rem = max_cot_len - total_toks
            if rem <= 0 or not ids:
                break
            ids = ids[:rem]
            sub_slices = [ids[i : i + cap] for i in range(0, len(ids), cap)]
            n_sub = len(sub_slices)
            for sub_i, ch_ids in enumerate(sub_slices):
                chunks_meta.append(
                    {
                        "chunk_idx": chunk_idx,
                        "step_idx": step_idx,
                        "chunk_type": ctype,
                        "cap": cap,
                        "sub_chunk_idx": sub_i,
                        "n_sub_chunks": n_sub,
                        "token_ids": ch_ids,
                        "token_len": len(ch_ids),
                        "text": tokenizer.decode(ch_ids, skip_special_tokens=True),
                        "start_tok_pos": total_toks,
                        "end_tok_pos": total_toks + len(ch_ids),
                    }
                )
                chunk_idx += 1
                total_toks += len(ch_ids)
    return chunks_meta


def _strip_res_num(text: str) -> Optional[float]:
    s = text.strip().rstrip(">»").strip()
    return parse_number(s)


def _chunk_match_flags(
    pred_ids: Sequence[int],
    gold_ids: Sequence[int],
    pred_text: str,
    gold_text: str,
    chunk_type: str,
) -> Dict[str, bool]:
    tok_exact = list(pred_ids) == list(gold_ids)
    text_exact = pred_text.strip() == gold_text.strip()
    raw_text_exact = pred_text == gold_text
    if chunk_type == "res":
        p_num = _strip_res_num(pred_text)
        g_num = _strip_res_num(gold_text)
        val_exact = bool(g_num is not None and nums_equal(p_num, g_num))
    else:
        val_exact = text_exact
    return {
        "tok_exact": tok_exact,
        "text_exact": text_exact,
        "raw_text_exact": raw_text_exact,
        "val_exact": val_exact,
    }


def _classify_decoded_chunk(text: str) -> str:
    s = text.strip()
    if "<<" in s or "«" in s or "=" in s:
        return "expr"
    if ">>" in s or "»" in s:
        return "res"
    return "other"


@torch.no_grad()
def forward_tf_latents_and_stop_logits(
    model: CodecTargetCoLaR,
    questions: List[str],
    steps_list: List[str],
    answers: List[str],
    prompts: Optional[List[str]] = None,
    step_lists: Optional[List[List[str]]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[List[int]]]:
    """Mirror `CodecTargetCoLaR.teacher_forced_latents` and also return argmax stop tokens at each latent."""
    B = len(questions)
    device = next(model.llm.parameters()).device
    emb_layer = model.llm.get_input_embeddings()

    q_texts = [f"{model.question_template.format(q)}{model.speed_template.format(model.R)}" for q in questions]
    q_ids, q_mask = model._prepare_texts(q_texts, padding_side="left")
    q_embeds = emb_layer(q_ids)

    eos_str = model.tokenizer.eos_token or ""
    a_texts = [f"{model.thinking_separator}{model.answer_template.format(a)}{eos_str}" for a in answers]
    a_ids, _ = model._prepare_texts(a_texts, padding_side="right")
    a_embeds = emb_layer(a_ids)

    steps_embeds, steps_mask, _, z_targets = model._encode_steps_with_frozen_codec(
        steps_list, sep_embed=a_embeds[:, 0:1, :], questions=questions, prompts=prompts, step_lists=step_lists
    )
    L_q = q_embeds.shape[1]
    L_s = steps_embeds.shape[1]

    qs_embeds = torch.cat([q_embeds, steps_embeds], dim=1)
    qs_mask = torch.cat([q_mask, steps_mask], dim=1)
    qs_pos = get_position_ids_from_attention_mask(qs_mask)

    out = model.llm(
        inputs_embeds=qs_embeds,
        attention_mask=qs_mask,
        position_ids=qs_pos,
        use_cache=False,
        output_hidden_states=True,
    )
    h_pred = out.hidden_states[-1][:, L_q : L_q + L_s, :].float()
    tf_pred = model.latent_policy(h_pred, temperature=1e-6).mean
    step_logits_argmax = out.logits[:, L_q : L_q + L_s, :].argmax(dim=-1)

    gold_rows, tf_rows, mask_rows = [], [], []
    tf_stop_preds: List[List[int]] = []
    max_real = max(1, L_s - 1)
    for b in range(B):
        valid_idx = (steps_mask[b] == 1).nonzero(as_tuple=True)[0]
        real_idx = valid_idx[1:] if valid_idx.numel() > 1 else valid_idx[:0]
        n_r = real_idx.numel()
        pad_r = max_real - n_r
        pred_idx = (real_idx - 1).clamp(min=0)
        g_b = torch.cat([z_targets[b, pred_idx], torch.zeros((pad_r, model.d_z), device=device, dtype=torch.float32)], dim=0)
        t_b = torch.cat([tf_pred[b, pred_idx], torch.zeros((pad_r, model.d_z), device=device, dtype=torch.float32)], dim=0)
        m_b = torch.cat(
            [torch.ones(n_r, device=device, dtype=torch.long), torch.zeros(pad_r, device=device, dtype=torch.long)],
            dim=0,
        )
        gold_rows.append(g_b)
        tf_rows.append(t_b)
        mask_rows.append(m_b)
        tf_stop_preds.append([int(x) for x in step_logits_argmax[b, real_idx].cpu().tolist()])

    return torch.stack(gold_rows, dim=0), torch.stack(tf_rows, dim=0), torch.stack(mask_rows, dim=0), tf_stop_preds


@torch.no_grad()
def compute_gold_token_surprisal(
    base_model,
    tokenizer,
    examples: Sequence[object],
    chunk_token_lists: Sequence[List[List[int]]],
    device: torch.device,
    batch_size: int = 32,
) -> List[List[float]]:
    """Compute exact causal NLL s_t = -log p_base(x_t | x_<t) for every CoT token in `chunk_token_lists`."""
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    all_cot_nlls: List[List[float]] = []

    for start in range(0, len(examples), batch_size):
        ex_batch = examples[start : start + batch_size]
        ch_batch = chunk_token_lists[start : start + batch_size]

        rows: List[List[int]] = []
        prompt_lens: List[int] = []
        cot_lens: List[int] = []
        for ex, chs in zip(ex_batch, ch_batch):
            p_ids = list(tokenizer.encode(ex.prompt, add_special_tokens=True))
            c_ids = [tid for ch in chs for tid in ch]
            prompt_lens.append(len(p_ids))
            cot_lens.append(len(c_ids))
            rows.append(p_ids + c_ids)

        max_len = max((len(r) for r in rows), default=1)
        B = len(rows)
        input_ids = torch.full((B, max_len), pad_id, device=device, dtype=torch.long)
        attn_mask = torch.zeros((B, max_len), device=device, dtype=torch.long)
        for b, r in enumerate(rows):
            if r:
                input_ids[b, : len(r)] = torch.tensor(r, device=device, dtype=torch.long)
                attn_mask[b, : len(r)] = 1
        pos_ids = (attn_mask.long().cumsum(-1) - 1).clamp(min=0)

        out = base_model(input_ids=input_ids, attention_mask=attn_mask, position_ids=pos_ids, use_cache=False)
        logits = out.logits  # (B, max_len, V)

        for b in range(B):
            p_len = prompt_lens[b]
            c_len = cot_lens[b]
            if c_len == 0:
                all_cot_nlls.append([])
                continue
            # Position p_len - 1 + t predicts token at p_len + t (where t in 0..c_len-1)
            pred_logits = logits[b, p_len - 1 : p_len - 1 + c_len, :].float()
            targets = input_ids[b, p_len : p_len + c_len]
            nll = F.cross_entropy(pred_logits, targets, reduction="none")
            all_cot_nlls.append([float(x) for x in nll.cpu().tolist()])

    return all_cot_nlls


def _ranks_with_ties(values: Sequence[float]) -> List[float]:
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and values[order[j]] == values[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        for k in range(i, j):
            ranks[order[k]] = avg_rank
        i = j
    return ranks


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    n = len(xs)
    if n < 2:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    denom = math.sqrt(vx * vy)
    if denom <= 1e-12:
        return None
    return num / denom


def _spearman(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    if len(xs) < 2:
        return None
    return _pearson(_ranks_with_ties(xs), _ranks_with_ties(ys))


def _auroc(scores: Sequence[float], labels: Sequence[int]) -> Optional[float]:
    """Exact Mann-Whitney AUROC for binary labels (1=failure, 0=pass) with tie handling."""
    n1 = sum(1 for y in labels if y == 1)
    n0 = len(labels) - n1
    if n1 == 0 or n0 == 0:
        return None
    ranks = _ranks_with_ties(scores)
    sum_r1 = sum(r for r, y in zip(ranks, labels) if y == 1)
    u1 = sum_r1 - n1 * (n1 + 1) / 2.0
    return u1 / (n1 * n0)


def _residualize_against(values: Sequence[float], covar: Sequence[float]) -> List[float]:
    n = len(values)
    if n < 2:
        return list(values)
    mc = sum(covar) / n
    mv = sum(values) / n
    var_c = sum((c - mc) ** 2 for c in covar)
    if var_c <= 1e-12:
        return [v - mv for v in values]
    slope = sum((c - mc) * (v - mv) for c, v in zip(covar, values)) / var_c
    return [(v - mv) - slope * (c - mc) for c, v in zip(covar, values)]


def _surprisal_stats(chunks: Sequence[Dict[str, object]], fail_key: str, score_key: str = "cum_surprisal") -> Dict[str, object]:
    if not chunks:
        return {"n": 0}
    scores = [float(c[score_key]) for c in chunks]
    lens = [float(c["token_len"]) for c in chunks]
    labels = [1 if bool(c[fail_key]) else 0 for c in chunks]
    n_fail = sum(labels)
    n_pass = len(labels) - n_fail

    pass_scores = [s for s, y in zip(scores, labels) if y == 0]
    fail_scores = [s for s, y in zip(scores, labels) if y == 1]

    # Quartile failure rates (sorted by score)
    order = sorted(range(len(chunks)), key=lambda i: scores[i])
    quartiles = []
    q_size = len(order) / 4.0
    for q in range(4):
        lo = int(round(q * q_size))
        hi = int(round((q + 1) * q_size))
        idxs = order[lo:hi]
        if idxs:
            q_scores = [scores[i] for i in idxs]
            q_fails = sum(labels[i] for i in idxs)
            quartiles.append(
                {
                    "quartile": q + 1,
                    "n": len(idxs),
                    "score_min": min(q_scores),
                    "score_max": max(q_scores),
                    "score_mean": sum(q_scores) / len(idxs),
                    "fail_count": q_fails,
                    "fail_rate": q_fails / len(idxs),
                }
            )

    res_scores = _residualize_against(scores, lens)
    res_labels = _residualize_against([float(y) for y in labels], lens)

    return {
        "n": len(chunks),
        "n_fail": n_fail,
        "fail_rate": n_fail / len(chunks),
        "mean_score_pass": (sum(pass_scores) / n_pass) if n_pass > 0 else None,
        "median_score_pass": statistics.median(pass_scores) if n_pass > 0 else None,
        "mean_score_fail": (sum(fail_scores) / n_fail) if n_fail > 0 else None,
        "median_score_fail": statistics.median(fail_scores) if n_fail > 0 else None,
        "pearson_r": _pearson(scores, labels),
        "spearman_rho": _spearman(scores, labels),
        "auroc": _auroc(scores, labels),
        "partial_r_ctrl_len": _pearson(res_scores, res_labels),
        "quartiles": quartiles,
    }


def _agg_chunk_bucket(rows: Sequence[Dict[str, object]]) -> Dict[str, object]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    fr_present = [r for r in rows if r["fr_present"]]
    fr_clean = [r for r in rows if r["fr_prefix_clean"]]
    n_pres = len(fr_present)
    n_clean = len(fr_clean)
    return {
        "n": n,
        "ceiling_tok_acc": sum(1 for r in rows if r["ceil_tok_exact"]) / n,
        "ceiling_text_acc": sum(1 for r in rows if r["ceil_text_exact"]) / n,
        "tf_tok_acc": sum(1 for r in rows if r["tf_tok_exact"]) / n,
        "tf_text_acc": sum(1 for r in rows if r["tf_text_exact"]) / n,
        "tf_val_acc": sum(1 for r in rows if r["tf_val_exact"]) / n,
        "fr_all_tok_acc": sum(1 for r in rows if r["fr_tok_exact"]) / n,
        "fr_all_text_acc": sum(1 for r in rows if r["fr_text_exact"]) / n,
        "fr_all_val_acc": sum(1 for r in rows if r["fr_val_exact"]) / n,
        "fr_present_n": n_pres,
        "fr_present_rate": n_pres / n,
        "fr_present_tok_acc": (sum(1 for r in fr_present if r["fr_tok_exact"]) / n_pres) if n_pres > 0 else None,
        "fr_present_text_acc": (sum(1 for r in fr_present if r["fr_text_exact"]) / n_pres) if n_pres > 0 else None,
        "fr_present_val_acc": (sum(1 for r in fr_present if r["fr_val_exact"]) / n_pres) if n_pres > 0 else None,
        "fr_prefix_clean_n": n_clean,
        "fr_prefix_clean_tok_acc": (sum(1 for r in fr_clean if r["fr_tok_exact"]) / n_clean) if n_clean > 0 else None,
        "fr_prefix_clean_text_acc": (sum(1 for r in fr_clean if r["fr_text_exact"]) / n_clean) if n_clean > 0 else None,
        "fr_prefix_clean_val_acc": (sum(1 for r in fr_clean if r["fr_val_exact"]) / n_clean) if n_clean > 0 else None,
        "mean_cum_surprisal": (
            sum(float(r["cum_surprisal"]) for r in rows if r.get("cum_surprisal") is not None) / n
            if all(r.get("cum_surprisal") is not None for r in rows)
            else None
        ),
    }


def summarize_diagnostic(
    chunk_records: Sequence[Dict[str, object]],
    problem_records: Sequence[Dict[str, object]],
) -> Dict[str, object]:
    """Aggregate Part 1 (chunk TF/FR by type & length), Part 2 (surprisal), Part 3 (stop horizon)."""
    # Part 1: Chunk-level TF vs FR split by chunk_type and token length L in [1, 12]
    by_type: Dict[str, object] = {}
    for ctype in ("expr", "res", "fallback"):
        sub = [c for c in chunk_records if c["chunk_type"] == ctype]
        if not sub:
            continue
        by_len: Dict[str, object] = {}
        for L in range(1, 13):
            sub_l = [c for c in sub if int(c["token_len"]) == L]
            if sub_l:
                by_len[str(L)] = _agg_chunk_bucket(sub_l)
        sub_gt12 = [c for c in sub if int(c["token_len"]) > 12]
        if sub_gt12:
            by_len[">12"] = _agg_chunk_bucket(sub_gt12)

        len_bands = {
            "L_1_to_4": _agg_chunk_bucket([c for c in sub if 1 <= int(c["token_len"]) <= 4]),
            "L_5_to_7": _agg_chunk_bucket([c for c in sub if 5 <= int(c["token_len"]) <= 7]),
            "L_8_to_12": _agg_chunk_bucket([c for c in sub if 8 <= int(c["token_len"]) <= 12]),
        }
        split_stats = {
            "sub_chunk_0": _agg_chunk_bucket([c for c in sub if int(c["sub_chunk_idx"]) == 0]),
            "sub_chunk_gt0": _agg_chunk_bucket([c for c in sub if int(c["sub_chunk_idx"]) > 0]),
        }
        by_type[ctype] = {
            "overall": _agg_chunk_bucket(sub),
            "by_length": by_len,
            "by_length_band": len_bands,
            "by_sub_chunk": split_stats,
        }

    # Sample failures for qualitative inspection
    sample_tf_expr_fails = [
        {
            "ex_idx": c["ex_idx"],
            "chunk_idx": c["chunk_idx"],
            "L": c["token_len"],
            "gold_text": c["gold_text"],
            "tf_text": c["tf_text"],
            "ceil_text": c["ceil_text"],
            "cum_surprisal": c.get("cum_surprisal"),
        }
        for c in chunk_records
        if c["chunk_type"] == "expr" and not c["tf_tok_exact"]
    ][:25]
    sample_tf_res_fails = [
        {
            "ex_idx": c["ex_idx"],
            "chunk_idx": c["chunk_idx"],
            "L": c["token_len"],
            "gold_text": c["gold_text"],
            "tf_text": c["tf_text"],
            "ceil_text": c["ceil_text"],
            "tf_val_exact": c["tf_val_exact"],
            "cum_surprisal": c.get("cum_surprisal"),
        }
        for c in chunk_records
        if c["chunk_type"] == "res" and not c["tf_tok_exact"]
    ][:25]

    # Part 2: Causal surprisal correlation
    has_surp = bool(chunk_records) and all(c.get("cum_surprisal") is not None for c in chunk_records)
    surprisal_report: Dict[str, object] = {}
    if has_surp:
        for c in chunk_records:
            c["tf_tok_fail"] = not c["tf_tok_exact"]
            c["tf_text_fail"] = not c["tf_text_exact"]
            c["fr_tok_fail"] = not c["fr_tok_exact"]
            c["fr_text_fail"] = not c["fr_text_exact"]

        expr_rows = [c for c in chunk_records if c["chunk_type"] == "expr"]
        res_rows = [c for c in chunk_records if c["chunk_type"] == "res"]
        pres_rows = [c for c in chunk_records if c["fr_present"]]
        pres_expr = [c for c in expr_rows if c["fr_present"]]
        pres_res = [c for c in res_rows if c["fr_present"]]
        clean_rows = [c for c in chunk_records if c["fr_prefix_clean"]]
        clean_expr = [c for c in expr_rows if c["fr_prefix_clean"]]
        clean_res = [c for c in res_rows if c["fr_prefix_clean"]]

        surprisal_report = {
            "cum_surprisal_vs_tf_tok_fail": {
                "all": _surprisal_stats(chunk_records, "tf_tok_fail", "cum_surprisal"),
                "expr": _surprisal_stats(expr_rows, "tf_tok_fail", "cum_surprisal"),
                "res": _surprisal_stats(res_rows, "tf_tok_fail", "cum_surprisal"),
                "expr_L_ge_8": _surprisal_stats(
                    [c for c in expr_rows if int(c["token_len"]) >= 8], "tf_tok_fail", "cum_surprisal"
                ),
                "expr_L_lt_8": _surprisal_stats(
                    [c for c in expr_rows if int(c["token_len"]) < 8], "tf_tok_fail", "cum_surprisal"
                ),
            },
            "mean_surprisal_vs_tf_tok_fail": {
                "all": _surprisal_stats(chunk_records, "tf_tok_fail", "mean_surprisal"),
                "expr": _surprisal_stats(expr_rows, "tf_tok_fail", "mean_surprisal"),
                "res": _surprisal_stats(res_rows, "tf_tok_fail", "mean_surprisal"),
            },
            "max_surprisal_vs_tf_tok_fail": {
                "all": _surprisal_stats(chunk_records, "tf_tok_fail", "max_surprisal"),
                "expr": _surprisal_stats(expr_rows, "tf_tok_fail", "max_surprisal"),
                "res": _surprisal_stats(res_rows, "tf_tok_fail", "max_surprisal"),
            },
            "cum_surprisal_vs_fr_present_tok_fail": {
                "all": _surprisal_stats(pres_rows, "fr_tok_fail", "cum_surprisal"),
                "expr": _surprisal_stats(pres_expr, "fr_tok_fail", "cum_surprisal"),
                "res": _surprisal_stats(pres_res, "fr_tok_fail", "cum_surprisal"),
            },
            "cum_surprisal_vs_fr_prefix_clean_tok_fail": {
                "all": _surprisal_stats(clean_rows, "fr_tok_fail", "cum_surprisal"),
                "expr": _surprisal_stats(clean_expr, "fr_tok_fail", "cum_surprisal"),
                "res": _surprisal_stats(clean_res, "fr_tok_fail", "cum_surprisal"),
            },
        }

    # Part 3: Stop-horizon check (#L_pred vs #L_gold)
    n_prob = len(problem_records)
    deltas = [int(p["n_pred_latents"]) - int(p["n_gold_latents"]) for p in problem_records]
    early = [p for p in problem_records if int(p["n_pred_latents"]) < int(p["n_gold_latents"])]
    exact_h = [p for p in problem_records if int(p["n_pred_latents"]) == int(p["n_gold_latents"])]
    late = [p for p in problem_records if int(p["n_pred_latents"]) > int(p["n_gold_latents"])]

    delta_hist: Dict[str, int] = defaultdict(int)
    for d in deltas:
        if d <= -5:
            delta_hist["<=-5"] += 1
        elif d >= 5:
            delta_hist[">=+5"] += 1
        else:
            delta_hist[f"{d:+d}" if d != 0 else "0"] += 1

    def _p_bucket_stats(sub: Sequence[Dict[str, object]]) -> Dict[str, object]:
        cnt = len(sub)
        return {
            "count": cnt,
            "fraction": cnt / max(1, n_prob),
            "e2e_answer_acc": (sum(1 for p in sub if p["e2e_correct"]) / cnt) if cnt > 0 else None,
            "fr_trace_answer_acc": (sum(1 for p in sub if p["fr_trace_answer_correct"]) / cnt) if cnt > 0 else None,
            "mean_n_gold": (sum(int(p["n_gold_latents"]) for p in sub) / cnt) if cnt > 0 else None,
            "mean_n_pred": (sum(int(p["n_pred_latents"]) for p in sub) / cnt) if cnt > 0 else None,
        }

    # Pure stop errors: prefix up to min(n_pred, n_gold) is 100% tok-exact, yet n_pred != n_gold
    prefix_exact_all = [p for p in problem_records if p["overlap_all_tok_exact"]]
    prefix_exact_wrong_len = [p for p in prefix_exact_all if p["n_pred_latents"] != p["n_gold_latents"]]
    prefix_exact_early = [p for p in prefix_exact_all if p["n_pred_latents"] < p["n_gold_latents"]]
    prefix_exact_late = [p for p in prefix_exact_all if p["n_pred_latents"] > p["n_gold_latents"]]

    val_ok_all = [p for p in problem_records if p.get("overlap_steps_val_ok", False)]
    val_ok_wrong_len = [p for p in val_ok_all if p["n_pred_latents"] != p["n_gold_latents"]]
    val_ok_early = [p for p in val_ok_all if p["n_pred_latents"] < p["n_gold_latents"]]
    val_ok_late = [p for p in val_ok_all if p["n_pred_latents"] > p["n_gold_latents"]]

    by_gold_len = {
        "L_le_4": _p_bucket_stats([p for p in problem_records if int(p["n_gold_latents"]) <= 4]),
        "L_5_to_6": _p_bucket_stats([p for p in problem_records if 5 <= int(p["n_gold_latents"]) <= 6]),
        "L_7_to_8": _p_bucket_stats([p for p in problem_records if 7 <= int(p["n_gold_latents"]) <= 8]),
        "L_ge_9": _p_bucket_stats([p for p in problem_records if int(p["n_gold_latents"]) >= 9]),
    }

    stop_horizon = {
        "n_problems": n_prob,
        "mean_n_gold_latents": sum(int(p["n_gold_latents"]) for p in problem_records) / max(1, n_prob),
        "mean_n_pred_latents": sum(int(p["n_pred_latents"]) for p in problem_records) / max(1, n_prob),
        "mean_delta": sum(deltas) / max(1, n_prob),
        "std_delta": statistics.stdev(deltas) if len(deltas) > 1 else 0.0,
        "mae_delta": sum(abs(d) for d in deltas) / max(1, n_prob),
        "median_delta": statistics.median(deltas) if deltas else 0.0,
        "min_delta": min(deltas) if deltas else 0,
        "max_delta": max(deltas) if deltas else 0,
        "hit_max_cap_count": sum(1 for p in problem_records if p["hit_max_cap"]),
        "odd_delta_count": sum(1 for d in deltas if abs(d) % 2 == 1),
        "too_early": _p_bucket_stats(early),
        "exact": _p_bucket_stats(exact_h),
        "too_late": _p_bucket_stats(late),
        "delta_histogram": dict(sorted(delta_hist.items())),
        "by_gold_latent_count": {
            k: {
                **v,
                "exact_rate": (
                    sum(
                        1
                        for p in problem_records
                        if (
                            (k == "L_le_4" and int(p["n_gold_latents"]) <= 4)
                            or (k == "L_5_to_6" and 5 <= int(p["n_gold_latents"]) <= 6)
                            or (k == "L_7_to_8" and 7 <= int(p["n_gold_latents"]) <= 8)
                            or (k == "L_ge_9" and int(p["n_gold_latents"]) >= 9)
                        )
                        and int(p["n_pred_latents"]) == int(p["n_gold_latents"])
                    )
                    / max(1, v["count"])
                ),
                "early_rate": (
                    sum(
                        1
                        for p in problem_records
                        if (
                            (k == "L_le_4" and int(p["n_gold_latents"]) <= 4)
                            or (k == "L_5_to_6" and 5 <= int(p["n_gold_latents"]) <= 6)
                            or (k == "L_7_to_8" and 7 <= int(p["n_gold_latents"]) <= 8)
                            or (k == "L_ge_9" and int(p["n_gold_latents"]) >= 9)
                        )
                        and int(p["n_pred_latents"]) < int(p["n_gold_latents"])
                    )
                    / max(1, v["count"])
                ),
                "late_rate": (
                    sum(
                        1
                        for p in problem_records
                        if (
                            (k == "L_le_4" and int(p["n_gold_latents"]) <= 4)
                            or (k == "L_5_to_6" and 5 <= int(p["n_gold_latents"]) <= 6)
                            or (k == "L_7_to_8" and 7 <= int(p["n_gold_latents"]) <= 8)
                            or (k == "L_ge_9" and int(p["n_gold_latents"]) >= 9)
                        )
                        and int(p["n_pred_latents"]) > int(p["n_gold_latents"])
                    )
                    / max(1, v["count"])
                ),
            }
            for k, v in by_gold_len.items()
        },
        "overlap_tok_exact_stop_breakdown": {
            "n_overlap_tok_exact": len(prefix_exact_all),
            "n_wrong_len": len(prefix_exact_wrong_len),
            "n_early": len(prefix_exact_early),
            "n_late": len(prefix_exact_late),
            "e2e_acc_exact_len": (
                sum(1 for p in prefix_exact_all if p["n_pred_latents"] == p["n_gold_latents"] and p["e2e_correct"])
                / max(1, len(prefix_exact_all) - len(prefix_exact_wrong_len))
            )
            if len(prefix_exact_all) > len(prefix_exact_wrong_len)
            else None,
            "e2e_acc_early": (
                sum(1 for p in prefix_exact_early if p["e2e_correct"]) / len(prefix_exact_early)
                if prefix_exact_early
                else None
            ),
            "e2e_acc_late": (
                sum(1 for p in prefix_exact_late if p["e2e_correct"]) / len(prefix_exact_late)
                if prefix_exact_late
                else None
            ),
        },
        "emitted_steps_val_ok_stop_breakdown": {
            "n_val_ok": len(val_ok_all),
            "n_wrong_len": len(val_ok_wrong_len),
            "n_early": len(val_ok_early),
            "n_late": len(val_ok_late),
            "e2e_acc_exact_len": (
                sum(1 for p in val_ok_all if p["n_pred_latents"] == p["n_gold_latents"] and p["e2e_correct"])
                / max(1, len(val_ok_all) - len(val_ok_wrong_len))
            )
            if len(val_ok_all) > len(val_ok_wrong_len)
            else None,
            "e2e_acc_early": (
                sum(1 for p in val_ok_early if p["e2e_correct"]) / len(val_ok_early)
                if val_ok_early
                else None
            ),
            "e2e_acc_late": (
                sum(1 for p in val_ok_late if p["e2e_correct"]) / len(val_ok_late)
                if val_ok_late
                else None
            ),
        },
        "teacher_forced_stop": {
            "premature_stop_count": sum(1 for p in problem_records if p["tf_premature_stop"]),
            "premature_stop_rate": sum(1 for p in problem_records if p["tf_premature_stop"]) / max(1, n_prob),
            "exact_end_stop_count": sum(1 for p in problem_records if p["tf_exact_end_stop"]),
            "exact_end_stop_rate": sum(1 for p in problem_records if p["tf_exact_end_stop"]) / max(1, n_prob),
            "missed_end_stop_count": sum(1 for p in problem_records if p["tf_missed_end_stop"]),
            "missed_end_stop_rate": sum(1 for p in problem_records if p["tf_missed_end_stop"]) / max(1, n_prob),
        },
    }

    overall_e2e = sum(1 for p in problem_records if p["e2e_correct"]) / max(1, n_prob)
    overall_tf_step = sum(float(p["tf_step_exact_acc"]) for p in problem_records) / max(1, n_prob)
    overall_fr_step = sum(float(p["fr_step_exact_acc"]) for p in problem_records) / max(1, n_prob)

    return {
        "overall_sanity": {
            "n_problems": n_prob,
            "n_gold_chunks": len(chunk_records),
            "e2e_answer_accuracy": overall_e2e,
            "tf_step_exact_accuracy": overall_tf_step,
            "fr_step_exact_accuracy": overall_fr_step,
            "mean_n_gold_latents": stop_horizon["mean_n_gold_latents"],
            "mean_n_pred_latents": stop_horizon["mean_n_pred_latents"],
        },
        "part1_chunk_tf_vs_fr": by_type,
        "part2_causal_surprisal": surprisal_report,
        "part3_stop_horizon": stop_horizon,
        "sample_failures": {
            "tf_expr_fails": sample_tf_expr_fails,
            "tf_res_fails": sample_tf_res_fails,
        },
    }


def format_human_report(report: Dict[str, object]) -> str:
    ov = report["overall_sanity"]
    lines = [
        "==========================================================================",
        " Route B (12/4) Gatekeeper Diagnostic (n={})".format(ov["n_problems"]),
        "==========================================================================",
        (
            f"Sanity check: E2E Ans={ov['e2e_answer_accuracy']*100:.2f}% | "
            f"TF Step={ov['tf_step_exact_accuracy']*100:.2f}% | "
            f"FR Step={ov['fr_step_exact_accuracy']*100:.2f}% | "
            f"#L_gold={ov['mean_n_gold_latents']:.2f} vs #L_pred={ov['mean_n_pred_latents']:.2f}"
        ),
        "",
        "--- PART 1: Chunk-level Ceiling vs. TF vs. FR by Type & Token Length L ---",
    ]
    for ctype in ("expr", "res", "fallback"):
        block = report["part1_chunk_tf_vs_fr"].get(ctype)
        if not block:
            continue
        o = block["overall"]
        lines.append(
            f"[{ctype.upper()}] n={o['n']} | Ceil(tok)={o['ceiling_tok_acc']*100:.2f}% | "
            f"TF(tok/text/val)={o['tf_tok_acc']*100:.2f}%/{o['tf_text_acc']*100:.2f}%/{o['tf_val_acc']*100:.2f}% | "
            f"FR-all(tok)={o['fr_all_tok_acc']*100:.2f}% | "
            f"FR-pres(tok, n={o['fr_present_n']})={(o['fr_present_tok_acc'] or 0)*100:.2f}% | "
            f"FR-clean(tok, n={o['fr_prefix_clean_n']})={(o['fr_prefix_clean_tok_acc'] or 0)*100:.2f}%"
        )
        for band in ("L_1_to_4", "L_5_to_7", "L_8_to_12"):
            b = block["by_length_band"][band]
            if b["n"] == 0:
                continue
            lines.append(
                f"  band {band:9s}: n={b['n']:4d} | Ceil={b['ceiling_tok_acc']*100:5.2f}% | "
                f"TF(tok/val)={b['tf_tok_acc']*100:5.2f}%/{b['tf_val_acc']*100:5.2f}% | "
                f"FR-pres={(b['fr_present_tok_acc'] or 0)*100:5.2f}% | "
                f"FR-clean={(b['fr_prefix_clean_tok_acc'] or 0)*100:5.2f}%"
            )
        for L_key, b in block["by_length"].items():
            lines.append(
                f"    L={L_key:>3s}: n={b['n']:4d} | Ceil={b['ceiling_tok_acc']*100:5.2f}% | "
                f"TF(tok/val)={b['tf_tok_acc']*100:5.2f}%/{b['tf_val_acc']*100:5.2f}% | "
                f"FR-all={b['fr_all_tok_acc']*100:5.2f}% | "
                f"FR-pres={(b['fr_present_tok_acc'] or 0)*100:5.2f}% | "
                f"FR-clean={(b['fr_prefix_clean_tok_acc'] or 0)*100:5.2f}%"
            )

    p2 = report.get("part2_causal_surprisal", {})
    if p2:
        lines.append("")
        lines.append("--- PART 2: Causal Surprisal Correlation (Frozen Llama-3.2-1B-Instruct NLL) ---")
        for metric_key in (
            "cum_surprisal_vs_tf_tok_fail",
            "mean_surprisal_vs_tf_tok_fail",
            "cum_surprisal_vs_fr_present_tok_fail",
            "cum_surprisal_vs_fr_prefix_clean_tok_fail",
        ):
            lines.append(f"[{metric_key}]")
            for sub_key, st in p2.get(metric_key, {}).items():
                if not st or st.get("n", 0) == 0:
                    continue
                r_s = f"{st['pearson_r']:+.4f}" if st.get("pearson_r") is not None else "None"
                rho_s = f"{st['spearman_rho']:+.4f}" if st.get("spearman_rho") is not None else "None"
                auc_s = f"{st['auroc']:.4f}" if st.get("auroc") is not None else "None"
                pr_s = f"{st['partial_r_ctrl_len']:+.4f}" if st.get("partial_r_ctrl_len") is not None else "None"
                mp = f"{st['mean_score_pass']:.2f}" if st.get("mean_score_pass") is not None else "None"
                mf = f"{st['mean_score_fail']:.2f}" if st.get("mean_score_fail") is not None else "None"
                qs = ", ".join(f"Q{q['quartile']}:{q['fail_rate']*100:.1f}%" for q in st.get("quartiles", []))
                lines.append(
                    f"  {sub_key:12s}: n={st['n']:4d} fail={st['n_fail']:4d} ({st['fail_rate']*100:5.2f}%) | "
                    f"mean(pass/fail)={mp}/{mf} | r={r_s} rho={rho_s} AUC={auc_s} r|L={pr_s} | {qs}"
                )

    p3 = report["part3_stop_horizon"]
    lines.extend(
        [
            "",
            "--- PART 3: Stop-Horizon Error Check (#L_pred vs #L_gold) ---",
            (
                f"Exact={p3['exact']['count']} ({p3['exact']['fraction']*100:.2f}%, E2E={(p3['exact']['e2e_answer_acc'] or 0)*100:.2f}%) | "
                f"Early={p3['too_early']['count']} ({p3['too_early']['fraction']*100:.2f}%, E2E={(p3['too_early']['e2e_answer_acc'] or 0)*100:.2f}%) | "
                f"Late={p3['too_late']['count']} ({p3['too_late']['fraction']*100:.2f}%, E2E={(p3['too_late']['e2e_answer_acc'] or 0)*100:.2f}%)"
            ),
            (
                f"Delta (#L_pred - #L_gold): mean={p3['mean_delta']:+.3f} ± {p3['std_delta']:.3f} | "
                f"MAE={p3['mae_delta']:.3f} | median={p3['median_delta']:.1f} | "
                f"range=[{p3['min_delta']}, {p3['max_delta']}] | hit_max_cap={p3['hit_max_cap_count']} | odd_delta={p3['odd_delta_count']}"
            ),
            f"Delta histogram: {p3['delta_histogram']}",
            f"Overlap tok-exact stop breakdown: {p3['overlap_tok_exact_stop_breakdown']}",
            f"Emitted steps val-ok stop breakdown: {p3['emitted_steps_val_ok_stop_breakdown']}",
            f"Teacher-forced stop: {p3['teacher_forced_stop']}",
        ]
    )
    return "\n".join(lines)


@torch.no_grad()
def run_diagnostic(
    run_dir: Path,
    model_name: str,
    batch_size: int = 32,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.bfloat16,
    max_examples: Optional[int] = None,
    skip_surprisal: bool = False,
) -> Dict[str, object]:
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    splits = load_gsm8k_aug_splits(mode="cot", seed=0)
    test_examples = list(splits["test"])
    if max_examples is not None:
        test_examples = test_examples[:max_examples]

    ckpt_p = run_dir / "colar_codec_gen_final.pt"
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]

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

    mods_str = str(cfg.get("target_modules", "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"))
    mods = [m.strip() for m in mods_str.split(",") if m.strip()]
    lcfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=int(cfg["lora_r"]),
        lora_alpha=int(cfg["lora_alpha"]),
        lora_dropout=0.05,
        target_modules=mods,
    )
    llm = get_peft_model(base, lcfg)
    model = CodecTargetCoLaR(
        llm=llm,
        tokenizer=tok,
        codec=codec,
        codec_tokenizer=ctok,
        max_cot_len=codec.cfg.max_cot_len,
        max_q_len=int(cfg.get("max_q_len", 512)),
    ).to(device)
    model.load_state_dict(ck["state_dict"], strict=False)
    model.eval()

    c_expr = int(getattr(codec.cfg, "c_expr", 12))
    c_res = int(getattr(codec.cfg, "c_res", 4))
    max_cot_len = int(codec.cfg.max_cot_len)
    max_lat_fwd = int(cfg.get("max_n_latent_forward", 64))

    # Precompute gold chunks + metadata and verify exact parity with build_codec_chunks.
    all_gold_meta: List[List[Dict[str, object]]] = []
    all_gold_tok_lists: List[List[List[int]]] = []
    for ex in test_examples:
        metas = build_compute_aware_chunks_with_meta(
            ex.steps, ctok, c_expr=c_expr, c_res=c_res, max_cot_len=max_cot_len
        )
        toks = [list(m["token_ids"]) for m in metas]
        ref = build_codec_chunks(
            ex.steps, ctok, strategy="compute_aware", R=codec.cfg.R, c_expr=c_expr, c_res=c_res, max_cot_len=max_cot_len
        )
        assert toks == ref, "Chunk metadata builder diverged from build_codec_chunks!"
        all_gold_meta.append(metas)
        all_gold_tok_lists.append(toks)

    ds = CodecCoLaRDataset(test_examples)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_qsa)

    chunk_records: List[Dict[str, object]] = []
    problem_records: List[Dict[str, object]] = []
    t0 = time.perf_counter()
    idx_offset = 0

    for b_idx, batch in enumerate(loader, start=1):
        B = len(batch["question"])
        pred_ids, n_lat, z_seq, _ = model.latent_generate(
            questions=batch["question"],
            max_n_latent_forward=max_lat_fwd,
            max_new_tokens=24,
            latent_temperature=0.0,
            do_sample_answer=False,
            greedy_eol=True,
            return_latent_info=True,
        )
        pred_strs = model.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        n_lat_list = [int(x) for x in n_lat.squeeze(-1).cpu().tolist()]

        q_codec_texts = [ex.prompt for ex in batch["example"]]
        step_lists = [ex.steps for ex in batch["example"]]
        gold_z, tf_z, tf_mask, tf_stop_preds = forward_tf_latents_and_stop_logits(
            model,
            batch["question"],
            batch["steps"],
            batch["answer"],
            prompts=q_codec_texts,
            step_lists=step_lists,
        )

        # Batch-decode all FR, TF, and Gold latents through the frozen Stage-1 decoder.
        flat_fr, fr_counts = [], []
        flat_tf, flat_gold, tf_counts = [], [], []
        for b in range(B):
            n_fr = min(n_lat_list[b], z_seq.shape[1]) if z_seq.shape[1] > 0 else 0
            if n_fr > 0:
                flat_fr.append(codec.unstandardize(z_seq[b, :n_fr]))
            fr_counts.append(n_fr)

            n_tf = int(tf_mask[b].sum().item())
            if n_tf > 0:
                flat_tf.append(codec.unstandardize(tf_z[b, :n_tf]))
                flat_gold.append(codec.unstandardize(gold_z[b, :n_tf]))
            tf_counts.append(n_tf)

        fr_chunks_flat = codec.decode_chunk_ids_and_text(torch.cat(flat_fr, dim=0), ctok)[0] if flat_fr else []
        tf_chunks_flat = codec.decode_chunk_ids_and_text(torch.cat(flat_tf, dim=0), ctok)[0] if flat_tf else []
        gold_chunks_flat = codec.decode_chunk_ids_and_text(torch.cat(flat_gold, dim=0), ctok)[0] if flat_gold else []

        fr_off, tf_off = 0, 0
        for b, ex in enumerate(batch["example"]):
            ex_idx = idx_offset + b
            metas = all_gold_meta[ex_idx]
            n_gold = len(metas)
            n_fr = fr_counts[b]
            n_tf = tf_counts[b]
            assert n_tf == n_gold, f"Ex {ex_idx}: tf_mask count {n_tf} != gold chunks {n_gold}"

            fr_ids_list = fr_chunks_flat[fr_off : fr_off + n_fr]
            fr_off += n_fr
            tf_ids_list = tf_chunks_flat[tf_off : tf_off + n_tf]
            ceil_ids_list = gold_chunks_flat[tf_off : tf_off + n_tf]
            tf_off += n_tf

            fr_trace_str = ctok.decode([tid for ch in fr_ids_list for tid in ch], skip_special_tokens=True)
            tf_trace_str = ctok.decode([tid for ch in tf_ids_list for tid in ch], skip_special_tokens=True)

            ans_extracted = extract_colar_pred_answer(pred_strs[b])
            e2e_res = score_prediction(f"#### {ans_extracted}", ex.steps, ex.answer)
            fr_res = score_prediction(fr_trace_str, ex.steps, ex.answer)
            tf_res = score_prediction(tf_trace_str, ex.steps, ex.answer)

            prefix_clean = True
            overlap_all_tok_exact = True
            for j, meta in enumerate(metas):
                gold_ids = meta["token_ids"]
                gold_text = str(meta["text"])
                ctype = str(meta["chunk_type"])

                ceil_ids = ceil_ids_list[j]
                ceil_text = ctok.decode(ceil_ids, skip_special_tokens=True)
                ceil_flags = _chunk_match_flags(ceil_ids, gold_ids, ceil_text, gold_text, ctype)

                tf_ids = tf_ids_list[j]
                tf_text = ctok.decode(tf_ids, skip_special_tokens=True)
                tf_flags = _chunk_match_flags(tf_ids, gold_ids, tf_text, gold_text, ctype)

                fr_present = j < n_fr
                if fr_present:
                    fr_ids = fr_ids_list[j]
                    fr_text = ctok.decode(fr_ids, skip_special_tokens=True)
                    fr_flags = _chunk_match_flags(fr_ids, gold_ids, fr_text, gold_text, ctype)
                    fr_pred_type = _classify_decoded_chunk(fr_text)
                else:
                    fr_ids = []
                    fr_text = ""
                    fr_flags = {
                        "tok_exact": False,
                        "text_exact": False,
                        "raw_text_exact": False,
                        "val_exact": False,
                    }
                    fr_pred_type = "missing"

                if fr_present and not fr_flags["tok_exact"]:
                    overlap_all_tok_exact = False

                chunk_records.append(
                    {
                        "ex_idx": ex_idx,
                        "chunk_idx": j,
                        "step_idx": meta["step_idx"],
                        "chunk_type": ctype,
                        "token_len": meta["token_len"],
                        "sub_chunk_idx": meta["sub_chunk_idx"],
                        "n_sub_chunks": meta["n_sub_chunks"],
                        "start_tok_pos": meta["start_tok_pos"],
                        "end_tok_pos": meta["end_tok_pos"],
                        "gold_text": gold_text,
                        "ceil_text": ceil_text,
                        "tf_text": tf_text,
                        "fr_text": fr_text,
                        "fr_pred_type": fr_pred_type,
                        "ceil_tok_exact": ceil_flags["tok_exact"],
                        "ceil_text_exact": ceil_flags["text_exact"],
                        "tf_tok_exact": tf_flags["tok_exact"],
                        "tf_text_exact": tf_flags["text_exact"],
                        "tf_val_exact": tf_flags["val_exact"],
                        "fr_present": fr_present,
                        "fr_prefix_clean": prefix_clean,
                        "fr_tok_exact": fr_flags["tok_exact"],
                        "fr_text_exact": fr_flags["text_exact"],
                        "fr_val_exact": fr_flags["val_exact"],
                    }
                )
                if not fr_flags["tok_exact"]:
                    prefix_clean = False

            from dlm.eval.gsm8k_metrics import extract_steps as _extract_steps
            gold_parsed = _extract_steps(ex.steps)
            fr_parsed = _extract_steps(fr_trace_str)
            n_ov_steps = min(len(gold_parsed), len(fr_parsed))
            overlap_steps_val_ok = bool(
                n_ov_steps == len(fr_parsed)
                and all(nums_equal(fr_parsed[i][2], gold_parsed[i][2]) for i in range(n_ov_steps))
            ) if len(gold_parsed) > 0 else True

            stop_preds = tf_stop_preds[b]
            sep_id = model.thinking_separator_id
            tf_premature = any(tok_id == sep_id for tok_id in stop_preds[:-1]) if len(stop_preds) > 1 else False
            tf_end_ok = bool(stop_preds and stop_preds[-1] == sep_id)
            problem_records.append(
                {
                    "ex_idx": ex_idx,
                    "n_gold_latents": n_gold,
                    "n_pred_latents": n_lat_list[b],
                    "hit_max_cap": bool(n_lat_list[b] >= max_lat_fwd),
                    "e2e_correct": bool(e2e_res.answer_correct),
                    "fr_trace_answer_correct": bool(fr_res.answer_correct),
                    "tf_step_exact_acc": float(tf_res.step_exact_acc),
                    "fr_step_exact_acc": float(fr_res.step_exact_acc),
                    "overlap_all_tok_exact": overlap_all_tok_exact,
                    "overlap_steps_val_ok": overlap_steps_val_ok,
                    "tf_premature_stop": tf_premature,
                    "tf_exact_end_stop": bool(tf_end_ok and not tf_premature),
                    "tf_missed_end_stop": not tf_end_ok,
                }
            )

        idx_offset += B
        if b_idx == 1 or b_idx % 10 == 0 or b_idx == len(loader):
            print(f"  [diag pass1] batch {b_idx}/{len(loader)} ({idx_offset}/{len(test_examples)}) | {time.perf_counter()-t0:.1f}s", flush=True)

    del model, llm, base, codec
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if not skip_surprisal:
        t1 = time.perf_counter()
        base_frozen = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device)
        base_frozen.eval()
        cot_nlls = compute_gold_token_surprisal(
            base_frozen, ctok, test_examples, all_gold_tok_lists, device=device, batch_size=batch_size
        )
        del base_frozen
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"  [diag pass2] causal surprisal scored in {time.perf_counter()-t1:.1f}s", flush=True)

        for rec in chunk_records:
            ex_nlls = cot_nlls[int(rec["ex_idx"])]
            s_pos = int(rec["start_tok_pos"])
            e_pos = int(rec["end_tok_pos"])
            span = ex_nlls[s_pos:e_pos]
            cum_s = float(sum(span))
            rec["cum_surprisal"] = cum_s
            rec["mean_surprisal"] = cum_s / max(1, len(span))
            rec["max_surprisal"] = max(span) if span else 0.0

    report = summarize_diagnostic(chunk_records, problem_records)
    report["meta"] = {
        "run_dir": str(run_dir),
        "model_name": model_name,
        "dtype": str(dtype),
        "device": str(device),
        "n_examples": len(test_examples),
        "wall_clock_sec": time.perf_counter() - t0,
    }
    return report


def parse_args():
    p = argparse.ArgumentParser(description="Gatekeeper diagnostic for Route B 12/4 checkpoint")
    p.add_argument("--run-dir", default="outputs/m3_route_b_10ep_s0")
    p.add_argument("--model-name", default=DEFAULT_MODEL)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--dtype", choices=["auto", "fp32", "bf16", "fp16"], default="auto")
    p.add_argument("--max-examples", type=int, default=None)
    p.add_argument("--skip-surprisal", action="store_true")
    p.add_argument("--out-json", default="outputs/m3_route_b_10ep_s0_gatekeeper_diag.json")
    p.add_argument("--out-txt", default="outputs/m3_route_b_10ep_s0_gatekeeper_diag.txt")
    return p.parse_args()


def main():
    args = parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    if args.dtype == "auto":
        if device.type == "cuda":
            use_bf16 = torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
            dtype = torch.bfloat16 if use_bf16 else torch.float16
        else:
            dtype = torch.float32
    else:
        dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[args.dtype]

    report = run_diagnostic(
        run_dir=Path(args.run_dir),
        model_name=args.model_name,
        batch_size=args.batch_size,
        device=device,
        dtype=dtype,
        max_examples=args.max_examples,
        skip_surprisal=args.skip_surprisal,
    )
    text_summary = format_human_report(report)
    _atomic_write_text(Path(args.out_json), json.dumps(report, indent=2))
    _atomic_write_text(Path(args.out_txt), text_summary + "\n")
    print(text_summary, flush=True)


if __name__ == "__main__":
    main()
