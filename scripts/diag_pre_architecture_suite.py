"""Self-contained zero-training pre-architecture diagnostic suite.

Runs six mechanistic diagnostics on saved checkpoints and evaluation artifacts
WITHOUT modifying any locked training/eval pipelines or model checkpoints:
  1. R=12 semantic error taxonomy & L=1..4 (n=84) anomaly audit (m3_route_b_10ep_s0)
  2. Counterfactual M1 (R=1) vs Route B (12/4) on long expressions (n=1,319)
  3. Boundary-rule simulation on GSM8K-Aug & untemplated GSM8K-Aug-NL
  4. ProsQA Route B chunk-level TF vs FR & surprisal breakdown (s0, n=500)
  5. Per-step trajectory drift (j=1..8) & inference Snap-to-Text control (s0, n=1,319)
  6. 3-seed error overlap & systematic failure analysis (s0..s2, n=1,319)
"""
from __future__ import annotations

import argparse
import ast
import gc
import json
import math
import os
import re
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dlm.data.chunking import build_codec_chunks, split_logic_step_conclusion, split_step_expr_result
from dlm.data.gsm8k_aug import GSM8KExample, format_prompt, load_gsm8k_aug_splits
from dlm.data.prosqa import load_prosqa_split
from dlm.eval.gsm8k_metrics import (
    _logic_tail_value,
    _norm_expr,
    compute_step_decodability,
    extract_steps,
    nums_equal,
    parse_number,
    safe_eval_expr,
    score_prediction,
    summarize_decodability,
    summarize_results,
)
from dlm.models.codec_colar_gen import CodecTargetCoLaR
from dlm.models.phase2_colar import get_position_ids_from_attention_mask
from dlm.train.train_colar_codec_gen import CodecCoLaRDataset, _decode_until_eos, load_frozen_codec
from dlm.train.train_phase2_colar import collate_qsa, extract_colar_pred_answer
from scripts.analyze_route_b_proballsteps import _step_match_flags, aggregate_records, score_example_record
from scripts.diagnose_route_b_12_4 import (
    _agg_chunk_bucket,
    _classify_decoded_chunk,
    _surprisal_stats,
    build_compute_aware_chunks_with_meta,
    compute_gold_token_surprisal,
    forward_tf_latents_and_stop_logits,
)

DEFAULT_MODEL = "meta-llama/Llama-3.2-1B-Instruct"

_BIN_OP_TAGS = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.Div: "/",
    ast.FloorDiv: "//",
    ast.Mod: "%",
    ast.Pow: "**",
}
_NUM_SCAN_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?|\.\d+")
_OP_SCAN_RE = re.compile(r"[+\-*/%]")
_ALPHA_WORD_RE = re.compile(r"[A-Za-z]{2,}")


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text)
    tmp.replace(path)


def _resolve_device_and_dtype(device_arg: str = "auto", dtype_arg: str = "auto") -> Tuple[torch.device, torch.dtype, str]:
    if device_arg == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_arg)
    if dtype_arg == "auto":
        if device.type == "cuda":
            use_bf16 = torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
            dtype = torch.bfloat16 if use_bf16 else torch.float16
            dtype_str = "bf16" if use_bf16 else "fp16"
        else:
            dtype = torch.float32
            dtype_str = "fp32"
    else:
        dtype_map = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
        dtype = dtype_map[dtype_arg]
        dtype_str = dtype_arg
    return device, dtype, dtype_str


def load_codec_colar_model(
    run_dir: Path,
    model_name: str,
    device: torch.device,
    dtype: torch.dtype,
):
    """Load a saved CodecTargetCoLaR checkpoint in read-only eval mode without altering any weights."""
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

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
    return model, codec, tok, ctok, cfg


def _free_model(*objs) -> None:
    for o in objs:
        del o
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Diagnostic 1: R=12 Semantic Error Taxonomy & L=1..4 (n=84) Anomaly Audit
# ---------------------------------------------------------------------------

def _extract_ast_ops_and_nums(expr: str) -> Optional[Tuple[List[str], List[float]]]:
    """Parse arithmetic expression into ordered operator list and numeric operand list."""
    cleaned = expr.strip().replace(",", "").replace("$", "")
    if not cleaned:
        return None
    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError:
        return None

    ops: List[str] = []
    nums: List[float] = []

    def _walk(node: ast.AST) -> bool:
        if isinstance(node, ast.Expression):
            return _walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            nums.append(float(node.value))
            return True
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            if isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, (int, float)):
                val = float(node.operand.value)
                nums.append(-val if isinstance(node.op, ast.USub) else val)
                return True
            ops.append("u-" if isinstance(node.op, ast.USub) else "u+")
            return _walk(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OP_TAGS:
            ok_l = _walk(node.left)
            ops.append(_BIN_OP_TAGS[type(node.op)])
            ok_r = _walk(node.right)
            return ok_l and ok_r
        return False

    if not _walk(tree):
        return None
    return ops, nums


def _nums_multiset_equal(a: Sequence[float], b: Sequence[float], tol: float = 1e-6) -> bool:
    if len(a) != len(b):
        return False
    sa = sorted(a)
    sb = sorted(b)
    return all(nums_equal(x, y, tol=tol) for x, y in zip(sa, sb))


def _strip_expr_delims(text: str) -> Tuple[str, bool, bool]:
    s = text.strip()
    has_open = s.startswith("<<") or s.startswith("«")
    has_eq = s.endswith("=")
    inner = s
    if inner.startswith("<<") or inner.startswith("«"):
        inner = inner[2:] if inner.startswith("<<") else inner[1:]
    if inner.endswith("="):
        inner = inner[:-1]
    return inner.strip(), has_open, has_eq


def classify_r12_expr_mismatch(
    gold_text: str,
    pred_text: str,
    sub_chunk_idx: int = 0,
    n_sub_chunks: int = 1,
    paired_pred_res_text: Optional[str] = None,
    other_gold_step_vals: Sequence[float] = (),
    gold_answer_val: Optional[float] = None,
    trace_answer_correct: bool = False,
) -> Tuple[str, str]:
    """Classify an R=12 expression chunk mismatch into (category, sub_reason).

    Categories:
      a_benign_commutative_or_valid_alt
      b_wrong_operand
      c_wrong_operator
      d_malformed_or_truncated_or_interstitial
    """
    p_s = pred_text.strip()
    if not p_s:
        return "d_malformed_or_truncated_or_interstitial", "empty_or_missing"

    if ">>" in p_s or "»" in p_s or "###" in p_s or "Answer:" in p_s or _ALPHA_WORD_RE.search(p_s):
        return "d_malformed_or_truncated_or_interstitial", "interstitial_or_extra_delim"

    # Tail sub-chunk of a >12-token expression (no leading '<<', ends with '=')
    if sub_chunk_idx > 0:
        if "<<" in p_s or "«" in p_s or not p_s.endswith("="):
            return "d_malformed_or_truncated_or_interstitial", "tail_subchunk_syntax"
        g_ops = _OP_SCAN_RE.findall(gold_text)
        p_ops = _OP_SCAN_RE.findall(p_s)
        g_nums = [v for v in (parse_number(m) for m in _NUM_SCAN_RE.findall(gold_text)) if v is not None]
        p_nums = [v for v in (parse_number(m) for m in _NUM_SCAN_RE.findall(p_s)) if v is not None]
        if not p_ops and not p_nums:
            return "d_malformed_or_truncated_or_interstitial", "tail_subchunk_empty_math"
        if _nums_multiset_equal(p_nums, g_nums) and p_ops != g_ops:
            return "c_wrong_operator", "tail_wrong_operator"
        return "b_wrong_operand", "tail_wrong_operand"

    # First/only chunk of an expression
    p_inner, p_open, p_eq = _strip_expr_delims(p_s)
    g_inner, _, g_eq = _strip_expr_delims(gold_text)

    if not p_open:
        return "d_malformed_or_truncated_or_interstitial", "missing_open_delim"
    if n_sub_chunks == 1 and not p_eq:
        return "d_malformed_or_truncated_or_interstitial", "missing_equals_delim"
    if n_sub_chunks > 1 and not g_eq:
        # Prefix chunk of a >12-token expression: check prefix math tokens
        g_ops = _OP_SCAN_RE.findall(g_inner)
        p_ops = _OP_SCAN_RE.findall(p_inner)
        g_nums = [v for v in (parse_number(m) for m in _NUM_SCAN_RE.findall(g_inner)) if v is not None]
        p_nums = [v for v in (parse_number(m) for m in _NUM_SCAN_RE.findall(p_inner)) if v is not None]
        if not p_nums:
            return "d_malformed_or_truncated_or_interstitial", "prefix_subchunk_no_nums"
        if _nums_multiset_equal(p_nums, g_nums) and p_ops != g_ops:
            return "c_wrong_operator", "prefix_wrong_operator"
        return "b_wrong_operand", "prefix_wrong_operand"

    p_val = safe_eval_expr(p_inner)
    p_ast = _extract_ast_ops_and_nums(p_inner)
    if p_val is None or p_ast is None:
        return "d_malformed_or_truncated_or_interstitial", "unparseable_expr"

    g_val = safe_eval_expr(g_inner)
    g_ast = _extract_ast_ops_and_nums(g_inner)

    # (a) Benign commutative/equivalent expression or valid alternative advancing step
    if g_val is not None and nums_equal(p_val, g_val):
        return "a_benign_commutative_or_valid_alt", "commutative_or_equiv"

    paired_res_val = None
    if paired_pred_res_text is not None:
        paired_res_val = parse_number(paired_pred_res_text.strip().rstrip(">»").strip())

    res_consistent = paired_res_val is not None and nums_equal(p_val, paired_res_val)
    matches_other_gold = any(nums_equal(p_val, gv) for gv in other_gold_step_vals) or (
        gold_answer_val is not None and nums_equal(p_val, gold_answer_val)
    )
    if (res_consistent and (matches_other_gold or trace_answer_correct)) or (
        paired_pred_res_text is None and matches_other_gold
    ):
        return "a_benign_commutative_or_valid_alt", "valid_alt_step"

    if g_ast is None:
        return "b_wrong_operand", "gold_unparseable_fallback"

    g_ops, g_nums = g_ast
    p_ops, p_nums = p_ast

    if _nums_multiset_equal(p_nums, g_nums) and sorted(p_ops) != sorted(g_ops):
        return "c_wrong_operator", "operator_swap"
    if _nums_multiset_equal(p_nums, g_nums) and p_ops != g_ops:
        return "c_wrong_operator", "operator_reorder"
    if p_ops == g_ops:
        if _nums_multiset_equal(p_nums, g_nums):
            return "b_wrong_operand", "operand_order_swap"
        return "b_wrong_operand", "wrong_operand_only"
    return "b_wrong_operand", "both_operand_and_operator"


def summarize_r12_taxonomy(records: Sequence[Dict[str, object]], mode: str) -> Dict[str, object]:
    """Aggregate taxonomy counts for mode in {'tf', 'fr_clean', 'fr_present'}."""
    cat_counts: Counter = Counter()
    sub_counts: Counter = Counter()
    by_band: Dict[str, Counter] = defaultdict(Counter)

    for r in records:
        if r["chunk_type"] != "expr":
            continue
        if mode == "tf":
            if r["tf_tok_exact"]:
                continue
            cat = str(r["tf_tax_cat"])
            sub = str(r["tf_tax_sub"])
        elif mode == "fr_clean":
            if not r["fr_prefix_clean"] or r["fr_tok_exact"]:
                continue
            cat = str(r["fr_tax_cat"])
            sub = str(r["fr_tax_sub"])
        elif mode == "fr_present":
            if not r["fr_present"] or r["fr_tok_exact"]:
                continue
            cat = str(r["fr_tax_cat"])
            sub = str(r["fr_tax_sub"])
        else:
            raise ValueError(mode)

        cat_counts[cat] += 1
        sub_counts[sub] += 1
        L = int(r["token_len"])
        band = "L_1_to_4" if L <= 4 else ("L_5_to_7" if L <= 7 else "L_8_to_12")
        by_band[band][cat] += 1

    total = sum(cat_counts.values())
    cats_ordered = [
        "a_benign_commutative_or_valid_alt",
        "b_wrong_operand",
        "c_wrong_operator",
        "d_malformed_or_truncated_or_interstitial",
    ]
    return {
        "n_mismatches": total,
        "counts": {k: int(cat_counts.get(k, 0)) for k in cats_ordered},
        "fractions": {k: (cat_counts.get(k, 0) / total if total > 0 else 0.0) for k in cats_ordered},
        "sub_reason_counts": dict(sub_counts.most_common()),
        "by_length_band": {
            b: {
                "n": int(sum(cnts.values())),
                "counts": {k: int(cnts.get(k, 0)) for k in cats_ordered},
                "fractions": {k: (cnts.get(k, 0) / max(1, sum(cnts.values()))) for k in cats_ordered},
            }
            for b, cnts in sorted(by_band.items())
        },
    }


def _match_chunk_flags_generic(
    pred_ids: Sequence[int],
    gold_ids: Sequence[int],
    pred_text: str,
    gold_text: str,
    chunk_type: str,
    dataset: str = "gsm8k",
) -> Dict[str, bool]:
    tok_exact = list(pred_ids) == list(gold_ids)
    text_exact = pred_text.strip() == gold_text.strip()
    if chunk_type == "res":
        if dataset == "prosqa":
            p_clean = pred_text.strip().rstrip(".").lower()
            g_clean = gold_text.strip().rstrip(".").lower()
            val_exact = bool(g_clean and p_clean == g_clean)
        else:
            p_num = parse_number(pred_text.strip().rstrip(">»").strip())
            g_num = parse_number(gold_text.strip().rstrip(">»").strip())
            val_exact = bool(g_num is not None and nums_equal(p_num, g_num))
    else:
        val_exact = text_exact
    return {
        "tok_exact": tok_exact,
        "text_exact": text_exact,
        "val_exact": val_exact,
    }


@torch.no_grad()
def evaluate_route_b_detailed(
    run_dir: Path,
    examples: Sequence[object],
    model_name: str,
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int = 32,
    dataset: str = "gsm8k",
    collect_latents_and_chunks: bool = True,
    compute_surprisal: bool = True,
) -> Dict[str, object]:
    """Run Route B (12/4) evaluation returning problem records, chunk records, and latent drift arrays."""
    model, codec, tok, ctok, cfg = load_codec_colar_model(run_dir, model_name, device, dtype)
    c_expr = int(getattr(codec.cfg, "c_expr", 12))
    c_res = int(getattr(codec.cfg, "c_res", 4))
    max_cot_len = int(codec.cfg.max_cot_len)
    max_lat_fwd = int(cfg.get("max_n_latent_forward", 64))

    all_gold_meta: List[List[Dict[str, object]]] = []
    all_gold_tok_lists: List[List[List[int]]] = []
    for ex in examples:
        metas = build_compute_aware_chunks_with_meta(
            ex.steps, ctok, c_expr=c_expr, c_res=c_res, max_cot_len=max_cot_len
        )
        all_gold_meta.append(metas)
        all_gold_tok_lists.append([list(m["token_ids"]) for m in metas])

    ds = CodecCoLaRDataset(examples)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_qsa)

    problem_records: List[Dict[str, object]] = []
    chunk_records: List[Dict[str, object]] = []
    per_problem_chunks_latent_stats: List[List[Dict[str, object]]] = []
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

        if collect_latents_and_chunks:
            gold_z, tf_z, tf_mask, tf_stop_preds = forward_tf_latents_and_stop_logits(
                model,
                batch["question"],
                batch["steps"],
                batch["answer"],
                prompts=q_codec_texts,
                step_lists=step_lists,
            )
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
        else:
            # Lighter path (for s1, s2 error overlap)
            flat_fr, fr_counts = [], []
            for b in range(B):
                n_fr = min(n_lat_list[b], z_seq.shape[1]) if z_seq.shape[1] > 0 else 0
                if n_fr > 0:
                    flat_fr.append(codec.unstandardize(z_seq[b, :n_fr]))
                fr_counts.append(n_fr)
            fr_chunks_flat = codec.decode_chunk_ids_and_text(torch.cat(flat_fr, dim=0), ctok)[0] if flat_fr else []
            tf_chunks_flat, gold_chunks_flat = [], []
            gold_z = tf_z = tf_mask = None
            tf_stop_preds = [[] for _ in range(B)]

        fr_off, tf_off = 0, 0
        for b, ex in enumerate(batch["example"]):
            ex_idx = idx_offset + b
            metas = all_gold_meta[ex_idx]
            n_gold = len(metas)
            n_fr = fr_counts[b]

            fr_ids_list = fr_chunks_flat[fr_off : fr_off + n_fr]
            fr_off += n_fr
            fr_trace_str = ctok.decode([tid for ch in fr_ids_list for tid in ch], skip_special_tokens=True)

            tf_trace_str: Optional[str] = None
            if collect_latents_and_chunks:
                n_tf = tf_counts[b]
                tf_ids_list = tf_chunks_flat[tf_off : tf_off + n_tf]
                ceil_ids_list = gold_chunks_flat[tf_off : tf_off + n_tf]
                tf_off += n_tf
                tf_trace_str = ctok.decode([tid for ch in tf_ids_list for tid in ch], skip_special_tokens=True)
            else:
                tf_ids_list = []
                ceil_ids_list = []

            rec = score_example_record(
                idx=ex_idx,
                pred_answer_str=pred_strs[b],
                decoded_trace_str=fr_trace_str,
                gold_steps=ex.steps,
                gold_answer=ex.answer,
                tf_trace_str=tf_trace_str,
                n_latent_forward=n_lat_list[b],
            )
            max_expr_chunk_len = max((int(m["token_len"]) for m in metas if m["chunk_type"] == "expr"), default=0)
            rec["max_expr_chunk_len"] = max_expr_chunk_len
            rec["n_gold_latents"] = n_gold

            if collect_latents_and_chunks:
                gold_parsed_steps = extract_steps(ex.steps) if dataset == "gsm8k" else []
                gold_step_vals = [gv for _, _, gv in gold_parsed_steps if gv is not None]
                gold_ans_val = parse_number(ex.answer) if dataset == "gsm8k" else None

                prefix_clean = True
                ex_latent_rows: List[Dict[str, object]] = []
                # Pre-decode chunk texts so expr can look ahead at paired res chunk at j+1
                fr_texts_b = [ctok.decode(ids, skip_special_tokens=True) for ids in fr_ids_list]
                tf_texts_b = [ctok.decode(ids, skip_special_tokens=True) for ids in tf_ids_list]

                for j, meta in enumerate(metas):
                    gold_ids = meta["token_ids"]
                    gold_text = str(meta["text"])
                    ctype = str(meta["chunk_type"])

                    ceil_ids = ceil_ids_list[j]
                    ceil_text = ctok.decode(ceil_ids, skip_special_tokens=True)
                    ceil_flags = _match_chunk_flags_generic(ceil_ids, gold_ids, ceil_text, gold_text, ctype, dataset=dataset)

                    tf_ids = tf_ids_list[j]
                    tf_text = tf_texts_b[j]
                    tf_flags = _match_chunk_flags_generic(tf_ids, gold_ids, tf_text, gold_text, ctype, dataset=dataset)

                    fr_present = j < n_fr
                    if fr_present:
                        fr_ids = fr_ids_list[j]
                        fr_text = fr_texts_b[j]
                        fr_flags = _match_chunk_flags_generic(fr_ids, gold_ids, fr_text, gold_text, ctype, dataset=dataset)
                        fr_pred_type = _classify_decoded_chunk(fr_text)
                    else:
                        fr_ids = []
                        fr_text = ""
                        fr_flags = {"tok_exact": False, "text_exact": False, "val_exact": False}
                        fr_pred_type = "missing"

                    # Latent drift metrics (in standardized d_z space)
                    gz = gold_z[b, j]
                    tz = tf_z[b, j]
                    l2_tf_gold = float(torch.linalg.vector_norm(tz - gz).item())
                    cos_tf_gold = float(F.cosine_similarity(tz.unsqueeze(0), gz.unsqueeze(0)).item())
                    if fr_present:
                        fz = z_seq[b, j]
                        l2_fr_gold = float(torch.linalg.vector_norm(fz - gz).item())
                        cos_fr_gold = float(F.cosine_similarity(fz.unsqueeze(0), gz.unsqueeze(0)).item())
                        l2_fr_tf = float(torch.linalg.vector_norm(fz - tz).item())
                        cos_fr_tf = float(F.cosine_similarity(fz.unsqueeze(0), tz.unsqueeze(0)).item())
                    else:
                        l2_fr_gold = cos_fr_gold = l2_fr_tf = cos_fr_tf = None

                    # Semantic taxonomy for GSM8K R=12 expr mismatches
                    tf_tax_cat = tf_tax_sub = fr_tax_cat = fr_tax_sub = ""
                    if dataset == "gsm8k" and ctype == "expr":
                        s_idx = int(meta["step_idx"])
                        other_vals = [gold_step_vals[k] for k in range(len(gold_step_vals)) if k != s_idx]
                        if not tf_flags["tok_exact"]:
                            # In TF, chunk j+1 is teacher-forced with gold expr j; check gold_step_vals/ans
                            tf_tax_cat, tf_tax_sub = classify_r12_expr_mismatch(
                                gold_text=gold_text,
                                pred_text=tf_text,
                                sub_chunk_idx=int(meta["sub_chunk_idx"]),
                                n_sub_chunks=int(meta["n_sub_chunks"]),
                                paired_pred_res_text=None,
                                other_gold_step_vals=other_vals,
                                gold_answer_val=gold_ans_val,
                                trace_answer_correct=False,
                            )
                        if fr_present and not fr_flags["tok_exact"]:
                            paired_fr_res = None
                            if (j + 1) < n_fr and (j + 1) < len(metas) and metas[j + 1]["chunk_type"] == "res":
                                paired_fr_res = fr_texts_b[j + 1]
                            fr_tax_cat, fr_tax_sub = classify_r12_expr_mismatch(
                                gold_text=gold_text,
                                pred_text=fr_text,
                                sub_chunk_idx=int(meta["sub_chunk_idx"]),
                                n_sub_chunks=int(meta["n_sub_chunks"]),
                                paired_pred_res_text=paired_fr_res,
                                other_gold_step_vals=other_vals,
                                gold_answer_val=gold_ans_val,
                                trace_answer_correct=bool(rec["e2e_answer_correct"] or rec["fr_trace_answer_correct"]),
                            )

                    chunk_row = {
                        "ex_idx": ex_idx,
                        "chunk_idx": j,
                        "step_idx": int(meta["step_idx"]),
                        "chunk_type": ctype,
                        "token_len": int(meta["token_len"]),
                        "sub_chunk_idx": int(meta["sub_chunk_idx"]),
                        "n_sub_chunks": int(meta["n_sub_chunks"]),
                        "start_tok_pos": int(meta["start_tok_pos"]),
                        "end_tok_pos": int(meta["end_tok_pos"]),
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
                        "tf_tax_cat": tf_tax_cat,
                        "tf_tax_sub": tf_tax_sub,
                        "fr_tax_cat": fr_tax_cat,
                        "fr_tax_sub": fr_tax_sub,
                        "l2_fr_vs_gold": l2_fr_gold,
                        "cos_fr_vs_gold": cos_fr_gold,
                        "l2_tf_vs_gold": l2_tf_gold,
                        "cos_tf_vs_gold": cos_tf_gold,
                        "l2_fr_vs_tf": l2_fr_tf,
                        "cos_fr_vs_tf": cos_fr_tf,
                    }
                    chunk_records.append(chunk_row)
                    ex_latent_rows.append(chunk_row)
                    if not fr_flags["tok_exact"]:
                        prefix_clean = False

                per_problem_chunks_latent_stats.append(ex_latent_rows)
                stop_preds = tf_stop_preds[b]
                sep_id = model.thinking_separator_id
                rec["tf_premature_stop"] = any(tid == sep_id for tid in stop_preds[:-1]) if len(stop_preds) > 1 else False
                rec["tf_exact_end_stop"] = bool(stop_preds and stop_preds[-1] == sep_id and not rec["tf_premature_stop"])
                rec["tf_missed_end_stop"] = not bool(stop_preds and stop_preds[-1] == sep_id)

            problem_records.append(rec)

        idx_offset += B
        if b_idx == 1 or b_idx % 10 == 0 or b_idx == len(loader):
            print(f"  [{run_dir.name}] batch {b_idx}/{len(loader)} ({idx_offset}/{len(examples)}) | {time.perf_counter()-t0:.1f}s", flush=True)

    _free_model(model, codec)

    if collect_latents_and_chunks and compute_surprisal:
        from transformers import AutoModelForCausalLM

        t1 = time.perf_counter()
        base_frozen = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device)
        base_frozen.eval()
        cot_nlls = compute_gold_token_surprisal(
            base_frozen, ctok, examples, all_gold_tok_lists, device=device, batch_size=batch_size
        )
        _free_model(base_frozen)
        print(f"  [{run_dir.name}] causal surprisal scored in {time.perf_counter()-t1:.1f}s", flush=True)

        for cr in chunk_records:
            ex_nlls = cot_nlls[int(cr["ex_idx"])]
            span = ex_nlls[int(cr["start_tok_pos"]) : int(cr["end_tok_pos"])]
            cum_s = float(sum(span))
            cr["cum_surprisal"] = cum_s
            cr["mean_surprisal"] = cum_s / max(1, len(span))
            cr["max_surprisal"] = max(span) if span else 0.0

    return {
        "run_dir": str(run_dir),
        "dataset": dataset,
        "problem_records": problem_records,
        "chunk_records": chunk_records,
        "wall_clock_sec": time.perf_counter() - t0,
    }


def run_diag1_from_records(
    rb_eval: Dict[str, object],
    examples: Sequence[object],
    gatekeeper_json_path: Optional[Path] = None,
) -> Dict[str, object]:
    """Compute Diagnostic 1 (R=12 semantic error taxonomy + L=1..4 n=84 anomaly audit)."""
    chunk_records = rb_eval["chunk_records"]
    tf_tax = summarize_r12_taxonomy(chunk_records, "tf")
    fr_clean_tax = summarize_r12_taxonomy(chunk_records, "fr_clean")
    fr_present_tax = summarize_r12_taxonomy(chunk_records, "fr_present")

    l14_chunks = [c for c in chunk_records if c["chunk_type"] == "expr" and 1 <= int(c["token_len"]) <= 4]
    l14_by_len = Counter(int(c["token_len"]) for c in l14_chunks)
    l14_sub_gt0 = sum(1 for c in l14_chunks if int(c["sub_chunk_idx"]) > 0)
    l14_sub_0 = len(l14_chunks) - l14_sub_gt0
    l14_tf_pass = sum(1 for c in l14_chunks if c["tf_tok_exact"])
    l14_fr_pres_pass = sum(1 for c in l14_chunks if c["fr_present"] and c["fr_tok_exact"])
    l14_tf_tax = summarize_r12_taxonomy(l14_chunks, "tf")
    l14_fr_clean_tax = summarize_r12_taxonomy(l14_chunks, "fr_clean")

    # Select 20 concrete examples (prioritizing diversity across lengths and sub_chunk_idx)
    examples_dump: List[Dict[str, object]] = []
    # First pick up to 6 with sub_chunk_idx == 0 (if any), then fill up to 20 with sub_chunk_idx > 0
    sub0 = [c for c in l14_chunks if int(c["sub_chunk_idx"]) == 0]
    sub1 = [c for c in l14_chunks if int(c["sub_chunk_idx"]) > 0]
    picked = sub0[:6] + sub1[: max(0, 20 - min(6, len(sub0)))]
    for c in picked[:20]:
        ex = examples[int(c["ex_idx"])]
        s_idx = int(c["step_idx"])
        full_step = ex.steps[s_idx] if 0 <= s_idx < len(ex.steps) else ""
        examples_dump.append(
            {
                "ex_idx": int(c["ex_idx"]),
                "step_idx": s_idx,
                "sub_chunk_idx": int(c["sub_chunk_idx"]),
                "n_sub_chunks": int(c["n_sub_chunks"]),
                "L": int(c["token_len"]),
                "full_gold_step": full_step,
                "gold_text": c["gold_text"],
                "ceil_text": c["ceil_text"],
                "tf_text": c["tf_text"],
                "fr_text": c["fr_text"],
                "tf_tok_exact": bool(c["tf_tok_exact"]),
                "fr_tok_exact": bool(c["fr_tok_exact"]),
                "tf_tax_cat": c["tf_tax_cat"] or "exact_match",
                "tf_tax_sub": c["tf_tax_sub"] or "exact_match",
                "fr_tax_cat": c["fr_tax_cat"] or ("missing" if not c["fr_present"] else "exact_match"),
                "fr_tax_sub": c["fr_tax_sub"] or ("missing" if not c["fr_present"] else "exact_match"),
                "cum_surprisal": c.get("cum_surprisal"),
                "question_snippet": ex.question[:140],
            }
        )

    gk_ref = None
    if gatekeeper_json_path is not None and gatekeeper_json_path.exists():
        gk = json.loads(gatekeeper_json_path.read_text())
        gk_ref = {
            "path": str(gatekeeper_json_path),
            "overall_sanity": gk.get("overall_sanity"),
            "expr_L_1_to_4": gk.get("part1_chunk_tf_vs_fr", {}).get("expr", {}).get("by_length_band", {}).get("L_1_to_4"),
        }

    return {
        "gatekeeper_reference": gk_ref,
        "tf_expr_taxonomy": tf_tax,
        "fr_prefix_clean_expr_taxonomy": fr_clean_tax,
        "fr_present_expr_taxonomy": fr_present_tax,
        "l1_4_anomaly_audit": {
            "n": len(l14_chunks),
            "by_token_len": {str(k): int(v) for k, v in sorted(l14_by_len.items())},
            "sub_chunk_0_count": int(l14_sub_0),
            "sub_chunk_gt0_count": int(l14_sub_gt0),
            "tf_tok_exact_count": int(l14_tf_pass),
            "tf_tok_exact_acc": l14_tf_pass / max(1, len(l14_chunks)),
            "fr_present_tok_exact_count": int(l14_fr_pres_pass),
            "tf_taxonomy": l14_tf_tax,
            "fr_prefix_clean_taxonomy": l14_fr_clean_tax,
            "concrete_examples_20": examples_dump,
        },
    }


# ---------------------------------------------------------------------------
# Diagnostic 2: Counterfactual M1 (R=1) vs Route B (12/4) on Long Expressions
# ---------------------------------------------------------------------------

def stratify_by_max_expr_len(
    problem_records: Sequence[Dict[str, object]],
    max_expr_lens: Sequence[int],
) -> Dict[str, Dict[str, object]]:
    """Aggregate problem_records stratified by Route B max expression chunk length."""
    strata = {
        "all": list(range(len(problem_records))),
        "L_le_5": [i for i, l in enumerate(max_expr_lens) if l <= 5],
        "L_6_to_7": [i for i, l in enumerate(max_expr_lens) if 6 <= l <= 7],
        "L_ge_8": [i for i, l in enumerate(max_expr_lens) if l >= 8],
    }
    out: Dict[str, Dict[str, object]] = {}
    for name, idxs in strata.items():
        sub = [problem_records[i] for i in idxs]
        if not sub:
            out[name] = {"n": 0}
            continue
        agg = aggregate_records(sub, max_step_idx=8)["overall"]
        agg["mean_n_latent_forward"] = sum(
            float(r["n_latent_forward"]) for r in sub if r.get("n_latent_forward") is not None
        ) / len(sub)
        out[name] = agg
    return out


def run_diag2_m1_vs_route_b(
    m1_dir: Path,
    rb_problem_records: Sequence[Dict[str, object]],
    examples: Sequence[object],
    model_name: str,
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int = 32,
) -> Dict[str, object]:
    """Evaluate M1 (R=1) and compare side-by-side against Route B (12/4) by max expression chunk length."""
    from transformers import AutoTokenizer

    ctok = AutoTokenizer.from_pretrained(model_name)
    if ctok.pad_token is None:
        ctok.pad_token = ctok.eos_token

    max_expr_chunk_lens: List[int] = []
    max_expr_full_lens: List[int] = []
    for ex in examples:
        metas = build_compute_aware_chunks_with_meta(ex.steps, ctok, c_expr=12, c_res=4, max_cot_len=160)
        max_expr_chunk_lens.append(max((int(m["token_len"]) for m in metas if m["chunk_type"] == "expr"), default=0))
        by_step: Dict[int, int] = defaultdict(int)
        for m in metas:
            if m["chunk_type"] == "expr":
                by_step[int(m["step_idx"])] += int(m["token_len"])
        max_expr_full_lens.append(max(by_step.values(), default=0))

    # Evaluate M1 (R=1)
    model, codec, tok, ctok_m1, cfg = load_codec_colar_model(m1_dir, model_name, device, dtype)
    max_lat_fwd = int(cfg.get("max_n_latent_forward", 160))
    ds = CodecCoLaRDataset(examples)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_qsa)

    m1_records: List[Dict[str, object]] = []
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

        # Decode M1 R=1 FR & TF latents
        dec_strs = [""] * B
        tf_dec_strs = [""] * B
        use_var = bool(getattr(codec.cfg, "chunk_local_decode", False))
        if use_var:
            flat_z, counts = [], []
            for b, n_b in enumerate(n_lat_list):
                n_use = min(n_b, z_seq.shape[1])
                if n_use > 0:
                    flat_z.append(codec.unstandardize(z_seq[b, :n_use]))
                counts.append(n_use)
            if flat_z:
                ch, _ = codec.decode_chunk_ids_and_text(torch.cat(flat_z, dim=0), ctok_m1)
                off = 0
                for b, cnt in enumerate(counts):
                    if cnt > 0:
                        dec_strs[b] = ctok_m1.decode([tid for c in ch[off : off + cnt] for tid in c], skip_special_tokens=True)
                        off += cnt
            _, tf_z, tf_mask = model.teacher_forced_latents(
                batch["question"], batch["steps"], batch["answer"], prompts=q_codec_texts, step_lists=step_lists
            )
            flat_tf, tf_counts = [], []
            for b in range(B):
                ng = int(tf_mask[b].sum().item())
                if ng > 0:
                    flat_tf.append(codec.unstandardize(tf_z[b, :ng]))
                tf_counts.append(ng)
            if flat_tf:
                ch_tf, _ = codec.decode_chunk_ids_and_text(torch.cat(flat_tf, dim=0), ctok_m1)
                off = 0
                for b, cnt in enumerate(tf_counts):
                    if cnt > 0:
                        tf_dec_strs[b] = ctok_m1.decode([tid for c in ch_tf[off : off + cnt] for tid in c], skip_special_tokens=True)
                        off += cnt
        else:
            orig_side = getattr(ctok_m1, "padding_side", "right")
            ctok_m1.padding_side = "left"
            try:
                qc_enc = ctok_m1(q_codec_texts, return_tensors="pt", add_special_tokens=True, padding=True)
            finally:
                ctok_m1.padding_side = orig_side
            qc_ids = qc_enc["input_ids"].to(device)
            qc_mask = qc_enc["attention_mask"].to(device)
            if z_seq.shape[1] > 0:
                for b, n_b in enumerate(n_lat_list):
                    if n_b <= 0:
                        continue
                    z_b = codec.unstandardize(z_seq[b : b + 1, :n_b])
                    out_len_b = min(model.max_cot_len, n_b * model.R)
                    dec_logits = codec.decode_logits(z_b, qc_ids[b : b + 1], qc_mask[b : b + 1], out_len=out_len_b)
                    dec_strs[b] = _decode_until_eos(dec_logits.argmax(dim=-1).cpu()[0].tolist(), ctok_m1)
            _, tf_z, tf_mask = model.teacher_forced_latents(
                batch["question"], batch["steps"], batch["answer"], prompts=q_codec_texts, step_lists=step_lists
            )
            for b in range(B):
                ng = int(tf_mask[b].sum().item())
                if ng <= 0:
                    continue
                z_tf_b = codec.unstandardize(tf_z[b : b + 1, :ng])
                out_len_b = min(model.max_cot_len, ng * model.R)
                tf_logits = codec.decode_logits(z_tf_b, qc_ids[b : b + 1], qc_mask[b : b + 1], out_len=out_len_b)
                tf_dec_strs[b] = _decode_until_eos(tf_logits.argmax(dim=-1).cpu()[0].tolist(), ctok_m1)

        for b, ex in enumerate(batch["example"]):
            m1_records.append(
                score_example_record(
                    idx=idx_offset + b,
                    pred_answer_str=pred_strs[b],
                    decoded_trace_str=dec_strs[b],
                    gold_steps=ex.steps,
                    gold_answer=ex.answer,
                    tf_trace_str=tf_dec_strs[b],
                    n_latent_forward=n_lat_list[b],
                )
            )
        idx_offset += B
        if b_idx == 1 or b_idx % 10 == 0 or b_idx == len(loader):
            print(f"  [M1 R=1] batch {b_idx}/{len(loader)} ({idx_offset}/{len(examples)}) | {time.perf_counter()-t0:.1f}s", flush=True)

    _free_model(model, codec)

    rb_strata = stratify_by_max_expr_len(rb_problem_records, max_expr_chunk_lens)
    m1_strata = stratify_by_max_expr_len(m1_records, max_expr_chunk_lens)
    stratum_match_count = sum(
        1
        for a, b in zip(max_expr_chunk_lens, max_expr_full_lens)
        if ((a <= 5 and b <= 5) or (6 <= a <= 7 and 6 <= b <= 7) or (a >= 8 and b >= 8))
    )
    return {
        "m1_run_dir": str(m1_dir),
        "n_problems": len(examples),
        "chunk_vs_full_stratum_agreement": stratum_match_count / max(1, len(examples)),
        "route_b_by_max_expr_len": rb_strata,
        "m1_r1_by_max_expr_len": m1_strata,
        "wall_clock_sec": time.perf_counter() - t0,
    }


# ---------------------------------------------------------------------------
# Diagnostic 3: Boundary-Rule Simulation (GSM8K-Aug & GSM8K-Aug-NL)
# ---------------------------------------------------------------------------

def segment_by_surprisal_budget(
    nlls: Sequence[float],
    tau: float,
    r_min: int = 2,
    r_max: int = 8,
) -> List[Tuple[int, int]]:
    """Strictly causal greedy segmentation: cut after t if len >= r_max or (len >= r_min and cum_nll >= tau)."""
    T = len(nlls)
    if T == 0:
        return []
    spans: List[Tuple[int, int]] = []
    start = 0
    cum = 0.0
    for t in range(T):
        cum += float(nlls[t])
        cur_len = t - start + 1
        if cur_len >= r_max or (cur_len >= r_min and cum >= tau):
            spans.append((start, t + 1))
            start = t + 1
            cum = 0.0
    if start < T:
        spans.append((start, T))
    return spans


def segment_by_hnet_cosine(
    p_scores: Sequence[float],
    tau_p: float,
    r_min: int = 2,
    r_max: int = 8,
    cut_before_t: bool = False,
) -> List[Tuple[int, int]]:
    """Segment using H-Net adjacent cosine dissimilarity p_t = 0.5 * (1 - cos(q_t, k_{t-1})).

    If cut_before_t=False (strictly causal x_<=t): cut after t when p_t >= tau_p and cur_len >= r_min.
    If cut_before_t=True (standard transition cut): cut before t (ending chunk at t-1) when p_t >= tau_p and (t - start) >= r_min.
    """
    T = len(p_scores)
    if T == 0:
        return []
    spans: List[Tuple[int, int]] = []
    start = 0
    for t in range(T):
        if cut_before_t:
            cur_before = t - start
            if cur_before >= r_max or (t > start and cur_before >= r_min and float(p_scores[t]) >= tau_p):
                spans.append((start, t))
                start = t
        else:
            cur_len = t - start + 1
            if cur_len >= r_max or (cur_len >= r_min and float(p_scores[t]) >= tau_p):
                spans.append((start, t + 1))
                start = t + 1
    if start < T:
        spans.append((start, T))
    return spans


def calibrate_threshold_for_target_chunks(
    seq_list: Sequence[Sequence[float]],
    segment_fn: Callable[[Sequence[float], float], List[Tuple[int, int]]],
    target_mean_chunks: float = 6.5,
    lo: float = 0.0,
    hi: float = 100.0,
    steps: int = 35,
) -> Tuple[float, float]:
    """Binary search threshold tau (higher tau -> fewer chunks) to match target_mean_chunks."""
    n = max(1, len(seq_list))

    def _mean_l(th: float) -> float:
        return sum(len(segment_fn(seq, th)) for seq in seq_list) / n

    # Check endpoints; monotonically non-increasing in threshold
    m_lo = _mean_l(lo)
    m_hi = _mean_l(hi)
    if m_lo <= target_mean_chunks:
        return lo, m_lo
    if m_hi >= target_mean_chunks:
        return hi, m_hi

    best_th = 0.5 * (lo + hi)
    best_m = _mean_l(best_th)
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        m_mid = _mean_l(mid)
        if abs(m_mid - target_mean_chunks) < abs(best_m - target_mean_chunks):
            best_th, best_m = mid, m_mid
        if m_mid > target_mean_chunks:
            lo = mid
        else:
            hi = mid
    return best_th, best_m


@torch.no_grad()
def extract_base_lm_signals(
    base_model,
    tokenizer,
    examples: Sequence[object],
    device: torch.device,
    batch_size: int = 32,
    max_cot_len: int = 512,
    is_templated: bool = True,
) -> List[Dict[str, object]]:
    """Compute per-token causal NLLs, H-Net p_t scores, and char->token semantic boundaries."""
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    records: List[Dict[str, object]] = []

    for start in range(0, len(examples), batch_size):
        batch_ex = examples[start : start + batch_size]
        rows: List[List[int]] = []
        prompt_lens: List[int] = []
        cot_metas: List[Dict[str, object]] = []

        for ex in batch_ex:
            p_ids = list(tokenizer.encode(ex.prompt, add_special_tokens=True))
            clean_steps = [s.strip() for s in ex.steps if s and s.strip()]
            joined = " ".join(clean_steps)
            try:
                enc = tokenizer(joined, add_special_tokens=False, return_offsets_mapping=True)
                c_ids = list(enc["input_ids"])[:max_cot_len]
                offsets = list(enc["offset_mapping"])[:max_cot_len]
            except (TypeError, NotImplementedError):
                c_ids = list(tokenizer.encode(joined, add_special_tokens=False))[:max_cot_len]
                offsets = []
                ch_cur = 0
                for tid in c_ids:
                    piece = tokenizer.decode([tid], skip_special_tokens=True)
                    offsets.append((ch_cur, ch_cur + max(1, len(piece))))
                    ch_cur += max(1, len(piece))

            # Map character positions of step ends, '=', and clause punctuation to cut indices in 1..T-1
            step_end_chars = set()
            cursor = 0
            for si, st in enumerate(clean_steps):
                if si > 0:
                    cursor += 1  # space
                cursor += len(st)
                step_end_chars.add(cursor - 1)  # last char of step

            eq_chars = {m.start() for m in re.finditer(r"=", joined)}
            clause_chars = {m.start() for m in re.finditer(r"[.,;?!]", joined)}

            step_cuts: set[int] = set()
            eq_cuts: set[int] = set()
            clause_cuts: set[int] = set()
            T = len(c_ids)
            for t_idx, (cs, ce) in enumerate(offsets):
                cut_pos = t_idx + 1  # boundary AFTER t_idx
                if cut_pos >= T:
                    continue
                if any(cs <= ch < ce for ch in step_end_chars):
                    step_cuts.add(cut_pos)
                if any(cs <= ch < ce for ch in eq_chars):
                    eq_cuts.add(cut_pos)
                if any(cs <= ch < ce for ch in clause_chars):
                    clause_cuts.add(cut_pos)

            # Also compute compute-aware 12/4 and 6/4 spans on the example
            ca12 = build_compute_aware_chunks_with_meta(clean_steps, tokenizer, c_expr=12, c_res=4, max_cot_len=max_cot_len)
            ca6 = build_compute_aware_chunks_with_meta(clean_steps, tokenizer, c_expr=6, c_res=4, max_cot_len=max_cot_len)
            ca12_joined = "".join(str(m["text"]) for m in ca12)
            ca12_eq_cuts: set[int] = set()
            ca12_clause_cuts: set[int] = set()
            ca_pos_tok = 0
            for ci, m in enumerate(ca12):
                ca_pos_tok += int(m["token_len"])
                if ci < len(ca12) - 1:
                    t_str = str(m["text"])
                    if "=" in t_str or (m["chunk_type"] == "expr" and ca12[ci + 1]["chunk_type"] == "res"):
                        ca12_eq_cuts.add(ca_pos_tok)
                    if m["step_idx"] != ca12[ci + 1]["step_idx"] or any(ch in t_str for ch in ".,;?!="):
                        ca12_clause_cuts.add(ca_pos_tok)

            prompt_lens.append(len(p_ids))
            rows.append(p_ids + c_ids)
            cot_metas.append(
                {
                    "c_ids": c_ids,
                    "joined": joined,
                    "clean_steps": clean_steps,
                    "step_cuts": sorted(step_cuts),
                    "eq_cuts": sorted(eq_cuts),
                    "clause_cuts": sorted(clause_cuts | step_cuts),
                    "ca12_spans": [(int(m["start_tok_pos"]), int(m["end_tok_pos"])) for m in ca12],
                    "ca6_spans": [(int(m["start_tok_pos"]), int(m["end_tok_pos"])) for m in ca6],
                    "ca12_step_cuts": sorted(
                        {
                            int(ca12[i]["end_tok_pos"])
                            for i in range(len(ca12) - 1)
                            if ca12[i]["step_idx"] != ca12[i + 1]["step_idx"]
                        }
                    ),
                    "ca12_eq_cuts": sorted(ca12_eq_cuts),
                    "ca12_clause_cuts": sorted(ca12_clause_cuts),
                    "ca12_tok_ids": [tid for m in ca12 for tid in m["token_ids"]],
                }
            )

        max_len = max((len(r) for r in rows), default=1)
        B = len(rows)
        input_ids = torch.full((B, max_len), pad_id, device=device, dtype=torch.long)
        attn_mask = torch.zeros((B, max_len), device=device, dtype=torch.long)
        for b, r in enumerate(rows):
            if r:
                input_ids[b, : len(r)] = torch.tensor(r, device=device, dtype=torch.long)
                attn_mask[b, : len(r)] = 1
        pos_ids = (attn_mask.long().cumsum(-1) - 1).clamp(min=0)

        out = base_model(
            input_ids=input_ids,
            attention_mask=attn_mask,
            position_ids=pos_ids,
            use_cache=False,
            output_hidden_states=True,
        )
        logits = out.logits
        h_last = out.hidden_states[-1].float()  # (B, max_len, H)

        # Always score CA12 separate tokenization so 12/4 and 6/4 NLLs align 1-to-1 with ca12_spans
        ca_rows = [
            list(tokenizer.encode(ex.prompt, add_special_tokens=True)) + meta["ca12_tok_ids"]
            for ex, meta in zip(batch_ex, cot_metas)
        ]
        ca_max = max((len(r) for r in ca_rows), default=1)
        ca_ids = torch.full((B, ca_max), pad_id, device=device, dtype=torch.long)
        ca_mask = torch.zeros((B, ca_max), device=device, dtype=torch.long)
        for b, r in enumerate(ca_rows):
            if r:
                ca_ids[b, : len(r)] = torch.tensor(r, device=device, dtype=torch.long)
                ca_mask[b, : len(r)] = 1
        ca_pos = (ca_mask.long().cumsum(-1) - 1).clamp(min=0)
        ca_logits = base_model(input_ids=ca_ids, attention_mask=ca_mask, position_ids=ca_pos, use_cache=False).logits
        ca12_nlls_batch: List[List[float]] = []
        for b in range(B):
            p_len = prompt_lens[b]
            c_len = len(cot_metas[b]["ca12_tok_ids"])
            if c_len == 0:
                ca12_nlls_batch.append([])
            else:
                nll = F.cross_entropy(
                    ca_logits[b, p_len - 1 : p_len - 1 + c_len, :].float(),
                    ca_ids[b, p_len : p_len + c_len],
                    reduction="none",
                )
                ca12_nlls_batch.append([float(x) for x in nll.cpu().tolist()])

        for b in range(B):
            p_len = prompt_lens[b]
            meta = cot_metas[b]
            c_len = len(meta["c_ids"])
            if c_len == 0:
                meta["nlls"] = []
                meta["hnet_p"] = []
                meta["ca12_nlls"] = []
            else:
                nll = F.cross_entropy(
                    logits[b, p_len - 1 : p_len - 1 + c_len, :].float(),
                    input_ids[b, p_len : p_len + c_len],
                    reduction="none",
                )
                meta["nlls"] = [float(x) for x in nll.cpu().tolist()]

                # H-Net adjacent cosine dissimilarity: p_t = 0.5 * (1 - cos(h_t, h_{t-1}))
                h_slice = h_last[b, p_len - 1 : p_len + c_len, :]  # index 0 is last prompt tok, 1..c_len are CoT toks
                h_cur = h_slice[1:]    # (c_len, H) -> h_t
                h_prev = h_slice[:-1]  # (c_len, H) -> h_{t-1}
                cos_adj = F.cosine_similarity(h_cur, h_prev, dim=-1).clamp(-1.0, 1.0)
                p_vals = 0.5 * (1.0 - cos_adj)
                meta["hnet_p"] = [float(x) for x in p_vals.cpu().tolist()]
                meta["ca12_nlls"] = ca12_nlls_batch[b] if ca12_nlls_batch is not None else meta["nlls"]
            records.append(meta)

    return records


def evaluate_boundary_splitter(
    records: Sequence[Dict[str, object]],
    spans_per_ex: Sequence[List[Tuple[int, int]]],
    use_ca12_nlls: bool = False,
    baseline_q4_thresh: Optional[float] = None,
    baseline_var: Optional[float] = None,
    baseline_q4_mean: Optional[float] = None,
) -> Dict[str, object]:
    """Compute #L, length stats, surprisal variance/Q4 tail, and equation/clause boundary alignment."""
    n_ex = len(records)
    chunk_lens: List[int] = []
    chunk_surps: List[float] = []
    num_chunks_list: List[int] = []

    step_tp = step_gold = step_pred = 0
    eq_tp = eq_gold = 0
    clause_tp = clause_gold = 0
    combined_tp = combined_gold = 0
    cross_step_chunks = 0
    cross_eq_chunks = 0

    for rec, spans in zip(records, spans_per_ex):
        nlls = rec["ca12_nlls"] if use_ca12_nlls else rec["nlls"]
        num_chunks_list.append(len(spans))

        pred_cuts = {e for (_, e) in spans[:-1]}
        step_cuts = set(rec["ca12_step_cuts"] if use_ca12_nlls else rec["step_cuts"])
        eq_cuts = set(rec["ca12_eq_cuts"] if use_ca12_nlls else rec["eq_cuts"])
        clause_cuts = set(rec["ca12_clause_cuts"] if use_ca12_nlls else rec["clause_cuts"])
        comb_cuts = step_cuts | eq_cuts

        step_gold += len(step_cuts)
        eq_gold += len(eq_cuts)
        clause_gold += len(clause_cuts)
        combined_gold += len(comb_cuts)
        step_pred += len(pred_cuts)

        step_tp += len(pred_cuts & step_cuts)
        eq_tp += len(pred_cuts & eq_cuts)
        clause_tp += len(pred_cuts & clause_cuts)
        combined_tp += len(pred_cuts & comb_cuts)

        for a, b in spans:
            chunk_lens.append(b - a)
            chunk_surps.append(float(sum(nlls[a:b])))
            if any(a < c < b for c in step_cuts):
                cross_step_chunks += 1
            if any(a < c < b for c in eq_cuts):
                cross_eq_chunks += 1

    n_ch = max(1, len(chunk_surps))
    sorted_s = sorted(chunk_surps)
    var_s = statistics.pvariance(sorted_s) if len(sorted_s) > 1 else 0.0
    std_s = math.sqrt(var_s)
    mean_s = sum(sorted_s) / n_ch
    q_sz = len(sorted_s) / 4.0
    q1_vals = sorted_s[: max(1, int(round(q_sz)))]
    q4_vals = sorted_s[int(round(3 * q_sz)) :] or sorted_s[-1:]
    q1_mean = sum(q1_vals) / len(q1_vals)
    q4_mean = sum(q4_vals) / len(q4_vals)
    p90 = sorted_s[min(len(sorted_s) - 1, int(0.90 * len(sorted_s)))]
    p95 = sorted_s[min(len(sorted_s) - 1, int(0.95 * len(sorted_s)))]
    max_s = sorted_s[-1] if sorted_s else 0.0
    q4_thresh = q4_vals[0]

    def _prf(tp: int, gold: int, pred: int) -> Dict[str, float]:
        rec_v = tp / gold if gold > 0 else 0.0
        prec_v = tp / pred if pred > 0 else 0.0
        f1_v = (2 * prec_v * rec_v / (prec_v + rec_v)) if (prec_v + rec_v) > 0 else 0.0
        return {"recall": rec_v, "precision": prec_v, "f1": f1_v}

    res: Dict[str, object] = {
        "n_examples": n_ex,
        "n_chunks": len(chunk_surps),
        "mean_num_latents": sum(num_chunks_list) / max(1, n_ex),
        "mean_chunk_len": sum(chunk_lens) / n_ch,
        "std_chunk_len": statistics.pstdev(chunk_lens) if len(chunk_lens) > 1 else 0.0,
        "min_chunk_len": min(chunk_lens) if chunk_lens else 0,
        "max_chunk_len": max(chunk_lens) if chunk_lens else 0,
        "surprisal_mean": mean_s,
        "surprisal_variance": var_s,
        "surprisal_std": std_s,
        "surprisal_median": statistics.median(sorted_s) if sorted_s else 0.0,
        "surprisal_p90": p90,
        "surprisal_p95": p95,
        "surprisal_max": max_s,
        "surprisal_q1_mean": q1_mean,
        "surprisal_q4_mean": q4_mean,
        "surprisal_q4_min_thresh": q4_thresh,
        "surprisal_q4_over_q1": q4_mean / max(1e-6, q1_mean),
        "step_boundary_align": _prf(step_tp, step_gold, step_pred),
        "eq_boundary_align": _prf(eq_tp, eq_gold, step_pred),
        "clause_boundary_align": _prf(clause_tp, clause_gold, step_pred),
        "combined_eq_step_align": _prf(combined_tp, combined_gold, step_pred),
        "step_crossing_rate": cross_step_chunks / n_ch,
        "eq_crossing_rate": cross_eq_chunks / n_ch,
    }
    if baseline_q4_thresh is not None:
        res["frac_above_12_4_q4_thresh"] = sum(1 for s in sorted_s if s >= baseline_q4_thresh) / n_ch
    if baseline_var is not None and baseline_var > 0:
        res["surprisal_var_reduction_vs_12_4"] = (baseline_var - var_s) / baseline_var
    if baseline_q4_mean is not None and baseline_q4_mean > 0:
        res["surprisal_q4_mean_reduction_vs_12_4"] = (baseline_q4_mean - q4_mean) / baseline_q4_mean
    return res


def _load_gsm8k_nl_examples(split: str = "test", local_path: Optional[str] = None) -> List[GSM8KExample]:
    if local_path:
        p = Path(local_path)
        rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()] if p.suffix == ".jsonl" else json.loads(p.read_text())
    else:
        from datasets import load_dataset
        rows = list(load_dataset("whynlp/gsm8k-aug-nl", split=split))
    out: List[GSM8KExample] = []
    for r in rows:
        q = str(r["question"]).strip()
        raw_steps = r["steps"]
        steps = [str(s).strip() for s in raw_steps] if isinstance(raw_steps, list) else [str(raw_steps).strip()]
        ans = str(r["answer"]).strip()
        out.append(GSM8KExample(question=q, steps=steps, answer=ans, prompt=format_prompt(q), target=" ".join(steps) + f"\n#### {ans}"))
    return out


@torch.no_grad()
def run_diag3_boundary_simulation(
    model_name: str,
    device: torch.device,
    dtype: torch.dtype,
    val_aug: Sequence[GSM8KExample],
    test_aug: Sequence[GSM8KExample],
    test_nl: Sequence[GSM8KExample],
    batch_size: int = 32,
) -> Dict[str, object]:
    """Compare 12/4, 6/4, causal surprisal budget, and H-Net cosine splitters on GSM8K-Aug & GSM8K-Aug-NL."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device)
    base.eval()

    print("  [diag3] Extracting frozen Llama-3.2-1B-Instruct NLL & hidden states...", flush=True)
    val_aug_rec = extract_base_lm_signals(base, tok, val_aug, device=device, batch_size=batch_size, max_cot_len=512, is_templated=True)
    test_aug_rec = extract_base_lm_signals(base, tok, test_aug, device=device, batch_size=batch_size, max_cot_len=512, is_templated=True)
    test_nl_rec = extract_base_lm_signals(base, tok, test_nl, device=device, batch_size=batch_size, max_cot_len=512, is_templated=False)
    _free_model(base)

    target_l = sum(len(r["ca12_spans"]) for r in val_aug_rec) / max(1, len(val_aug_rec))

    # Calibrate thresholds on GSM8K-Aug validation (n=500) to match #L ≈ 6.5
    val_nlls = [r["nlls"] for r in val_aug_rec]
    val_p = [r["hnet_p"] for r in val_aug_rec]

    tau_2_6, val_l_2_6 = calibrate_threshold_for_target_chunks(
        val_nlls, lambda s, th: segment_by_surprisal_budget(s, th, r_min=2, r_max=6), target_mean_chunks=target_l, lo=0.1, hi=80.0
    )
    tau_2_8, val_l_2_8 = calibrate_threshold_for_target_chunks(
        val_nlls, lambda s, th: segment_by_surprisal_budget(s, th, r_min=2, r_max=8), target_mean_chunks=target_l, lo=0.1, hi=80.0
    )
    tau_hnet_after_2_8, val_l_h_after = calibrate_threshold_for_target_chunks(
        val_p, lambda s, th: segment_by_hnet_cosine(s, th, r_min=2, r_max=8, cut_before_t=False), target_mean_chunks=target_l, lo=0.0, hi=1.0
    )
    tau_hnet_before_2_8, val_l_h_before = calibrate_threshold_for_target_chunks(
        val_p, lambda s, th: segment_by_hnet_cosine(s, th, r_min=2, r_max=8, cut_before_t=True), target_mean_chunks=target_l, lo=0.0, hi=1.0
    )

    def _eval_suite(recs: Sequence[Dict[str, object]]) -> Dict[str, object]:
        res: Dict[str, object] = {}
        res["12_4"] = evaluate_boundary_splitter(recs, [r["ca12_spans"] for r in recs], use_ca12_nlls=True)
        b_q4 = float(res["12_4"]["surprisal_q4_min_thresh"])
        b_var = float(res["12_4"]["surprisal_variance"])
        b_q4m = float(res["12_4"]["surprisal_q4_mean"])

        res["6_4"] = evaluate_boundary_splitter(
            recs, [r["ca6_spans"] for r in recs], use_ca12_nlls=True,
            baseline_q4_thresh=b_q4, baseline_var=b_var, baseline_q4_mean=b_q4m,
        )
        res["surprisal_2_6_aug_cal"] = evaluate_boundary_splitter(
            recs, [segment_by_surprisal_budget(r["nlls"], tau_2_6, 2, 6) for r in recs],
            baseline_q4_thresh=b_q4, baseline_var=b_var, baseline_q4_mean=b_q4m,
        )
        res["surprisal_2_8_aug_cal"] = evaluate_boundary_splitter(
            recs, [segment_by_surprisal_budget(r["nlls"], tau_2_8, 2, 8) for r in recs],
            baseline_q4_thresh=b_q4, baseline_var=b_var, baseline_q4_mean=b_q4m,
        )
        res["hnet_cos_after_t_2_8_aug_cal"] = evaluate_boundary_splitter(
            recs, [segment_by_hnet_cosine(r["hnet_p"], tau_hnet_after_2_8, 2, 8, cut_before_t=False) for r in recs],
            baseline_q4_thresh=b_q4, baseline_var=b_var, baseline_q4_mean=b_q4m,
        )
        res["hnet_cos_before_t_2_8_aug_cal"] = evaluate_boundary_splitter(
            recs, [segment_by_hnet_cosine(r["hnet_p"], tau_hnet_before_2_8, 2, 8, cut_before_t=True) for r in recs],
            baseline_q4_thresh=b_q4, baseline_var=b_var, baseline_q4_mean=b_q4m,
        )
        return res

    aug_test_res = _eval_suite(test_aug_rec)
    nl_test_res = _eval_suite(test_nl_rec)

    # Also evaluate rate-matched NL calibration (matching 12/4's #L on GSM8K-Aug-NL)
    nl_target_l = float(nl_test_res["12_4"]["mean_num_latents"])
    nl_tau_2_8, _ = calibrate_threshold_for_target_chunks(
        [r["nlls"] for r in test_nl_rec],
        lambda s, th: segment_by_surprisal_budget(s, th, 2, 8),
        target_mean_chunks=nl_target_l,
        lo=0.1,
        hi=80.0,
    )
    nl_tau_hnet, _ = calibrate_threshold_for_target_chunks(
        [r["hnet_p"] for r in test_nl_rec],
        lambda s, th: segment_by_hnet_cosine(s, th, 2, 8, cut_before_t=False),
        target_mean_chunks=nl_target_l,
        lo=0.0,
        hi=1.0,
    )
    nl_q4 = float(nl_test_res["12_4"]["surprisal_q4_min_thresh"])
    nl_var = float(nl_test_res["12_4"]["surprisal_variance"])
    nl_q4m = float(nl_test_res["12_4"]["surprisal_q4_mean"])
    nl_test_res["surprisal_2_8_nl_ratematched"] = evaluate_boundary_splitter(
        test_nl_rec,
        [segment_by_surprisal_budget(r["nlls"], nl_tau_2_8, 2, 8) for r in test_nl_rec],
        baseline_q4_thresh=nl_q4, baseline_var=nl_var, baseline_q4_mean=nl_q4m,
    )
    nl_test_res["hnet_cos_after_t_2_8_nl_ratematched"] = evaluate_boundary_splitter(
        test_nl_rec,
        [segment_by_hnet_cosine(r["hnet_p"], nl_tau_hnet, 2, 8, cut_before_t=False) for r in test_nl_rec],
        baseline_q4_thresh=nl_q4, baseline_var=nl_var, baseline_q4_mean=nl_q4m,
    )

    return {
        "calibration_on_gsm8k_aug_val": {
            "n_val": len(val_aug_rec),
            "target_mean_num_latents_12_4": target_l,
            "tau_surprisal_2_6": tau_2_6,
            "achieved_val_L_2_6": val_l_2_6,
            "tau_surprisal_2_8": tau_2_8,
            "achieved_val_L_2_8": val_l_2_8,
            "tau_hnet_after_t_2_8": tau_hnet_after_2_8,
            "achieved_val_L_hnet_after": val_l_h_after,
            "tau_hnet_before_t_2_8": tau_hnet_before_2_8,
            "achieved_val_L_hnet_before": val_l_h_before,
            "nl_ratematched_tau_2_8": nl_tau_2_8,
            "nl_ratematched_tau_hnet_after_t": nl_tau_hnet,
        },
        "gsm8k_aug_test": aug_test_res,
        "gsm8k_aug_nl_test": nl_test_res,
        "wall_clock_sec": time.perf_counter() - t0,
    }


# ---------------------------------------------------------------------------
# Diagnostic 4: ProsQA Route B Chunk-Level Breakdown (s0)
# ---------------------------------------------------------------------------

def summarize_chunk_level_breakdown(chunk_records: Sequence[Dict[str, object]], problem_records: Sequence[Dict[str, object]]) -> Dict[str, object]:
    """Summarize chunk-level Ceiling/TF/FR by chunk_type & token_len plus causal surprisal correlation."""
    by_type: Dict[str, object] = {}
    for ctype in ("expr", "res", "fallback"):
        sub = [c for c in chunk_records if c["chunk_type"] == ctype]
        if not sub:
            continue
        by_len: Dict[str, object] = {}
        for L in sorted({int(c["token_len"]) for c in sub}):
            by_len[str(L)] = _agg_chunk_bucket([c for c in sub if int(c["token_len"]) == L])
        by_type[ctype] = {
            "overall": _agg_chunk_bucket(sub),
            "by_length": by_len,
            "by_length_band": {
                "L_1_to_4": _agg_chunk_bucket([c for c in sub if 1 <= int(c["token_len"]) <= 4]),
                "L_5_to_7": _agg_chunk_bucket([c for c in sub if 5 <= int(c["token_len"]) <= 7]),
                "L_8_to_12": _agg_chunk_bucket([c for c in sub if 8 <= int(c["token_len"]) <= 12]),
            },
        }

    has_surp = bool(chunk_records) and all(c.get("cum_surprisal") is not None for c in chunk_records)
    surprisal_report: Dict[str, object] = {}
    if has_surp:
        for c in chunk_records:
            c["tf_tok_fail"] = not c["tf_tok_exact"]
            c["fr_tok_fail"] = not c["fr_tok_exact"]
        expr_rows = [c for c in chunk_records if c["chunk_type"] == "expr"]
        res_rows = [c for c in chunk_records if c["chunk_type"] == "res"]
        clean_rows = [c for c in chunk_records if c["fr_prefix_clean"]]
        clean_expr = [c for c in expr_rows if c["fr_prefix_clean"]]
        clean_res = [c for c in res_rows if c["fr_prefix_clean"]]
        surprisal_report = {
            "cum_surprisal_vs_tf_tok_fail": {
                "all": _surprisal_stats(chunk_records, "tf_tok_fail", "cum_surprisal"),
                "expr": _surprisal_stats(expr_rows, "tf_tok_fail", "cum_surprisal"),
                "res": _surprisal_stats(res_rows, "tf_tok_fail", "cum_surprisal"),
            },
            "cum_surprisal_vs_fr_prefix_clean_tok_fail": {
                "all": _surprisal_stats(clean_rows, "fr_tok_fail", "cum_surprisal"),
                "expr": _surprisal_stats(clean_expr, "fr_tok_fail", "cum_surprisal"),
                "res": _surprisal_stats(clean_res, "fr_tok_fail", "cum_surprisal"),
            },
        }

    n_p = len(problem_records)
    deltas = [int(p["n_latent_forward"]) - int(p["n_gold_latents"]) for p in problem_records]
    return {
        "overall": {
            "n_problems": n_p,
            "n_gold_chunks": len(chunk_records),
            "e2e_answer_accuracy": sum(1 for p in problem_records if p["e2e_answer_correct"]) / max(1, n_p),
            "tf_step_exact_accuracy": sum(float(p.get("tf_step_exact_acc", 0.0)) for p in problem_records) / max(1, n_p),
            "fr_step_exact_accuracy": sum(float(p["fr_step_exact_acc"]) for p in problem_records) / max(1, n_p),
            "mean_n_gold_latents": sum(int(p["n_gold_latents"]) for p in problem_records) / max(1, n_p),
            "mean_n_pred_latents": sum(int(p["n_latent_forward"]) for p in problem_records) / max(1, n_p),
            "exact_stop_rate": sum(1 for d in deltas if d == 0) / max(1, n_p),
            "early_stop_rate": sum(1 for d in deltas if d < 0) / max(1, n_p),
            "late_stop_rate": sum(1 for d in deltas if d > 0) / max(1, n_p),
        },
        "by_chunk_type": by_type,
        "causal_surprisal": surprisal_report,
    }


# ---------------------------------------------------------------------------
# Diagnostic 5: Trajectory Drift (j=1..8) & Snap-to-Text Rollout Control
# ---------------------------------------------------------------------------

def compute_trajectory_drift_summary(
    problem_records: Sequence[Dict[str, object]],
    chunk_records: Sequence[Dict[str, object]],
    max_step_idx: int = 8,
    max_chunk_idx: int = 12,
) -> Dict[str, object]:
    """Aggregate step accuracy and L2/cosine drift by step index j=1..8 and chunk index k=1..12."""
    by_ex_step: Dict[Tuple[int, int], List[Dict[str, object]]] = defaultdict(list)
    by_chunk_k: Dict[int, List[Dict[str, object]]] = defaultdict(list)
    for c in chunk_records:
        by_ex_step[(int(c["ex_idx"]), int(c["step_idx"]))].append(c)
        by_chunk_k[int(c["chunk_idx"])].append(c)

    def _mean_or_none(vals: Sequence[Optional[float]]) -> Optional[float]:
        clean = [float(v) for v in vals if v is not None]
        return (sum(clean) / len(clean)) if clean else None

    step_rows: List[Dict[str, object]] = []
    for j in range(1, max_step_idx + 1):
        s_idx = j - 1
        with_j = [p for p in problem_records if len(p["fr_step_val_ok"]) >= j]
        n_j = len(with_j)
        if n_j == 0:
            continue

        all_ch_j: List[Dict[str, object]] = []
        clean_ch_j: List[Dict[str, object]] = []
        expr_ch_j: List[Dict[str, object]] = []
        res_ch_j: List[Dict[str, object]] = []
        for p in with_j:
            chs = by_ex_step.get((int(p["idx"]), s_idx), [])
            for c in chs:
                if c["fr_present"]:
                    all_ch_j.append(c)
                    if c["fr_prefix_clean"]:
                        clean_ch_j.append(c)
                    if c["chunk_type"] == "expr":
                        expr_ch_j.append(c)
                    elif c["chunk_type"] == "res":
                        res_ch_j.append(c)

        step_rows.append(
            {
                "step_index": j,
                "n_examples": n_j,
                "fr_step_exact_acc": sum(1 for p in with_j if p["fr_step_val_ok"][s_idx]) / n_j,
                "fr_step_full_acc": sum(1 for p in with_j if p["fr_step_full_ok"][s_idx]) / n_j,
                "fr_step_present_rate": sum(1 for p in with_j if p["fr_step_present"][s_idx]) / n_j,
                "tf_step_exact_acc": sum(1 for p in with_j if p["tf_step_val_ok"][s_idx]) / n_j,
                "tf_step_full_acc": sum(1 for p in with_j if p["tf_step_full_ok"][s_idx]) / n_j,
                "n_present_chunks": len(all_ch_j),
                "l2_fr_vs_gold": _mean_or_none([c["l2_fr_vs_gold"] for c in all_ch_j]),
                "cos_fr_vs_gold": _mean_or_none([c["cos_fr_vs_gold"] for c in all_ch_j]),
                "l2_tf_vs_gold": _mean_or_none([c["l2_tf_vs_gold"] for c in all_ch_j]),
                "cos_tf_vs_gold": _mean_or_none([c["cos_tf_vs_gold"] for c in all_ch_j]),
                "l2_fr_vs_tf": _mean_or_none([c["l2_fr_vs_tf"] for c in all_ch_j]),
                "cos_fr_vs_tf": _mean_or_none([c["cos_fr_vs_tf"] for c in all_ch_j]),
                "l2_fr_vs_gold_prefix_clean": _mean_or_none([c["l2_fr_vs_gold"] for c in clean_ch_j]),
                "cos_fr_vs_gold_prefix_clean": _mean_or_none([c["cos_fr_vs_gold"] for c in clean_ch_j]),
                "l2_fr_vs_gold_expr": _mean_or_none([c["l2_fr_vs_gold"] for c in expr_ch_j]),
                "l2_fr_vs_gold_res": _mean_or_none([c["l2_fr_vs_gold"] for c in res_ch_j]),
            }
        )

    chunk_rows: List[Dict[str, object]] = []
    for k in range(max_chunk_idx):
        chs = [c for c in by_chunk_k.get(k, []) if c["fr_present"]]
        if not chs:
            continue
        chunk_rows.append(
            {
                "chunk_index": k + 1,
                "n_present": len(chs),
                "fr_tok_acc": sum(1 for c in chs if c["fr_tok_exact"]) / len(chs),
                "tf_tok_acc": sum(1 for c in chs if c["tf_tok_exact"]) / len(chs),
                "l2_fr_vs_gold": _mean_or_none([c["l2_fr_vs_gold"] for c in chs]),
                "cos_fr_vs_gold": _mean_or_none([c["cos_fr_vs_gold"] for c in chs]),
                "l2_tf_vs_gold": _mean_or_none([c["l2_tf_vs_gold"] for c in chs]),
                "cos_tf_vs_gold": _mean_or_none([c["cos_tf_vs_gold"] for c in chs]),
            }
        )

    return {"by_step_index": step_rows, "by_chunk_index": chunk_rows}


@torch.no_grad()
def snap_to_text_latent_generate(
    model: CodecTargetCoLaR,
    questions: List[str],
    max_n_latent_forward: int = 64,
    max_new_tokens: int = 24,
    snap: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[List[str]]]:
    """Inference-only rollout matching CodecTargetCoLaR.latent_generate, optionally snapping z_hat -> text -> z_snap."""
    B = len(questions)
    device = next(model.llm.parameters()).device
    emb_layer = model.llm.get_input_embeddings()
    dtype = emb_layer.weight.dtype
    c_pad = model.codec_tokenizer.pad_token_id if model.codec_tokenizer.pad_token_id is not None else 0

    suffix = model.speed_template.format(model.R) + model.thinking_separator
    q_texts = [model.question_template.format(q) + suffix for q in questions]
    q_ids, q_mask = model._prepare_texts(q_texts, padding_side="left")
    q_pos = get_position_ids_from_attention_mask(q_mask)
    q_embeds = emb_layer(q_ids)

    was_use_cache = getattr(model.llm.config, "use_cache", False)
    model.llm.config.use_cache = True
    try:
        outputs = model.llm(
            inputs_embeds=q_embeds,
            attention_mask=q_mask,
            position_ids=q_pos,
            use_cache=True,
            output_hidden_states=True,
        )
        all_inputs_embeds = [q_embeds]
        all_z_latents: List[torch.Tensor] = []
        emitted_toks_per_step: List[List[int]] = [[] for _ in range(B)]
        all_attention_mask = q_mask
        current_pos = q_pos[:, -1:]
        past_key_values = outputs.past_key_values
        is_done = torch.zeros((B, 1), device=device, dtype=torch.bool)
        n_latent_forward = torch.zeros((B, 1), device=device, dtype=torch.long)

        for _ in range(max_n_latent_forward):
            h_last = outputs.hidden_states[-1][:, -1:, :].float()
            dist = model.latent_policy(h_last, temperature=1e-6)
            z_hat = dist.mean  # (B, 1, d_z)

            if snap:
                z_unstd = model.codec.unstandardize(z_hat.squeeze(1))
                decoded_ids, _ = model.codec.decode_chunk_ids_and_text(z_unstd, model.codec_tokenizer)
                re_tok_chunks: List[List[int]] = []
                for b in range(B):
                    txt_b = model.codec_tokenizer.decode(decoded_ids[b], skip_special_tokens=True)
                    re_ids = list(model.codec_tokenizer.encode(txt_b, add_special_tokens=False)) if txt_b else []
                    if not bool(is_done[b, 0].item()):
                        emitted_toks_per_step[b].extend(re_ids)
                    re_tok_chunks.append(re_ids)
                z_next = model.codec.encode_chunk_list_standardized(re_tok_chunks, pad_id=c_pad).unsqueeze(1).float()
            else:
                z_next = z_hat

            if model.residual_colar:
                lat_embed = (z_next * model.embeds_std).to(dtype)
            else:
                lat_embed = model.codec_in_proj(z_next.to(model.codec_in_proj.weight.dtype)).to(dtype)

            all_inputs_embeds.append(lat_embed)
            all_z_latents.append(z_next)
            not_done_long = (~is_done).long()
            all_attention_mask = torch.cat([all_attention_mask, not_done_long], dim=1)
            current_pos = current_pos + not_done_long
            n_latent_forward += not_done_long

            outputs = model.llm(
                inputs_embeds=lat_embed,
                attention_mask=all_attention_mask,
                position_ids=current_pos,
                past_key_values=past_key_values,
                use_cache=True,
                output_hidden_states=True,
            )
            past_key_values = outputs.past_key_values

            next_tok = outputs.logits[:, -1].argmax(dim=-1, keepdim=True)
            is_done = is_done | (next_tok == model.thinking_separator_id)
            if is_done.all():
                break

        sep_ids = torch.full((B, 1), model.thinking_separator_id, device=device, dtype=torch.long)
        sep_emb = emb_layer(sep_ids)
        raw_embeds = torch.cat(all_inputs_embeds, dim=1)
        H = raw_embeds.shape[-1]

        compact_rows, compact_masks = [], []
        for b in range(B):
            active = raw_embeds[b][all_attention_mask[b] == 1]
            compact_rows.append(torch.cat([active, sep_emb[b]], dim=0))
        max_compact_len = max(r.shape[0] for r in compact_rows)
        padded_rows = []
        for r in compact_rows:
            pad_n = max_compact_len - r.shape[0]
            if pad_n > 0:
                padded_rows.append(torch.cat([torch.zeros((pad_n, H), device=device, dtype=dtype), r], dim=0))
                compact_masks.append(
                    torch.cat(
                        [torch.zeros(pad_n, device=device, dtype=torch.long), torch.ones(r.shape[0], device=device, dtype=torch.long)],
                        dim=0,
                    )
                )
            else:
                padded_rows.append(r)
                compact_masks.append(torch.ones(r.shape[0], device=device, dtype=torch.long))
        full_embeds = torch.stack(padded_rows, dim=0)
        compact_mask = torch.stack(compact_masks, dim=0)

        pred_ids = model.llm.generate(
            inputs_embeds=full_embeds,
            attention_mask=compact_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=model.tokenizer.pad_token_id,
            eos_token_id=model.tokenizer.eos_token_id,
        )
        z_seq = (
            torch.cat(all_z_latents, dim=1)
            if all_z_latents
            else torch.zeros((B, 0, model.d_z), device=device, dtype=torch.float32)
        )
        emitted_texts_per_step = [
            model.codec_tokenizer.decode(tids, skip_special_tokens=True) for tids in emitted_toks_per_step
        ]
        return pred_ids, n_latent_forward, z_seq, emitted_texts_per_step
    finally:
        model.llm.config.use_cache = was_use_cache


@torch.no_grad()
def run_diag5_drift_and_snap(
    run_dir: Path,
    rb_eval: Dict[str, object],
    examples: Sequence[object],
    model_name: str,
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int = 32,
) -> Dict[str, object]:
    """Compute per-step drift j=1..8 and run inference-only Snap-to-Text rollout on Route B s0."""
    drift_summary = compute_trajectory_drift_summary(
        rb_eval["problem_records"], rb_eval["chunk_records"], max_step_idx=8, max_chunk_idx=12
    )

    model, codec, tok, ctok, cfg = load_codec_colar_model(run_dir, model_name, device, dtype)
    max_lat_fwd = int(cfg.get("max_n_latent_forward", 64))
    ds = CodecCoLaRDataset(examples)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_qsa)

    snap_raw_records: List[Dict[str, object]] = []
    snap_reenc_records: List[Dict[str, object]] = []
    t0 = time.perf_counter()
    idx_offset = 0

    for b_idx, batch in enumerate(loader, start=1):
        B = len(batch["question"])
        pred_ids, n_lat, z_seq, raw_texts_list = snap_to_text_latent_generate(
            model,
            questions=batch["question"],
            max_n_latent_forward=max_lat_fwd,
            max_new_tokens=24,
            snap=True,
        )
        pred_strs = model.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        n_lat_list = [int(x) for x in n_lat.squeeze(-1).cpu().tolist()]

        reenc_dec_strs = [""] * B
        if z_seq.shape[1] > 0:
            flat_z, counts = [], []
            for b, n_b in enumerate(n_lat_list):
                n_use = min(n_b, z_seq.shape[1])
                if n_use > 0:
                    flat_z.append(codec.unstandardize(z_seq[b, :n_use]))
                counts.append(n_use)
            if flat_z:
                ch, _ = codec.decode_chunk_ids_and_text(torch.cat(flat_z, dim=0), ctok)
                off = 0
                for b, cnt in enumerate(counts):
                    if cnt > 0:
                        reenc_dec_strs[b] = ctok.decode([tid for c in ch[off : off + cnt] for tid in c], skip_special_tokens=True)
                        off += cnt

        for b, ex in enumerate(batch["example"]):
            raw_trace_str = raw_texts_list[b]
            snap_raw_records.append(
                score_example_record(
                    idx=idx_offset + b,
                    pred_answer_str=pred_strs[b],
                    decoded_trace_str=raw_trace_str,
                    gold_steps=ex.steps,
                    gold_answer=ex.answer,
                    n_latent_forward=n_lat_list[b],
                )
            )
            snap_reenc_records.append(
                score_example_record(
                    idx=idx_offset + b,
                    pred_answer_str=pred_strs[b],
                    decoded_trace_str=reenc_dec_strs[b],
                    gold_steps=ex.steps,
                    gold_answer=ex.answer,
                    n_latent_forward=n_lat_list[b],
                )
            )
        idx_offset += B
        if b_idx == 1 or b_idx % 10 == 0 or b_idx == len(loader):
            print(f"  [Snap-to-Text] batch {b_idx}/{len(loader)} ({idx_offset}/{len(examples)}) | {time.perf_counter()-t0:.1f}s", flush=True)

    _free_model(model, codec)

    std_agg = aggregate_records(rb_eval["problem_records"], max_step_idx=8)
    snap_raw_agg = aggregate_records(snap_raw_records, max_step_idx=8)
    snap_reenc_agg = aggregate_records(snap_reenc_records, max_step_idx=8)

    std_fr_step = float(std_agg["overall"]["fr_step_exact_accuracy"])
    tf_step = float(std_agg["overall"]["tf_step_exact_accuracy"])
    snap_fr_step = float(snap_raw_agg["overall"]["fr_step_exact_accuracy"])
    gap = tf_step - std_fr_step
    recovery = ((snap_fr_step - std_fr_step) / gap) if abs(gap) > 1e-9 else 0.0

    std_errs = Counter(str(r["fr_error_type"]) for r in rb_eval["problem_records"])
    snap_errs = Counter(str(r["fr_error_type"]) for r in snap_raw_records)

    return {
        "trajectory_drift": drift_summary,
        "snap_to_text_control": {
            "standard_fr": {
                **std_agg["overall"],
                "mean_n_latent_forward": sum(int(r["n_latent_forward"]) for r in rb_eval["problem_records"]) / len(examples),
                "error_type_counts": dict(std_errs),
            },
            "snap_to_text_raw": {
                **snap_raw_agg["overall"],
                "mean_n_latent_forward": sum(int(r["n_latent_forward"]) for r in snap_raw_records) / len(examples),
                "error_type_counts": dict(snap_errs),
                "by_step_index": snap_raw_agg["by_step_index"],
            },
            "snap_to_text_reencoded": {
                **snap_reenc_agg["overall"],
                "mean_n_latent_forward": sum(int(r["n_latent_forward"]) for r in snap_reenc_records) / len(examples),
            },
            "deltas": {
                "e2e_delta": float(snap_raw_agg["overall"]["e2e_answer_accuracy"]) - float(std_agg["overall"]["e2e_answer_accuracy"]),
                "fr_step_delta": snap_fr_step - std_fr_step,
                "tf_to_fr_gap": gap,
                "tf_to_fr_gap_recovery_fraction": recovery,
                "prob_all_steps_delta": float(snap_raw_agg["overall"]["prob_all_steps"]) - float(std_agg["overall"]["prob_all_steps"]),
            },
            "wall_clock_sec": time.perf_counter() - t0,
        },
    }


# ---------------------------------------------------------------------------
# Diagnostic 6: 3-Seed Error Overlap (m3_route_b_10ep_s0..s2)
# ---------------------------------------------------------------------------

def compute_three_seed_overlap(
    seed_records: Dict[str, Sequence[Dict[str, object]]],
    max_expr_lens: Sequence[int],
) -> Dict[str, object]:
    """Compute pairwise and 3-way test problem error overlap across s0, s1, s2."""
    seeds = sorted(seed_records.keys())
    assert len(seeds) == 3, f"Expected 3 seeds, got {seeds}"
    n = len(seed_records[seeds[0]])
    for s in seeds:
        assert len(seed_records[s]) == n

    correct_vecs = {s: [bool(r["e2e_answer_correct"]) for r in seed_records[s]] for s in seeds}
    per_seed_acc = {s: sum(correct_vecs[s]) / max(1, n) for s in seeds}

    pairwise: Dict[str, Dict[str, float]] = {}
    for i in range(3):
        for j in range(i + 1, 3):
            sa, sb = seeds[i], seeds[j]
            va, vb = correct_vecs[sa], correct_vecs[sb]
            both_wrong = sum(1 for a, b in zip(va, vb) if (not a and not b))
            both_right = sum(1 for a, b in zip(va, vb) if (a and b))
            only_a_wrong = sum(1 for a, b in zip(va, vb) if (not a and b))
            only_b_wrong = sum(1 for a, b in zip(va, vb) if (a and not b))
            err_union = both_wrong + only_a_wrong + only_b_wrong
            jaccard_err = both_wrong / err_union if err_union > 0 else 0.0
            p_agree = (both_wrong + both_right) / max(1, n)
            pa_c = sum(va) / max(1, n)
            pb_c = sum(vb) / max(1, n)
            p_exp = pa_c * pb_c + (1 - pa_c) * (1 - pb_c)
            kappa = (p_agree - p_exp) / (1 - p_exp) if (1 - p_exp) > 1e-12 else 1.0
            pairwise[f"{sa}_vs_{sb}"] = {
                "both_wrong": both_wrong,
                "both_right": both_right,
                "only_a_wrong": only_a_wrong,
                "only_b_wrong": only_b_wrong,
                "error_jaccard": jaccard_err,
                "p_b_wrong_given_a_wrong": both_wrong / max(1, both_wrong + only_a_wrong),
                "p_a_wrong_given_b_wrong": both_wrong / max(1, both_wrong + only_b_wrong),
                "agreement": p_agree,
                "cohens_kappa": kappa,
            }

    hit_counts = [sum(1 for s in seeds if correct_vecs[s][idx]) for idx in range(n)]
    hist = Counter(hit_counts)
    oracle_acc = sum(1 for h in hit_counts if h >= 1) / max(1, n)
    majority_acc = sum(1 for h in hit_counts if h >= 2) / max(1, n)
    all_3_correct = hist.get(3, 0)
    all_3_wrong = hist.get(0, 0)

    # Stratify 0/3 (systematic failures) vs 3/3 by max_expr_len and #L_gold
    by_max_expr: Dict[str, Dict[str, object]] = {}
    for name, cond in [
        ("L_le_5", lambda l: l <= 5),
        ("L_6_to_7", lambda l: 6 <= l <= 7),
        ("L_ge_8", lambda l: l >= 8),
    ]:
        idxs = [i for i, l in enumerate(max_expr_lens) if cond(l)]
        sub_h = Counter(hit_counts[i] for i in idxs)
        cnt = max(1, len(idxs))
        by_max_expr[name] = {
            "n": len(idxs),
            "all_3_correct_rate": sub_h.get(3, 0) / cnt,
            "mixed_1_or_2_rate": (sub_h.get(1, 0) + sub_h.get(2, 0)) / cnt,
            "all_3_wrong_rate": sub_h.get(0, 0) / cnt,
        }

    return {
        "n_problems": n,
        "seeds": seeds,
        "per_seed_e2e_acc": per_seed_acc,
        "pairwise": pairwise,
        "three_way_correct_counts": {str(k): int(hist.get(k, 0)) for k in (3, 2, 1, 0)},
        "three_way_correct_fractions": {str(k): hist.get(k, 0) / max(1, n) for k in (3, 2, 1, 0)},
        "all_3_correct_count": int(all_3_correct),
        "all_3_wrong_count": int(all_3_wrong),
        "oracle_union_e2e_acc": oracle_acc,
        "majority_vote_e2e_acc": majority_acc,
        "by_max_expr_len": by_max_expr,
    }


# ---------------------------------------------------------------------------
# Human-Readable Report Formatting
# ---------------------------------------------------------------------------

def format_pre_arch_report(report: Dict[str, object]) -> str:
    lines: List[str] = [
        "==============================================================================",
        " Pre-Architecture Mechanistic Diagnostic Suite (Zero-Training)",
        "==============================================================================",
    ]

    if "diag1_r12_taxonomy_and_l1_4" in report:
        d1 = report["diag1_r12_taxonomy_and_l1_4"]
        lines.append("\n[DIAG 1] R=12 Semantic Error Taxonomy & L=1..4 (n=84) Anomaly Audit")
        for label, key in [
            ("TF R=12 Expr Mismatches", "tf_expr_taxonomy"),
            ("FR-Prefix-Clean R=12 Expr Mismatches", "fr_prefix_clean_expr_taxonomy"),
            ("FR-Present R=12 Expr Mismatches", "fr_present_expr_taxonomy"),
        ]:
            t = d1[key]
            c = t["counts"]
            f = t["fractions"]
            lines.append(
                f"  {label} (n={t['n_mismatches']}): "
                f"(a) Benign={c['a_benign_commutative_or_valid_alt']} ({f['a_benign_commutative_or_valid_alt']*100:.2f}%), "
                f"(b) WrongOpnd={c['b_wrong_operand']} ({f['b_wrong_operand']*100:.2f}%), "
                f"(c) WrongOp={c['c_wrong_operator']} ({f['c_wrong_operator']*100:.2f}%), "
                f"(d) Malformed={c['d_malformed_or_truncated_or_interstitial']} ({f['d_malformed_or_truncated_or_interstitial']*100:.2f}%)"
            )
            lines.append(f"    sub_reasons={t['sub_reason_counts']}")
        a = d1["l1_4_anomaly_audit"]
        lines.append(
            f"  L=1..4 Expr Slice (n={a['n']}): lengths={a['by_token_len']} | "
            f"sub_chunk=0: {a['sub_chunk_0_count']}, sub_chunk>0 (tail of >12-tok expr): {a['sub_chunk_gt0_count']} | "
            f"TF={a['tf_tok_exact_count']}/{a['n']} ({a['tf_tok_exact_acc']*100:.2f}%)"
        )
        lines.append("  20 Concrete L=1..4 Examples:")
        for i, ex in enumerate(a["concrete_examples_20"], start=1):
            lines.append(
                f"    #{i:02d} ex={ex['ex_idx']} step={ex['step_idx']} sub={ex['sub_chunk_idx']}/{ex['n_sub_chunks']} L={ex['L']} | "
                f"full={ex['full_gold_step']!r} | gold={ex['gold_text']!r} | ceil={ex['ceil_text']!r} | "
                f"tf={ex['tf_text']!r} ({ex['tf_tax_sub']}) | fr={ex['fr_text']!r} ({ex['fr_tax_sub']})"
            )

    if "diag2_counterfactual_m1_r1_vs_route_b" in report:
        d2 = report["diag2_counterfactual_m1_r1_vs_route_b"]
        lines.append("\n[DIAG 2] Counterfactual M1 (R=1) vs Route B (12/4) by Max Expr Chunk Length")
        for stratum in ("all", "L_le_5", "L_6_to_7", "L_ge_8"):
            rb = d2["route_b_by_max_expr_len"][stratum]
            m1 = d2["m1_r1_by_max_expr_len"][stratum]
            if rb["n"] == 0:
                continue
            lines.append(
                f"  {stratum:8s} (n={rb['n']:4d}): "
                f"RouteB E2E={rb['e2e_answer_accuracy']*100:5.2f}% FR-Step={rb['fr_step_exact_accuracy']*100:5.2f}% TF-Step={rb.get('tf_step_exact_accuracy', 0)*100:5.2f}% (#L={rb['mean_n_latent_forward']:.2f}) | "
                f"M1-R1 E2E={m1['e2e_answer_accuracy']*100:5.2f}% FR-Step={m1['fr_step_exact_accuracy']*100:5.2f}% TF-Step={m1.get('tf_step_exact_accuracy', 0)*100:5.2f}% (#L={m1['mean_n_latent_forward']:.2f})"
            )

    if "diag3_boundary_rule_simulation" in report:
        d3 = report["diag3_boundary_rule_simulation"]
        cal = d3["calibration_on_gsm8k_aug_val"]
        lines.append(
            f"\n[DIAG 3] Boundary-Rule Simulation (Val target #L={cal['target_mean_num_latents_12_4']:.2f} | "
            f"tau_2_6={cal['tau_surprisal_2_6']:.3f}, tau_2_8={cal['tau_surprisal_2_8']:.3f}, "
            f"tau_hnet_after={cal['tau_hnet_after_t_2_8']:.4f}, tau_hnet_before={cal['tau_hnet_before_t_2_8']:.4f})"
        )
        for ds_name, key in [("GSM8K-Aug Test", "gsm8k_aug_test"), ("GSM8K-Aug-NL Test", "gsm8k_aug_nl_test")]:
            lines.append(f"  [{ds_name}]")
            for rname, m in d3[key].items():
                vr = m.get("surprisal_var_reduction_vs_12_4")
                qr = m.get("surprisal_q4_mean_reduction_vs_12_4")
                vr_s = f"{vr*100:+.1f}%" if vr is not None else "ref"
                qr_s = f"{qr*100:+.1f}%" if qr is not None else "ref"
                lines.append(
                    f"    {rname:32s}: #L={m['mean_num_latents']:5.2f} len={m['mean_chunk_len']:4.2f}±{m['std_chunk_len']:4.2f} | "
                    f"surp_var={m['surprisal_variance']:6.2f} ({vr_s}) Q4={m['surprisal_q4_mean']:5.2f} ({qr_s}) max={m['surprisal_max']:5.2f} | "
                    f"eqF1={m['eq_boundary_align']['f1']:.3f} stepF1={m['step_boundary_align']['f1']:.3f} "
                    f"clauseF1={m['clause_boundary_align']['f1']:.3f} stepCross={m['step_crossing_rate']*100:4.1f}%"
                )

    if "diag4_prosqa_route_b_breakdown" in report:
        d4 = report["diag4_prosqa_route_b_breakdown"]
        ov = d4["overall"]
        lines.append(
            f"\n[DIAG 4] ProsQA Route B (s0, n={ov['n_problems']}): E2E={ov['e2e_answer_accuracy']*100:.2f}% | "
            f"TF={ov['tf_step_exact_accuracy']*100:.2f}% | FR={ov['fr_step_exact_accuracy']*100:.2f}% | "
            f"#L_gold={ov['mean_n_gold_latents']:.2f} vs #L_pred={ov['mean_n_pred_latents']:.2f} "
            f"(exact={ov['exact_stop_rate']*100:.1f}%, early={ov['early_stop_rate']*100:.1f}%, late={ov['late_stop_rate']*100:.1f}%)"
        )
        for ctype, blk in d4["by_chunk_type"].items():
            o = blk["overall"]
            lines.append(
                f"  [{ctype.upper()}] n={o['n']} | Ceil={o['ceiling_tok_acc']*100:.2f}% | "
                f"TF(tok/val)={o['tf_tok_acc']*100:.2f}%/{o['tf_val_acc']*100:.2f}% | "
                f"FR-pres={(o['fr_present_tok_acc'] or 0)*100:.2f}% | FR-clean={(o['fr_prefix_clean_tok_acc'] or 0)*100:.2f}%"
            )
            for lk, b in blk["by_length"].items():
                lines.append(
                    f"    L={lk:>2s}: n={b['n']:4d} | Ceil={b['ceiling_tok_acc']*100:5.2f}% | "
                    f"TF={b['tf_tok_acc']*100:5.2f}% | FR-pres={(b['fr_present_tok_acc'] or 0)*100:5.2f}% | FR-clean={(b['fr_prefix_clean_tok_acc'] or 0)*100:5.2f}%"
                )
        for mkey, subdict in d4.get("causal_surprisal", {}).items():
            lines.append(f"  [{mkey}]")
            for sk, st in subdict.items():
                if not st or st.get("n", 0) == 0:
                    continue
                qs = ", ".join(f"Q{q['quartile']}:{q['fail_rate']*100:.1f}%" for q in st.get("quartiles", []))
                r_s = f"{st['pearson_r']:+.4f}" if st.get("pearson_r") is not None else "None"
                auc_s = f"{st['auroc']:.4f}" if st.get("auroc") is not None else "None"
                lines.append(f"    {sk:6s}: n={st['n']:4d} fail={st['n_fail']:4d} | r={r_s} AUC={auc_s} | {qs}")

    if "diag5_trajectory_drift_and_snap_control" in report:
        d5 = report["diag5_trajectory_drift_and_snap_control"]
        lines.append("\n[DIAG 5] Trajectory Drift (j=1..8) & Snap-to-Text Rollout Control (s0, n=1,319)")
        for row in d5["trajectory_drift"]["by_step_index"]:
            l2_fg = f"{row['l2_fr_vs_gold']:.2f}" if row["l2_fr_vs_gold"] is not None else "None"
            cos_fg = f"{row['cos_fr_vs_gold']:.3f}" if row["cos_fr_vs_gold"] is not None else "None"
            l2_tg = f"{row['l2_tf_vs_gold']:.2f}" if row["l2_tf_vs_gold"] is not None else "None"
            l2_clean = f"{row['l2_fr_vs_gold_prefix_clean']:.2f}" if row["l2_fr_vs_gold_prefix_clean"] is not None else "None"
            lines.append(
                f"  j={row['step_index']} (n={row['n_examples']:4d}): TF-Step={row['tf_step_exact_acc']*100:5.2f}% | "
                f"FR-Step={row['fr_step_exact_acc']*100:5.2f}% | L2(FR,gold)={l2_fg} (clean={l2_clean}) | "
                f"cos(FR,gold)={cos_fg} | L2(TF,gold)={l2_tg}"
            )
        sc = d5["snap_to_text_control"]
        st_f = sc["standard_fr"]
        sn_f = sc["snap_to_text_raw"]
        dl = sc["deltas"]
        lines.append(
            f"  Standard FR: E2E={st_f['e2e_answer_accuracy']*100:.2f}% | FR-Step={st_f['fr_step_exact_accuracy']*100:.2f}% | "
            f"ProbAllSteps={st_f['prob_all_steps']*100:.2f}% | #L={st_f['mean_n_latent_forward']:.2f}"
        )
        lines.append(
            f"  Snap-to-Text: E2E={sn_f['e2e_answer_accuracy']*100:.2f}% ({dl['e2e_delta']*100:+.2f} pp) | "
            f"FR-Step={sn_f['fr_step_exact_accuracy']*100:.2f}% ({dl['fr_step_delta']*100:+.2f} pp, "
            f"TF->FR gap recovery={dl['tf_to_fr_gap_recovery_fraction']*100:.1f}%) | "
            f"ProbAllSteps={sn_f['prob_all_steps']*100:.2f}% | #L={sn_f['mean_n_latent_forward']:.2f}"
        )

    if "diag6_three_seed_error_overlap" in report:
        d6 = report["diag6_three_seed_error_overlap"]
        lines.append("\n[DIAG 6] 3-Seed Error Overlap (m3_route_b_10ep_s0..s2, n=1,319)")
        lines.append(
            "  Per-seed E2E: " + ", ".join(f"{k}={v*100:.2f}%" for k, v in d6["per_seed_e2e_acc"].items())
        )
        h = d6["three_way_correct_counts"]
        hf = d6["three_way_correct_fractions"]
        lines.append(
            f"  3-Way Correctness: 3/3={h['3']} ({hf['3']*100:.2f}%), 2/3={h['2']} ({hf['2']*100:.2f}%), "
            f"1/3={h['1']} ({hf['1']*100:.2f}%), 0/3 (all wrong)={h['0']} ({hf['0']*100:.2f}%)"
        )
        lines.append(
            f"  Oracle (>=1/3)={d6['oracle_union_e2e_acc']*100:.2f}% | Majority (>=2/3)={d6['majority_vote_e2e_acc']*100:.2f}%"
        )
        for pk, pv in d6["pairwise"].items():
            lines.append(
                f"  {pk}: both_wrong={pv['both_wrong']}, only_a={pv['only_a_wrong']}, only_b={pv['only_b_wrong']}, "
                f"err_Jaccard={pv['error_jaccard']:.3f}, kappa={pv['cohens_kappa']:.3f}"
            )

    return "\n".join(lines)


def parse_args():
    p = argparse.ArgumentParser(description="Pre-Architecture Zero-Training Diagnostic Suite")
    p.add_argument("--model-name", default=DEFAULT_MODEL)
    p.add_argument("--rb-s0-dir", default="outputs/m3_route_b_10ep_s0")
    p.add_argument("--rb-s1-dir", default="outputs/m3_route_b_10ep_s1")
    p.add_argument("--rb-s2-dir", default="outputs/m3_route_b_10ep_s2")
    p.add_argument("--m1-r1-dir", default="outputs/local_colar_gen_r1_s0")
    p.add_argument("--prosqa-rb-dir", default="outputs/m3_prosqa_rb_gen_15ep_s0")
    p.add_argument("--prosqa-test", default="data/prosqa/prosqa_test.json")
    p.add_argument("--gatekeeper-json", default="outputs/m3_route_b_10ep_s0_gatekeeper_diag.json")
    p.add_argument("--gsm8k-nl-path", default=None)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--dtype", choices=["auto", "fp32", "bf16", "fp16"], default="auto")
    p.add_argument("--max-examples", type=int, default=None)
    p.add_argument("--diagnostics", nargs="+", type=int, default=[1, 2, 3, 4, 5, 6])
    p.add_argument("--out-json", default="outputs/pre_arch_diagnostics.json")
    p.add_argument("--out-txt", default="outputs/pre_arch_diagnostics.txt")
    return p.parse_args()


def main():
    args = parse_args()
    t_all = time.perf_counter()
    device, dtype, dtype_str = _resolve_device_and_dtype(args.device, args.dtype)
    diags = set(args.diagnostics)

    print(f"[pre-arch-diag] device={device}, dtype={dtype_str}, diagnostics={sorted(diags)}", flush=True)
    report: Dict[str, object] = {
        "meta": {
            "model_name": args.model_name,
            "device": str(device),
            "dtype": dtype_str,
            "diagnostics": sorted(diags),
        }
    }

    gsm_splits = load_gsm8k_aug_splits(mode="cot", seed=0)
    gsm_val = list(gsm_splits["validation"])
    gsm_test = list(gsm_splits["test"])
    if args.max_examples is not None:
        gsm_val = gsm_val[: min(len(gsm_val), args.max_examples)]
        gsm_test = gsm_test[: args.max_examples]

    rb_s0_eval: Optional[Dict[str, object]] = None
    if diags & {1, 2, 5, 6}:
        print("\n=== Running Route B s0 detailed evaluation (shared by Diags 1, 2, 5, 6) ===", flush=True)
        need_lat = bool(diags & {1, 5})
        rb_s0_eval = evaluate_route_b_detailed(
            Path(args.rb_s0_dir),
            gsm_test,
            model_name=args.model_name,
            device=device,
            dtype=dtype,
            batch_size=args.batch_size,
            dataset="gsm8k",
            collect_latents_and_chunks=need_lat,
            compute_surprisal=bool(1 in diags),
        )

    if 1 in diags:
        print("\n=== Diagnostic 1: R=12 Taxonomy & L=1..4 Audit ===", flush=True)
        assert rb_s0_eval is not None
        report["diag1_r12_taxonomy_and_l1_4"] = run_diag1_from_records(
            rb_s0_eval, gsm_test, gatekeeper_json_path=Path(args.gatekeeper_json)
        )

    if 2 in diags:
        print("\n=== Diagnostic 2: Counterfactual M1 (R=1) vs Route B (12/4) ===", flush=True)
        assert rb_s0_eval is not None
        report["diag2_counterfactual_m1_r1_vs_route_b"] = run_diag2_m1_vs_route_b(
            Path(args.m1_r1_dir),
            rb_s0_eval["problem_records"],
            gsm_test,
            model_name=args.model_name,
            device=device,
            dtype=dtype,
            batch_size=args.batch_size,
        )

    if 3 in diags:
        print("\n=== Diagnostic 3: Boundary-Rule Simulation (GSM8K-Aug & GSM8K-Aug-NL) ===", flush=True)
        nl_test = _load_gsm8k_nl_examples(split="test", local_path=args.gsm8k_nl_path)
        if args.max_examples is not None:
            nl_test = nl_test[: args.max_examples]
        report["diag3_boundary_rule_simulation"] = run_diag3_boundary_simulation(
            model_name=args.model_name,
            device=device,
            dtype=dtype,
            val_aug=gsm_val,
            test_aug=gsm_test,
            test_nl=nl_test,
            batch_size=args.batch_size,
        )

    if 4 in diags:
        print("\n=== Diagnostic 4: ProsQA Route B Chunk-Level Breakdown (s0) ===", flush=True)
        prosqa_test = load_prosqa_split("test", local_path=args.prosqa_test)
        if args.max_examples is not None:
            prosqa_test = prosqa_test[: args.max_examples]
        pq_eval = evaluate_route_b_detailed(
            Path(args.prosqa_rb_dir),
            prosqa_test,
            model_name=args.model_name,
            device=device,
            dtype=dtype,
            batch_size=min(args.batch_size, 16),
            dataset="prosqa",
            collect_latents_and_chunks=True,
            compute_surprisal=True,
        )
        report["diag4_prosqa_route_b_breakdown"] = summarize_chunk_level_breakdown(
            pq_eval["chunk_records"], pq_eval["problem_records"]
        )

    if 5 in diags:
        print("\n=== Diagnostic 5: Per-Step Trajectory Drift & Snap-to-Text Rollout ===", flush=True)
        assert rb_s0_eval is not None
        report["diag5_trajectory_drift_and_snap_control"] = run_diag5_drift_and_snap(
            Path(args.rb_s0_dir),
            rb_s0_eval,
            gsm_test,
            model_name=args.model_name,
            device=device,
            dtype=dtype,
            batch_size=args.batch_size,
        )

    if 6 in diags:
        print("\n=== Diagnostic 6: 3-Seed Error Overlap (s0..s2) ===", flush=True)
        assert rb_s0_eval is not None
        rb_s1_eval = evaluate_route_b_detailed(
            Path(args.rb_s1_dir),
            gsm_test,
            model_name=args.model_name,
            device=device,
            dtype=dtype,
            batch_size=args.batch_size,
            dataset="gsm8k",
            collect_latents_and_chunks=False,
            compute_surprisal=False,
        )
        rb_s2_eval = evaluate_route_b_detailed(
            Path(args.rb_s2_dir),
            gsm_test,
            model_name=args.model_name,
            device=device,
            dtype=dtype,
            batch_size=args.batch_size,
            dataset="gsm8k",
            collect_latents_and_chunks=False,
            compute_surprisal=False,
        )
        max_expr_lens = [int(r["max_expr_chunk_len"]) for r in rb_s0_eval["problem_records"]]
        report["diag6_three_seed_error_overlap"] = compute_three_seed_overlap(
            {
                "s0": rb_s0_eval["problem_records"],
                "s1": rb_s1_eval["problem_records"],
                "s2": rb_s2_eval["problem_records"],
            },
            max_expr_lens=max_expr_lens,
        )

    report["meta"]["total_wall_clock_sec"] = time.perf_counter() - t_all
    txt = format_pre_arch_report(report)
    _atomic_write_text(Path(args.out_json), json.dumps(report, indent=2))
    _atomic_write_text(Path(args.out_txt), txt + "\n")
    print("\n" + txt, flush=True)
    print(f"\nSaved -> {args.out_json} & {args.out_txt} ({report['meta']['total_wall_clock_sec']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
