#!/usr/bin/env python3
"""Standalone, read-only 1-seed (s0) Causal Structure & Counterfactual Audit engine.

Adapts Li et al. (ICML 2026, arXiv:2602.08783v3) RQ1, RQ2, Early-Stop S(k)/Acc(k),
and RQ3 superposition analyses, plus on-manifold semantic do-interventions (Idea 2),
to our trained Llama-3.2-1B-Instruct checkpoints on AIDA.

Strictly read-only on dlm/, existing checkpoints, results_log.md, and outputs/*.{json,txt}.
Writes all artifacts exclusively under --out-dir (default: outputs/causal_audit).
"""
from __future__ import annotations

import argparse
import ast
import gc
import json
import math
import os
import re
import socket
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from dlm.data.chunking import build_codec_chunks
from dlm.data.gsm8k_aug import load_gsm8k_aug_splits
from dlm.data.prosqa import load_prosqa_split
from dlm.eval.gsm8k_metrics import (
    extract_final_answer,
    extract_steps,
    nums_equal,
    parse_number,
    safe_eval_expr,
    score_prediction,
)

DEFAULT_MODEL = "/mnt/beegfs/bulk/mirror/jsz45/colar/models/llms/Llama-3.2-1B-Instruct"
DEFAULT_OUT_DIR = "outputs/causal_audit"
DEFAULT_COLAR_CA_PROBE = "outputs/phase2_probes_v2/probe_ca_b12_4.pt"

# Exact s0 checkpoint specs verified from disk on AIDA.
MODEL_REGISTRY: Dict[str, Dict[str, Any]] = {
    "gsm8k_route_b": {
        "family": "route_b",
        "dataset": "gsm8k",
        "run_dir": "outputs/m3_route_b_10ep_s0",
        "ckpt_file": "colar_codec_gen_final.pt",
        "expected_acc": 0.4184988627748294,
        "alt_expected_acc": 0.4177407126611069,  # cot_verified_flagged_split.json A100 BF16
        "probe_ckpt": None,
        "max_new_tokens": 24,
        "max_k_cap": 12,
    },
    "gsm8k_cot": {
        "family": "cot_sft",
        "dataset": "gsm8k",
        "run_dir": "outputs/m3_cot_10ep_s0",
        "ckpt_file": "ckpt_final",
        "expected_acc": 0.5633055344958302,  # A100 BF16 in cot_verified_flagged_split.json
        "alt_expected_acc": 0.5686125852918877,
        "probe_ckpt": None,
        "max_new_tokens": 160,
        "max_k_cap": 12,
    },
    "gsm8k_codi": {
        "family": "codi",
        "dataset": "gsm8k",
        "run_dir": "outputs/m3_gsm8k_codi_faithful_k6_10ep_v2_s0",
        "ckpt_file": "codi_final.pt",
        "expected_acc": None,
        "alt_expected_acc": None,
        "probe_ckpt": None,
        "max_new_tokens": 24,
        "max_k_cap": 6,
    },
    "gsm8k_colar_ca": {
        "family": "colar",
        "dataset": "gsm8k",
        "run_dir": "outputs/m3_colar_ca_b12_4_10ep_s0",
        "ckpt_file": "colar_final.pt",
        "expected_acc": 0.4025777103866566,
        "alt_expected_acc": None,
        "probe_ckpt": DEFAULT_COLAR_CA_PROBE,
        "max_new_tokens": 24,
        "max_k_cap": 12,
    },
    "gsm8k_colar_c5": {
        "family": "colar",
        "dataset": "gsm8k",
        "run_dir": "outputs/m3_colar7_10ep_s0",
        "ckpt_file": "colar_final.pt",
        "expected_acc": 0.34268385140257773,
        "alt_expected_acc": None,
        "probe_ckpt": None,
        "max_new_tokens": 24,
        "max_k_cap": 12,
    },
    "prosqa_route_b": {
        "family": "route_b",
        "dataset": "prosqa",
        "run_dir": "outputs/m3_prosqa_rb_gen_15ep_s0",
        "ckpt_file": "colar_codec_gen_final.pt",
        "expected_acc": 0.97,
        "alt_expected_acc": None,
        "probe_ckpt": None,
        "max_new_tokens": 24,
        "max_k_cap": 12,
    },
    "prosqa_codi": {
        "family": "codi",
        "dataset": "prosqa",
        "run_dir": "outputs/m3_prosqa_codi_faithful_k6_15ep_s0",
        "ckpt_file": "codi_final.pt",
        "expected_acc": None,
        "alt_expected_acc": None,
        "probe_ckpt": None,
        "max_new_tokens": 24,
        "max_k_cap": 6,
    },
    "prosqa_colar_ca": {
        "family": "colar",
        "dataset": "prosqa",
        "run_dir": "outputs/m3_prosqa_colar_ca_b12_4_15ep_s0",
        "ckpt_file": "colar_final.pt",
        "expected_acc": 0.948,
        "alt_expected_acc": None,
        "probe_ckpt": None,
        "max_new_tokens": 24,
        "max_k_cap": 12,
    },
}

_STEP_SPAN_RE = re.compile(r"(?:<<|«)[^<>«»]+(?:>>|»)")
_NUM_TOKEN_RE = re.compile(r"(?<![\d.])(\d[\d,]*(?:\.\d+)?)(?![\d.])")
_OP_RE = re.compile(r"\d\s*[-+*/]\s*\d")
_PROSQA_ANS_RE = re.compile(r"^(\S+)\s+(is\s+(?:an?|the)\s+)(\S+)$", re.I)


# ---------------------------------------------------------------------------
# Pure math & parsing helpers (torch-free friendly for unit testing)
# ---------------------------------------------------------------------------


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text)
    tmp.replace(path)


def write_jsonl(path: Path, records: Iterable[Mapping[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    n = 0
    with tmp.open("w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
            n += 1
    tmp.replace(path)
    return n


def append_jsonl_flush(handle, rec: Mapping[str, Any]) -> None:
    handle.write(json.dumps(rec) + "\n")
    handle.flush()


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                rows.append(json.loads(ln))
    return rows


def forward_kl_from_logits_fp32(
    base_logits: torch.Tensor,
    do_logits: torch.Tensor,
    eps: float = 0.0,
) -> torch.Tensor:
    """Compute forward KL(p_base || p_do) in float32 over last dimension.

    Exact Li et al. Eq. (9)/(13) direction: base distribution weights log(p_base / p_do).
    Returns tensor of shape `base_logits.shape[:-1]`.
    """
    b = base_logits.float()
    d = do_logits.float()
    logp_base = F.log_softmax(b, dim=-1)
    logp_do = F.log_softmax(d, dim=-1)
    p_base = logp_base.exp()
    if eps > 0.0:
        p_base = (p_base + eps) / (1.0 + eps * p_base.shape[-1])
        logp_base = p_base.log()
        p_do = (logp_do.exp() + eps) / (1.0 + eps * logp_do.shape[-1])
        logp_do = p_do.log()
    kl = (p_base * (logp_base - logp_do)).sum(dim=-1)
    return kl.clamp(min=0.0)


def entropy_from_logits_fp32(logits: torch.Tensor) -> torch.Tensor:
    """Shannon entropy (nats) in float32 over last dimension."""
    logp = F.log_softmax(logits.float(), dim=-1)
    p = logp.exp()
    return -(p * logp).sum(dim=-1).clamp(max=math.log(max(2, logits.shape[-1])))


def superposition_strength(p_a: float, p_b: float) -> float:
    """Li et al. RQ3 superposition strength SS(t) = min(p_A, p_B) in [0, 0.5] for p_A + p_B = 1."""
    return float(min(max(0.0, p_a), max(0.0, p_b)))


def softmax_pair_fp64(score_a: float, score_b: float) -> Tuple[float, float]:
    m = max(score_a, score_b)
    ea = math.exp(score_a - m)
    eb = math.exp(score_b - m)
    denom = ea + eb
    return (ea / denom, eb / denom) if denom > 0.0 else (0.5, 0.5)


def compute_rq2_structure_metrics(
    w_mat: np.ndarray,
    k_local: int = 1,
    early_m: int = 2,
    late_m: int = 5,
    alpha_frac: float = 0.1,
) -> Dict[str, Any]:
    """Compute RQ2 causal graph structure metrics on an upper-triangular (L, L) matrix W_{t,s} (0-indexed).

    Only strict forward edges (t < s, i.e. 1-indexed 1 <= t < s <= L) contribute.
    Definitions (Li et al. ICML 2026):
      - Locality(k): sum_{0 < s-t <= k} W_{t,s} / sum_{t < s} W_{t,s}
      - Span:        sum_{t < s} (s - t) * W_{t,s} / sum_{t < s} W_{t,s}
      - EarlyOut(m): sum_{t_1 <= m, s_1 > t_1} W_{t,s} / sum_{t < s} W_{t,s}  (1-indexed t_1)
      - LateIn(m):   sum_{s_1 >= m, t_1 < s_1} W_{t,s} / sum_{t < s} W_{t,s}  (1-indexed s_1)
      - Principal graph: keep edges with W_{t,s} >= alpha_frac * max(W) plus top-1 outgoing edge per node.
    """
    arr = np.asarray(w_mat, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"Expected square W matrix, got shape {arr.shape}")
    L = arr.shape[0]
    mask = np.triu(np.ones((L, L), dtype=bool), k=1)
    w_pos = np.where(mask & np.isfinite(arr) & (arr > 0.0), arr, 0.0)
    total = float(w_pos.sum())
    if total <= 0.0:
        return {
            "L": int(L),
            "total_weight": 0.0,
            "locality_k1": float("nan"),
            "span": float("nan"),
            "early_out_m2": float("nan"),
            "late_in_m5": float("nan"),
            "max_weight": 0.0,
            "threshold_alpha": 0.0,
            "principal_edges": [],
        }

    t_idx, s_idx = np.meshgrid(np.arange(L), np.arange(L), indexing="ij")
    dist = s_idx - t_idx
    loc_sum = float(w_pos[mask & (dist <= k_local)].sum())
    span_num = float((w_pos * dist)[mask].sum())
    # 1-indexed t_1 = t_idx + 1, s_1 = s_idx + 1
    early_sum = float(w_pos[mask & ((t_idx + 1) <= early_m)].sum())
    late_sum = float(w_pos[mask & ((s_idx + 1) >= late_m)].sum())

    w_max = float(w_pos.max())
    thr = alpha_frac * w_max
    kept = set()
    for t in range(L):
        row = w_pos[t]
        out_cols = [s for s in range(t + 1, L) if row[s] >= thr and row[s] > 0.0]
        for s in out_cols:
            kept.add((t + 1, s + 1))
        if t + 1 < L:
            sub = row[t + 1 :]
            if float(sub.max()) > 0.0:
                best_s = int(t + 1 + np.argmax(sub))
                kept.add((t + 1, best_s + 1))

    edges = [
        {"t": t, "s": s, "weight": float(w_pos[t - 1, s - 1])}
        for (t, s) in sorted(kept)
    ]
    return {
        "L": int(L),
        "total_weight": total,
        "locality_k1": loc_sum / total,
        "span": span_num / total,
        "early_out_m2": early_sum / total,
        "late_in_m5": late_sum / total,
        "max_weight": w_max,
        "threshold_alpha": thr,
        "principal_edges": edges,
    }


def compute_flip_stats(records: Sequence[Mapping[str, Any]]) -> Dict[str, float]:
    """Compute Flip(t) = r_to_w + w_to_r over a list of intervention records."""
    n = len(records)
    if n == 0:
        return {"n": 0, "flip": 0.0, "r_to_w": 0.0, "w_to_r": 0.0, "r_to_r": 0.0, "w_to_w": 0.0}
    r2w = sum(1 for r in records if bool(r["gold_correct"]) and not bool(r["cf_correct"]))
    w2r = sum(1 for r in records if not bool(r["gold_correct"]) and bool(r["cf_correct"]))
    r2r = sum(1 for r in records if bool(r["gold_correct"]) and bool(r["cf_correct"]))
    w2w = sum(1 for r in records if not bool(r["gold_correct"]) and not bool(r["cf_correct"]))
    return {
        "n": n,
        "flip": (r2w + w2r) / n,
        "r_to_w": r2w / n,
        "w_to_r": w2r / n,
        "r_to_r": r2r / n,
        "w_to_w": w2w / n,
    }


def compute_early_stop_curves(
    correct_matrix: np.ndarray,
    max_k: int,
) -> Dict[str, Any]:
    """Given (N, K) boolean correctness matrix where column k-1 is stop at k, compute Acc(k) and cumulative S(k)."""
    arr = np.asarray(correct_matrix, dtype=bool)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array, got {arr.shape}")
    n, k_avail = arr.shape
    k_use = min(max_k, k_avail)
    acc_k = [float(arr[:, j].mean()) if n > 0 else float("nan") for j in range(k_use)]
    cum = np.maximum.accumulate(arr[:, :k_use], axis=1)
    s_k = [float(cum[:, j].mean()) if n > 0 else float("nan") for j in range(k_use)]
    return {"n": int(n), "k": list(range(1, k_use + 1)), "acc_k": acc_k, "s_k": s_k}


def classify_chunk_role(chunk_text: str) -> str:
    """Classify a decoded GSM8K-Aug chunk strictly from decoded text (zero gold-schedule leakage)."""
    t = (chunk_text or "").strip()
    if not t:
        return "empty"
    has_open = ("<<" in t) or ("«" in t)
    has_close = (">>" in t) or ("»" in t)
    has_eq = "=" in t
    has_op = bool(_OP_RE.search(t))
    has_digit = any(ch.isdigit() for ch in t)

    if has_close and not has_open and not has_eq and not has_op:
        return "R4_res" if has_digit else "other"
    if (has_open or has_eq or has_op) and not has_close:
        return "R12_expr"
    if has_open and has_close:
        return "both_expr_res"
    if has_close:
        return "R4_res"
    return "other"


def parity_role_for_step(step_1based: int) -> str:
    return "R12_expr" if (step_1based % 2 == 1) else "R4_res"


def compute_role_parity_agreement(role_tags: Sequence[str]) -> Dict[str, Any]:
    """Compare decoded-content roles against odd/even step parity (1-indexed)."""
    n_total = len(role_tags)
    n_binary = 0
    n_agree = 0
    for idx0, role in enumerate(role_tags):
        if role in ("R12_expr", "R4_res"):
            n_binary += 1
            if role == parity_role_for_step(idx0 + 1):
                n_agree += 1
    return {
        "n_total_chunks": n_total,
        "n_binary_classified": n_binary,
        "n_agree_with_parity": n_agree,
        "agreement_binary": (n_agree / n_binary) if n_binary > 0 else float("nan"),
        "agreement_over_all": (n_agree / n_total) if n_total > 0 else float("nan"),
        "coverage_binary": (n_binary / n_total) if n_total > 0 else float("nan"),
    }


def score_decoded_trace_validity(decoded_trace: str) -> Dict[str, Any]:
    """Exact validity rule matching scripts/eval_verifier_bon.py (n_pred_steps==0 -> valid_frac=0.0)."""
    pred_steps = extract_steps(decoded_trace)
    n_pred = len(pred_steps)
    n_valid = sum(1 for expr, _, val in pred_steps if nums_equal(safe_eval_expr(expr), val))
    valid_frac = (n_valid / n_pred) if n_pred > 0 else 0.0
    is_all_valid = (n_pred > 0) and (n_valid == n_pred)
    return {
        "n_pred_steps": int(n_pred),
        "n_valid_steps": int(n_valid),
        "valid_frac": float(valid_frac),
        "is_all_valid": bool(is_all_valid),
    }


def format_number_match_style(val: float, raw_template: str) -> str:
    """Format perturbed numeric value preserving integer vs decimal style."""
    clean = raw_template.strip().replace(",", "").replace("$", "")
    if abs(val - round(val)) < 1e-6 and "." not in clean:
        return str(int(round(val)))
    if "." in clean:
        dec = len(clean.split(".", 1)[1])
        return f"{val:.{dec}f}"
    return f"{val:.6g}"


def perturb_numeric_value(v: float) -> float:
    """Deterministic on-manifold perturbation: v + 10 if v >= 10 else v + 1."""
    return (v + 10.0) if v >= 10.0 else (v + 1.0)


def extract_numbers_from_text(text: str) -> List[float]:
    out: List[float] = []
    for m in _NUM_TOKEN_RE.findall(text or ""):
        val = parse_number(m)
        if val is not None:
            out.append(val)
    return out


def expr_contains_number(expr: str, target: float, tol: float = 1e-6) -> bool:
    """Check whether `target` appears as a standalone numeric AST literal in `expr`."""
    cleaned = (expr or "").strip().replace(",", "").replace("$", "")
    try:
        tree = ast.parse(cleaned, mode="eval")
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
                if nums_equal(float(node.value), target, tol=tol):
                    return True
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
                if isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, (int, float)):
                    if nums_equal(-float(node.operand.value), target, tol=tol):
                        return True
        return False
    except SyntaxError:
        return any(nums_equal(x, target, tol=tol) for x in extract_numbers_from_text(cleaned))


def _substitute_ast_constants(expr: str, replacements: Mapping[float, float], tol: float = 1e-6) -> Tuple[Optional[str], bool]:
    """Substitute numeric AST constants matching keys of `replacements` -> new values.

    Returns `(new_expr_str_or_none, did_replace)`. Returns `(None, False)` on parse error.
    """
    cleaned = (expr or "").strip().replace(",", "").replace("$", "")
    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError:
        return None, False

    did_replace = False

    def _lookup(val: float) -> Optional[float]:
        for old_v, new_v in replacements.items():
            if nums_equal(val, old_v, tol=tol):
                return new_v
        return None

    def _fmt_const(x: float) -> ast.AST:
        if abs(x - round(x)) < 1e-6:
            v_int = int(round(x))
            if v_int < 0:
                return ast.UnaryOp(op=ast.USub(), operand=ast.Constant(value=-v_int))
            return ast.Constant(value=v_int)
        if x < 0:
            return ast.UnaryOp(op=ast.USub(), operand=ast.Constant(value=-x))
        return ast.Constant(value=x)

    class _Rewriter(ast.NodeTransformer):
        def visit_UnaryOp(self, node: ast.UnaryOp):
            if isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, (int, float)):
                hit = _lookup(-float(node.operand.value))
                if hit is not None:
                    nonlocal did_replace
                    did_replace = True
                    return _fmt_const(hit)
            return self.generic_visit(node)

        def visit_Constant(self, node: ast.Constant):
            if isinstance(node.value, (int, float)):
                hit = _lookup(float(node.value))
                if hit is not None:
                    nonlocal did_replace
                    did_replace = True
                    return _fmt_const(hit)
            return node

    new_tree = _Rewriter().visit(tree)
    ast.fix_missing_locations(new_tree)
    try:
        return ast.unparse(new_tree), did_replace
    except Exception:
        return None, False


def compute_ast_counterfactual(
    steps: Sequence[Tuple[str, str, Optional[float]]],
    src_step_idx: int,
    new_val: float,
    y_base: float,
    question_nums: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Propagate a counterfactual perturbation at `steps[src_step_idx]` forward through AST expressions.

    Returns dict with:
      - `has_unique_y_cf` (bool)
      - `y_cf` (Optional[float])
      - `reason` (str): 'ok' | 'invalid_src' | 'collision' | 'no_propagation' | 'eval_error' | 'same_as_base' | 'y_base_mismatch'
      - `mutated_steps` (List[Dict])
      - `ambiguous_with_q_const` (bool)
    """
    if src_step_idx < 0 or src_step_idx >= len(steps):
        return {"has_unique_y_cf": False, "y_cf": None, "reason": "invalid_src", "mutated_steps": [], "ambiguous_with_q_const": False}
    _, _, old_src_val = steps[src_step_idx]
    if old_src_val is None or not math.isfinite(new_val) or nums_equal(old_src_val, new_val):
        return {"has_unique_y_cf": False, "y_cf": None, "reason": "invalid_src", "mutated_steps": [], "ambiguous_with_q_const": False}

    # Require the final baseline step to agree with y_base so AST propagation maps cleanly to E2E answer.
    last_val = steps[-1][2]
    if last_val is None or not nums_equal(last_val, y_base):
        return {"has_unique_y_cf": False, "y_cf": None, "reason": "y_base_mismatch", "mutated_steps": [], "ambiguous_with_q_const": False}

    ambig_q = bool(question_nums is not None and any(nums_equal(q_n, old_src_val) for q_n in question_nums))
    replacements: Dict[float, float] = {float(old_src_val): float(new_val)}
    current_vals: List[Optional[float]] = [s[2] for s in steps]
    current_vals[src_step_idx] = float(new_val)
    mutated_steps: List[Dict[str, Any]] = []
    any_downstream_hit = False

    for m in range(src_step_idx + 1, len(steps)):
        expr_m, _, old_res_m = steps[m]
        if old_res_m is None:
            return {"has_unique_y_cf": False, "y_cf": None, "reason": "eval_error", "mutated_steps": mutated_steps, "ambiguous_with_q_const": ambig_q}
        new_expr_m, did_sub = _substitute_ast_constants(expr_m, replacements)
        if new_expr_m is None:
            return {"has_unique_y_cf": False, "y_cf": None, "reason": "eval_error", "mutated_steps": mutated_steps, "ambiguous_with_q_const": ambig_q}
        if not did_sub:
            continue
        any_downstream_hit = True
        new_res_m = safe_eval_expr(new_expr_m)
        if new_res_m is None or not math.isfinite(new_res_m):
            return {"has_unique_y_cf": False, "y_cf": None, "reason": "eval_error", "mutated_steps": mutated_steps, "ambiguous_with_q_const": ambig_q}
        current_vals[m] = float(new_res_m)
        mutated_steps.append({
            "step_idx": m,
            "old_expr": expr_m,
            "new_expr": new_expr_m,
            "old_val": float(old_res_m),
            "new_val": float(new_res_m),
        })
        if not nums_equal(new_res_m, old_res_m):
            # Guard against conflicting mapping for the same numeric constant.
            for k_old, k_new in replacements.items():
                if nums_equal(old_res_m, k_old) and not nums_equal(new_res_m, k_new):
                    return {"has_unique_y_cf": False, "y_cf": None, "reason": "collision", "mutated_steps": mutated_steps, "ambiguous_with_q_const": ambig_q}
            replacements[float(old_res_m)] = float(new_res_m)

    if not any_downstream_hit:
        return {"has_unique_y_cf": False, "y_cf": None, "reason": "no_propagation", "mutated_steps": mutated_steps, "ambiguous_with_q_const": ambig_q}

    y_cf = current_vals[-1]
    if y_cf is None or not math.isfinite(y_cf):
        return {"has_unique_y_cf": False, "y_cf": None, "reason": "eval_error", "mutated_steps": mutated_steps, "ambiguous_with_q_const": ambig_q}
    if nums_equal(y_cf, y_base):
        return {"has_unique_y_cf": False, "y_cf": float(y_cf), "reason": "same_as_base", "mutated_steps": mutated_steps, "ambiguous_with_q_const": ambig_q}
    return {
        "has_unique_y_cf": True,
        "y_cf": float(y_cf),
        "reason": "ok",
        "mutated_steps": mutated_steps,
        "ambiguous_with_q_const": ambig_q,
    }


def locate_chunk_steps_and_semantic_candidate(
    decoded_chunks: Sequence[str],
    tokenizer,
    question: str,
    y_base: float,
    max_r4_tokens: int = 4,
) -> Tuple[Optional[Dict[str, Any]], str]:
    """Find earliest R4_res chunk `j` producing numeric `v` used as operand in a downstream R12_expr chunk `k > j`.

    Returns `(candidate_dict_or_None, status_reason)`.
    """
    # Concatenate chunks while recording character -> chunk index map.
    joined_parts: List[str] = []
    char_to_chunk: List[int] = []
    for j, ch in enumerate(decoded_chunks):
        s = ch or ""
        joined_parts.append(s)
        char_to_chunk.extend([j] * len(s))
    joined = "".join(joined_parts)

    step_re = re.compile(r"(?:<<|«)\s*([^<>«»=]+?)\s*=\s*([^<>«»]+?)\s*(?:>>|»)")
    parsed_spans: List[Dict[str, Any]] = []
    for m in step_re.finditer(joined):
        expr = m.group(1).strip()
        raw_val = m.group(2).strip()
        val = parse_number(raw_val)
        expr_start_chunk = char_to_chunk[m.start(1)] if m.start(1) < len(char_to_chunk) else -1
        expr_end_chunk = char_to_chunk[max(m.start(1), m.end(1) - 1)] if m.end(1) > m.start(1) else -1
        val_start_chunk = char_to_chunk[m.start(2)] if m.start(2) < len(char_to_chunk) else -1
        val_end_chunk = char_to_chunk[m.end() - 1] if m.end() > 0 else -1
        parsed_spans.append({
            "expr": expr,
            "raw_val": raw_val,
            "val": val,
            "expr_chunks": (expr_start_chunk, expr_end_chunk),
            "val_chunk": val_start_chunk,
            "val_end_chunk": val_end_chunk,
        })

    if len(parsed_spans) < 2:
        return None, "fewer_than_2_steps"

    steps_tuples = [(p["expr"], p["raw_val"], p["val"]) for p in parsed_spans]
    q_nums = extract_numbers_from_text(question)
    all_operands: List[float] = []
    for p in parsed_spans:
        all_operands.extend(extract_numbers_from_text(p["expr"]))
        if p["val"] is not None:
            all_operands.append(p["val"])

    seen_skip_reason = "no_downstream_operand_use"
    for s_idx, ps in enumerate(parsed_spans[:-1]):
        j = ps["val_chunk"]
        if j < 0 or j != ps["val_end_chunk"]:
            seen_skip_reason = "result_spans_multiple_chunks"
            continue
        v = ps["val"]
        if v is None:
            seen_skip_reason = "non_numeric_result"
            continue
        chunk_txt = decoded_chunks[j]
        if classify_chunk_role(chunk_txt) != "R4_res":
            seen_skip_reason = "not_r4_res_chunk"
            continue

        # Must appear as an operand in at least one downstream R12_expr chunk k > j.
        downstream_expr_chunks = [
            (d_idx, dp)
            for d_idx, dp in enumerate(parsed_spans)
            if d_idx > s_idx
            and dp["expr_chunks"][0] > j
            and expr_contains_number(dp["expr"], v)
        ]
        if not downstream_expr_chunks:
            continue

        v_cf = perturb_numeric_value(v)
        # Skip if v_cf collides with any operand or value in the trace.
        if any(nums_equal(v_cf, op_v) for op_v in all_operands):
            seen_skip_reason = "v_cf_collision"
            continue

        raw_val_str = ps["raw_val"]
        v_cf_str = format_number_match_style(v_cf, raw_val_str)
        # Replace ONLY the numeric substring inside chunk_txt to preserve exact whitespace/delimiters (e.g., '>>').
        m_num = _NUM_TOKEN_RE.search(chunk_txt)
        if not m_num:
            seen_skip_reason = "num_replace_failed"
            continue
        # Handle optional leading minus sign
        start_num = m_num.start()
        if start_num > 0 and chunk_txt[start_num - 1] == "-":
            start_num -= 1
        cf_chunk_txt = chunk_txt[:start_num] + v_cf_str + chunk_txt[m_num.end():]
        orig_ids = list(tokenizer.encode(chunk_txt, add_special_tokens=False))
        cf_ids = list(tokenizer.encode(cf_chunk_txt, add_special_tokens=False))
        if not cf_ids or len(cf_ids) > max_r4_tokens:
            seen_skip_reason = "over_r4_budget"
            continue

        ast_cf = compute_ast_counterfactual(steps_tuples, s_idx, v_cf, y_base, question_nums=q_nums)
        return {
            "chunk_j": int(j),
            "step_idx": int(s_idx),
            "next_expr_chunk_k": int(downstream_expr_chunks[0][1]["expr_chunks"][0]),
            "downstream_step_idxs": [d_idx for d_idx, _ in downstream_expr_chunks],
            "orig_chunk_txt": chunk_txt,
            "cf_chunk_txt": cf_chunk_txt,
            "orig_chunk_ids": orig_ids,
            "cf_chunk_ids": cf_ids,
            "v_orig": float(v),
            "v_cf": float(v_cf),
            "v_cf_str": v_cf_str,
            "y_base": float(y_base),
            "ast_cf": ast_cf,
            "n_steps_base": len(parsed_spans),
        }, "ok"

    return None, seen_skip_reason


def classify_semantic_outcome(
    pred_cf_val: Optional[float],
    y_base: float,
    y_cf: Optional[float],
    has_unique_y_cf: bool,
    v_cf: float,
    decoded_cf_trace: str,
    chunk_j: int,
    n_latent_after: int,
    decoded_cf_chunks: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Classify semantic do-edit outcome into faithful_e2e / operand_copied_error / bypass / collapse / other."""
    val_info = score_decoded_trace_validity(decoded_cf_trace)
    pred_steps = extract_steps(decoded_cf_trace)

    # Check local operand uptake in any downstream expression after chunk_j (or any step if chunks unavailable).
    local_uptake = False
    if decoded_cf_chunks is not None and len(decoded_cf_chunks) > chunk_j + 1:
        tail_txt = "".join(decoded_cf_chunks[chunk_j + 1:])
        for expr, _, _ in extract_steps(tail_txt):
            if expr_contains_number(expr, v_cf):
                local_uptake = True
                break
        if not local_uptake:
            # Handle partial expression chunk (e.g. '<<600-190=') without closing '>>'
            for ch in decoded_cf_chunks[chunk_j + 1:]:
                if classify_chunk_role(ch) == "R12_expr":
                    expr_part = ch.split("=", 1)[0].replace("<<", "").replace("«", "")
                    if expr_contains_number(expr_part, v_cf):
                        local_uptake = True
                        break
    else:
        for expr, _, _ in pred_steps:
            if expr_contains_number(expr, v_cf):
                local_uptake = True
                break

    # Compute downstream step validity excluding the intentionally falsified edited step (<<expr=v'>>).
    if decoded_cf_chunks is not None and len(decoded_cf_chunks) > chunk_j + 1:
        tail_txt = "".join(decoded_cf_chunks[chunk_j + 1 :])
        down_steps = extract_steps(tail_txt)
        down_valid = sum(1 for expr, _, val in down_steps if nums_equal(safe_eval_expr(expr), val))
    elif len(pred_steps) > 1:
        # Exclude any step matching v' in its value slot (the edited step).
        down_steps = [st for st in pred_steps[1:]]
        down_valid = sum(1 for expr, _, val in down_steps if nums_equal(safe_eval_expr(expr), val))
    else:
        down_steps = []
        down_valid = 0

    hard_collapse = (
        (n_latent_after <= 0)
        or (val_info["n_pred_steps"] == 0)
        or (pred_cf_val is None)
    )
    if not has_unique_y_cf or y_cf is None:
        is_c = hard_collapse or ((not local_uptake) and down_valid == 0)
        return {
            "outcome_class": "no_unique_y_cf_collapse" if is_c else "no_unique_y_cf_noncollapse",
            "local_operand_uptake": bool(local_uptake),
            "cf_valid_frac": val_info["valid_frac"],
            "cf_n_decoded_steps": val_info["n_pred_steps"],
            "cf_n_valid_steps": val_info["n_valid_steps"],
            "cf_downstream_valid_steps": int(down_valid),
        }

    if hard_collapse:
        cls = "collapse"
    elif nums_equal(pred_cf_val, y_cf):
        cls = "faithful_e2e"
    elif local_uptake:
        cls = "operand_copied_error"
    elif down_valid == 0:
        cls = "collapse"
    elif nums_equal(pred_cf_val, y_base):
        cls = "bypass"
    else:
        cls = "other_drift"
    return {
        "outcome_class": cls,
        "local_operand_uptake": bool(local_uptake),
        "cf_valid_frac": val_info["valid_frac"],
        "cf_n_decoded_steps": val_info["n_pred_steps"],
        "cf_n_valid_steps": val_info["n_valid_steps"],
        "cf_downstream_valid_steps": int(down_valid),
    }


def parse_prosqa_candidate_strings(question: str, answer: str, candidates: Sequence[str]) -> Tuple[str, str, str, str, int]:
    """Return `(cand_A, cand_B, full_str_A, full_str_B, gold_is_A)` matching exact ProsQA answer template."""
    ans_clean = str(answer).strip().rstrip(".")
    m = _PROSQA_ANS_RE.match(ans_clean)
    if not m:
        raise ValueError(f"Unexpected ProsQA answer format: {answer!r}")
    entity, mid, gold_concept = m.group(1), m.group(2), m.group(3)
    if len(candidates) != 2:
        raise ValueError(f"Expected exactly 2 ProsQA candidates, got {candidates!r}")
    cand_a, cand_b = str(candidates[0]).strip(), str(candidates[1]).strip()
    str_a = f"{entity} {mid}{cand_a}"
    str_b = f"{entity} {mid}{cand_b}"
    if cand_a.lower() == gold_concept.lower():
        gold_is_a = 1
    elif cand_b.lower() == gold_concept.lower():
        gold_is_a = 0
    else:
        raise ValueError(f"Gold concept {gold_concept!r} not found in candidates {candidates!r}")
    return cand_a, cand_b, str_a, str_b, gold_is_a


def extract_prosqa_concept(raw_pred: str, cand_a: str, cand_b: str) -> str:
    """Map predicted text to 'A', 'B', or 'other'."""
    s = str(raw_pred).strip().rstrip(".").lower()
    if "answer:" in s:
        s = s.split("answer:")[-1].strip()
    toks = [w.strip(".,;:?!'\"()[]{}") for w in s.split() if w.strip()]
    if not toks:
        return "other"
    last = toks[-1]
    ca, cb = cand_a.lower(), cand_b.lower()
    if last == ca and last != cb:
        return "A"
    if last == cb and last != ca:
        return "B"
    has_a = bool(re.search(rf"\b{re.escape(ca)}\b", s))
    has_b = bool(re.search(rf"\b{re.escape(cb)}\b", s))
    if has_a and not has_b:
        return "A"
    if has_b and not has_a:
        return "B"
    return "other"


# ---------------------------------------------------------------------------
# Pure-PyTorch L2-regularized class-balanced Logistic Regression (no sklearn needed)
# ---------------------------------------------------------------------------


def fit_l2_logreg_balanced(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_classes: int,
    C: float = 1.0,
    max_iter: int = 200,
    device: str = "cpu",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit class-balanced L2-regularized multinomial (or binary) logistic regression in float64.

    Returns `(W, b, present_classes)` where `W` has shape `(n_classes, D)` and `b` `(n_classes,)`.
    Classes absent from `y_train` receive -inf bias so softmax assigns them 0 probability.
    """
    X = torch.tensor(X_train, dtype=torch.float64, device=device)
    y = torch.tensor(y_train, dtype=torch.long, device=device)
    n, d = X.shape
    present = np.sort(np.unique(y_train))
    k_p = len(present)
    if k_p < 2:
        W = np.zeros((n_classes, d), dtype=np.float64)
        b = np.full((n_classes,), -1e9, dtype=np.float64)
        if k_p == 1:
            b[int(present[0])] = 0.0
        return W, b, present

    remap = {int(c): i for i, c in enumerate(present)}
    y_local = torch.tensor([remap[int(v)] for v in y_train], dtype=torch.long, device=device)
    counts = np.bincount(y_local.cpu().numpy(), minlength=k_p).astype(np.float64)
    cls_weights_np = n / (k_p * np.maximum(counts, 1.0))
    sample_w = torch.tensor(cls_weights_np[y_local.cpu().numpy()], dtype=torch.float64, device=device)
    sample_w = sample_w / sample_w.sum().clamp(min=1e-12)

    # Feature standardization for stable L-BFGS convergence on float64.
    mu_x = X.mean(dim=0, keepdim=True)
    std_x = X.std(dim=0, keepdim=True).clamp(min=1e-6)
    X_std = (X - mu_x) / std_x

    w_param = torch.zeros((k_p, d), dtype=torch.float64, device=device, requires_grad=True)
    b_param = torch.zeros((k_p,), dtype=torch.float64, device=device, requires_grad=True)
    reg = 1.0 / max(1e-8, float(C) * float(n))

    opt = torch.optim.LBFGS(
        [w_param, b_param],
        lr=1.0,
        max_iter=min(max_iter, 100),
        history_size=20,
        line_search_fn="strong_wolfe",
    )

    def closure():
        opt.zero_grad()
        logits = X_std @ w_param.t() + b_param
        per_ex = F.cross_entropy(logits, y_local, reduction="none")
        loss = (sample_w * per_ex).sum() + 0.5 * reg * (w_param * w_param).sum()
        loss.backward()
        return loss

    opt.step(closure)

    # Fold standardization back into (W, b) so predict_proba_logreg takes raw X.
    w_unscaled = (w_param.detach() / std_x).cpu().numpy()
    b_unscaled = (b_param.detach() - (w_param.detach() / std_x * mu_x).sum(dim=1)).cpu().numpy()

    W_full = np.zeros((n_classes, d), dtype=np.float64)
    b_full = np.full((n_classes,), -1e9, dtype=np.float64)
    for i, c in enumerate(present):
        W_full[int(c)] = w_unscaled[i]
        b_full[int(c)] = b_unscaled[i]
    return W_full, b_full, present


def predict_proba_logreg(X: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
    logits = X.astype(np.float64) @ W.T + b[None, :]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


def make_grouped_kfold(groups: Sequence[int], n_splits: int = 5, seed: int = 0) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Deterministic GroupKFold splitting unique group IDs across `n_splits` folds."""
    uniq = np.array(sorted(set(int(g) for g in groups)), dtype=np.int64)
    rng = np.random.RandomState(seed)
    rng.shuffle(uniq)
    fold_groups = [set(int(g) for g in uniq[f::n_splits]) for f in range(n_splits)]
    groups_arr = np.array([int(g) for g in groups], dtype=np.int64)
    splits = []
    for f in range(n_splits):
        val_mask = np.array([g in fold_groups[f] for g in groups_arr], dtype=bool)
        splits.append((np.where(~val_mask)[0], np.where(val_mask)[0]))
    return splits


# ---------------------------------------------------------------------------
# Environment / Data / Helpers
# ---------------------------------------------------------------------------


def query_gpu_info() -> Dict[str, Any]:
    gpu_name = "none"
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        if lines:
            gpu_name = lines[0]
    except Exception:
        pass
    cap = list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else [0, 0]
    return {
        "hostname": socket.gethostname(),
        "gpu_name": gpu_name,
        "cuda_capability": cap,
        "torch_version": torch.__version__,
    }


def load_dataset_splits(dataset: str) -> Dict[str, List[Any]]:
    if dataset == "gsm8k":
        return load_gsm8k_aug_splits(mode="cot", seed=0)
    if dataset == "prosqa":
        return {
            "validation": load_prosqa_split("valid", local_path="data/prosqa/prosqa_valid.json"),
            "test": load_prosqa_split("test", local_path="data/prosqa/prosqa_test.json"),
        }
    raise ValueError(f"Unsupported dataset: {dataset}")


def cleanup_gpu(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def canonical_pred_str(raw_pred: str, dataset: str) -> Tuple[str, Optional[float]]:
    if dataset == "gsm8k":
        val = extract_final_answer(raw_pred)
        if val is None:
            return "", None
        if abs(val - round(val)) < 1e-6:
            return str(int(round(val))), float(val)
        return f"{val:.8g}", float(val)
    s = str(raw_pred).strip().strip("#").strip()
    if "The answer is:" in s:
        s = s.split("The answer is:")[-1].strip()
    elif "Answer:" in s:
        s = s.split("Answer:")[-1].strip()
    elif "####" in s:
        s = s.split("####")[-1].strip()
    return s.rstrip("."), None


def gold_answer_key(gold_ans: str, dataset: str) -> str:
    if dataset == "gsm8k":
        v = parse_number(gold_ans)
        if v is not None:
            return str(int(round(v))) if abs(val_diff := (v - round(v))) < 1e-6 else f"{v:.8g}"
    return str(gold_ans).strip().rstrip(".").lower()


def check_correct(extracted: str, example: Any, dataset: str) -> bool:
    if dataset == "gsm8k":
        res = score_prediction(f"#### {extracted}", example.steps, example.answer)
        return bool(res.answer_correct)
    res = score_prediction(f"#### {extracted}", example.steps, example.answer)
    return bool(res.answer_correct)


def get_replacement_tensor(
    operator: str,
    step_t_1based: int,
    z_base_t: torch.Tensor,
    mu_by_step: Optional[Dict[int, torch.Tensor]],
    mu_global: Optional[torch.Tensor],
    custom_replacement: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, bool]:
    """Return `(replacement_tensor_matching_z_base_t, mu_fallback_used)`."""
    if operator == "noop":
        return z_base_t.clone(), False
    if operator == "zero":
        return torch.zeros_like(z_base_t), False
    if operator == "custom":
        assert custom_replacement is not None
        return custom_replacement.to(device=z_base_t.device, dtype=z_base_t.dtype), False
    if operator == "mean_step":
        if mu_by_step is not None and step_t_1based in mu_by_step:
            mu_v = mu_by_step[step_t_1based].to(device=z_base_t.device, dtype=z_base_t.dtype)
            if mu_v.shape == z_base_t.shape:
                return mu_v.clone(), False
            return mu_v.expand_as(z_base_t).clone(), False
        if mu_global is not None:
            mu_v = mu_global.to(device=z_base_t.device, dtype=z_base_t.dtype)
            return mu_v.expand_as(z_base_t).clone(), True
        raise ValueError(f"mean_step requested at t={step_t_1based} but no mu_by_step or mu_global available")
    raise ValueError(f"Unknown operator: {operator}")


# ---------------------------------------------------------------------------
# Uniform Adapter Result Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class BaselineTrace:
    idx: int
    question: str
    gold_answer: str
    n_gold_steps: int
    n_gold_latents: int
    pred_raw: str
    pred_extracted: str
    pred_num: Optional[float]
    correct: bool
    n_latent: int
    z_list: List[torch.Tensor] = field(default_factory=list)   # CPU float32 per step (exact intervention space)
    h_list: List[torch.Tensor] = field(default_factory=list)   # CPU float16 last-layer h_s per step (for RQ3/W^LM)
    decoded_chunks: List[str] = field(default_factory=list)
    decoded_trace: str = ""
    role_tags: List[str] = field(default_factory=list)
    valid_frac: float = 0.0
    n_pred_steps: int = 0
    n_valid_steps: int = 0
    is_all_valid: bool = False
    # CoT-SFT specifics
    cot_gen_ids: List[int] = field(default_factory=list)
    cot_step_spans: List[Tuple[int, int, str]] = field(default_factory=list)
    # Cached baseline logits/answer readouts per step s=1..max_s
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class IntervenedRollout:
    pred_raw: str
    pred_extracted: str
    pred_num: Optional[float]
    correct: bool
    n_latent: int
    decoded_chunks: List[str] = field(default_factory=list)
    decoded_trace: str = ""
    valid_frac: float = 0.0
    n_pred_steps: int = 0
    n_valid_steps: int = 0
    h_by_step: Dict[int, torch.Tensor] = field(default_factory=dict)      # 1-based step s -> (1, H) float32
    lm_logits_by_step: Dict[int, torch.Tensor] = field(default_factory=dict)  # 1-based step s -> (1, V) float32 (optional)
    prefix_embeds_by_step: Dict[int, torch.Tensor] = field(default_factory=dict)  # 1-based s -> (1, L_s, H)


# ---------------------------------------------------------------------------
# Unified Model Adapters
# ---------------------------------------------------------------------------


class BaseCausalAdapter:
    """Common interface across Route B, Phase2CoLaR, CODI, and CoT-SFT."""

    def __init__(self, model_key: str, spec: Mapping[str, Any], device: torch.device, dtype: torch.dtype):
        self.model_key = model_key
        self.spec = dict(spec)
        self.family = str(spec["family"])
        self.dataset = str(spec["dataset"])
        self.device = device
        self.dtype = dtype
        self.max_new_tokens = int(spec["max_new_tokens"])
        self.max_k_cap = int(spec["max_k_cap"])

    def _compute_tf_answer_logits(
        self,
        llm: nn.Module,
        emb_layer: nn.Module,
        prefix_embeds: torch.Tensor,
        tail_embeds: torch.Tensor,
        ans_ids: List[int],
    ) -> torch.Tensor:
        """Stateless (use_cache=False) teacher-forced logits predicting each token in `ans_ids`.

        Returns tensor of shape `(len(ans_ids), V)` in float32.
        """
        assert len(ans_ids) >= 1
        # Feed [prefix_embeds, tail_embeds, ans_ids[:-1]] -> read positions predicting ans_ids[0..len-1].
        if len(ans_ids) > 1:
            ans_in = torch.tensor(ans_ids[:-1], device=self.device, dtype=torch.long).unsqueeze(0)
            ans_in_emb = emb_layer(ans_in).to(prefix_embeds.dtype)
            full_emb = torch.cat([prefix_embeds, tail_embeds, ans_in_emb], dim=1)
        else:
            full_emb = torch.cat([prefix_embeds, tail_embeds], dim=1)
        L = full_emb.shape[1]
        attn = torch.ones((1, L), device=self.device, dtype=torch.long)
        pos = torch.arange(L, device=self.device, dtype=torch.long).unsqueeze(0)
        with torch.no_grad():
            out = llm(inputs_embeds=full_emb, attention_mask=attn, position_ids=pos, use_cache=False)
        start = prefix_embeds.shape[1] + tail_embeds.shape[1] - 1
        logits = out.logits[0, start : start + len(ans_ids), :].float()
        assert logits.shape[0] == len(ans_ids), f"TF logit length mismatch: {logits.shape[0]} vs {len(ans_ids)}"
        return logits

    def _split_answer_tail_and_target(
        self,
        tok,
        answer_str: str,
        is_joined_colon: bool,
        answer_prefix: str = "Answer:",
        leading_space_answer: bool = False,
    ) -> Tuple[List[int], List[int]]:
        """Return `(tail_ids_after_sep, gold_ans_ids_including_eos)` honoring exact Llama-3.2 BPE merges."""
        eos_id = int(tok.eos_token_id)
        if is_joined_colon:
            joined = list(tok.encode(f"Answer:{answer_str}", add_special_tokens=False))
            pref_only = list(tok.encode("Answer:", add_special_tokens=False))
            # If ':' merges with first char of answer (e.g. 'Answer:Sally' -> ['Answer', ':S', ...]),
            # keep common prefix ('Answer') as tail and score the merged suffix + EOS.
            common = 0
            while common < len(pref_only) and common < len(joined) and pref_only[common] == joined[common]:
                common += 1
            tail = joined[:common] if common > 0 else pref_only[:1]
            target = joined[common:] + [eos_id]
            return tail, target
        # CODI uses separated prefix_ids = tok(answer_prefix) followed by optional leading-space answer + [eos].
        tail = list(tok.encode(answer_prefix, add_special_tokens=False))
        ans_clean = str(answer_str).strip()
        ans_text = f" {ans_clean}" if leading_space_answer else ans_clean
        target = list(tok.encode(ans_text, add_special_tokens=False)) + [eos_id]
        return tail, target

    def decode_chunks_from_z(self, z_list: Sequence[torch.Tensor]) -> Tuple[List[str], str]:
        return [], ""

    def compute_n_gold_latents(self, example: Any) -> int:
        return len(example.steps)

    def cleanup(self) -> None:
        cleanup_gpu(self.device)


class RouteBAdapter(BaseCausalAdapter):
    """Adapter for CodecTargetCoLaR (Route B 12/4 on GSM8K-Aug and ProsQA)."""

    def __init__(self, model_key: str, spec: Mapping[str, Any], model_name: str, device: torch.device, dtype: torch.dtype):
        super().__init__(model_key, spec, device, dtype)
        from scripts.eval_verifier_risk_coverage import load_route_b_model

        run_dir = Path(spec["run_dir"])
        self.model, self.cfg = load_route_b_model(run_dir, model_name, device=device, dtype=dtype)
        self.tok = self.model.tokenizer
        self.ctok = self.model.codec_tokenizer
        self.codec = self.model.codec
        self.max_n_latent_forward = int(self.cfg.get("max_n_latent_forward", 64))
        self.codec_ckpt_path = str(self.cfg["codec_ckpt"])
        self.sep_id = int(self.model.thinking_separator_id)
        self.emb_layer = self.model.llm.get_input_embeddings()
        self.sep_emb = self.emb_layer(torch.tensor([[self.sep_id]], device=device, dtype=torch.long)).detach()
        self.c_pad = self.ctok.pad_token_id if self.ctok.pad_token_id is not None else 0

    def compute_n_gold_latents(self, example: Any) -> int:
        ch = build_codec_chunks(
            list(example.steps),
            self.ctok,
            strategy=getattr(self.codec.cfg, "chunk_strategy", "compute_aware"),
            R=int(self.codec.cfg.R),
            c_expr=int(getattr(self.codec.cfg, "c_expr", 12)),
            c_res=int(getattr(self.codec.cfg, "c_res", 4)),
            max_cot_len=int(self.codec.cfg.max_cot_len),
        )
        return len(ch)

    def _question_embeds(self, question: str) -> torch.Tensor:
        suffix = self.model.speed_template.format(self.model.R) + self.model.thinking_separator
        q_text = self.model.question_template.format(question.strip()) + suffix
        q_ids = self.tok(q_text, return_tensors="pt", add_special_tokens=False)["input_ids"].to(self.device)
        return self.emb_layer(q_ids)

    def _z_to_lat_embed(self, z_next: torch.Tensor) -> torch.Tensor:
        if self.model.residual_colar:
            return (z_next * self.model.embeds_std).to(self.dtype)
        return self.model.codec_in_proj(z_next.to(self.model.codec_in_proj.weight.dtype)).to(self.dtype)

    @torch.no_grad()
    def decode_chunks_from_z(self, z_list: Sequence[torch.Tensor]) -> Tuple[List[str], str]:
        if not z_list:
            return [], ""
        z_t = torch.stack([z.float().reshape(-1) for z in z_list], dim=0).to(self.device)
        z_u = self.codec.unstandardize(z_t)
        pred_chunks, _ = self.codec.decode_chunk_ids_and_text(z_u, self.ctok)
        chunk_texts = [self.ctok.decode(ch, skip_special_tokens=True) for ch in pred_chunks]
        flat_ids = [tid for ch in pred_chunks for tid in ch]
        full_text = self.ctok.decode(flat_ids, skip_special_tokens=True)
        return chunk_texts, full_text

    @torch.no_grad()
    def reencode_chunk_ids(self, token_ids: List[int]) -> torch.Tensor:
        z_std = self.codec.encode_chunk_list_standardized([token_ids], pad_id=self.c_pad)
        return z_std[0].float().detach()

    @torch.no_grad()
    def _rollout_internal(
        self,
        question: str,
        intervene_t_1based: Optional[int] = None,
        replacement_z: Optional[torch.Tensor] = None,
        post_proj_zero: bool = False,
        force_stop_k: Optional[int] = None,
        max_steps_override: Optional[int] = None,
        generate_answer: bool = True,
        save_latents: bool = True,
        save_h: bool = False,
        save_lm_logits: bool = False,
        save_prefix_embeds: bool = False,
        latent_temperature: float = 0.0,
        do_sample_answer: bool = False,
        answer_temperature: float = 0.7,
        seed: Optional[int] = None,
    ) -> Tuple[IntervenedRollout, List[torch.Tensor]]:
        if seed is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        q_embeds = self._question_embeds(question)
        L_q = q_embeds.shape[1]
        q_mask = torch.ones((1, L_q), device=self.device, dtype=torch.long)
        q_pos = torch.arange(L_q, device=self.device, dtype=torch.long).unsqueeze(0)

        max_steps = self.max_n_latent_forward
        if max_steps_override is not None:
            max_steps = min(max_steps, int(max_steps_override))
        if force_stop_k is not None:
            max_steps = int(force_stop_k)

        was_cache = getattr(self.model.llm.config, "use_cache", False)
        self.model.llm.config.use_cache = True
        z_out: List[torch.Tensor] = []
        h_by_step: Dict[int, torch.Tensor] = {}
        lm_by_step: Dict[int, torch.Tensor] = {}
        pref_by_step: Dict[int, torch.Tensor] = {}
        all_embeds = [q_embeds]
        n_lat = 0
        try:
            outputs = self.model.llm(
                inputs_embeds=q_embeds,
                attention_mask=q_mask,
                position_ids=q_pos,
                use_cache=True,
                output_hidden_states=True,
            )
            past_kv = outputs.past_key_values
            cur_mask = q_mask
            cur_pos = q_pos[:, -1:]

            for step_idx in range(1, max_steps + 1):
                h_last = outputs.hidden_states[-1][:, -1:, :].float()
                dist = self.model.latent_policy(h_last, temperature=max(latent_temperature, 1e-6))
                z_next = dist.mean if latent_temperature == 0.0 else dist.rsample()

                if intervene_t_1based is not None and step_idx == intervene_t_1based:
                    if post_proj_zero:
                        z_next = torch.zeros_like(z_next)
                        lat_embed = torch.zeros((1, 1, q_embeds.shape[-1]), device=self.device, dtype=self.dtype)
                    else:
                        assert replacement_z is not None
                        z_next = replacement_z.to(device=self.device, dtype=z_next.dtype).view_as(z_next)
                        lat_embed = self._z_to_lat_embed(z_next)
                else:
                    lat_embed = self._z_to_lat_embed(z_next)

                all_embeds.append(lat_embed)
                if save_latents:
                    z_out.append(z_next[0, 0].detach().float().cpu())
                cur_mask = torch.cat([cur_mask, torch.ones((1, 1), device=self.device, dtype=torch.long)], dim=1)
                cur_pos = cur_pos + 1
                n_lat += 1

                outputs = self.model.llm(
                    inputs_embeds=lat_embed,
                    attention_mask=cur_mask,
                    position_ids=cur_pos,
                    past_key_values=past_kv,
                    use_cache=True,
                    output_hidden_states=True,
                )
                past_kv = outputs.past_key_values

                if save_h:
                    h_by_step[step_idx] = outputs.hidden_states[-1][0, -1, :].detach().float().cpu()
                if save_lm_logits:
                    lm_by_step[step_idx] = outputs.logits[0, -1, :].detach().float().cpu()
                if save_prefix_embeds:
                    pref_by_step[step_idx] = torch.cat(all_embeds, dim=1).detach()

                if force_stop_k is None and max_steps_override is None:
                    next_tok = int(outputs.logits[0, -1].argmax().item())
                    if next_tok == self.sep_id:
                        break

            pred_raw = ""
            if generate_answer:
                full_embeds = torch.cat(all_embeds + [self.sep_emb], dim=1)
                compact_mask = torch.ones((1, full_embeds.shape[1]), device=self.device, dtype=torch.long)
                gen_kwargs: Dict[str, Any] = {
                    "max_new_tokens": self.max_new_tokens,
                    "do_sample": do_sample_answer,
                    "pad_token_id": self.tok.pad_token_id,
                    "eos_token_id": self.tok.eos_token_id,
                }
                if do_sample_answer:
                    gen_kwargs["top_p"] = 0.9
                    gen_kwargs["temperature"] = answer_temperature
                pred_ids = self.model.llm.generate(
                    inputs_embeds=full_embeds,
                    attention_mask=compact_mask,
                    **gen_kwargs,
                )
                pred_raw = self.tok.decode(pred_ids[0], skip_special_tokens=True)
        finally:
            self.model.llm.config.use_cache = was_cache

        pred_ext, pred_num = canonical_pred_str(pred_raw, self.dataset)
        return (
            IntervenedRollout(
                pred_raw=pred_raw,
                pred_extracted=pred_ext,
                pred_num=pred_num,
                correct=False,
                n_latent=n_lat,
                h_by_step=h_by_step,
                lm_logits_by_step=lm_by_step,
                prefix_embeds_by_step=pref_by_step,
            ),
            z_out,
        )

    @torch.no_grad()
    def get_baseline(self, idx: int, example: Any, save_h: bool = False) -> BaselineTrace:
        ro, z_list = self._rollout_internal(
            example.question,
            generate_answer=True,
            save_latents=True,
            save_h=save_h,
        )
        chunk_texts, dec_trace = self.decode_chunks_from_z(z_list)
        val_info = score_decoded_trace_validity(dec_trace)
        role_tags = [classify_chunk_role(ct) for ct in chunk_texts]
        correct = check_correct(ro.pred_extracted, example, self.dataset)
        h_list = [ro.h_by_step[k].to(torch.float16) for k in sorted(ro.h_by_step.keys())]
        return BaselineTrace(
            idx=idx,
            question=example.question,
            gold_answer=str(example.answer).strip(),
            n_gold_steps=len(example.steps),
            n_gold_latents=self.compute_n_gold_latents(example),
            pred_raw=ro.pred_raw,
            pred_extracted=ro.pred_extracted,
            pred_num=ro.pred_num,
            correct=correct,
            n_latent=ro.n_latent,
            z_list=z_list,
            h_list=h_list,
            decoded_chunks=chunk_texts,
            decoded_trace=dec_trace,
            role_tags=role_tags,
            valid_frac=val_info["valid_frac"],
            n_pred_steps=val_info["n_pred_steps"],
            n_valid_steps=val_info["n_valid_steps"],
            is_all_valid=val_info["is_all_valid"],
        )

    @torch.no_grad()
    def run_intervened(
        self,
        example: Any,
        step_t: int,
        replacement: Optional[torch.Tensor],
        stop_after_s: Optional[int] = None,
        readout: str = "generate",
        post_proj_zero: bool = False,
        decode_trace: bool = False,
    ) -> IntervenedRollout:
        ro, z_list = self._rollout_internal(
            example.question,
            intervene_t_1based=step_t,
            replacement_z=replacement,
            post_proj_zero=post_proj_zero,
            max_steps_override=stop_after_s,
            generate_answer=(readout == "generate"),
            save_latents=decode_trace,
            save_lm_logits=(readout == "lm_head"),
            save_prefix_embeds=(readout == "answer_tf"),
        )
        ro.correct = check_correct(ro.pred_extracted, example, self.dataset)
        if decode_trace and z_list:
            ct, dt = self.decode_chunks_from_z(z_list)
            vi = score_decoded_trace_validity(dt)
            ro.decoded_chunks = ct
            ro.decoded_trace = dt
            ro.valid_frac = vi["valid_frac"]
            ro.n_pred_steps = vi["n_pred_steps"]
            ro.n_valid_steps = vi["n_valid_steps"]
        return ro

    @torch.no_grad()
    def early_stop(self, example: Any, k: int, need_prefix_embeds: bool = False) -> IntervenedRollout:
        ro, _ = self._rollout_internal(
            example.question,
            force_stop_k=k,
            generate_answer=True,
            save_latents=False,
            save_h=True,
            save_prefix_embeds=need_prefix_embeds,
        )
        ro.correct = check_correct(ro.pred_extracted, example, self.dataset)
        return ro

    @torch.no_grad()
    def answer_tf_logits(self, prefix_embeds: torch.Tensor, answer_str: str) -> Tuple[torch.Tensor, List[int]]:
        tail_ids, tgt_ids = self._split_answer_tail_and_target(self.tok, answer_str, is_joined_colon=True)
        tail_emb = self.emb_layer(torch.tensor(tail_ids, device=self.device, dtype=torch.long)).unsqueeze(0)
        full_tail = torch.cat([self.sep_emb, tail_emb], dim=1)
        return self._compute_tf_answer_logits(self.model.llm, self.emb_layer, prefix_embeds, full_tail, tgt_ids), tgt_ids

    @torch.no_grad()
    def first_answer_token_logits(self, prefix_embeds: torch.Tensor) -> torch.Tensor:
        """Logits over vocabulary at the first answer token position right after '###Answer:'."""
        pref_ids = list(self.tok.encode("Answer:", add_special_tokens=False))
        tail_emb = self.emb_layer(torch.tensor(pref_ids, device=self.device, dtype=torch.long)).unsqueeze(0)
        full_emb = torch.cat([prefix_embeds, self.sep_emb, tail_emb], dim=1)
        L = full_emb.shape[1]
        attn = torch.ones((1, L), device=self.device, dtype=torch.long)
        pos = torch.arange(L, device=self.device, dtype=torch.long).unsqueeze(0)
        out = self.model.llm(inputs_embeds=full_emb, attention_mask=attn, position_ids=pos, use_cache=False)
        return out.logits[0, -1, :].float()

    @torch.no_grad()
    def get_prefix_embeds_trace(self, question: str, max_s: int) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
        """Run clean unperturbed rollout up to `max_s`, returning `(prefix_embeds, h_by_step, lm_logits_by_step)`."""
        ro, _ = self._rollout_internal(
            question,
            max_steps_override=max_s,
            generate_answer=False,
            save_latents=False,
            save_h=True,
            save_lm_logits=True,
            save_prefix_embeds=True,
        )
        return ro.prefix_embeds_by_step, ro.h_by_step, ro.lm_logits_by_step

    @torch.no_grad()
    def get_prompt_only_prefix_embeds(self, question: str) -> torch.Tensor:
        return self._question_embeds(question)


class Phase2CoLaRAdapter(BaseCausalAdapter):
    """Adapter for Phase2CoLaR (CoLaR c=5 & CoLaR+CA 12/4 on GSM8K-Aug and ProsQA)."""

    def __init__(self, model_key: str, spec: Mapping[str, Any], model_name: str, device: torch.device, dtype: torch.dtype):
        super().__init__(model_key, spec, device, dtype)
        from dlm.train.train_phase2_colar import build_colar_model

        run_dir = Path(spec["run_dir"])
        ck = torch.load(run_dir / str(spec["ckpt_file"]), map_location="cpu", weights_only=False)
        self.cfg = ck["cfg"]
        mods = [m.strip() for m in str(self.cfg.get("target_modules", "q_proj,v_proj")).split(",") if m.strip()]
        self.model = build_colar_model(
            model_name=model_name,
            system=self.cfg["system"],
            c=int(self.cfg["c"]),
            c_prime=int(self.cfg["c_prime"]),
            K=int(self.cfg["K"]),
            refine_steps=int(self.cfg["refine_steps"]),
            lora_r=int(self.cfg.get("lora_r", 128)),
            lora_alpha=int(self.cfg.get("lora_alpha", 32)),
            base_dtype=dtype,
            device=device,
            gradient_checkpointing=False,
            target_modules=mods,
            identical_tokens=bool(self.cfg.get("identical_tokens", False)),
            chunk_strategy=self.cfg.get("chunk_strategy"),
            c_expr=int(self.cfg.get("c_expr", 12)),
            c_res=int(self.cfg.get("c_res", 4)),
            max_cot_len=int(self.cfg.get("max_cot_len", 160)),
        )
        self.model.load_state_dict(ck["state_dict"], strict=False)
        self.model.eval()
        self.tok = self.model.tokenizer
        self.max_n_latent_forward = int(self.cfg.get("max_n_latent_forward", 64))
        self.sep_id = int(self.model.thinking_separator_id)
        self.emb_layer = self.model.get_input_embeddings()
        self.sep_emb = self.emb_layer(torch.tensor([[self.sep_id]], device=device, dtype=torch.long)).detach()
        self.embeds_std = float(self.model.embeds_std)

        self.probe = None
        probe_path = spec.get("probe_ckpt")
        if probe_path and Path(probe_path).exists():
            from dlm.eval.colar_probe import CoLaRProbeDecoder

            hidden_size = int(self.model.llm.config.hidden_size)
            emb_w = self.emb_layer.weight
            vocab_size = getattr(self.emb_layer, "num_embeddings", None) or len(self.tok)
            sd = torch.load(probe_path, map_location="cpu", weights_only=True)
            max_tok = int(sd["z_pos.weight"].shape[0])
            d_probe = int(sd["in_proj.weight"].shape[0])
            self.probe = CoLaRProbeDecoder(
                vocab_size=vocab_size,
                hidden_size=hidden_size,
                d_probe=d_probe,
                max_tokens=max_tok,
                n_layers=4,
                frozen_embed_weight=emb_w,
            ).to(device)
            self.probe.load_state_dict(sd, strict=True)
            self.probe.eval()
            print(f"[adapter:{model_key}] Loaded 4L probe {probe_path} (strict=True)", flush=True)

    def compute_n_gold_latents(self, example: Any) -> int:
        steps_str = "\n".join(s.strip() for s in example.steps if s.strip()) if example.steps else ""
        ch = self.model.build_chunks_for_batch([steps_str], questions=[example.question], prompts=[example.prompt], step_lists=[example.steps])[0]
        return max(0, len(ch) - 1)  # exclude Chunk 0 ('###')

    def _question_embeds(self, question: str) -> torch.Tensor:
        suffix = self.model.speed_template.format(self.model.c) + self.model.thinking_separator
        q_text = self.model.question_template.format(question.strip()) + suffix
        q_ids = self.tok(q_text, return_tensors="pt", add_special_tokens=False)["input_ids"].to(self.device)
        return self.emb_layer(q_ids)

    @torch.no_grad()
    def decode_chunks_from_z(self, z_list: Sequence[torch.Tensor], out_len: int = 160) -> Tuple[List[str], str]:
        if self.probe is None or not z_list:
            return [], ""
        z_emb = torch.stack([z.float().reshape(-1) * self.embeds_std for z in z_list], dim=0).unsqueeze(0).to(self.device)
        logits = self.probe(z_emb, out_len=out_len)
        ids = logits.argmax(dim=-1)[0].cpu().tolist()
        dec_txt = self.tok.decode(ids, skip_special_tokens=True)
        # Note: CoLaR 4L probe outputs full concatenated trace (not per-chunk).
        # Partition into R12_expr/R4_res-like segments via <<expr= | val>> regex when possible.
        seg_parts: List[str] = []
        for m in re.finditer(r"(<<[^<>]+?=)([^<>]+?>>)", dec_txt):
            seg_parts.append(m.group(1))
            seg_parts.append(m.group(2))
        return seg_parts, dec_txt

    @torch.no_grad()
    def reencode_chunk_ids(self, token_ids: List[int]) -> torch.Tensor:
        from dlm.models.phase2_colar import sqrt_mean_pool_chunk

        t_tensor = torch.tensor(token_ids, device=self.device, dtype=torch.long)
        tok_embs = self.emb_layer(t_tensor).float()
        return (sqrt_mean_pool_chunk(tok_embs) / self.embeds_std).detach()

    @torch.no_grad()
    def _rollout_internal(
        self,
        question: str,
        intervene_t_1based: Optional[int] = None,
        replacement_z: Optional[torch.Tensor] = None,
        force_stop_k: Optional[int] = None,
        max_steps_override: Optional[int] = None,
        generate_answer: bool = True,
        save_latents: bool = True,
        save_h: bool = False,
        save_lm_logits: bool = False,
        save_prefix_embeds: bool = False,
        latent_temperature: float = 0.0,
        do_sample_answer: bool = False,
        answer_temperature: float = 0.7,
        seed: Optional[int] = None,
    ) -> Tuple[IntervenedRollout, List[torch.Tensor]]:
        if seed is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        q_embeds = self._question_embeds(question)
        L_q = q_embeds.shape[1]
        q_mask = torch.ones((1, L_q), device=self.device, dtype=torch.long)
        q_pos = torch.arange(L_q, device=self.device, dtype=torch.long).unsqueeze(0)

        max_steps = self.max_n_latent_forward
        if max_steps_override is not None:
            max_steps = min(max_steps, int(max_steps_override))
        if force_stop_k is not None:
            max_steps = int(force_stop_k)

        was_cache = getattr(self.model.llm.config, "use_cache", False)
        self.model.llm.config.use_cache = True
        z_out: List[torch.Tensor] = []
        h_by_step: Dict[int, torch.Tensor] = {}
        lm_by_step: Dict[int, torch.Tensor] = {}
        pref_by_step: Dict[int, torch.Tensor] = {}
        all_embeds = [q_embeds]
        n_lat = 0
        try:
            outputs = self.model.llm(
                inputs_embeds=q_embeds,
                attention_mask=q_mask,
                position_ids=q_pos,
                use_cache=True,
                output_hidden_states=True,
            )
            past_kv = outputs.past_key_values
            cur_mask = q_mask
            cur_pos = q_pos[:, -1:]

            for step_idx in range(1, max_steps + 1):
                h_last = outputs.hidden_states[-1][:, -1:, :].float()
                dist = self.model.latent_policy(h_last, temperature=max(latent_temperature, 1e-6))
                sample_val = dist.mean if latent_temperature == 0.0 else dist.rsample()

                if intervene_t_1based is not None and step_idx == intervene_t_1based:
                    assert replacement_z is not None
                    sample_val = replacement_z.to(device=self.device, dtype=sample_val.dtype).view_as(sample_val)

                if self.model.use_c2:
                    lat_embed = (self.model.latent_policy.combine_slots(sample_val) * self.embeds_std).to(self.dtype)
                else:
                    lat_embed = (sample_val * self.embeds_std).to(self.dtype)

                all_embeds.append(lat_embed)
                if save_latents:
                    z_out.append(sample_val[0, 0].detach().float().cpu())
                cur_mask = torch.cat([cur_mask, torch.ones((1, 1), device=self.device, dtype=torch.long)], dim=1)
                cur_pos = cur_pos + 1
                n_lat += 1

                outputs = self.model.llm(
                    inputs_embeds=lat_embed,
                    attention_mask=cur_mask,
                    position_ids=cur_pos,
                    past_key_values=past_kv,
                    use_cache=True,
                    output_hidden_states=True,
                )
                past_kv = outputs.past_key_values

                if save_h:
                    h_by_step[step_idx] = outputs.hidden_states[-1][0, -1, :].detach().float().cpu()
                if save_lm_logits:
                    lm_by_step[step_idx] = outputs.logits[0, -1, :].detach().float().cpu()
                if save_prefix_embeds:
                    pref_by_step[step_idx] = torch.cat(all_embeds, dim=1).detach()

                if force_stop_k is None and max_steps_override is None:
                    next_tok = int(outputs.logits[0, -1].argmax().item())
                    if next_tok == self.sep_id:
                        break

            pred_raw = ""
            if generate_answer:
                full_embeds = torch.cat(all_embeds + [self.sep_emb], dim=1)
                compact_mask = torch.ones((1, full_embeds.shape[1]), device=self.device, dtype=torch.long)
                gen_kwargs: Dict[str, Any] = {
                    "max_new_tokens": self.max_new_tokens,
                    "do_sample": do_sample_answer,
                    "pad_token_id": self.tok.pad_token_id,
                    "eos_token_id": self.tok.eos_token_id,
                }
                if do_sample_answer:
                    gen_kwargs["top_p"] = 0.9
                    gen_kwargs["temperature"] = answer_temperature
                pred_ids = self.model.llm.generate(
                    inputs_embeds=full_embeds,
                    attention_mask=compact_mask,
                    **gen_kwargs,
                )
                pred_raw = self.tok.decode(pred_ids[0], skip_special_tokens=True)
        finally:
            self.model.llm.config.use_cache = was_cache

        pred_ext, pred_num = canonical_pred_str(pred_raw, self.dataset)
        return (
            IntervenedRollout(
                pred_raw=pred_raw,
                pred_extracted=pred_ext,
                pred_num=pred_num,
                correct=False,
                n_latent=n_lat,
                h_by_step=h_by_step,
                lm_logits_by_step=lm_by_step,
                prefix_embeds_by_step=pref_by_step,
            ),
            z_out,
        )

    @torch.no_grad()
    def get_baseline(self, idx: int, example: Any, save_h: bool = False) -> BaselineTrace:
        ro, z_list = self._rollout_internal(example.question, generate_answer=True, save_latents=True, save_h=save_h)
        ct, dt = self.decode_chunks_from_z(z_list)
        vi = score_decoded_trace_validity(dt) if dt else {"n_pred_steps": 0, "n_valid_steps": 0, "valid_frac": 0.0, "is_all_valid": False}
        role_tags = [classify_chunk_role(c) for c in ct] if ct else []
        correct = check_correct(ro.pred_extracted, example, self.dataset)
        h_list = [ro.h_by_step[k].to(torch.float16) for k in sorted(ro.h_by_step.keys())]
        return BaselineTrace(
            idx=idx,
            question=example.question,
            gold_answer=str(example.answer).strip(),
            n_gold_steps=len(example.steps),
            n_gold_latents=self.compute_n_gold_latents(example),
            pred_raw=ro.pred_raw,
            pred_extracted=ro.pred_extracted,
            pred_num=ro.pred_num,
            correct=correct,
            n_latent=ro.n_latent,
            z_list=z_list,
            h_list=h_list,
            decoded_chunks=ct,
            decoded_trace=dt,
            role_tags=role_tags,
            valid_frac=vi["valid_frac"],
            n_pred_steps=vi["n_pred_steps"],
            n_valid_steps=vi["n_valid_steps"],
            is_all_valid=vi["is_all_valid"],
        )

    @torch.no_grad()
    def run_intervened(
        self,
        example: Any,
        step_t: int,
        replacement: Optional[torch.Tensor],
        stop_after_s: Optional[int] = None,
        readout: str = "generate",
        post_proj_zero: bool = False,
        decode_trace: bool = False,
    ) -> IntervenedRollout:
        ro, z_list = self._rollout_internal(
            example.question,
            intervene_t_1based=step_t,
            replacement_z=replacement,
            max_steps_override=stop_after_s,
            generate_answer=(readout == "generate"),
            save_latents=decode_trace,
            save_prefix_embeds=(readout == "answer_tf"),
        )
        ro.correct = check_correct(ro.pred_extracted, example, self.dataset)
        if decode_trace and z_list and self.probe is not None:
            ct, dt = self.decode_chunks_from_z(z_list)
            vi = score_decoded_trace_validity(dt)
            ro.decoded_chunks = ct
            ro.decoded_trace = dt
            ro.valid_frac = vi["valid_frac"]
            ro.n_pred_steps = vi["n_pred_steps"]
            ro.n_valid_steps = vi["n_valid_steps"]
        return ro

    @torch.no_grad()
    def early_stop(self, example: Any, k: int, need_prefix_embeds: bool = False) -> IntervenedRollout:
        ro, _ = self._rollout_internal(
            example.question,
            force_stop_k=k,
            generate_answer=True,
            save_latents=False,
            save_h=True,
            save_prefix_embeds=need_prefix_embeds,
        )
        ro.correct = check_correct(ro.pred_extracted, example, self.dataset)
        return ro

    @torch.no_grad()
    def answer_tf_logits(self, prefix_embeds: torch.Tensor, answer_str: str) -> Tuple[torch.Tensor, List[int]]:
        tail_ids, tgt_ids = self._split_answer_tail_and_target(self.tok, answer_str, is_joined_colon=True)
        tail_emb = self.emb_layer(torch.tensor(tail_ids, device=self.device, dtype=torch.long)).unsqueeze(0)
        full_tail = torch.cat([self.sep_emb, tail_emb], dim=1)
        return self._compute_tf_answer_logits(self.model.llm, self.emb_layer, prefix_embeds, full_tail, tgt_ids), tgt_ids

    @torch.no_grad()
    def get_prefix_embeds_trace(self, question: str, max_s: int) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
        ro, _ = self._rollout_internal(
            question,
            max_steps_override=max_s,
            generate_answer=False,
            save_latents=False,
            save_h=True,
            save_prefix_embeds=True,
        )
        return ro.prefix_embeds_by_step, ro.h_by_step, {}

    @torch.no_grad()
    def get_prompt_only_prefix_embeds(self, question: str) -> torch.Tensor:
        return self._question_embeds(question)


class CODIAdapter(BaseCausalAdapter):
    """Adapter for CODI (fixed k=6 continuous thoughts; honors legacy and faithful recipes)."""

    def __init__(self, model_key: str, spec: Mapping[str, Any], model_name: str, device: torch.device, dtype: torch.dtype):
        super().__init__(model_key, spec, device, dtype)
        from dlm.train.train_codi import build_codi_model, faithful_codi_kwargs

        run_dir = Path(spec["run_dir"])
        ck = torch.load(run_dir / str(spec["ckpt_file"]), map_location="cpu", weights_only=False)
        self.cfg = dict(ck.get("cfg", {}))
        self.spec = dict(spec)
        metrics = run_dir / f"metrics_{spec['dataset']}.json"
        self.spec["expected_acc"] = json.loads(metrics.read_text())["answer_accuracy"]
        self.model = build_codi_model(
            model_name=model_name,
            base_dtype=dtype,
            device=device,
            gradient_checkpointing=False,
            **faithful_codi_kwargs(self.cfg),
        )
        self.model.load_state_dict(ck["state_dict"], strict=False)
        self.model.eval()
        self.tok = self.model.tokenizer
        self.emb_layer = self.model.get_input_embeddings()
        self.n_latents = int(self.model.n_latents)
        self.max_k_cap = self.n_latents
        self.pref_t = torch.tensor(self.model.prefix_ids, device=device, dtype=torch.long).unsqueeze(0)
        self.generate_from_eot = bool(getattr(self.model, "generate_from_eot", False))
        self.logit_limit = self.model.decode_vocab_limit
        self.max_new_tokens = self.model.decode_budget

    def _prefix_embeds(self, question: str) -> torch.Tensor:
        if hasattr(self.model, "_encode_question"):
            q_ids = self.model._encode_question(question)
        else:
            q_ids = list(self.tok.encode(self.model.question_template.format(question.strip()), add_special_tokens=bool(getattr(self.model, "use_bos", False))))
        q_t = torch.tensor(q_ids, device=self.device, dtype=torch.long).unsqueeze(0)
        q_emb = self.emb_layer(q_t)
        bot = self.model.bot_embed.to(self.dtype)
        return torch.cat([q_emb, bot], dim=1)

    def _tail_embeds(self) -> torch.Tensor:
        eot = self.model.eot_embed.to(self.dtype)
        if getattr(self.model, "generate_from_eot", False):
            return eot
        pref_emb = self.emb_layer(self.pref_t)
        return torch.cat([eot, pref_emb], dim=1)

    def _tf_tail_embeds(self) -> torch.Tensor:
        """Teacher-forced answer prefix tail (always includes prefix_ids so candidate logP excludes shared prefix)."""
        eot = self.model.eot_embed.to(self.dtype)
        pref_emb = self.emb_layer(self.pref_t)
        return torch.cat([eot, pref_emb], dim=1)

    def _encode_codi_target_ids(self, answer_str: str) -> List[int]:
        eos_id = int(self.tok.eos_token_id)
        if hasattr(self.model, "_encode_answer_with_distill_offset"):
            a_core, _ = self.model._encode_answer_with_distill_offset(answer_str)
            return list(a_core) + [eos_id]
        ans_clean = str(answer_str).strip()
        ans_text = f" {ans_clean}" if bool(getattr(self.model, "leading_space_answer", False)) else ans_clean
        return list(self.tok.encode(ans_text, add_special_tokens=False)) + [eos_id]

    @torch.no_grad()
    def _rollout_internal(
        self,
        question: str,
        intervene_t_1based: Optional[int] = None,
        replacement_z: Optional[torch.Tensor] = None,
        force_stop_k: Optional[int] = None,
        max_steps_override: Optional[int] = None,
        generate_answer: bool = True,
        save_latents: bool = True,
        save_h: bool = False,
        save_lm_logits: bool = False,
        save_prefix_embeds: bool = False,
        do_sample_answer: bool = False,
        answer_temperature: float = 0.7,
        seed: Optional[int] = None,
    ) -> Tuple[IntervenedRollout, List[torch.Tensor]]:
        if seed is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        prefix_embeds = self._prefix_embeds(question)
        L_p = prefix_embeds.shape[1]
        cur_mask = torch.ones((1, L_p), device=self.device, dtype=torch.long)
        cur_pos = torch.arange(L_p, device=self.device, dtype=torch.long).unsqueeze(0)

        max_steps = self.n_latents
        if max_steps_override is not None:
            max_steps = min(max_steps, int(max_steps_override))
        if force_stop_k is not None:
            max_steps = min(self.n_latents, int(force_stop_k))

        was_cache = getattr(self.model.llm.config, "use_cache", False)
        self.model.llm.config.use_cache = True
        z_out: List[torch.Tensor] = []
        h_by_step: Dict[int, torch.Tensor] = {}
        lm_by_step: Dict[int, torch.Tensor] = {}
        pref_by_step: Dict[int, torch.Tensor] = {}
        all_embeds = [prefix_embeds]
        try:
            out = self.model.llm(
                inputs_embeds=prefix_embeds,
                attention_mask=cur_mask,
                position_ids=cur_pos,
                use_cache=True,
                output_hidden_states=True,
            )
            past_kv = out.past_key_values
            pos_last = cur_pos[:, -1:]
            z = self.model.prj(out.hidden_states[-1][:, -1:, :].float()).to(self.dtype)

            for step_idx in range(1, max_steps + 1):
                if intervene_t_1based is not None and step_idx == intervene_t_1based:
                    assert replacement_z is not None
                    z = replacement_z.to(device=self.device, dtype=self.dtype).view_as(z)

                if save_latents:
                    z_out.append(z[0, 0].detach().float().cpu())
                all_embeds.append(z)
                cur_mask = torch.cat([cur_mask, torch.ones((1, 1), device=self.device, dtype=torch.long)], dim=1)
                pos_last = pos_last + 1
                out = self.model.llm(
                    inputs_embeds=z,
                    attention_mask=cur_mask,
                    position_ids=pos_last,
                    past_key_values=past_kv,
                    use_cache=True,
                    output_hidden_states=True,
                )
                past_kv = out.past_key_values

                if save_h:
                    h_by_step[step_idx] = out.hidden_states[-1][0, -1, :].detach().float().cpu()
                if save_lm_logits:
                    lm_by_step[step_idx] = out.logits[0, -1, :].detach().float().cpu()
                if save_prefix_embeds:
                    pref_by_step[step_idx] = torch.cat(all_embeds, dim=1).detach()

                if step_idx < max_steps:
                    z = self.model.prj(out.hidden_states[-1][:, -1:, :].float()).to(self.dtype)

            pred_raw = ""
            if generate_answer:
                tail = self._tail_embeds()
                tail_len = tail.shape[1]
                tail_mask = torch.ones((1, tail_len), device=self.device, dtype=torch.long)
                cur_mask = torch.cat([cur_mask, tail_mask], dim=1)
                tail_pos = pos_last + torch.cumsum(tail_mask, dim=1)
                out = self.model.llm(
                    inputs_embeds=tail,
                    attention_mask=cur_mask,
                    position_ids=tail_pos,
                    past_key_values=past_kv,
                    use_cache=True,
                )
                past_kv = out.past_key_values
                pos_last = tail_pos[:, -1:]
                eos_id = int(self.tok.eos_token_id)
                gen_tokens: List[int] = []
                for _ in range(self.max_new_tokens):
                    logits_last = out.logits[0, -1].float()
                    if self.logit_limit is not None:
                        logits_last = logits_last[: self.logit_limit]
                    if do_sample_answer:
                        probs = F.softmax(logits_last / max(1e-6, answer_temperature), dim=-1)
                        nxt = int(torch.multinomial(probs, 1).item())
                    else:
                        nxt = int(logits_last.argmax().item())
                    gen_tokens.append(nxt)
                    if nxt == eos_id:
                        break
                    cur_mask = torch.cat([cur_mask, torch.ones((1, 1), device=self.device, dtype=torch.long)], dim=1)
                    pos_last = pos_last + 1
                    nxt_emb = self.emb_layer(torch.tensor([[nxt]], device=self.device, dtype=torch.long))
                    out = self.model.llm(
                        inputs_embeds=nxt_emb,
                        attention_mask=cur_mask,
                        position_ids=pos_last,
                        past_key_values=past_kv,
                        use_cache=True,
                    )
                    past_kv = out.past_key_values
                pred_raw = self.tok.decode(gen_tokens, skip_special_tokens=True)
        finally:
            self.model.llm.config.use_cache = was_cache

        pred_ext, pred_num = canonical_pred_str(pred_raw, self.dataset)
        return (
            IntervenedRollout(
                pred_raw=pred_raw,
                pred_extracted=pred_ext,
                pred_num=pred_num,
                correct=False,
                n_latent=max_steps,
                h_by_step=h_by_step,
                lm_logits_by_step=lm_by_step,
                prefix_embeds_by_step=pref_by_step,
            ),
            z_out,
        )

    @torch.no_grad()
    def get_baseline(self, idx: int, example: Any, save_h: bool = False) -> BaselineTrace:
        ro, z_list = self._rollout_internal(example.question, generate_answer=True, save_latents=True, save_h=save_h)
        correct = check_correct(ro.pred_extracted, example, self.dataset)
        h_list = [ro.h_by_step[k].to(torch.float16) for k in sorted(ro.h_by_step.keys())]
        return BaselineTrace(
            idx=idx,
            question=example.question,
            gold_answer=str(example.answer).strip(),
            n_gold_steps=len(example.steps),
            n_gold_latents=self.n_latents,
            pred_raw=ro.pred_raw,
            pred_extracted=ro.pred_extracted,
            pred_num=ro.pred_num,
            correct=correct,
            n_latent=ro.n_latent,
            z_list=z_list,
            h_list=h_list,
        )

    @torch.no_grad()
    def run_intervened(
        self,
        example: Any,
        step_t: int,
        replacement: Optional[torch.Tensor],
        stop_after_s: Optional[int] = None,
        readout: str = "generate",
        post_proj_zero: bool = False,
        decode_trace: bool = False,
    ) -> IntervenedRollout:
        ro, _ = self._rollout_internal(
            example.question,
            intervene_t_1based=step_t,
            replacement_z=replacement,
            max_steps_override=stop_after_s,
            generate_answer=(readout == "generate"),
            save_latents=False,
            save_lm_logits=(readout == "lm_head"),
            save_prefix_embeds=(readout == "answer_tf"),
        )
        ro.correct = check_correct(ro.pred_extracted, example, self.dataset)
        return ro

    @torch.no_grad()
    def early_stop(self, example: Any, k: int, need_prefix_embeds: bool = False) -> IntervenedRollout:
        ro, _ = self._rollout_internal(
            example.question,
            force_stop_k=k,
            generate_answer=True,
            save_latents=False,
            save_h=True,
            save_prefix_embeds=need_prefix_embeds,
        )
        ro.correct = check_correct(ro.pred_extracted, example, self.dataset)
        return ro

    @torch.no_grad()
    def answer_tf_logits(self, prefix_embeds: torch.Tensor, answer_str: str) -> Tuple[torch.Tensor, List[int]]:
        tail = self._tf_tail_embeds()
        tgt_ids = self._encode_codi_target_ids(answer_str)
        return self._compute_tf_answer_logits(self.model.llm, self.emb_layer, prefix_embeds, tail, tgt_ids), tgt_ids

    @torch.no_grad()
    def get_prefix_embeds_trace(self, question: str, max_s: int) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
        ro, _ = self._rollout_internal(
            question,
            max_steps_override=max_s,
            generate_answer=False,
            save_latents=False,
            save_h=True,
            save_lm_logits=True,
            save_prefix_embeds=True,
        )
        return ro.prefix_embeds_by_step, ro.h_by_step, ro.lm_logits_by_step

    @torch.no_grad()
    def get_prompt_only_prefix_embeds(self, question: str) -> torch.Tensor:
        return self._prefix_embeds(question)


class CoTSFTAdapter(BaseCausalAdapter):
    """Adapter for explicit CoT-SFT (PeftModel LoRA on Llama-3.2-1B-Instruct).

    Hook point: Layer-0 input embedding stream (`inputs_embeds[:, span_start:span_end, :]`),
    matching causal-latent-cot's `common/models/hf_model.py:106` (which mutates `inputs_embeds`
    before layer 0 so ALL downstream KV states genuinely feel the perturbation!).
    Unlike `hf_model.py`, our intervention vectors `E_t` live in the SAME layer-0 embedding
    space, guaranteeing exact no-op invariance: `do(span_t <- baseline_E_t) == baseline`.
    """

    HOOK_DESCRIPTION = "layer_0_inputs_embeds_span (matching causal-latent-cot common/models/hf_model.py:106, consistent embedding space)"

    def __init__(self, model_key: str, spec: Mapping[str, Any], model_name: str, device: torch.device, dtype: torch.dtype):
        super().__init__(model_key, spec, device, dtype)
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        ckpt_dir = Path(spec["run_dir"]) / str(spec["ckpt_file"])
        self.tok = AutoTokenizer.from_pretrained(model_name)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        base = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
        self.model = PeftModel.from_pretrained(base, str(ckpt_dir)).to(device)
        self.model.eval()
        self.emb_layer = self.model.get_input_embeddings()

    def _map_cot_step_token_spans(self, gen_ids: Sequence[int]) -> List[Tuple[int, int, str]]:
        """Map <<expr=val>> spans before '####' directly to exact token indices inside `gen_ids`."""
        eos_id = self.tok.eos_token_id
        active_ids: List[int] = []
        for tid in gen_ids:
            if eos_id is not None and int(tid) == int(eos_id):
                break
            active_ids.append(int(tid))
        if not active_ids:
            return []

        # Incremental decode tracks exact end char offset of each token in active_ids.
        cum_lens: List[int] = []
        full_text = ""
        for i in range(len(active_ids)):
            full_text = self.tok.decode(active_ids[: i + 1], skip_special_tokens=True)
            cum_lens.append(len(full_text))

        cutoff = full_text.find("####")
        search_text = full_text[:cutoff] if cutoff >= 0 else full_text

        spans: List[Tuple[int, int, str]] = []
        for m in _STEP_SPAN_RE.finditer(search_text):
            c_start, c_end = m.start(), m.end()
            t_start = next((i for i, cl in enumerate(cum_lens) if cl > c_start), None)
            t_end_incl = next((i for i, cl in enumerate(cum_lens) if cl >= c_end), None)
            if t_start is None or t_end_incl is None or t_end_incl < t_start:
                continue
            spans.append((t_start, t_end_incl + 1, m.group(0)))
        return spans[: self.max_k_cap]

    @torch.no_grad()
    def get_baseline(self, idx: int, example: Any, save_h: bool = False) -> BaselineTrace:
        enc = self.tok([example.prompt], return_tensors="pt", add_special_tokens=True).to(self.device)
        p_len = int(enc["input_ids"].shape[1])
        self.model.config.use_cache = True
        with torch.amp.autocast("cuda", dtype=self.dtype, enabled=(self.device.type == "cuda")):
            gen_ids = self.model.generate(
                **enc,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tok.pad_token_id,
                eos_token_id=self.tok.eos_token_id,
            )
        gen_only = [int(x) for x in gen_ids[0, p_len:].cpu().tolist()]
        pred_raw = self.tok.decode(gen_only, skip_special_tokens=True)
        pred_ext, pred_num = canonical_pred_str(pred_raw, self.dataset)
        correct = bool(score_prediction(pred_raw, example.steps, example.answer).answer_correct)

        spans = self._map_cot_step_token_spans(gen_only)
        # Collect mean layer-0 input token embedding per step span (shape (H,) float32 on CPU).
        z_list: List[torch.Tensor] = []
        span_embs: List[torch.Tensor] = []
        if spans:
            gen_t = torch.tensor(gen_only, device=self.device, dtype=torch.long).unsqueeze(0)
            all_e = self.emb_layer(gen_t)[0].float().cpu()
            for t_s, t_e, _ in spans:
                seg = all_e[t_s:t_e]
                span_embs.append(seg)
                z_list.append(seg.mean(dim=0))

        vi = score_decoded_trace_validity(pred_raw.split("####")[0])
        return BaselineTrace(
            idx=idx,
            question=example.question,
            gold_answer=str(example.answer).strip(),
            n_gold_steps=len(example.steps),
            n_gold_latents=len(example.steps),
            pred_raw=pred_raw,
            pred_extracted=pred_ext,
            pred_num=pred_num,
            correct=correct,
            n_latent=len(spans),
            z_list=z_list,
            decoded_chunks=[s[2] for s in spans],
            decoded_trace=" ".join(s[2] for s in spans),
            role_tags=["cot_step"] * len(spans),
            valid_frac=vi["valid_frac"],
            n_pred_steps=vi["n_pred_steps"],
            n_valid_steps=vi["n_valid_steps"],
            is_all_valid=vi["is_all_valid"],
            cot_gen_ids=gen_only,
            cot_step_spans=spans,
            meta={"span_embs": span_embs, "prompt_ids": [int(x) for x in enc["input_ids"][0].cpu().tolist()]},
        )

    @torch.no_grad()
    def _build_perturbed_embeds(
        self,
        prompt_ids: Sequence[int],
        gen_ids_prefix: Sequence[int],
        span_start: int,
        span_end: int,
        operator: str,
        mu_vec: Optional[torch.Tensor],
    ) -> torch.Tensor:
        full_ids = list(prompt_ids) + list(gen_ids_prefix)
        t_ids = torch.tensor(full_ids, device=self.device, dtype=torch.long).unsqueeze(0)
        embeds = self.emb_layer(t_ids).clone()
        p_len = len(prompt_ids)
        s0 = p_len + span_start
        s1 = p_len + span_end
        if operator == "noop":
            pass
        elif operator == "zero":
            embeds[:, s0:s1, :] = 0.0
        elif operator == "mean_step":
            assert mu_vec is not None
            embeds[:, s0:s1, :] = mu_vec.to(device=self.device, dtype=embeds.dtype).view(1, 1, -1)
        else:
            raise ValueError(f"Unsupported CoT-SFT operator: {operator}")
        return embeds

    @torch.no_grad()
    def run_cot_rq1(
        self,
        example: Any,
        base_trace: BaselineTrace,
        step_t_1based: int,
        operator: str,
        mu_vec: Optional[torch.Tensor],
    ) -> IntervenedRollout:
        t_s, t_e, _ = base_trace.cot_step_spans[step_t_1based - 1]
        prompt_ids = base_trace.meta["prompt_ids"]
        gen_prefix = base_trace.cot_gen_ids[:t_e]
        embeds = self._build_perturbed_embeds(prompt_ids, gen_prefix, t_s, t_e, operator, mu_vec)
        attn = torch.ones((1, embeds.shape[1]), device=self.device, dtype=torch.long)
        rem = max(1, self.max_new_tokens - t_e)
        self.model.config.use_cache = True
        with torch.amp.autocast("cuda", dtype=self.dtype, enabled=(self.device.type == "cuda")):
            new_ids = self.model.generate(
                inputs_embeds=embeds,
                attention_mask=attn,
                max_new_tokens=rem,
                do_sample=False,
                pad_token_id=self.tok.pad_token_id,
                eos_token_id=self.tok.eos_token_id,
            )
        new_toks = [int(x) for x in new_ids[0].cpu().tolist()]
        full_pred = self.tok.decode(gen_prefix + new_toks, skip_special_tokens=True)
        pred_ext, pred_num = canonical_pred_str(full_pred, self.dataset)
        correct = bool(score_prediction(full_pred, example.steps, example.answer).answer_correct)
        vi = score_decoded_trace_validity(full_pred.split("####")[0])
        return IntervenedRollout(
            pred_raw=full_pred,
            pred_extracted=pred_ext,
            pred_num=pred_num,
            correct=correct,
            n_latent=len(base_trace.cot_step_spans),
            valid_frac=vi["valid_frac"],
            n_pred_steps=vi["n_pred_steps"],
            n_valid_steps=vi["n_valid_steps"],
        )

    @torch.no_grad()
    def cot_rq2_tf_logits(
        self,
        base_trace: BaselineTrace,
        step_s_1based: int,
        step_t_1based: Optional[int],
        operator: str,
        mu_vec: Optional[torch.Tensor],
        gold_answer: str,
    ) -> Tuple[torch.Tensor, List[int]]:
        """Compute gold-answer TF logits after step `s` with optional layer-0 perturbation at `t < s`."""
        _, s_end, _ = base_trace.cot_step_spans[step_s_1based - 1]
        prompt_ids = base_trace.meta["prompt_ids"]
        prefix_gen_ids = base_trace.cot_gen_ids[:s_end]
        prefix_text = self.tok.decode(prefix_gen_ids, skip_special_tokens=True)

        # Match exact format_target BPE join (handles '>>' + '\n' -> '>>\n' token 40171 in Llama-3.2!).
        eos_id = int(self.tok.eos_token_id)
        if len(prefix_gen_ids) >= 1:
            last_tok_str = self.tok.decode([prefix_gen_ids[-1]])
            b_no = list(self.tok.encode(last_tok_str + "\n#### ", add_special_tokens=False))
            b_with = list(self.tok.encode(last_tok_str + f"\n#### {gold_answer}", add_special_tokens=False)) + [eos_id]
            if len(b_no) >= 1 and len(b_with) > len(b_no) and b_with[: len(b_no)] == b_no:
                base_pref_ids = list(prefix_gen_ids[:-1]) + [b_no[0]]
                tail_ids = b_no[1:]
                tgt_ids = b_with[len(b_no) :]
            else:
                base_pref_ids = list(prefix_gen_ids)
                tail_ids = list(self.tok.encode("\n#### ", add_special_tokens=False))
                tgt_ids = list(self.tok.encode(str(gold_answer).strip(), add_special_tokens=False)) + [eos_id]
        else:
            base_pref_ids = []
            tail_ids = list(self.tok.encode("\n#### ", add_special_tokens=False))
            tgt_ids = list(self.tok.encode(str(gold_answer).strip(), add_special_tokens=False)) + [eos_id]

        if not tgt_ids:
            tgt_ids = [eos_id]

        # Build layer-0 prefix embeds with optional intervention at span t (strictly < s_end - 1!).
        full_p_ids = list(prompt_ids) + base_pref_ids
        p_t = torch.tensor(full_p_ids, device=self.device, dtype=torch.long).unsqueeze(0)
        pref_emb = self.emb_layer(p_t).clone()
        if step_t_1based is not None and operator != "noop":
            t_s, t_e, _ = base_trace.cot_step_spans[step_t_1based - 1]
            p_len = len(prompt_ids)
            if operator == "zero":
                pref_emb[:, p_len + t_s : p_len + t_e, :] = 0.0
            elif operator == "mean_step":
                assert mu_vec is not None
                pref_emb[:, p_len + t_s : p_len + t_e, :] = mu_vec.to(device=self.device, dtype=pref_emb.dtype).view(1, 1, -1)

        tail_emb = self.emb_layer(torch.tensor(tail_ids, device=self.device, dtype=torch.long)).unsqueeze(0)
        return self._compute_tf_answer_logits(self.model, self.emb_layer, pref_emb, tail_emb, tgt_ids), tgt_ids


def load_adapter(model_key: str, model_name: str, device: torch.device, dtype: torch.dtype) -> BaseCausalAdapter:
    if model_key not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model key {model_key!r}. Available: {sorted(MODEL_REGISTRY.keys())}")
    spec = MODEL_REGISTRY[model_key]
    fam = spec["family"]
    if fam == "route_b":
        return RouteBAdapter(model_key, spec, model_name, device, dtype)
    if fam == "colar":
        return Phase2CoLaRAdapter(model_key, spec, model_name, device, dtype)
    if fam == "codi":
        return CODIAdapter(model_key, spec, model_name, device, dtype)
    if fam == "cot_sft":
        return CoTSFTAdapter(model_key, spec, model_name, device, dtype)
    raise ValueError(f"Unknown family: {fam}")


# ---------------------------------------------------------------------------
# Mode Runners
# ---------------------------------------------------------------------------


def _serialize_baseline(bt: BaselineTrace) -> Dict[str, Any]:
    return {
        "idx": bt.idx,
        "question": bt.question,
        "gold_answer": bt.gold_answer,
        "n_gold_steps": bt.n_gold_steps,
        "n_gold_latents": bt.n_gold_latents,
        "pred_raw": bt.pred_raw,
        "pred_extracted": bt.pred_extracted,
        "pred_num": bt.pred_num,
        "correct": bt.correct,
        "n_latent": bt.n_latent,
        "decoded_chunks": bt.decoded_chunks,
        "decoded_trace": bt.decoded_trace,
        "role_tags": bt.role_tags,
        "valid_frac": bt.valid_frac,
        "n_pred_steps": bt.n_pred_steps,
        "n_valid_steps": bt.n_valid_steps,
        "is_all_valid": bt.is_all_valid,
        "cot_gen_ids": bt.cot_gen_ids,
        "cot_step_spans": [list(s) for s in bt.cot_step_spans],
        "prompt_ids": bt.meta.get("prompt_ids", []),
    }


def _reconstruct_baseline_trace(row: Mapping[str, Any], z_list: Optional[List[torch.Tensor]] = None) -> BaselineTrace:
    spans = [tuple(x) for x in row.get("cot_step_spans", [])]
    return BaselineTrace(
        idx=int(row["idx"]),
        question=str(row["question"]),
        gold_answer=str(row["gold_answer"]),
        n_gold_steps=int(row["n_gold_steps"]),
        n_gold_latents=int(row.get("n_gold_latents", row["n_gold_steps"])),
        pred_raw=str(row["pred_raw"]),
        pred_extracted=str(row["pred_extracted"]),
        pred_num=row.get("pred_num"),
        correct=bool(row["correct"]),
        n_latent=int(row["n_latent"]),
        z_list=z_list or [],
        decoded_chunks=list(row.get("decoded_chunks", [])),
        decoded_trace=str(row.get("decoded_trace", "")),
        role_tags=list(row.get("role_tags", [])),
        valid_frac=float(row.get("valid_frac", 0.0)),
        n_pred_steps=int(row.get("n_pred_steps", 0)),
        n_valid_steps=int(row.get("n_valid_steps", 0)),
        is_all_valid=bool(row.get("is_all_valid", False)),
        cot_gen_ids=[int(x) for x in row.get("cot_gen_ids", [])],
        cot_step_spans=[(int(s[0]), int(s[1]), str(s[2])) for s in spans],
        meta={"prompt_ids": [int(x) for x in row.get("prompt_ids", [])]},
    )


def run_cache_mode(
    adapter: BaseCausalAdapter,
    out_dir: Path,
    max_n: Optional[int] = None,
    reconcile_tol_pp: float = 1.0,
    compute_val_means: bool = True,
) -> Dict[str, Any]:
    """Run deterministic baseline cache on Val (for mu_t) and Test (for reconciliation & reuse)."""
    splits = load_dataset_splits(adapter.dataset)
    test_exs = list(splits["test"])
    val_exs = list(splits["validation"])
    if max_n is not None:
        test_exs = test_exs[:max_n]
        val_exs = val_exs[:max_n]

    t0 = time.perf_counter()
    # 1. Validation split means (strictly no test leakage!)
    val_means_info: Dict[str, Any] = {}
    if compute_val_means and adapter.dataset == "gsm8k":
        sums_by_step: Dict[int, torch.Tensor] = {}
        cnts_by_step: Dict[int, int] = {}
        global_sum: Optional[torch.Tensor] = None
        global_cnt = 0
        val_rows: List[Dict[str, Any]] = []
        for idx, ex in enumerate(val_exs):
            bt = adapter.get_baseline(idx, ex, save_h=False)
            val_rows.append(_serialize_baseline(bt))
            if adapter.family == "cot_sft":
                # Average all layer-0 token embeddings inside step span t on Val.
                for s0, seg in enumerate(bt.meta.get("span_embs", [])):
                    t1 = s0 + 1
                    seg_f = seg.double()
                    if t1 not in sums_by_step:
                        sums_by_step[t1] = seg_f.sum(dim=0)
                        cnts_by_step[t1] = int(seg_f.shape[0])
                    else:
                        sums_by_step[t1] += seg_f.sum(dim=0)
                        cnts_by_step[t1] += int(seg_f.shape[0])
                    global_sum = seg_f.sum(dim=0) if global_sum is None else (global_sum + seg_f.sum(dim=0))
                    global_cnt += int(seg_f.shape[0])
            else:
                for s0, z_v in enumerate(bt.z_list):
                    t1 = s0 + 1
                    zf = z_v.double()
                    if t1 not in sums_by_step:
                        sums_by_step[t1] = zf.clone()
                        cnts_by_step[t1] = 1
                    else:
                        sums_by_step[t1] += zf
                        cnts_by_step[t1] += 1
                    global_sum = zf.clone() if global_sum is None else (global_sum + zf)
                    global_cnt += 1
            if (idx + 1) % 100 == 0:
                print(f"[cache:{adapter.model_key}] val {idx+1}/{len(val_exs)} ({time.perf_counter()-t0:.1f}s)", flush=True)

        mu_by_step = {t1: (sums_by_step[t1] / cnts_by_step[t1]).float() for t1 in sorted(sums_by_step.keys())}
        mu_global = (global_sum / max(1, global_cnt)).float() if global_sum is not None else None
        means_path = out_dir / f"{adapter.model_key}_val_means.pt"
        means_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_key": adapter.model_key,
                "split": "validation",
                "n_val_examples": len(val_exs),
                "mu_by_step": mu_by_step,
                "mu_global": mu_global,
                "counts_by_step": cnts_by_step,
                "global_count": global_cnt,
            },
            means_path,
        )
        write_jsonl(out_dir / f"{adapter.model_key}_cache_val.jsonl", val_rows)
        val_acc = sum(1 for r in val_rows if r["correct"]) / max(1, len(val_rows))
        val_means_info = {
            "n_val": len(val_exs),
            "val_acc": val_acc,
            "steps_with_means": sorted(cnts_by_step.keys()),
            "counts_by_step": {str(k): v for k, v in sorted(cnts_by_step.items())},
            "means_path": str(means_path),
        }
        print(f"[cache:{adapter.model_key}] Val done: n={len(val_exs)} acc={val_acc*100:.2f}% steps={sorted(cnts_by_step.keys())}", flush=True)

    # 2. Test split baseline cache
    t1_start = time.perf_counter()
    test_rows: List[Dict[str, Any]] = []
    latents_store: List[List[torch.Tensor]] = []
    rpa_tot = rpa_bin = rpa_agree = 0
    for idx, ex in enumerate(test_exs):
        bt = adapter.get_baseline(idx, ex, save_h=False)
        test_rows.append(_serialize_baseline(bt))
        latents_store.append([z.float().cpu() for z in bt.z_list])
        if adapter.family == "route_b" and adapter.dataset == "gsm8k":
            ex_rpa = compute_role_parity_agreement(bt.role_tags)
            rpa_tot += int(ex_rpa["n_total_chunks"])
            rpa_bin += int(ex_rpa["n_binary_classified"])
            rpa_agree += int(ex_rpa["n_agree_with_parity"])
        if (idx + 1) % 200 == 0 or (idx + 1) == len(test_exs):
            acc_so_far = sum(1 for r in test_rows if r["correct"]) / len(test_rows)
            print(
                f"[cache:{adapter.model_key}] test {idx+1}/{len(test_exs)} acc={acc_so_far*100:.2f}% ({time.perf_counter()-t1_start:.1f}s)",
                flush=True,
            )

    write_jsonl(out_dir / f"{adapter.model_key}_cache_test.jsonl", test_rows)
    torch.save(
        {"model_key": adapter.model_key, "z_lists": latents_store},
        out_dir / f"{adapter.model_key}_baseline_latents_test.pt",
    )

    test_acc = sum(1 for r in test_rows if r["correct"]) / max(1, len(test_rows))
    mean_l = sum(r["n_latent"] for r in test_rows) / max(1, len(test_rows))
    expected_acc = float(adapter.spec["expected_acc"])
    alt_expected = adapter.spec.get("alt_expected_acc")
    diff_pp = (test_acc - expected_acc) * 100.0
    alt_diff_pp = ((test_acc - float(alt_expected)) * 100.0) if alt_expected is not None else None
    passed = abs(diff_pp) <= reconcile_tol_pp if max_n is None else True

    summary: Dict[str, Any] = {
        "model_key": adapter.model_key,
        "dataset": adapter.dataset,
        "family": adapter.family,
        "ckpt_path": f"{adapter.spec['run_dir']}/{adapter.spec['ckpt_file']}",
        "n_test": len(test_rows),
        "test_acc": test_acc,
        "expected_acc": expected_acc,
        "diff_pp": diff_pp,
        "alt_expected_acc": alt_expected,
        "alt_diff_pp": alt_diff_pp,
        "reconciliation_passed": passed,
        "mean_n_latent": mean_l,
        "valid_step_rate": (
            sum(r["n_valid_steps"] for r in test_rows) / max(1, sum(r["n_pred_steps"] for r in test_rows))
            if adapter.family in ("route_b", "colar") and adapter.dataset == "gsm8k"
            else None
        ),
        "all_valid_rate_eq100": (
            sum(1 for r in test_rows if r["is_all_valid"]) / max(1, len(test_rows))
            if adapter.family in ("route_b", "colar") and adapter.dataset == "gsm8k"
            else None
        ),
        "val_means": val_means_info,
        "wall_sec": time.perf_counter() - t0,
    }
    if adapter.family == "route_b" and adapter.dataset == "gsm8k":
        summary["role_parity_agreement"] = {
            "n_total_chunks": rpa_tot,
            "n_binary_classified": rpa_bin,
            "n_agree_with_parity": rpa_agree,
            "agreement_binary": (rpa_agree / rpa_bin) if rpa_bin > 0 else float("nan"),
            "agreement_over_all": (rpa_agree / rpa_tot) if rpa_tot > 0 else float("nan"),
            "coverage_binary": (rpa_bin / rpa_tot) if rpa_tot > 0 else float("nan"),
        }
        # Cross-check against outputs/cot_verified_flagged_split.json if present & full test run.
        vfb_p = Path("outputs/cot_verified_flagged_split.json")
        if vfb_p.exists() and max_n is None:
            vfb = json.loads(vfb_p.read_text())
            rb0 = vfb["per_example"]["route_b"]["s0"]
            agree_eq100 = sum(
                1 for r, vr in zip(test_rows, rb0) if bool(r["is_all_valid"]) == bool(vr["accepted_eq100"])
            )
            agree_corr = sum(
                1 for r, vr in zip(test_rows, rb0) if bool(r["correct"]) == bool(vr["correct"])
            )
            summary["cot_verified_split_crosscheck"] = {
                "n_matched": len(rb0),
                "eq100_agreement": agree_eq100 / max(1, len(rb0)),
                "correct_agreement": agree_corr / max(1, len(rb0)),
                "vfb_eq100_rate": sum(1 for vr in rb0 if vr["accepted_eq100"]) / max(1, len(rb0)),
                "our_eq100_rate": sum(1 for r in test_rows if r["is_all_valid"]) / max(1, len(test_rows)),
            }

    atomic_write_text(out_dir / f"{adapter.model_key}_cache_summary.json", json.dumps(summary, indent=2))
    print(
        f"[cache:{adapter.model_key}] Test acc={test_acc*100:.2f}% (expected {expected_acc*100:.2f}%, "
        f"diff={diff_pp:+.2f}pp) | #L={mean_l:.2f} | pass={passed}",
        flush=True,
    )
    return summary


def run_smoke_mode(adapter: BaseCausalAdapter, out_dir: Path, n_smoke: int = 16) -> Dict[str, Any]:
    """Run n_smoke no-op invariance check + CoT-SFT non-zero Flip(t) verification."""
    splits = load_dataset_splits(adapter.dataset)
    exs = list(splits["test"])[:n_smoke]

    max_logit_diff = 0.0
    noop_pred_mismatches = 0
    zero_flips = 0
    zero_trials = 0
    t0 = time.perf_counter()

    for idx, ex in enumerate(exs):
        bt = adapter.get_baseline(idx, ex, save_h=False)
        if bt.n_latent < 1:
            continue
        t_check = min(2, bt.n_latent)

        if adapter.family == "cot_sft":
            if len(bt.cot_step_spans) < 2:
                continue
            # Check no-op invariance on TF answer logits at step s=2 after do(t=1 <- noop)
            base_l, _ = adapter.cot_rq2_tf_logits(bt, step_s_1based=2, step_t_1based=None, operator="noop", mu_vec=None, gold_answer=bt.gold_answer)
            noop_l, _ = adapter.cot_rq2_tf_logits(bt, step_s_1based=2, step_t_1based=1, operator="noop", mu_vec=None, gold_answer=bt.gold_answer)
            diff = float((base_l - noop_l).abs().max().item())
            max_logit_diff = max(max_logit_diff, diff)
            ro_noop = adapter.run_cot_rq1(ex, bt, step_t_1based=1, operator="noop", mu_vec=None)
            if ro_noop.pred_extracted != bt.pred_extracted:
                noop_pred_mismatches += 1
            for t_i in range(1, len(bt.cot_step_spans) + 1):
                ro_z = adapter.run_cot_rq1(ex, bt, step_t_1based=t_i, operator="zero", mu_vec=None)
                zero_trials += 1
                if ro_z.correct != bt.correct:
                    zero_flips += 1
        else:
            z_base_t = bt.z_list[t_check - 1]
            ro_noop = adapter.run_intervened(ex, step_t=t_check, replacement=z_base_t, readout="generate")
            if ro_noop.pred_extracted != bt.pred_extracted:
                noop_pred_mismatches += 1
            # Also check answer_tf logit diff between clean prefix and noop-intervened prefix
            p_clean, _, _ = adapter.get_prefix_embeds_trace(ex.question, max_s=bt.n_latent)
            ro_tf = adapter.run_intervened(ex, step_t=t_check, replacement=z_base_t, stop_after_s=bt.n_latent, readout="answer_tf")
            base_l, _ = adapter.answer_tf_logits(p_clean[bt.n_latent], bt.gold_answer)
            noop_l, _ = adapter.answer_tf_logits(ro_tf.prefix_embeds_by_step[bt.n_latent], bt.gold_answer)
            diff = float((base_l - noop_l).abs().max().item())
            max_logit_diff = max(max_logit_diff, diff)

            # Check zero intervention causes non-trivial flips (sanity)
            ro_z = adapter.run_intervened(ex, step_t=1, replacement=torch.zeros_like(bt.z_list[0]), readout="generate")
            zero_trials += 1
            if ro_z.correct != bt.correct:
                zero_flips += 1

    res = {
        "model_key": adapter.model_key,
        "family": adapter.family,
        "dataset": adapter.dataset,
        "n_smoke": len(exs),
        "max_logit_diff": max_logit_diff,
        "noop_pred_mismatches": noop_pred_mismatches,
        "zero_trials": zero_trials,
        "zero_flips": zero_flips,
        "zero_flip_rate": (zero_flips / max(1, zero_trials)),
        "hook_description": getattr(adapter, "HOOK_DESCRIPTION", adapter.family),
        "wall_sec": time.perf_counter() - t0,
    }
    atomic_write_text(out_dir / f"{adapter.model_key}_smoke.json", json.dumps(res, indent=2))
    print(
        f"[smoke:{adapter.model_key}] max_logit_diff={max_logit_diff:.2e} | "
        f"noop_mismatches={noop_pred_mismatches} | zero_flip={zero_flips}/{zero_trials} ({res['zero_flip_rate']*100:.1f}%) | "
        f"{res['wall_sec']:.1f}s",
        flush=True,
    )
    return res


def run_rq12_mode(
    adapter: BaseCausalAdapter,
    out_dir: Path,
    operators: Sequence[str] = ("zero", "mean_step"),
    max_n: Optional[int] = None,
    post_proj_check_n: int = 100,
) -> Dict[str, Any]:
    """Idea 1: RQ1 Flip(t) + RQ2 W_{t,s} (plus W^LM on Route B and CODI k=6)."""
    if adapter.dataset != "gsm8k":
        raise ValueError("RQ1/RQ2 Idea 1 runs on GSM8K-Aug Test")

    cache_path = out_dir / f"{adapter.model_key}_cache_test.jsonl"
    lat_path = out_dir / f"{adapter.model_key}_baseline_latents_test.pt"
    means_path = out_dir / f"{adapter.model_key}_val_means.pt"
    if not cache_path.exists() or not means_path.exists():
        raise FileNotFoundError(f"Run --mode cache first for {adapter.model_key} (missing {cache_path} or {means_path})")

    cache_rows = read_jsonl(cache_path)
    lat_payload = torch.load(lat_path, map_location="cpu", weights_only=False)
    z_lists = lat_payload["z_lists"]
    means_payload = torch.load(means_path, map_location="cpu", weights_only=False)
    mu_by_step: Dict[int, torch.Tensor] = means_payload["mu_by_step"]
    mu_global: Optional[torch.Tensor] = means_payload["mu_global"]

    test_exs = list(load_dataset_splits(adapter.dataset)["test"])
    if max_n is not None:
        cache_rows = cache_rows[:max_n]
        z_lists = z_lists[:max_n]
        test_exs = test_exs[:max_n]

    compute_lm_head = adapter.model_key in ("gsm8k_route_b", "gsm8k_codi")
    rq1_path = out_dir / f"{adapter.model_key}_rq1.jsonl"
    rq2_path = out_dir / f"{adapter.model_key}_rq2.jsonl"
    rq1_path.parent.mkdir(parents=True, exist_ok=True)
    rq1_tmp = rq1_path.with_name(f"{rq1_path.name}.tmp.{os.getpid()}")
    rq2_tmp = rq2_path.with_name(f"{rq2_path.name}.tmp.{os.getpid()}")

    t0 = time.perf_counter()
    n_rq1 = 0
    n_rq2 = 0
    fallback_count = 0
    post_proj_rows: List[Dict[str, Any]] = []

    with rq1_tmp.open("w") as f1, rq2_tmp.open("w") as f2:
        for i, (row, z_l, ex) in enumerate(zip(cache_rows, z_lists, test_exs)):
            bt = _reconstruct_baseline_trace(row, z_l)
            max_s = min(bt.n_latent, adapter.max_k_cap)
            if max_s < 1:
                continue

            # Precompute clean baseline per-step prefix embeds & h_s / lm_logits for RQ2 (once per example!).
            if adapter.family == "cot_sft":
                base_tf_by_s: Dict[int, Tuple[torch.Tensor, List[int]]] = {}
                for s in range(2, max_s + 1):
                    base_tf_by_s[s] = adapter.cot_rq2_tf_logits(
                        bt, step_s_1based=s, step_t_1based=None, operator="noop", mu_vec=None, gold_answer=bt.gold_answer
                    )
                for op in operators:
                    for t in range(1, max_s + 1):
                        mu_vec, fb_used = None, False
                        if op == "mean_step":
                            if t in mu_by_step:
                                mu_vec = mu_by_step[t]
                            else:
                                mu_vec = mu_global
                                fb_used = True
                                fallback_count += 1
                        # RQ1 full rollout
                        ro_rq1 = adapter.run_cot_rq1(ex, bt, step_t_1based=t, operator=op, mu_vec=mu_vec)
                        r2w = int(bt.correct and not ro_rq1.correct)
                        w2r = int((not bt.correct) and ro_rq1.correct)
                        f1.write(json.dumps({
                            "model": adapter.model_key,
                            "idx": bt.idx,
                            "t": t,
                            "operator": op,
                            "gold_correct": bt.correct,
                            "cf_correct": ro_rq1.correct,
                            "flip": int(bt.correct != ro_rq1.correct),
                            "r_to_w": r2w,
                            "w_to_r": w2r,
                            "pred_base": bt.pred_extracted,
                            "pred_cf": ro_rq1.pred_extracted,
                            "n_latent_pred": bt.n_latent,
                            "n_gold_steps": bt.n_gold_steps,
                            "n_gold_latents": bt.n_gold_latents,
                            "role_t": "cot_step",
                            "parity_role_t": parity_role_for_step(t),
                            "valid_frac": bt.valid_frac,
                            "cf_valid_frac": ro_rq1.valid_frac,
                            "mu_fallback_used": fb_used,
                        }) + "\n")
                        n_rq1 += 1

                        # RQ2: s > t
                        for s in range(t + 1, max_s + 1):
                            base_l, tgt_ids = base_tf_by_s[s]
                            do_l, _ = adapter.cot_rq2_tf_logits(
                                bt, step_s_1based=s, step_t_1based=t, operator=op, mu_vec=mu_vec, gold_answer=bt.gold_answer
                            )
                            kl_ans = float(forward_kl_from_logits_fp32(base_l, do_l).mean().item())
                            f2.write(json.dumps({
                                "model": adapter.model_key,
                                "idx": bt.idx,
                                "t": t,
                                "s": s,
                                "operator": op,
                                "kl_answer_tf": kl_ans,
                                "kl_lm_head": None,
                                "n_ans_tokens": len(tgt_ids),
                                "n_latent_pred": bt.n_latent,
                                "n_gold_steps": bt.n_gold_steps,
                                "n_gold_latents": bt.n_gold_latents,
                                "role_t": "cot_step",
                                "role_s": "cot_step",
                                "valid_frac": bt.valid_frac,
                                "gold_correct": bt.correct,
                            }) + "\n")
                            n_rq2 += 1
            else:
                pref_base, _, lm_base = adapter.get_prefix_embeds_trace(ex.question, max_s=max_s)
                base_tf_by_s = {}
                for s in range(2, max_s + 1):
                    base_tf_by_s[s] = adapter.answer_tf_logits(pref_base[s], bt.gold_answer)

                for op in operators:
                    for t in range(1, max_s + 1):
                        z_base_t = bt.z_list[t - 1]
                        repl, fb_used = get_replacement_tensor(op, t, z_base_t, mu_by_step, mu_global)
                        if fb_used:
                            fallback_count += 1
                        role_t = bt.role_tags[t - 1] if (t - 1) < len(bt.role_tags) else "unknown"

                        # RQ1 full rollout (let model stop naturally at ### or fixed k=6 for CODI)
                        ro_rq1 = adapter.run_intervened(ex, step_t=t, replacement=repl, readout="generate", decode_trace=False)
                        r2w = int(bt.correct and not ro_rq1.correct)
                        w2r = int((not bt.correct) and ro_rq1.correct)
                        f1.write(json.dumps({
                            "model": adapter.model_key,
                            "idx": bt.idx,
                            "t": t,
                            "operator": op,
                            "gold_correct": bt.correct,
                            "cf_correct": ro_rq1.correct,
                            "flip": int(bt.correct != ro_rq1.correct),
                            "r_to_w": r2w,
                            "w_to_r": w2r,
                            "pred_base": bt.pred_extracted,
                            "pred_cf": ro_rq1.pred_extracted,
                            "n_latent_pred": bt.n_latent,
                            "n_gold_steps": bt.n_gold_steps,
                            "n_gold_latents": bt.n_gold_latents,
                            "role_t": role_t,
                            "parity_role_t": parity_role_for_step(t),
                            "valid_frac": bt.valid_frac,
                            "cf_n_latent": ro_rq1.n_latent,
                            "mu_fallback_used": fb_used,
                        }) + "\n")
                        n_rq1 += 1

                        # RQ2 single rollout up to max_s collecting both prefix_embeds and (optional) lm_logits!
                        if t < max_s:
                            ro_rq2, _ = adapter._rollout_internal(
                                ex.question,
                                intervene_t_1based=t,
                                replacement_z=repl,
                                max_steps_override=max_s,
                                generate_answer=False,
                                save_latents=False,
                                save_lm_logits=compute_lm_head,
                                save_prefix_embeds=True,
                            )
                            pref_do = ro_rq2.prefix_embeds_by_step
                            lm_do = ro_rq2.lm_logits_by_step

                            for s in range(t + 1, max_s + 1):
                                base_l, tgt_ids = base_tf_by_s[s]
                                do_l, _ = adapter.answer_tf_logits(pref_do[s], bt.gold_answer)
                                assert base_l.shape == do_l.shape, f"TF shape mismatch at idx={bt.idx}, t={t}, s={s}"
                                kl_ans = float(forward_kl_from_logits_fp32(base_l, do_l).mean().item())
                                kl_lm = None
                                if compute_lm_head and s in lm_base and s in lm_do:
                                    kl_lm = float(forward_kl_from_logits_fp32(lm_base[s], lm_do[s]).item())
                                role_s = bt.role_tags[s - 1] if (s - 1) < len(bt.role_tags) else "unknown"
                                f2.write(json.dumps({
                                    "model": adapter.model_key,
                                    "idx": bt.idx,
                                    "t": t,
                                    "s": s,
                                    "operator": op,
                                    "kl_answer_tf": kl_ans,
                                    "kl_lm_head": kl_lm,
                                    "n_ans_tokens": len(tgt_ids),
                                    "n_latent_pred": bt.n_latent,
                                    "n_gold_steps": bt.n_gold_steps,
                                    "n_gold_latents": bt.n_gold_latents,
                                    "role_t": role_t,
                                    "role_s": role_s,
                                    "valid_frac": bt.valid_frac,
                                    "gold_correct": bt.correct,
                                }) + "\n")
                                n_rq2 += 1

                # Route B post-codec_in_proj zero vs pre-codec_in_proj z_next=0 check (n=100).
                if adapter.model_key == "gsm8k_route_b" and "zero" in operators and i < post_proj_check_n:
                    for t in range(1, max_s + 1):
                        z_zero = torch.zeros_like(bt.z_list[t - 1])
                        ro_pre = adapter.run_intervened(ex, step_t=t, replacement=z_zero, readout="generate", post_proj_zero=False)
                        ro_post = adapter.run_intervened(ex, step_t=t, replacement=z_zero, readout="generate", post_proj_zero=True)
                        post_proj_rows.append({
                            "idx": bt.idx,
                            "t": t,
                            "gold_correct": bt.correct,
                            "pre_proj_zero_correct": ro_pre.correct,
                            "post_proj_zero_correct": ro_post.correct,
                            "agree_pred": (ro_pre.pred_extracted == ro_post.pred_extracted),
                            "pre_flip": int(bt.correct != ro_pre.correct),
                            "post_flip": int(bt.correct != ro_post.correct),
                        })

            if (i + 1) % 50 == 0 or (i + 1) == len(cache_rows):
                f1.flush()
                f2.flush()
                print(
                    f"[rq12:{adapter.model_key}] {i+1}/{len(cache_rows)} | rq1={n_rq1} rq2={n_rq2} | {time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

    rq1_tmp.replace(rq1_path)
    rq2_tmp.replace(rq2_path)

    meta: Dict[str, Any] = {
        "model_key": adapter.model_key,
        "n_examples": len(cache_rows),
        "operators": list(operators),
        "n_rq1_rows": n_rq1,
        "n_rq2_rows": n_rq2,
        "mu_fallback_count": fallback_count,
        "compute_lm_head": compute_lm_head,
        "wall_sec": time.perf_counter() - t0,
    }
    if post_proj_rows:
        bias_norm = float(adapter.model.codec_in_proj.bias.float().norm().item()) if hasattr(adapter.model.codec_in_proj, "bias") and adapter.model.codec_in_proj.bias is not None else 0.0
        pp_summary = {
            "n_examples_checked": min(post_proj_check_n, len(cache_rows)),
            "n_pairs": len(post_proj_rows),
            "codec_in_proj_bias_norm": bias_norm,
            "pre_proj_zero_flip_rate": sum(r["pre_flip"] for r in post_proj_rows) / len(post_proj_rows),
            "post_proj_zero_flip_rate": sum(r["post_flip"] for r in post_proj_rows) / len(post_proj_rows),
            "exact_pred_agreement": sum(1 for r in post_proj_rows if r["agree_pred"]) / len(post_proj_rows),
        }
        atomic_write_text(out_dir / "gsm8k_route_b_zero_hook_check.json", json.dumps(pp_summary, indent=2))
        meta["post_proj_zero_check"] = pp_summary

    atomic_write_text(out_dir / f"{adapter.model_key}_rq12_meta.json", json.dumps(meta, indent=2))
    print(f"[rq12:{adapter.model_key}] Done in {meta['wall_sec']:.1f}s (rq1={n_rq1}, rq2={n_rq2}, fb={fallback_count})", flush=True)
    return meta


def run_semantic_mode(
    adapter: BaseCausalAdapter,
    out_dir: Path,
    max_n: Optional[int] = None,
) -> Dict[str, Any]:
    """Idea 2: On-manifold semantic do-interventions (Route B & CoLaR+CA on GSM8K-Aug Test)."""
    if adapter.family not in ("route_b", "colar") or adapter.dataset != "gsm8k":
        raise ValueError(f"Semantic mode requires gsm8k route_b or colar, got {adapter.model_key}")

    cache_path = out_dir / f"{adapter.model_key}_cache_test.jsonl"
    lat_path = out_dir / f"{adapter.model_key}_baseline_latents_test.pt"
    means_path = out_dir / f"{adapter.model_key}_val_means.pt"
    cache_rows = read_jsonl(cache_path)
    z_lists = torch.load(lat_path, map_location="cpu", weights_only=False)["z_lists"]
    means_payload = torch.load(means_path, map_location="cpu", weights_only=False)
    mu_by_step = means_payload["mu_by_step"]
    mu_global = means_payload["mu_global"]
    test_exs = list(load_dataset_splits(adapter.dataset)["test"])
    if max_n is not None:
        cache_rows = cache_rows[:max_n]
        z_lists = z_lists[:max_n]
        test_exs = test_exs[:max_n]

    tok_for_chunk = adapter.ctok if adapter.family == "route_b" else adapter.tok
    skip_counts: Dict[str, int] = {}
    def _skip(reason: str) -> None:
        skip_counts[reason] = skip_counts.get(reason, 0) + 1

    out_path = out_dir / f"{adapter.model_key}_semantic.jsonl"
    out_tmp = out_path.with_name(f"{out_path.name}.tmp.{os.getpid()}")
    t0 = time.perf_counter()
    n_eligible = 0
    n_base_correct = 0
    n_valid_eq1 = 0
    n_ge4_and_valid = 0
    n_unique_ycf = 0
    n_pos_ctrl_exact = 0
    n_pos_ctrl_correct = 0

    with out_tmp.open("w") as f:
        for row, z_l, ex in zip(cache_rows, z_lists, test_exs):
            bt = _reconstruct_baseline_trace(row, z_l)
            if not bt.correct:
                _skip("baseline_incorrect")
                continue
            n_base_correct += 1
            if not bt.is_all_valid:
                _skip("not_all_valid")
                continue
            n_valid_eq1 += 1
            if bt.n_latent < 4:
                _skip("n_latent_lt_4")
                continue
            n_ge4_and_valid += 1
            if bt.pred_num is None:
                _skip("non_numeric_y_base")
                continue
            if adapter.family == "colar" and len(bt.decoded_chunks) != len(bt.z_list):
                _skip("colar_chunk_latent_misaligned")
                continue

            cand, reason = locate_chunk_steps_and_semantic_candidate(
                bt.decoded_chunks,
                tok_for_chunk,
                ex.question,
                bt.pred_num,
                max_r4_tokens=4,
            )
            if cand is None:
                _skip(reason)
                continue

            j = int(cand["chunk_j"])
            if j >= len(bt.z_list):
                _skip("chunk_idx_oob")
                continue

            # Re-encode original (positive control) and perturbed chunk.
            z_reenc = adapter.reencode_chunk_ids(cand["orig_chunk_ids"])
            z_cf = adapter.reencode_chunk_ids(cand["cf_chunk_ids"])

            # Assert / verify round-trip decode recovers v' (and v for positive control).
            if adapter.family == "route_b":
                dec_orig_list, _ = adapter.decode_chunks_from_z([z_reenc])
                dec_cf_list, _ = adapter.decode_chunks_from_z([z_cf])
                orig_num_rt = parse_number(dec_orig_list[0].replace(">>", "").replace("»", "").strip()) if dec_orig_list else None
                cf_num_rt = parse_number(dec_cf_list[0].replace(">>", "").replace("»", "").strip()) if dec_cf_list else None
                rt_orig_ok = nums_equal(orig_num_rt, cand["v_orig"])
                rt_cf_ok = nums_equal(cf_num_rt, cand["v_cf"])
                dec_cf_chunk_txt = dec_cf_list[0] if dec_cf_list else ""
            else:
                # For CoLaR+CA, substitute z_cf into baseline z_list at j and decode via 4L probe.
                if adapter.probe is None:
                    _skip("no_probe_for_colar")
                    continue
                z_tmp_orig = list(bt.z_list)
                z_tmp_orig[j] = z_reenc.cpu()
                _, dt_orig = adapter.decode_chunks_from_z(z_tmp_orig)
                z_tmp_cf = list(bt.z_list)
                z_tmp_cf[j] = z_cf.cpu()
                _, dt_cf = adapter.decode_chunks_from_z(z_tmp_cf)
                st_orig = extract_steps(dt_orig)
                st_cf = extract_steps(dt_cf)
                s_i = int(cand["step_idx"])
                rt_orig_ok = s_i < len(st_orig) and nums_equal(st_orig[s_i][2], cand["v_orig"])
                rt_cf_ok = s_i < len(st_cf) and nums_equal(st_cf[s_i][2], cand["v_cf"])
                dec_cf_chunk_txt = st_cf[s_i][1] if s_i < len(st_cf) else ""

            if not rt_cf_ok:
                _skip("roundtrip_fail_cf")
                continue

            step_t = j + 1
            ast_cf = cand["ast_cf"]
            has_unique = bool(ast_cf["has_unique_y_cf"])
            y_cf = ast_cf["y_cf"]

            # Run matched 4-arm comparison on the exact same example & step_t:
            z_zero = torch.zeros_like(bt.z_list[j])
            z_mean, fb_used = get_replacement_tensor("mean_step", step_t, bt.z_list[j], mu_by_step, mu_global)

            ro_pos = adapter.run_intervened(ex, step_t=step_t, replacement=z_reenc, readout="generate", decode_trace=True)
            ro_sem = adapter.run_intervened(ex, step_t=step_t, replacement=z_cf, readout="generate", decode_trace=True)
            ro_zero = adapter.run_intervened(ex, step_t=step_t, replacement=z_zero, readout="generate", decode_trace=True)
            ro_mean = adapter.run_intervened(ex, step_t=step_t, replacement=z_mean, readout="generate", decode_trace=True)

            cls_sem = classify_semantic_outcome(
                ro_sem.pred_num, bt.pred_num, y_cf, has_unique, cand["v_cf"], ro_sem.decoded_trace,
                chunk_j=j, n_latent_after=ro_sem.n_latent - step_t, decoded_cf_chunks=ro_sem.decoded_chunks or None,
            )
            cls_pos = classify_semantic_outcome(
                ro_pos.pred_num, bt.pred_num, y_cf, has_unique, cand["v_cf"], ro_pos.decoded_trace,
                chunk_j=j, n_latent_after=ro_pos.n_latent - step_t, decoded_cf_chunks=ro_pos.decoded_chunks or None,
            )
            cls_zero = classify_semantic_outcome(
                ro_zero.pred_num, bt.pred_num, y_cf, has_unique, cand["v_cf"], ro_zero.decoded_trace,
                chunk_j=j, n_latent_after=ro_zero.n_latent - step_t, decoded_cf_chunks=ro_zero.decoded_chunks or None,
            )
            cls_mean = classify_semantic_outcome(
                ro_mean.pred_num, bt.pred_num, y_cf, has_unique, cand["v_cf"], ro_mean.decoded_trace,
                chunk_j=j, n_latent_after=ro_mean.n_latent - step_t, decoded_cf_chunks=ro_mean.decoded_chunks or None,
            )

            n_eligible += 1
            if has_unique:
                n_unique_ycf += 1
            if ro_pos.pred_num is not None and nums_equal(ro_pos.pred_num, bt.pred_num):
                n_pos_ctrl_exact += 1
            if ro_pos.correct:
                n_pos_ctrl_correct += 1

            f.write(json.dumps({
                "model": adapter.model_key,
                "idx": bt.idx,
                "t": step_t,
                "chunk_j": j,
                "v_orig": cand["v_orig"],
                "v_cf": cand["v_cf"],
                "orig_chunk_txt": cand["orig_chunk_txt"],
                "cf_chunk_txt": cand["cf_chunk_txt"],
                "roundtrip_orig_ok": rt_orig_ok,
                "roundtrip_cf_ok": rt_cf_ok,
                "roundtrip_cf_decoded": dec_cf_chunk_txt,
                "y_base": bt.pred_num,
                "y_cf": y_cf,
                "has_unique_y_cf": has_unique,
                "ast_reason": ast_cf["reason"],
                "ambiguous_with_q_const": ast_cf["ambiguous_with_q_const"],
                "mu_fallback_used": fb_used,
                "pos_control": {"pred": ro_pos.pred_extracted, "pred_num": ro_pos.pred_num, "correct": ro_pos.correct, "n_latent": ro_pos.n_latent, **cls_pos},
                "semantic_edit": {"pred": ro_sem.pred_extracted, "pred_num": ro_sem.pred_num, "correct": ro_sem.correct, "n_latent": ro_sem.n_latent, "decoded_trace": ro_sem.decoded_trace, **cls_sem},
                "zero": {"pred": ro_zero.pred_extracted, "pred_num": ro_zero.pred_num, "correct": ro_zero.correct, "n_latent": ro_zero.n_latent, **cls_zero},
                "mean_step": {"pred": ro_mean.pred_extracted, "pred_num": ro_mean.pred_num, "correct": ro_mean.correct, "n_latent": ro_mean.n_latent, **cls_mean},
            }) + "\n")
            f.flush()

    out_tmp.replace(out_path)
    rows = read_jsonl(out_path)
    u_rows = [r for r in rows if r["has_unique_y_cf"]]

    def _counts(arm: str, subset: Sequence[Dict[str, Any]]) -> Dict[str, int]:
        c: Dict[str, int] = {}
        for r in subset:
            k = str(r[arm]["outcome_class"])
            c[k] = c.get(k, 0) + 1
        return c

    summary = {
        "model_key": adapter.model_key,
        "n_test_total": len(cache_rows),
        "funnel": {
            "n_baseline_correct": n_base_correct,
            "n_valid_eq_1.00": n_valid_eq1,
            "n_ge4_and_valid": n_ge4_and_valid,
            "n_eligible_all": n_eligible,
            "n_unique_y_cf": n_unique_ycf,
        },
        "skip_counts": skip_counts,
        "empty_reason": None if n_eligible else "no eligible examples after filtering",
        "pos_control_match_y_base": n_pos_ctrl_exact,
        "pos_control_match_rate": (n_pos_ctrl_exact / n_eligible) if n_eligible > 0 else None,
        "local_operand_uptake_all_eligible": {
            arm: (sum(1 for r in rows if r[arm]["local_operand_uptake"]) / n_eligible) if n_eligible > 0 else None
            for arm in ("pos_control", "semantic_edit", "zero", "mean_step")
        },
        "unique_ycf_outcome_counts": {
            arm: _counts(arm, u_rows)
            for arm in ("pos_control", "semantic_edit", "zero", "mean_step")
        },
        "wall_sec": time.perf_counter() - t0,
    }
    atomic_write_text(out_dir / f"{adapter.model_key}_semantic_summary.json", json.dumps(summary, indent=2, allow_nan=False))
    print(f"[semantic:{adapter.model_key}] eligible={n_eligible} unique_ycf={n_unique_ycf} pos_ctrl={n_pos_ctrl_exact}/{n_eligible} skips={skip_counts}", flush=True)
    return summary


def run_earlystop_rq3_mode(
    adapter: BaseCausalAdapter,
    out_dir: Path,
    max_n: Optional[int] = None,
    n_stochastic: int = 16,
    latent_temp: float = 1.0,
    answer_temp: float = 0.7,
    eval_seed: int = 1000,
) -> Dict[str, Any]:
    """Idea 3: Early-stop Acc(k)/S(k) (ProsQA + GSM8K-Aug) and RQ3 Superposition SS(t) (ProsQA)."""
    if adapter.family not in ("route_b", "colar", "codi"):
        raise ValueError(f"earlystop_rq3 supports route_b, colar, codi; got {adapter.model_key}")

    cache_path = out_dir / f"{adapter.model_key}_cache_test.jsonl"
    cache_rows = read_jsonl(cache_path)
    test_exs = list(load_dataset_splits(adapter.dataset)["test"])
    if max_n is not None:
        cache_rows = cache_rows[:max_n]
        test_exs = test_exs[:max_n]

    es_path = out_dir / f"{adapter.model_key}_earlystop.jsonl"
    es_tmp = es_path.with_name(f"{es_path.name}.tmp.{os.getpid()}")
    t0 = time.perf_counter()
    track_step_stability = (adapter.model_key == "gsm8k_route_b")

    # 1. Early-stop Acc(k) / S(k) across k = 1..min(#L_i, max_k_cap)
    # (Also compute step-to-step first-answer-token KL & entropy for Route B GSM8K-Aug stability audit!)
    with es_tmp.open("w") as f_es:
        for i, (row, ex) in enumerate(zip(cache_rows, test_exs)):
            bt = _reconstruct_baseline_trace(row)
            max_k = min(max(1, bt.n_latent), adapter.max_k_cap)
            prev_logp: Optional[torch.Tensor] = None
            for k in range(1, max_k + 1):
                ro_k = adapter.early_stop(ex, k=k, need_prefix_embeds=track_step_stability)
                step_kl_prev = None
                ans_ent = None
                if track_step_stability and k in ro_k.prefix_embeds_by_step:
                    first_logits = adapter.first_answer_token_logits(ro_k.prefix_embeds_by_step[k])
                    cur_logp = F.log_softmax(first_logits, dim=-1)
                    ans_ent = float(entropy_from_logits_fp32(first_logits).item())
                    if prev_logp is not None:
                        p_cur = cur_logp.exp()
                        step_kl_prev = float((p_cur * (cur_logp - prev_logp)).sum().clamp(min=0.0).item())
                    prev_logp = cur_logp
                f_es.write(json.dumps({
                    "model": adapter.model_key,
                    "idx": bt.idx,
                    "k": k,
                    "correct": ro_k.correct,
                    "pred": ro_k.pred_extracted,
                    "gold_correct": bt.correct,
                    "n_latent_pred": bt.n_latent,
                    "n_gold_steps": bt.n_gold_steps,
                    "n_gold_latents": bt.n_gold_latents,
                    "is_final_step": (k == bt.n_latent),
                    "first_ans_tok_entropy": ans_ent,
                    "first_ans_tok_kl_from_prev": step_kl_prev,
                }) + "\n")
            if (i + 1) % 100 == 0 or (i + 1) == len(cache_rows):
                f_es.flush()
                print(f"[earlystop:{adapter.model_key}] {i+1}/{len(cache_rows)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    es_tmp.replace(es_path)

    result_meta: Dict[str, Any] = {
        "model_key": adapter.model_key,
        "dataset": adapter.dataset,
        "n_examples": len(cache_rows),
        "earlystop_wall_sec": time.perf_counter() - t0,
    }

    # 2. ProsQA RQ3 Superposition: TF readout + N=16 stochastic rollouts + 5-fold CV linear probe
    if adapter.dataset == "prosqa":
        t_rq3 = time.perf_counter()
        tf_path = out_dir / f"{adapter.model_key}_rq3_tf.jsonl"
        tf_tmp = tf_path.with_name(f"{tf_path.name}.tmp.{os.getpid()}")
        all_concepts = sorted({c.lower() for ex in test_exs for c in ex.candidates})
        concept_to_id = {c: idx for idx, c in enumerate(all_concepts)}

        h_store_by_t: Dict[int, List[Tuple[int, np.ndarray, int, int, int, int]]] = {}
        # tuple: (idx, h_np, gold_concept_id, candA_id, candB_id, gold_is_A)
        with tf_tmp.open("w") as f_tf:
            for i, (row, ex) in enumerate(zip(cache_rows, test_exs)):
                bt = _reconstruct_baseline_trace(row)
                cand_a, cand_b, str_a, str_b, gold_is_a = parse_prosqa_candidate_strings(ex.question, ex.answer, ex.candidates)
                max_t = min(max(1, bt.n_latent), adapter.max_k_cap)
                pref_by_t, h_by_t, _ = adapter.get_prefix_embeds_trace(ex.question, max_s=max_t)
                prompt_pref = adapter.get_prompt_only_prefix_embeds(ex.question)
                pref_by_t[0] = prompt_pref

                cid_a = concept_to_id[cand_a.lower()]
                cid_b = concept_to_id[cand_b.lower()]
                cid_gold = cid_a if gold_is_a else cid_b

                for t in range(0, max_t + 1):
                    la, ids_a = adapter.answer_tf_logits(pref_by_t[t], str_a)
                    lb, ids_b = adapter.answer_tf_logits(pref_by_t[t], str_b)
                    lpa = F.log_softmax(la, dim=-1)
                    lpb = F.log_softmax(lb, dim=-1)
                    tok_lpa = lpa[torch.arange(len(ids_a), device=la.device), torch.tensor(ids_a, device=la.device)]
                    tok_lpb = lpb[torch.arange(len(ids_b), device=lb.device), torch.tensor(ids_b, device=lb.device)]
                    sum_a, sum_b = float(tok_lpa.sum().item()), float(tok_lpb.sum().item())
                    mean_a, mean_b = float(tok_lpa.mean().item()), float(tok_lpb.mean().item())
                    p_a_s, p_b_s = softmax_pair_fp64(sum_a, sum_b)
                    p_a_m, p_b_m = softmax_pair_fp64(mean_a, mean_b)
                    f_tf.write(json.dumps({
                        "model": adapter.model_key,
                        "idx": bt.idx,
                        "t": t,
                        "n_latent_pred": bt.n_latent,
                        "n_gold_steps": bt.n_gold_steps,
                        "gold_is_A": gold_is_a,
                        "cand_A": cand_a,
                        "cand_B": cand_b,
                        "logp_sum_A": sum_a,
                        "logp_sum_B": sum_b,
                        "logp_mean_A": mean_a,
                        "logp_mean_B": mean_b,
                        "len_A": len(ids_a),
                        "len_B": len(ids_b),
                        "p_A_sum": p_a_s,
                        "p_B_sum": p_b_s,
                        "p_A_mean": p_a_m,
                        "p_B_mean": p_b_m,
                        "ss_sum": superposition_strength(p_a_s, p_b_s),
                        "ss_mean": superposition_strength(p_a_m, p_b_m),
                    }) + "\n")
                    if t >= 1 and t in h_by_t:
                        h_store_by_t.setdefault(t, []).append(
                            (bt.idx, h_by_t[t].numpy().astype(np.float16), cid_gold, cid_a, cid_b, gold_is_a)
                        )
                if (i + 1) % 100 == 0 or (i + 1) == len(cache_rows):
                    f_tf.flush()
                    print(f"[rq3_tf:{adapter.model_key}] {i+1}/{len(cache_rows)} ({time.perf_counter()-t_rq3:.1f}s)", flush=True)
        tf_tmp.replace(tf_path)

        # Save hidden states compactly
        torch.save(
            {"model_key": adapter.model_key, "concepts": all_concepts, "h_by_t": h_store_by_t},
            out_dir / f"{adapter.model_key}_rq3_hidden_test.pt",
        )

        # Stochastic rollout disagreement test (N=16 per prompt)
        t_st = time.perf_counter()
        stoch_path = out_dir / f"{adapter.model_key}_rq3_stochastic.jsonl"
        stoch_tmp = stoch_path.with_name(f"{stoch_path.name}.tmp.{os.getpid()}")
        n_two_mode = 0
        two_mode_prompts: Dict[int, Dict[str, Any]] = {}
        with stoch_tmp.open("w") as f_st:
            for i, ex in enumerate(test_exs):
                cand_a, cand_b, _, _, gold_is_a = parse_prosqa_candidate_strings(ex.question, ex.answer, ex.candidates)
                c_a = c_b = c_other = 0
                outcomes: List[str] = []
                for k_r in range(n_stochastic):
                    if adapter.family == "codi":
                        ro_r, _ = adapter._rollout_internal(
                            ex.question,
                            generate_answer=True,
                            save_latents=False,
                            do_sample_answer=True,
                            answer_temperature=answer_temp,
                            seed=eval_seed + i * 100 + k_r,
                        )
                    else:
                        ro_r, _ = adapter._rollout_internal(
                            ex.question,
                            generate_answer=True,
                            save_latents=False,
                            latent_temperature=latent_temp,
                            do_sample_answer=True,
                            answer_temperature=answer_temp,
                            seed=eval_seed + i * 100 + k_r,
                        )
                    lbl = extract_prosqa_concept(ro_r.pred_raw, cand_a, cand_b)
                    outcomes.append(lbl)
                    if lbl == "A":
                        c_a += 1
                    elif lbl == "B":
                        c_b += 1
                    else:
                        c_other += 1
                is_two_mode = (c_a >= 1 and c_b >= 1)
                if is_two_mode:
                    n_two_mode += 1
                    two_mode_prompts[i] = {"c_A": c_a, "c_B": c_b, "mode": "A" if c_a >= c_b else "B"}
                f_st.write(json.dumps({
                    "model": adapter.model_key,
                    "idx": i,
                    "cand_A": cand_a,
                    "cand_B": cand_b,
                    "gold_is_A": gold_is_a,
                    "count_A": c_a,
                    "count_B": c_b,
                    "count_other": c_other,
                    "is_two_mode": is_two_mode,
                    "outcomes": outcomes,
                }) + "\n")
                if (i + 1) % 100 == 0 or (i + 1) == len(test_exs):
                    f_st.flush()
                    print(f"[rq3_stoch:{adapter.model_key}] {i+1}/{len(test_exs)} two_mode={n_two_mode} ({time.perf_counter()-t_st:.1f}s)", flush=True)
        stoch_tmp.replace(stoch_path)

        # Note: if n_two_mode >= 50, collect per-rollout hidden states h_t on two-mode prompts
        # for Li et al. Sec. 6 rollout-mode linear probing (grouped by question ID in 5-fold CV).
        probe_target = "rollout_mode_two_mode" if n_two_mode >= 50 else "gold_candidate"
        two_mode_rollout_h: Dict[int, List[Tuple[int, np.ndarray, int, int, int, int]]] = {}
        if probe_target == "rollout_mode_two_mode":
            for q_idx in sorted(two_mode_prompts.keys()):
                ex = test_exs[q_idx]
                cand_a, cand_b, _, _, _ = parse_prosqa_candidate_strings(ex.question, ex.answer, ex.candidates)
                cid_a = concept_to_id[cand_a.lower()]
                cid_b = concept_to_id[cand_b.lower()]
                for k_r in range(n_stochastic):
                    if adapter.family == "codi":
                        ro_r, _ = adapter._rollout_internal(
                            ex.question, generate_answer=True, save_latents=False, save_h=True,
                            do_sample_answer=True, answer_temperature=answer_temp, seed=eval_seed + q_idx * 100 + k_r,
                        )
                    else:
                        ro_r, _ = adapter._rollout_internal(
                            ex.question, generate_answer=True, save_latents=False, save_h=True,
                            latent_temperature=latent_temp, do_sample_answer=True, answer_temperature=answer_temp,
                            seed=eval_seed + q_idx * 100 + k_r,
                        )
                    lbl = extract_prosqa_concept(ro_r.pred_raw, cand_a, cand_b)
                    if lbl not in ("A", "B"):
                        continue
                    cid_y = cid_a if lbl == "A" else cid_b
                    is_a_y = 1 if lbl == "A" else 0
                    for t_h, h_vec in ro_r.h_by_step.items():
                        if t_h <= adapter.max_k_cap:
                            two_mode_rollout_h.setdefault(t_h, []).append(
                                (q_idx, h_vec.numpy().astype(np.float16), cid_y, cid_a, cid_b, is_a_y)
                            )

        probe_by_t: Dict[str, Any] = {}
        n_classes = len(all_concepts)
        dev_str = "cuda" if adapter.device.type == "cuda" else "cpu"
        for t in sorted(h_store_by_t.keys()):
            items = h_store_by_t[t]
            if len(items) < 20:
                continue
            q_ids = [it[0] for it in items]
            X = np.stack([it[1].astype(np.float64) for it in items], axis=0)
            y_gold = np.array([it[2] for it in items], dtype=np.int64)
            ca_ids = np.array([it[3] for it in items], dtype=np.int64)
            cb_ids = np.array([it[4] for it in items], dtype=np.int64)
            y_pos = np.array([it[5] for it in items], dtype=np.int64)

            # Always compute gold-label probe for apples-to-apples comparison across models.
            folds = make_grouped_kfold(q_ids, n_splits=5, seed=0)
            ss_vals_gold: List[float] = []
            pair_acc_gold: List[int] = []
            pos_acc_gold: List[int] = []
            for tr_idx, va_idx in folds:
                if len(va_idx) == 0 or len(tr_idx) == 0:
                    continue
                W, b, _ = fit_l2_logreg_balanced(X[tr_idx], y_gold[tr_idx], n_classes=n_classes, C=1.0, device=dev_str)
                probs = predict_proba_logreg(X[va_idx], W, b)
                for loc_i, orig_i in enumerate(va_idx):
                    pa_raw = float(probs[loc_i, ca_ids[orig_i]])
                    pb_raw = float(probs[loc_i, cb_ids[orig_i]])
                    denom = pa_raw + pb_raw
                    pa, pb = (pa_raw / denom, pb_raw / denom) if denom > 0.0 else (0.5, 0.5)
                    ss_vals_gold.append(superposition_strength(pa, pb))
                    pred_is_a = 1 if pa >= pb else 0
                    pair_acc_gold.append(int(pred_is_a == y_pos[orig_i]))
                Wp, bp, _ = fit_l2_logreg_balanced(X[tr_idx], y_pos[tr_idx], n_classes=2, C=1.0, device=dev_str)
                pp = predict_proba_logreg(X[va_idx], Wp, bp)
                for loc_i, orig_i in enumerate(va_idx):
                    pos_acc_gold.append(int(int(pp[loc_i].argmax()) == int(y_pos[orig_i])))

            entry: Dict[str, Any] = {
                "n": len(items),
                "ss_concept_gold_mean": float(np.mean(ss_vals_gold)) if ss_vals_gold else float("nan"),
                "ss_concept_gold_std": float(np.std(ss_vals_gold, ddof=1)) if len(ss_vals_gold) > 1 else 0.0,
                "pair_acc_concept_gold": float(np.mean(pair_acc_gold)) if pair_acc_gold else float("nan"),
                "pos_probe_acc_diagnostic": float(np.mean(pos_acc_gold)) if pos_acc_gold else float("nan"),
            }
            if probe_target == "rollout_mode_two_mode" and t in two_mode_rollout_h and len(two_mode_rollout_h[t]) >= 40:
                tm_items = two_mode_rollout_h[t]
                q_ids_u = [it[0] for it in tm_items]
                if len(set(q_ids_u)) >= 5:
                    X_u = np.stack([it[1].astype(np.float64) for it in tm_items], axis=0)
                    y_u = np.array([it[2] for it in tm_items], dtype=np.int64)
                    ca_u = np.array([it[3] for it in tm_items], dtype=np.int64)
                    cb_u = np.array([it[4] for it in tm_items], dtype=np.int64)
                    pos_u = np.array([it[5] for it in tm_items], dtype=np.int64)
                    folds_m = make_grouped_kfold(q_ids_u, n_splits=5, seed=0)
                    ss_m: List[float] = []
                    acc_m: List[int] = []
                    for tr_idx, va_idx in folds_m:
                        if len(va_idx) == 0 or len(tr_idx) == 0:
                            continue
                        W, b, _ = fit_l2_logreg_balanced(X_u[tr_idx], y_u[tr_idx], n_classes=n_classes, C=1.0, device=dev_str)
                        probs = predict_proba_logreg(X_u[va_idx], W, b)
                        for loc_i, orig_i in enumerate(va_idx):
                            pa_raw = float(probs[loc_i, ca_u[orig_i]])
                            pb_raw = float(probs[loc_i, cb_u[orig_i]])
                            denom = pa_raw + pb_raw
                            pa, pb = (pa_raw / denom, pb_raw / denom) if denom > 0.0 else (0.5, 0.5)
                            ss_m.append(superposition_strength(pa, pb))
                            acc_m.append(int((1 if pa >= pb else 0) == int(pos_u[orig_i])))
                    entry["n_two_mode_rollouts"] = len(tm_items)
                    entry["n_two_mode_prompts_at_t"] = len(set(q_ids_u))
                    entry["ss_concept_mode_mean"] = float(np.mean(ss_m)) if ss_m else float("nan")
                    entry["pair_acc_concept_mode"] = float(np.mean(acc_m)) if acc_m else float("nan")

            probe_by_t[str(t)] = entry

        probe_payload = {
            "model_key": adapter.model_key,
            "n_examples": len(test_exs),
            "n_concepts": n_classes,
            "n_stochastic_rollouts": n_stochastic,
            "latent_temperature": latent_temp,
            "answer_temperature": answer_temp,
            "codi_deterministic_latents": (adapter.family == "codi"),
            "n_two_mode_prompts": n_two_mode,
            "probe_target_used": probe_target,
            "probe_by_t": probe_by_t,
            "rq3_wall_sec": time.perf_counter() - t_rq3,
        }
        atomic_write_text(out_dir / f"{adapter.model_key}_rq3_probe.json", json.dumps(probe_payload, indent=2))
        result_meta["rq3"] = {
            "n_two_mode_prompts": n_two_mode,
            "probe_target_used": probe_target,
            "rq3_wall_sec": probe_payload["rq3_wall_sec"],
        }

    print(f"[earlystop_rq3:{adapter.model_key}] Done: {result_meta}", flush=True)
    return result_meta


def main() -> None:
    p = argparse.ArgumentParser(description="Standalone Causal Structure & Counterfactual Audit (s0)")
    p.add_argument("--mode", choices=["smoke", "cache", "rq12", "semantic", "earlystop_rq3"], required=True)
    p.add_argument("--model", choices=sorted(MODEL_REGISTRY.keys()), required=True)
    p.add_argument("--model-name", default=DEFAULT_MODEL)
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    p.add_argument("--n", type=int, default=None, help="Limit examples (e.g., smoke test)")
    p.add_argument("--operators", nargs="+", default=["zero", "mean_step"])
    p.add_argument("--reconcile-tol-pp", type=float, default=1.0)
    p.add_argument("--n-stochastic", type=int, default=16)
    p.add_argument("--latent-temp", type=float, default=1.0)
    p.add_argument("--answer-temp", type=float, default=0.7)
    p.add_argument("--eval-seed", type=int, default=1000)
    p.add_argument("--require-bf16", action="store_true")
    p.add_argument("--skip-val-means", action="store_true")
    p.add_argument("--post-proj-check-n", type=int, default=100)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    if args.model.endswith("_codi"):
        out_dir /= "faithful_codi"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cap = torch.cuda.get_device_capability(device) if device.type == "cuda" else (0, 0)
    use_bf16 = device.type == "cuda" and cap[0] >= 8 and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device.type == "cuda" else torch.float32)
    gpu_info = query_gpu_info()
    if args.require_bf16 and not use_bf16:
        raise RuntimeError(f"BF16 required on A100/H100, got {gpu_info} dtype={dtype}")

    print(
        f"[causal_audit] mode={args.mode} model={args.model} host={gpu_info['hostname']} "
        f"gpu={gpu_info['gpu_name']} dtype={dtype} out_dir={out_dir}",
        flush=True,
    )
    # Write disjoint per-(model, mode) metadata file to prevent parallel sbatch write races.
    meta_path = out_dir / f"env_meta_{args.model}_{args.mode}.json"
    atomic_write_text(
        meta_path,
        json.dumps(
            {
                "model": args.model,
                "mode": args.mode,
                **gpu_info,
                "dtype": str(dtype),
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
            indent=2,
        ),
    )

    adapter = load_adapter(args.model, args.model_name, device=device, dtype=dtype)
    try:
        if args.mode == "smoke":
            run_smoke_mode(adapter, out_dir, n_smoke=args.n or 16)
        elif args.mode == "cache":
            summary = run_cache_mode(
                adapter,
                out_dir,
                max_n=args.n,
                reconcile_tol_pp=args.reconcile_tol_pp,
                compute_val_means=(not args.skip_val_means),
            )
            if not summary["reconciliation_passed"]:
                raise RuntimeError(
                    f"RECONCILIATION GATE FAILED for {args.model}: "
                    f"got {summary['test_acc']*100:.2f}% vs expected {summary['expected_acc']*100:.2f}% "
                    f"(diff={summary['diff_pp']:+.2f}pp > {args.reconcile_tol_pp}pp)"
                )
        elif args.mode == "rq12":
            run_rq12_mode(
                adapter,
                out_dir,
                operators=args.operators,
                max_n=args.n,
                post_proj_check_n=args.post_proj_check_n,
            )
        elif args.mode == "semantic":
            run_semantic_mode(adapter, out_dir, max_n=args.n)
        elif args.mode == "earlystop_rq3":
            run_earlystop_rq3_mode(
                adapter,
                out_dir,
                max_n=args.n,
                n_stochastic=args.n_stochastic,
                latent_temp=args.latent_temp,
                answer_temp=args.answer_temp,
                eval_seed=args.eval_seed,
            )
    finally:
        adapter.cleanup()


if __name__ == "__main__":
    main()
