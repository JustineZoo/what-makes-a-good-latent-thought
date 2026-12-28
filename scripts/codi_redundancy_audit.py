#!/usr/bin/env python3
"""Standalone, read-only Step 2 Multi-Slot Redundancy & Static-Bias Audit engine.

Combines protocols from:
  - Aswal et al. (arXiv:2606.12689v2, §6, Fig. 20, Appendix D):
      ANOVA variance decomposition (Var_time, Var_inst, Var_resid), variance-component
      ablations/isolations + matched-norm random control, Acc_{K=0} thought stripping.
  - Dilgren & Wiegreffe (arXiv:2604.04902v2, §4.1):
      Zero-latent-token stripping (k=0).
  - Zheng et al. (arXiv:2612.26220v1, Table 4):
      Simultaneous all-slot mean-latent replacement using mu_t from 1,000 random
      training questions (plus val-split cross-check).
  - Custom dual-semantics cumulative m-of-T curves:
      closed_loop (autoregressive recomputation) vs cached_override (frozen unreplaced
      slots), leave_one_in (m=T-1), and R12/R4 role-only ablations.

Strictly read-only on dlm/, existing checkpoints, results_log.md, and locked outputs.
Writes exclusively under --out-dir (default: outputs/causal_audit/redundancy_step2).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import re
import socket
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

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
DEFAULT_OUT_DIR = "outputs/causal_audit/redundancy_step2"
MIN_REF_COUNT = 20
TRAIN_SAMPLE_SIZE = 1000
TRAIN_SAMPLE_SEED = 42
PAIRWISE_COS_MAX_N = 256
PAIRWISE_COS_SEED = 42

# Exact verified checkpoint paths and results_log.md reference accuracies.
MODEL_SPECS: Dict[Tuple[str, str], Dict[str, Any]] = {
    ("gsm8k", "route_b"): {
        "family": "route_b",
        "run_dir_tmpl": "outputs/m3_route_b_10ep_s{seed}",
        "ckpt_file": "colar_codec_gen_final.pt",
        "max_new_tokens": 24,
        "expected_acc": {
            0: 0.4184988627748294,
            1: 0.4131918119787718,
            2: 0.42835481425322215,
        },
        "no_cot_ref_acc": 0.2820,
    },
    ("gsm8k", "codi"): {
        "family": "codi",
        "run_dir_tmpl": "outputs/m3_gsm8k_codi_faithful_k6_10ep_v2_s{seed}",
        "ckpt_file": "codi_final.pt",
        "max_new_tokens": 24,
        "expected_acc": None,
        "no_cot_ref_acc": 0.2820,
    },
    ("gsm8k", "colar_ca"): {
        "family": "colar",
        "run_dir_tmpl": "outputs/m3_colar_ca_b12_4_10ep_s{seed}",
        "ckpt_file": "colar_final.pt",
        "max_new_tokens": 24,
        "expected_acc": {
            0: 0.4025777103866566,
            1: 0.3965125094768764,
            2: 0.39878695981804396,
        },
        "no_cot_ref_acc": 0.2820,
    },
    ("gsm8k", "colar_c5"): {
        "family": "colar",
        "run_dir_tmpl": "outputs/m3_colar7_10ep_s{seed}",
        "ckpt_file": "colar_final.pt",
        "max_new_tokens": 24,
        "expected_acc": {
            0: 0.34268385140257773,
            1: 0.3366186504927976,
            2: 0.33282789992418496,
        },
        "no_cot_ref_acc": 0.2820,
    },
    ("prosqa", "route_b"): {
        "family": "route_b",
        "run_dir_tmpl": "outputs/m3_prosqa_rb_gen_15ep_s{seed}",
        "ckpt_file": "colar_codec_gen_final.pt",
        "max_new_tokens": 24,
        "expected_acc": {0: 0.970, 1: 0.954, 2: 0.974},
        "no_cot_ref_acc": 0.9987,
    },
    ("prosqa", "codi"): {
        "family": "codi",
        "run_dir_tmpl": "outputs/m3_prosqa_codi_faithful_k6_15ep_s{seed}",
        "ckpt_file": "codi_final.pt",
        "max_new_tokens": 24,
        "expected_acc": None,
        "no_cot_ref_acc": 0.9987,
    },
    ("prosqa", "colar_ca"): {
        "family": "colar",
        "run_dir_tmpl": "outputs/m3_prosqa_colar_ca_b12_4_15ep_s{seed}",
        "ckpt_file": "colar_final.pt",
        "max_new_tokens": 24,
        "expected_acc": {0: 0.948, 1: 0.968, 2: 0.952},
        "no_cot_ref_acc": 0.9987,
    },
}

# Prior completed RQ1 reference flip rates (s0 GSM8K-Aug, val mu_t, closed_loop m=1).
RQ1_REF_FLIP: Dict[Tuple[str, str], float] = {
    ("gsm8k", "route_b"): 0.3617,
}

# Trainable checkpoint key substrings that MUST never be missing on load.
REQUIRED_KEY_SUBSTRINGS: Tuple[str, ...] = (
    "lora_",
    "latent_policy.",
    "codec_in_proj.",
    "bot_embed",
    "eot_embed",
    "prj.",
)

_OP_RE = re.compile(r"\d\s*[-+*/]\s*\d")
_PROSQA_PREMISE_RE = re.compile(r"\b(?:is|are)\b", re.I)


# ---------------------------------------------------------------------------
# Pure I/O, Hashing, Role Classification & Linear-Algebra Utilities
# ---------------------------------------------------------------------------


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text)
    tmp.replace(path)


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    atomic_write_text(path, json.dumps(sanitize_for_json(dict(payload)), indent=2) + "\n")


def sanitize_for_json(obj: Any) -> Any:
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, dict):
        return {str(k): sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(v) for v in obj]
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def write_jsonl_atomic(path: Path, rows: Iterable[Mapping[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    n = 0
    with tmp.open("w") as f:
        for r in rows:
            f.write(json.dumps(sanitize_for_json(dict(r))) + "\n")
            n += 1
    tmp.replace(path)
    return n


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                rows.append(json.loads(ln))
    return rows


def question_hash(text: str) -> str:
    norm = " ".join((text or "").strip().split())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def assert_split_disjointness(
    test_examples: Sequence[Any],
    val_examples: Sequence[Any],
    train_sample_examples: Sequence[Any],
) -> Dict[str, Any]:
    """Fail loudly if any normalized test question appears in val or train_1000."""
    test_h = {question_hash(ex.question) for ex in test_examples}
    val_h = {question_hash(ex.question) for ex in val_examples}
    tr_h = {question_hash(ex.question) for ex in train_sample_examples}
    ov_val = test_h & val_h
    ov_tr = test_h & tr_h
    if ov_val:
        raise AssertionError(f"LEAKAGE DETECTED: {len(ov_val)} test prompts overlap validation split!")
    if ov_tr:
        raise AssertionError(f"LEAKAGE DETECTED: {len(ov_tr)} test prompts overlap train_1000 split!")
    return {
        "n_test_unique": len(test_h),
        "n_val_unique": len(val_h),
        "n_train_sample_unique": len(tr_h),
        "test_val_overlap": len(ov_val),
        "test_train_sample_overlap": len(ov_tr),
        "disjoint_verified": True,
    }


def classify_gsm8k_chunk_role(chunk_text: str) -> str:
    """Classify a decoded GSM8K-Aug Stage-1 chunk strictly from text (no gold schedule)."""
    t = (chunk_text or "").strip()
    if not t:
        return "empty"
    has_open = ("<<" in t) or ("\u00ab" in t)
    has_close = (">>" in t) or ("\u00bb" in t)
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


def classify_prosqa_chunk_role(chunk_text: str) -> str:
    """Classify a decoded ProsQA Stage-1 chunk strictly from text (premise vs commit)."""
    t = (chunk_text or "").strip()
    if not t:
        return "empty"
    if _PROSQA_PREMISE_RE.search(t):
        return "premise"
    if re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*\.?", t):
        return "commit"
    return "other"


def classify_chunk_role(chunk_text: str, dataset: str) -> str:
    if dataset == "gsm8k":
        return classify_gsm8k_chunk_role(chunk_text)
    if dataset == "prosqa":
        return classify_prosqa_chunk_role(chunk_text)
    raise ValueError(f"Unsupported dataset for role classification: {dataset}")


def compute_role_parity_agreement(role_tags: Sequence[str], dataset: str) -> Dict[str, Any]:
    if dataset == "gsm8k":
        pair = ("R12_expr", "R4_res")
    elif dataset == "prosqa":
        pair = ("premise", "commit")
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")
    n_tot = len(role_tags)
    n_bin = 0
    n_agree = 0
    for idx0, tag in enumerate(role_tags):
        if tag in pair:
            n_bin += 1
            expected = pair[0] if ((idx0 + 1) % 2 == 1) else pair[1]
            if tag == expected:
                n_agree += 1
    return {
        "n_total": n_tot,
        "n_binary": n_bin,
        "n_agree": n_agree,
        "agreement_binary": (n_agree / n_bin) if n_bin > 0 else float("nan"),
        "coverage_binary": (n_bin / n_tot) if n_tot > 0 else float("nan"),
    }


def aggregate_role_parity(per_example_roles: Sequence[Sequence[str]], dataset: str) -> Dict[str, Any]:
    n_tot = 0
    n_bin = 0
    n_agree = 0
    for tags in per_example_roles:
        r = compute_role_parity_agreement(tags, dataset)
        n_tot += int(r["n_total"])
        n_bin += int(r["n_binary"])
        n_agree += int(r["n_agree"])
    return {
        "n_total_chunks": n_tot,
        "n_binary_classified": n_bin,
        "n_agree_with_parity": n_agree,
        "agreement_binary": (n_agree / n_bin) if n_bin > 0 else float("nan"),
        "coverage_binary": (n_bin / n_tot) if n_tot > 0 else float("nan"),
    }


def score_decoded_trace_validity(decoded_trace: str) -> Dict[str, Any]:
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


def canonical_pred_str(raw_pred: str, dataset: str) -> Tuple[str, Optional[float], bool]:
    """Return `(canonical_str, parsed_num_or_None, is_empty_or_malformed)`."""
    if dataset == "gsm8k":
        s = (raw_pred or "").strip()
        if not s:
            return "", None, True
        val = extract_final_answer(s)
        if val is None:
            return "", None, True
        if abs(val - round(val)) < 1e-6:
            return str(int(round(val))), float(val), False
        return f"{val:.8g}", float(val), False
    if dataset == "prosqa":
        s = str(raw_pred or "").strip().strip("#").strip()
        if "The answer is:" in s:
            s = s.split("The answer is:")[-1].strip()
        elif "Answer:" in s:
            s = s.split("Answer:")[-1].strip()
        elif "####" in s:
            s = s.split("####")[-1].strip()
        s = s.rstrip(".")
        return s, None, (len(s) == 0)
    raise ValueError(f"Unsupported dataset: {dataset}")


def is_prosqa_malformed(pred_extracted: str, example: Any) -> bool:
    s = (pred_extracted or "").strip().rstrip(".").lower()
    if not s:
        return True
    words = [w.strip(".,;:?!'\"()[]{}").lower() for w in s.split() if w.strip()]
    if not words:
        return True
    cands = [str(c).strip().rstrip(".").lower() for c in getattr(example, "candidates", [])]
    if not cands:
        return False
    return (words[-1] not in cands) and (s not in cands)


def gold_answer_key(gold_ans: str, dataset: str) -> str:
    if dataset == "gsm8k":
        v = parse_number(gold_ans)
        if v is not None:
            return str(int(round(v))) if abs(v - round(v)) < 1e-6 else f"{v:.8g}"
    return str(gold_ans).strip().rstrip(".").lower()


def check_correct(extracted: str, example: Any, dataset: str) -> bool:
    res = score_prediction(f"#### {extracted}", example.steps, example.answer)
    return bool(res.answer_correct)


def verify_loaded_state_dict(
    model_key: str,
    missing_keys: Sequence[str],
    unexpected_keys: Sequence[str],
    ignore_missing_prefixes: Sequence[str] = (),
) -> Dict[str, Any]:
    """Fail loudly on any unexpected key or missing adapter/projector/policy key."""
    ignored_missing = [
        k for k in missing_keys if any(k.startswith(pfx) for pfx in ignore_missing_prefixes)
    ]
    checked_missing = [
        k for k in missing_keys if not any(k.startswith(pfx) for pfx in ignore_missing_prefixes)
    ]
    bad_missing = [
        k for k in checked_missing if any(sub in k for sub in REQUIRED_KEY_SUBSTRINGS)
    ]
    info = {
        "n_missing_keys": len(missing_keys),
        "n_ignored_frozen_submodule_missing": len(ignored_missing),
        "n_unexpected_keys": len(unexpected_keys),
        "n_bad_missing_keys": len(bad_missing),
        "bad_missing_sample": list(bad_missing[:10]),
        "unexpected_sample": list(unexpected_keys[:10]),
    }
    if len(unexpected_keys) > 0:
        raise RuntimeError(
            f"[{model_key}] Unexpected checkpoint keys ({len(unexpected_keys)}): {list(unexpected_keys[:10])}"
        )
    if len(bad_missing) > 0:
        raise RuntimeError(
            f"[{model_key}] Missing required trainable keys ({len(bad_missing)}): {list(bad_missing[:10])}"
        )
    return info


# ---------------------------------------------------------------------------
# Reference Statistics & Safe Fallback (Pure Torch/NumPy)
# ---------------------------------------------------------------------------


@dataclass
class FallbackTracker:
    counts_by_t: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    total_fallbacks: int = 0
    total_lookups: int = 0

    def record(self, t_1based: int, resolved_key: str, reason: str, ref_count: int, used_fallback: bool) -> None:
        self.total_lookups += 1
        if used_fallback:
            self.total_fallbacks += 1
        entry = self.counts_by_t.setdefault(
            int(t_1based),
            {
                "resolved_key": resolved_key,
                "reason": reason,
                "ref_count": int(ref_count),
                "used_fallback": bool(used_fallback),
                "n_lookups": 0,
            },
        )
        entry["n_lookups"] += 1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_lookups": self.total_lookups,
            "total_fallbacks": self.total_fallbacks,
            "by_t": {str(k): v for k, v in sorted(self.counts_by_t.items())},
        }


def compute_reference_stats(
    trajs: Sequence[torch.Tensor],
    min_count: int = MIN_REF_COUNT,
) -> Dict[str, Any]:
    """Compute per-step mu_t, std_t, norms, counts, and global mu over valid (i, t) pairs.

    `trajs` is a list of float32 tensors of shape `(L_i, D)`.
    """
    by_t: Dict[int, List[torch.Tensor]] = {}
    all_vecs: List[torch.Tensor] = []
    for tr in trajs:
        arr = tr.detach().float().cpu()
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D trajectory tensor (L, D), got {tuple(arr.shape)}")
        for t0 in range(arr.shape[0]):
            t1 = t0 + 1
            v = arr[t0]
            if not torch.isfinite(v).all():
                raise ValueError(f"Non-finite value in reference trajectory at t={t1}")
            by_t.setdefault(t1, []).append(v)
            all_vecs.append(v)

    if not all_vecs:
        raise ValueError("Cannot compute reference stats from empty trajectories")

    all_mat = torch.stack(all_vecs, dim=0).double()
    mu_global = all_mat.mean(dim=0).float()
    global_count = int(all_mat.shape[0])

    mu_t: Dict[int, torch.Tensor] = {}
    std_t: Dict[int, torch.Tensor] = {}
    count_t: Dict[int, int] = {}
    norm_mean_t: Dict[int, float] = {}
    mu_t_norm: Dict[int, float] = {}
    std_rms_t: Dict[int, float] = {}

    for t1 in sorted(by_t.keys()):
        mat = torch.stack(by_t[t1], dim=0).double()
        cnt = int(mat.shape[0])
        m = mat.mean(dim=0)
        var = ((mat - m) ** 2).mean(dim=0)
        s = var.sqrt()
        mu_t[t1] = m.float()
        std_t[t1] = s.float()
        count_t[t1] = cnt
        norm_mean_t[t1] = float(mat.norm(dim=-1).mean().item())
        mu_t_norm[t1] = float(m.norm().item())
        std_rms_t[t1] = float(var.mean().sqrt().item())

    return {
        "n_examples": len(trajs),
        "dim": int(mu_global.shape[0]),
        "min_count": int(min_count),
        "global_count": global_count,
        "mu_global": mu_global,
        "mu_global_norm": float(mu_global.double().norm().item()),
        "mu_t": mu_t,
        "std_t": std_t,
        "count_t": count_t,
        "norm_mean_t": norm_mean_t,
        "mu_t_norm": mu_t_norm,
        "std_rms_t": std_rms_t,
    }


def resolve_safe_mu_t(
    stats: Mapping[str, Any],
    t_1based: int,
    min_count: int = MIN_REF_COUNT,
    tracker: Optional[FallbackTracker] = None,
) -> Tuple[torch.Tensor, bool, str]:
    """Return `(safe_mu_t_float32, used_fallback, resolved_key)`.

    If `count_t[t] >= min_count`, return `mu_t[t]`.
    Otherwise use `mu_{t*}` for the largest `t* < t` with `count_t[t*] >= min_count`,
    else `mu_global`.
    """
    count_t: Mapping[int, int] = stats["count_t"]
    mu_t: Mapping[int, torch.Tensor] = stats["mu_t"]
    cnt = int(count_t.get(t_1based, 0))
    if t_1based in mu_t and cnt >= min_count:
        if tracker is not None:
            tracker.record(t_1based, str(t_1based), "exact", cnt, False)
        return mu_t[t_1based], False, str(t_1based)

    eligible_prev = [tp for tp, c in count_t.items() if tp < t_1based and int(c) >= min_count and tp in mu_t]
    if eligible_prev:
        best_t = max(eligible_prev)
        key = f"prev:{best_t}"
        if tracker is not None:
            tracker.record(t_1based, key, f"low_count({cnt}<{min_count})", cnt, True)
        return mu_t[best_t], True, key

    if tracker is not None:
        tracker.record(t_1based, "global", f"low_count_no_prev({cnt}<{min_count})", cnt, True)
    return stats["mu_global"], True, "global"


def compute_val_vs_train1k_agreement(
    val_stats: Mapping[str, Any],
    tr_stats: Mapping[str, Any],
    max_t: int = 12,
) -> Dict[str, Any]:
    common = sorted(set(val_stats["mu_t"].keys()) & set(tr_stats["mu_t"].keys()))
    use_t = [t for t in common if t <= max_t]
    rows: Dict[str, Dict[str, Any]] = {}
    for t in use_t:
        mv = val_stats["mu_t"][t].double()
        mt = tr_stats["mu_t"][t].double()
        nv = float(mv.norm().item())
        nt = float(mt.norm().item())
        cos = float(torch.dot(mv, mt).item() / max(nv * nt, 1e-12))
        rel_l2 = float((mv - mt).norm().item() / max(nv, 1e-12))
        rows[str(t)] = {
            "count_val": int(val_stats["count_t"][t]),
            "count_train1k": int(tr_stats["count_t"][t]),
            "norm_val": nv,
            "norm_train1k": nt,
            "cosine": cos,
            "rel_l2_diff_vs_val": rel_l2,
        }
    return {
        "n_steps_compared": len(rows),
        "by_step": rows,
        "mean_cosine": float(np.mean([v["cosine"] for v in rows.values()])) if rows else float("nan"),
        "mean_rel_l2": float(np.mean([v["rel_l2_diff_vs_val"] for v in rows.values()])) if rows else float("nan"),
    }


# ---------------------------------------------------------------------------
# Variance Decomposition & Geometry / Static-Bias Diagnostics (Float64 Exact)
# ---------------------------------------------------------------------------


def compute_anova_decomposition(
    trajs: Sequence[np.ndarray],
    assert_balanced_orth: bool = False,
    tol: float = 1e-4,
) -> Dict[str, Any]:
    """Compute exact ANOVA variance decomposition across variable- or fixed-length trajectories.

    Uses:
      mu        = E_{i,t}[h_{i,t}]
      mu_t      = E_i[h_{i,t}]
      mu_i      = E_t[h_{i,t}]
      Var_total = E_{i,t}[||h_{i,t} - mu||_2^2]
      Var_time  = E_{i,t}[||mu_t - mu||_2^2]    (sample-weighted by count_t)
      Var_inst  = E_{i,t}[||mu_i - mu||_2^2]    (sample-weighted by L_i)
      Var_resid = E_{i,t}[||h_{i,t} - mu_i - mu_t + mu||_2^2]

    For balanced panels (all L_i equal), cross_term == 0 identically.
    """
    valid_trajs = [np.asarray(tr, dtype=np.float64) for tr in trajs if np.asarray(tr).shape[0] > 0]
    if not valid_trajs:
        return {"n_examples": 0, "n_pairs": 0}

    lengths = [tr.shape[0] for tr in valid_trajs]
    is_balanced = len(set(lengths)) == 1
    d = valid_trajs[0].shape[1]
    n_pairs = int(sum(lengths))

    total_sum = np.zeros(d, dtype=np.float64)
    sum_by_t: Dict[int, np.ndarray] = {}
    cnt_by_t: Dict[int, int] = {}
    mu_i_list: List[np.ndarray] = []

    for tr in valid_trajs:
        total_sum += tr.sum(axis=0)
        mu_i_list.append(tr.mean(axis=0))
        for t0 in range(tr.shape[0]):
            t1 = t0 + 1
            if t1 not in sum_by_t:
                sum_by_t[t1] = np.zeros(d, dtype=np.float64)
                cnt_by_t[t1] = 0
            sum_by_t[t1] += tr[t0]
            cnt_by_t[t1] += 1

    mu = total_sum / n_pairs
    mu_t = {t1: sum_by_t[t1] / cnt_by_t[t1] for t1 in sum_by_t}

    ss_total = 0.0
    ss_time = 0.0
    ss_inst = 0.0
    ss_resid = 0.0
    energy_raw = 0.0

    for i, tr in enumerate(valid_trajs):
        mi = mu_i_list[i]
        ss_inst += tr.shape[0] * float(np.sum((mi - mu) ** 2))
        energy_raw += float(np.sum(tr ** 2))
        diff_tot = tr - mu
        ss_total += float(np.sum(diff_tot ** 2))
        for t0 in range(tr.shape[0]):
            mt = mu_t[t0 + 1]
            resid = tr[t0] - mi - mt + mu
            ss_resid += float(np.sum(resid ** 2))

    for t1, cnt in cnt_by_t.items():
        ss_time += cnt * float(np.sum((mu_t[t1] - mu) ** 2))

    var_total = ss_total / n_pairs
    var_time = ss_time / n_pairs
    var_inst = ss_inst / n_pairs
    var_resid = ss_resid / n_pairs
    cross_term = var_total - (var_time + var_inst + var_resid)
    rel_err = abs(cross_term) / max(var_total, 1e-8)

    if assert_balanced_orth:
        if not is_balanced:
            raise AssertionError(f"Expected balanced trajectories, got lengths set={sorted(set(lengths))}")
        if rel_err >= tol:
            raise AssertionError(
                f"ANOVA orthogonality violated: rel_err={rel_err:.3e} >= {tol:.3e} "
                f"(tot={var_total:.6g}, time={var_time:.6g}, inst={var_inst:.6g}, resid={var_resid:.6g})"
            )

    denom = max(var_total, 1e-12)
    return {
        "n_examples": len(valid_trajs),
        "n_pairs": n_pairs,
        "is_balanced": bool(is_balanced),
        "length_min": int(min(lengths)),
        "length_max": int(max(lengths)),
        "var_total": float(var_total),
        "var_time": float(var_time),
        "var_inst": float(var_inst),
        "var_resid": float(var_resid),
        "cross_term": float(cross_term),
        "cross_rel_err": float(rel_err),
        "share_time": float(var_time / denom) if var_total > 0.0 else 0.0,
        "share_inst": float(var_inst / denom) if var_total > 0.0 else 0.0,
        "share_resid": float(var_resid / denom) if var_total > 0.0 else 0.0,
        "share_cross": float(cross_term / denom) if var_total > 0.0 else 0.0,
        "mean_raw_sq_norm": float(energy_raw / n_pairs),
        "mu_sq_norm": float(np.sum(mu ** 2)),
    }


def compute_ref_residual_energy(
    trajs: Sequence[torch.Tensor],
    ref_stats: Mapping[str, Any],
    min_count: int = MIN_REF_COUNT,
    tracker: Optional[FallbackTracker] = None,
) -> Dict[str, Any]:
    """Compute E_{i,t}[||z_{i,t} - safe_mu_t^{ref}||_2^2] and norm ratios."""
    sq_err = 0.0
    sq_raw = 0.0
    n_pairs = 0
    for tr in trajs:
        arr = tr.detach().double().cpu()
        for t0 in range(arr.shape[0]):
            t1 = t0 + 1
            mu_ref, _, _ = resolve_safe_mu_t(ref_stats, t1, min_count=min_count, tracker=tracker)
            v = arr[t0]
            diff = v - mu_ref.double()
            sq_err += float(torch.dot(diff, diff).item())
            sq_raw += float(torch.dot(v, v).item())
            n_pairs += 1
    mean_sq_err = sq_err / max(1, n_pairs)
    mean_sq_raw = sq_raw / max(1, n_pairs)
    return {
        "n_pairs": int(n_pairs),
        "mean_sq_err_vs_ref_mu_t": float(mean_sq_err),
        "mean_raw_sq_norm": float(mean_sq_raw),
        "frac_of_raw_energy": float(mean_sq_err / max(mean_sq_raw, 1e-12)),
    }


def compute_pairwise_offdiag_cosine(
    mat: np.ndarray,
    max_n: int = PAIRWISE_COS_MAX_N,
    seed: int = PAIRWISE_COS_SEED,
) -> Dict[str, Any]:
    """Exact mean/std off-diagonal cosine similarity E_{i != j} cos(z_i, z_j)."""
    arr = np.asarray(mat, dtype=np.float64)
    n = arr.shape[0]
    if n < 2:
        return {"n_sampled": int(n), "mean": float("nan"), "std": float("nan")}
    if n > max_n:
        rng = np.random.RandomState(seed)
        idx = np.sort(rng.choice(n, size=max_n, replace=False))
        arr = arr[idx]
        n = max_n
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.maximum(norms, 1e-12)
    unit = arr / safe_norms
    gram = unit @ unit.T
    mask = ~np.eye(n, dtype=bool)
    vals = gram[mask]
    return {
        "n_sampled": int(n),
        "mean": float(vals.mean()),
        "std": float(vals.std()),
        "q25": float(np.quantile(vals, 0.25)),
        "q50": float(np.quantile(vals, 0.50)),
        "q75": float(np.quantile(vals, 0.75)),
    }


def compute_centered_pca_metrics(mat: np.ndarray) -> Dict[str, Any]:
    """Centered SVD explained-variance ratios, participation ratio, and entropy effective rank."""
    arr = np.asarray(mat, dtype=np.float64)
    n, d = arr.shape
    if n < 2:
        return {"n": int(n), "dim": int(d), "total_var": 0.0}
    centered = arr - arr.mean(axis=0, keepdims=True)
    _, svals, _ = np.linalg.svd(centered, full_matrices=False)
    eig = (svals ** 2) / max(1, n - 1)
    total = float(eig.sum())
    if total <= 1e-15:
        return {
            "n": int(n),
            "dim": int(d),
            "total_var": 0.0,
            "top1": 1.0,
            "top5": 1.0,
            "top10": 1.0,
            "participation_ratio": 1.0,
            "entropy_eff_rank": 1.0,
        }
    p = eig / total
    p_pos = p[p > 1e-15]
    pr = float((eig.sum() ** 2) / max(float((eig ** 2).sum()), 1e-30))
    ent_rank = float(math.exp(-float(np.sum(p_pos * np.log(p_pos)))))
    return {
        "n": int(n),
        "dim": int(d),
        "total_var": total,
        "top1": float(p[:1].sum()),
        "top5": float(p[:5].sum()),
        "top10": float(p[:10].sum()),
        "participation_ratio": pr,
        "entropy_eff_rank": ent_rank,
    }


def compute_geometry_block(
    mat: np.ndarray,
    mu_ref_tr: Optional[np.ndarray],
    mu_ref_val: Optional[np.ndarray],
    pairwise_max_n: int = PAIRWISE_COS_MAX_N,
    seed: int = PAIRWISE_COS_SEED,
) -> Dict[str, Any]:
    """Static-bias and geometry metrics for a matrix Z of shape (N, D)."""
    arr = np.asarray(mat, dtype=np.float64)
    n = arr.shape[0]
    if n == 0:
        return {"n": 0}
    norms = np.linalg.norm(arr, axis=1)
    mean_norm = float(norms.mean())
    out: Dict[str, Any] = {
        "n": int(n),
        "mean_z_norm": mean_norm,
        "std_z_norm": float(norms.std()),
        "pairwise_cos": compute_pairwise_offdiag_cosine(arr, max_n=pairwise_max_n, seed=seed),
        "pca": compute_centered_pca_metrics(arr),
    }

    def _ref_stats(mu_r: np.ndarray) -> Dict[str, Any]:
        mr = np.asarray(mu_r, dtype=np.float64)
        mr_norm = float(np.linalg.norm(mr))
        cos_vals = (arr @ mr) / np.maximum(norms * max(mr_norm, 1e-12), 1e-12)
        rel_devs = np.linalg.norm(arr - mr[None, :], axis=1) / np.maximum(norms, 1e-12)
        return {
            "mu_ref_norm": mr_norm,
            "norm_ratio_mu_over_mean_z": float(mr_norm / max(mean_norm, 1e-12)),
            "cos_mean": float(cos_vals.mean()),
            "cos_std": float(cos_vals.std()),
            "cos_q25": float(np.quantile(cos_vals, 0.25)),
            "cos_q50": float(np.quantile(cos_vals, 0.50)),
            "cos_q75": float(np.quantile(cos_vals, 0.75)),
            "rel_dev_mean": float(rel_devs.mean()),
            "rel_dev_std": float(rel_devs.std()),
            "rel_dev_q50": float(np.quantile(rel_devs, 0.50)),
        }

    if mu_ref_tr is not None:
        out["vs_train1k"] = _ref_stats(mu_ref_tr)
    if mu_ref_val is not None:
        out["vs_val"] = _ref_stats(mu_ref_val)
    return out


# ---------------------------------------------------------------------------
# Variance-Component Vector Transforms & Nested m-of-T Subset Generators
# ---------------------------------------------------------------------------


def build_variance_component_trajectory(
    arm: str,
    z_base_traj: torch.Tensor,
    stats: Mapping[str, Any],
    example_idx: int,
    min_count: int = MIN_REF_COUNT,
    tracker: Optional[FallbackTracker] = None,
) -> torch.Tensor:
    """Compute exact variance-component replacement trajectory (T, D) float32 from unperturbed baseline.

    Formulas (Aswal et al. Fig. 20, mu_i = mean_{t=1..#L_base} z_{i,t}):
      ablate_time      : z_t - mu_t + mu
      ablate_inst      : z_t - mu_i + mu
      ablate_resid     : mu_t + mu_i - mu
      isolate_time     : mu_t
      isolate_inst     : mu_i
      isolate_resid    : z_t - mu_t - mu_i + 2 * mu
      matched_norm_rand: z_t + eps * (||mu_t - mu||_2 / ||eps||_2)
    """
    z = z_base_traj.detach().float().cpu()
    T, D = z.shape
    mu = stats["mu_global"].detach().float().cpu()
    mu_i = z.double().mean(dim=0).float()

    out = torch.empty_like(z)
    for t0 in range(T):
        t1 = t0 + 1
        mu_t, _, _ = resolve_safe_mu_t(stats, t1, min_count=min_count, tracker=tracker)
        mu_t = mu_t.detach().float().cpu()
        zt = z[t0]
        if arm == "vc_ablate_time":
            out[t0] = zt - mu_t + mu
        elif arm == "vc_ablate_inst":
            out[t0] = zt - mu_i + mu
        elif arm == "vc_ablate_resid":
            out[t0] = mu_t + mu_i - mu
        elif arm == "vc_isolate_time":
            out[t0] = mu_t
        elif arm == "vc_isolate_inst":
            out[t0] = mu_i
        elif arm == "vc_isolate_resid":
            out[t0] = zt - mu_t - mu_i + 2.0 * mu
        elif arm == "vc_matched_norm_rand":
            target_norm = float((mu_t.double() - mu.double()).norm().item())
            gen = torch.Generator(device="cpu")
            gen.manual_seed(1000003 * (int(example_idx) + 1) + 97 * t1)
            eps = torch.randn((D,), generator=gen, dtype=torch.float32)
            eps_norm = float(eps.double().norm().item())
            scale = target_norm / max(eps_norm, 1e-12)
            out[t0] = zt + eps * scale
        else:
            raise ValueError(f"Unknown variance-component arm: {arm}")
    return out


def build_nested_random_perm(n_slots: int, perm_id: int, example_idx: int) -> List[int]:
    """Return deterministic 1-indexed permutation of slots 1..n_slots."""
    slots = list(range(1, n_slots + 1))
    rng = random.Random(100003 * (int(perm_id) + 1) + int(example_idx))
    rng.shuffle(slots)
    return slots


def build_m_of_t_specs(
    T: int,
    example_idx: int,
    model_name: str,
    dataset: str,
    role_tags: Sequence[str],
    n_random_perms: int,
) -> List[Dict[str, Any]]:
    """Build exact subset specs for one example of length T."""
    specs: List[Dict[str, Any]] = [
        {"subset_type": "baseline", "perm_id": -1, "m": 0, "slots": []},
        {"subset_type": "all_mean", "perm_id": -1, "m": T, "slots": list(range(1, T + 1))},
    ]
    max_m = min(6, T - 1)

    for pid in range(n_random_perms):
        perm = build_nested_random_perm(T, pid, example_idx)
        for m in range(1, max_m + 1):
            specs.append({
                "subset_type": "random",
                "perm_id": pid,
                "m": m,
                "slots": sorted(perm[:m]),
            })

    for m in range(1, max_m + 1):
        specs.append({
            "subset_type": "prefix",
            "perm_id": -1,
            "m": m,
            "slots": list(range(1, m + 1)),
        })
        specs.append({
            "subset_type": "suffix",
            "perm_id": -1,
            "m": m,
            "slots": list(range(T - m + 1, T + 1)),
        })

    if T == 6:
        for keep_t in range(1, 7):
            specs.append({
                "subset_type": "leave_one_in",
                "perm_id": keep_t,
                "m": 5,
                "slots": [t for t in range(1, 7) if t != keep_t],
                "kept_slot": keep_t,
            })

    if model_name in ("route_b", "colar_ca"):
        if dataset == "gsm8k":
            if len(role_tags) == T:
                r4_slots = [t for t in range(1, T + 1) if role_tags[t - 1] == "R4_res"]
                r12_slots = [t for t in range(1, T + 1) if role_tags[t - 1] == "R12_expr"]
                role_source = "decoded_chunk_text"
            else:
                r4_slots = [t for t in range(1, T + 1) if t % 2 == 0]
                r12_slots = [t for t in range(1, T + 1) if t % 2 == 1]
                role_source = "parity_fallback_no_probe"
            if 0 < len(r4_slots) < T:
                specs.append({
                    "subset_type": "role_replace_r4_keep_r12",
                    "perm_id": -1,
                    "m": len(r4_slots),
                    "slots": r4_slots,
                    "role_source": role_source,
                })
            if 0 < len(r12_slots) < T:
                specs.append({
                    "subset_type": "role_replace_r12_keep_r4",
                    "perm_id": -1,
                    "m": len(r12_slots),
                    "slots": r12_slots,
                    "role_source": role_source,
                })
        elif dataset == "prosqa":
            if len(role_tags) == T:
                commit_slots = [t for t in range(1, T + 1) if role_tags[t - 1] == "commit"]
                premise_slots = [t for t in range(1, T + 1) if role_tags[t - 1] == "premise"]
                role_source = "decoded_chunk_text"
            else:
                commit_slots = [t for t in range(1, T + 1) if t % 2 == 0]
                premise_slots = [t for t in range(1, T + 1) if t % 2 == 1]
                role_source = "parity_fallback_no_probe"
            if 0 < len(commit_slots) < T:
                specs.append({
                    "subset_type": "role_replace_even_keep_odd",
                    "perm_id": -1,
                    "m": len(commit_slots),
                    "slots": commit_slots,
                    "role_source": role_source,
                })
            if 0 < len(premise_slots) < T:
                specs.append({
                    "subset_type": "role_replace_odd_keep_even",
                    "perm_id": -1,
                    "m": len(premise_slots),
                    "slots": premise_slots,
                    "role_source": role_source,
                })

    return specs


# ---------------------------------------------------------------------------
# Environment / Hardware / Dataset Loaders
# ---------------------------------------------------------------------------


def query_env_info(device: torch.device, dtype: torch.dtype) -> Dict[str, Any]:
    gpu_name = "none"
    gpu_uuid = "none"
    gpu_mem = "0 MiB"
    if torch.cuda.is_available():
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,uuid,memory.total", "--format=csv,noheader"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=10,
            )
            first = next((ln.strip() for ln in out.splitlines() if ln.strip()), "")
            if first:
                parts = [p.strip() for p in first.split(",")]
                if len(parts) >= 3:
                    gpu_name, gpu_uuid, gpu_mem = parts[0], parts[1], parts[2]
                else:
                    gpu_name = first
        except (OSError, subprocess.SubprocessError) as exc:
            gpu_name = f"nvidia-smi-error:{exc}"
    cap = list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else [0, 0]
    return {
        "hostname": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
        "gpu_name": gpu_name,
        "gpu_uuid": gpu_uuid,
        "gpu_memory_total": gpu_mem,
        "cuda_capability": cap,
        "torch_version": torch.__version__,
        "dtype": str(dtype),
        "device": str(device),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def enforce_hardware_guards(env_info: Mapping[str, Any], require_bf16: bool, require_full_a100: bool) -> None:
    if require_bf16:
        if "bfloat16" not in str(env_info["dtype"]):
            raise RuntimeError(f"--require-bf16 failed: dtype={env_info['dtype']}")
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("--require-bf16 failed: CUDA BF16 unsupported on this device")
    if require_full_a100:
        name = str(env_info["gpu_name"])
        uuid = str(env_info["gpu_uuid"])
        mem_str = str(env_info["gpu_memory_total"])
        m_num = re.search(r"(\d+)", mem_str)
        mem_mib = int(m_num.group(1)) if m_num else 0
        if "MIG" in name.upper() or "MIG" in uuid.upper():
            raise RuntimeError(f"--require-full-a100 failed: MIG slice detected ({name}, {uuid})")
        if "A100" not in name.upper() or mem_mib < 70000:
            raise RuntimeError(f"--require-full-a100 failed: got {name} ({mem_str}), need full A100-80GB")


def load_dataset_all_splits(dataset: str) -> Dict[str, List[Any]]:
    if dataset == "gsm8k":
        return load_gsm8k_aug_splits(mode="cot", seed=0)
    if dataset == "prosqa":
        return {
            "train": load_prosqa_split("train", local_path="data/prosqa/prosqa_train.json"),
            "validation": load_prosqa_split("valid", local_path="data/prosqa/prosqa_valid.json"),
            "test": load_prosqa_split("test", local_path="data/prosqa/prosqa_test.json"),
        }
    raise ValueError(f"Unsupported dataset: {dataset}")


def sample_train_subset(train_examples: Sequence[Any], n: int = TRAIN_SAMPLE_SIZE, seed: int = TRAIN_SAMPLE_SEED) -> Tuple[List[Any], List[int]]:
    if len(train_examples) < n:
        raise ValueError(f"train split has only {len(train_examples)} examples < requested {n}")
    rng = random.Random(seed)
    indices = sorted(rng.sample(range(len(train_examples)), n))
    return [train_examples[i] for i in indices], indices


def cleanup_gpu(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Unified Standalone Model Adapters (Strict Key Audits, cur_pos[:, -1:] + 1)
# ---------------------------------------------------------------------------


@dataclass
class RolloutOutput:
    pred_raw: str
    pred_extracted: str
    pred_num: Optional[float]
    malformed: bool
    correct: bool
    n_latent: int
    z_list: List[torch.Tensor] = field(default_factory=list)  # CPU float32 per step (interface space)
    first_answer_logits: Optional[torch.Tensor] = None


class RouteBStandaloneAdapter:
    """Adapter for CodecTargetCoLaR (Route B CA 12/4)."""

    def __init__(self, dataset: str, model_name: str, seed: int, device: torch.device, dtype: torch.dtype):
        from peft import LoraConfig, TaskType, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from dlm.models.codec_colar_gen import CodecTargetCoLaR
        from dlm.train.train_llm_generator import load_frozen_codec

        spec = MODEL_SPECS[(dataset, "route_b")]
        self.dataset = dataset
        self.model_key = "route_b"
        self.family = "route_b"
        self.seed = seed
        self.device = device
        self.dtype = dtype
        self.max_new_tokens = int(spec["max_new_tokens"])
        self.run_dir = Path(spec["run_dir_tmpl"].format(seed=seed))
        self.ckpt_path = self.run_dir / str(spec["ckpt_file"])
        if not self.ckpt_path.exists():
            raise FileNotFoundError(f"Missing checkpoint: {self.ckpt_path}")

        ck = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
        self.cfg = dict(ck["cfg"])
        self.codec_ckpt_path = str(self.cfg["codec_ckpt"])
        codec = load_frozen_codec(self.codec_ckpt_path, device, dtype, model_name_override=model_name)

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

        mods = [m.strip() for m in str(self.cfg["target_modules"]).split(",") if m.strip()]
        lcfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=int(self.cfg["lora_r"]),
            lora_alpha=int(self.cfg["lora_alpha"]),
            lora_dropout=0.05,
            target_modules=mods,
        )
        llm = get_peft_model(base, lcfg)
        self.model = CodecTargetCoLaR(
            llm=llm,
            tokenizer=tok,
            codec=codec,
            codec_tokenizer=ctok,
            max_cot_len=codec.cfg.max_cot_len,
            max_q_len=int(self.cfg.get("max_q_len", 512)),
        ).to(device)

        incompat = self.model.load_state_dict(ck["state_dict"], strict=False)
        # Stage-1 frozen codec.* was already loaded with strict=True by load_frozen_codec().
        self.load_report = verify_loaded_state_dict(
            f"{dataset}:route_b:s{seed}",
            incompat.missing_keys,
            incompat.unexpected_keys,
            ignore_missing_prefixes=("codec.",),
        )
        self.model.eval()

        self.tok = tok
        self.ctok = ctok
        self.codec = codec
        self.max_n_latent_forward = int(self.cfg.get("max_n_latent_forward", 64))
        self.sep_id = int(self.model.thinking_separator_id)
        self.emb_layer = self.model.llm.get_input_embeddings()
        self.sep_emb = self.emb_layer(torch.tensor([[self.sep_id]], device=device, dtype=torch.long)).detach()
        self.residual_colar = bool(self.model.residual_colar)
        if not self.residual_colar:
            self.bias_norm = float(self.model.codec_in_proj.bias.detach().float().norm().item())
            self.weight_norm = float(self.model.codec_in_proj.weight.detach().float().norm().item())
        else:
            self.bias_norm = 0.0
            self.weight_norm = 0.0

        self.hook_description = "z_next = latent_policy(h_last, temp=1e-6).mean (pre-codec_in_proj)"
        self.delimiter_note = (
            "k0_strip feeds [q_text_ending_with_'###', sep_emb('###')] directly into greedy generate() "
            "(0 latent forward passes, 0 latent vectors), matching latent_generate() at L=0."
        )
        self.expected_acc = float(spec["expected_acc"][seed])
        self.no_cot_ref_acc = float(spec["no_cot_ref_acc"])
        print(
            f"[load:{dataset}:route_b:s{seed}] ckpt={self.ckpt_path} codec={self.codec_ckpt_path} "
            f"missing={self.load_report['n_missing_keys']} unexpected={self.load_report['n_unexpected_keys']} "
            f"codec_in_proj_bias_norm={self.bias_norm:.6f} residual_colar={self.residual_colar}",
            flush=True,
        )

    def _question_ids_and_embeds(self, question: str) -> Tuple[List[int], torch.Tensor]:
        suffix = self.model.speed_template.format(self.model.R) + self.model.thinking_separator
        q_text = self.model.question_template.format(question.strip()) + suffix
        q_ids = self.tok(q_text, return_tensors="pt", add_special_tokens=False)["input_ids"].to(self.device)
        return q_ids[0].cpu().tolist(), self.emb_layer(q_ids)

    def _z_to_lat_embed(self, z_next: torch.Tensor) -> torch.Tensor:
        if self.residual_colar:
            return (z_next * self.model.embeds_std).to(self.dtype)
        return self.model.codec_in_proj(z_next.to(self.model.codec_in_proj.weight.dtype)).to(self.dtype)

    def apply_post_proj(self, z_traj: torch.Tensor) -> np.ndarray:
        """Project CPU float32 pre-proj trajectory (L, d_z) -> post-codec_in_proj (L, H)."""
        with torch.no_grad():
            z_dev = z_traj.to(device=self.device, dtype=torch.float32)
            emb = self._z_to_lat_embed(z_dev)
            return emb.detach().float().cpu().numpy()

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

    def _greedy_generate_from_full_embeds(
        self,
        full_embeds: torch.Tensor,
        return_first_logits: bool = False,
    ) -> Tuple[str, Optional[torch.Tensor]]:
        mask = torch.ones((1, full_embeds.shape[1]), device=self.device, dtype=torch.long)
        first_logits: Optional[torch.Tensor] = None
        if return_first_logits:
            pos = torch.arange(full_embeds.shape[1], device=self.device, dtype=torch.long).unsqueeze(0)
            out0 = self.model.llm(inputs_embeds=full_embeds, attention_mask=mask, position_ids=pos, use_cache=False)
            first_logits = out0.logits[0, -1, :].detach().float().cpu()
        pred_ids = self.model.llm.generate(
            inputs_embeds=full_embeds,
            attention_mask=mask,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            pad_token_id=self.tok.pad_token_id,
            eos_token_id=self.tok.eos_token_id,
        )
        return self.tok.decode(pred_ids[0], skip_special_tokens=True), first_logits

    def _wrap_output(
        self,
        pred_raw: str,
        example: Any,
        n_lat: int,
        z_list: List[torch.Tensor],
        first_logits: Optional[torch.Tensor],
    ) -> RolloutOutput:
        ext, num, mal = canonical_pred_str(pred_raw, self.dataset)
        if self.dataset == "prosqa":
            mal = mal or is_prosqa_malformed(ext, example)
        corr = check_correct(ext, example, self.dataset)
        return RolloutOutput(
            pred_raw=pred_raw,
            pred_extracted=ext,
            pred_num=num,
            malformed=mal,
            correct=corr,
            n_latent=n_lat,
            z_list=z_list,
            first_answer_logits=first_logits,
        )

    @torch.no_grad()
    def rollout_closed_loop(
        self,
        example: Any,
        replace_map: Optional[Mapping[int, torch.Tensor]] = None,
        post_proj_zero_slots: Optional[Set[int]] = None,
        force_stop_k: Optional[int] = None,
        generate_answer: bool = True,
        save_latents: bool = True,
        return_first_logits: bool = False,
    ) -> RolloutOutput:
        _, q_embeds = self._question_ids_and_embeds(example.question)
        L_q = q_embeds.shape[1]
        cur_mask = torch.ones((1, L_q), device=self.device, dtype=torch.long)
        cur_pos = torch.arange(L_q, device=self.device, dtype=torch.long).unsqueeze(0)
        max_steps = int(force_stop_k) if force_stop_k is not None else self.max_n_latent_forward

        was_cache = getattr(self.model.llm.config, "use_cache", False)
        self.model.llm.config.use_cache = True
        all_embeds = [q_embeds]
        z_out: List[torch.Tensor] = []
        n_lat = 0
        try:
            outputs = self.model.llm(
                inputs_embeds=q_embeds,
                attention_mask=cur_mask,
                position_ids=cur_pos,
                use_cache=True,
                output_hidden_states=True,
            )
            past_kv = outputs.past_key_values
            for step_idx in range(1, max_steps + 1):
                h_last = outputs.hidden_states[-1][:, -1:, :].float()
                dist = self.model.latent_policy(h_last, temperature=1e-6)
                z_next = dist.mean

                if post_proj_zero_slots is not None and step_idx in post_proj_zero_slots:
                    z_next = torch.zeros_like(z_next)
                    lat_embed = torch.zeros((1, 1, q_embeds.shape[-1]), device=self.device, dtype=self.dtype)
                elif replace_map is not None and step_idx in replace_map:
                    z_next = replace_map[step_idx].to(device=self.device, dtype=z_next.dtype).view_as(z_next)
                    lat_embed = self._z_to_lat_embed(z_next)
                else:
                    lat_embed = self._z_to_lat_embed(z_next)

                all_embeds.append(lat_embed)
                if save_latents:
                    z_out.append(z_next[0, 0].detach().float().cpu())
                cur_mask = torch.cat([cur_mask, torch.ones((1, 1), device=self.device, dtype=torch.long)], dim=1)
                cur_pos = cur_pos[:, -1:] + 1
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

                if force_stop_k is None:
                    next_tok = int(outputs.logits[0, -1].argmax().item())
                    if next_tok == self.sep_id:
                        break

            pred_raw = ""
            first_logits = None
            if generate_answer:
                full_embeds = torch.cat(all_embeds + [self.sep_emb], dim=1)
                pred_raw, first_logits = self._greedy_generate_from_full_embeds(
                    full_embeds, return_first_logits=return_first_logits
                )
        finally:
            self.model.llm.config.use_cache = was_cache

        return self._wrap_output(pred_raw, example, n_lat, z_out, first_logits)

    @torch.no_grad()
    def rollout_cached_override(
        self,
        example: Any,
        z_seq_override: torch.Tensor,
        post_proj_zero_all: bool = False,
        return_first_logits: bool = False,
    ) -> RolloutOutput:
        _, q_embeds = self._question_ids_and_embeds(example.question)
        T = int(z_seq_override.shape[0])
        if post_proj_zero_all:
            lat_embeds = torch.zeros((1, T, q_embeds.shape[-1]), device=self.device, dtype=self.dtype)
            z_out = [torch.zeros((z_seq_override.shape[1],), dtype=torch.float32) for _ in range(T)]
        elif T > 0:
            z_dev = z_seq_override.to(device=self.device, dtype=torch.float32).unsqueeze(0)
            lat_embeds = self._z_to_lat_embed(z_dev)
            z_out = [z_seq_override[t].detach().float().cpu() for t in range(T)]
        else:
            lat_embeds = q_embeds[:, :0, :]
            z_out = []

        full_embeds = torch.cat([q_embeds, lat_embeds, self.sep_emb], dim=1)
        pred_raw, first_logits = self._greedy_generate_from_full_embeds(
            full_embeds, return_first_logits=return_first_logits
        )
        return self._wrap_output(pred_raw, example, T, z_out, first_logits)

    def _decode_generated_batch(
        self,
        full_embeds: torch.Tensor,
        return_first_logits: bool = False,
    ) -> Tuple[List[str], Optional[torch.Tensor]]:
        B, L, _ = full_embeds.shape
        mask = torch.ones((B, L), device=self.device, dtype=torch.long)
        first_logits: Optional[torch.Tensor] = None
        if return_first_logits:
            pos = torch.arange(L, device=self.device, dtype=torch.long).unsqueeze(0).expand(B, L)
            out0 = self.model.llm(inputs_embeds=full_embeds, attention_mask=mask, position_ids=pos, use_cache=False)
            first_logits = out0.logits[:, -1, :].detach().float().cpu()
        pred_ids = self.model.llm.generate(
            inputs_embeds=full_embeds,
            attention_mask=mask,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            pad_token_id=self.tok.pad_token_id,
            eos_token_id=self.tok.eos_token_id,
        )
        eos_id = int(self.tok.eos_token_id)
        texts: List[str] = []
        for b in range(B):
            ids_b = pred_ids[b].cpu().tolist()
            if eos_id in ids_b:
                ids_b = ids_b[: ids_b.index(eos_id) + 1]
            texts.append(self.tok.decode(ids_b, skip_special_tokens=True))
        return texts, first_logits

    @torch.no_grad()
    def rollout_cached_override_batch(
        self,
        example: Any,
        z_seqs: torch.Tensor,
        return_first_logits: bool = False,
    ) -> List[RolloutOutput]:
        _, q_embeds = self._question_ids_and_embeds(example.question)
        B, T, _ = z_seqs.shape
        q_b = q_embeds.expand(B, -1, -1)
        sep_b = self.sep_emb.expand(B, -1, -1)
        if T > 0:
            lat_b = self._z_to_lat_embed(z_seqs.to(device=self.device, dtype=torch.float32))
            full_embeds = torch.cat([q_b, lat_b, sep_b], dim=1)
        else:
            full_embeds = torch.cat([q_b, sep_b], dim=1)
        texts, first_logits = self._decode_generated_batch(full_embeds, return_first_logits=return_first_logits)
        return [
            self._wrap_output(texts[b], example, T, [], first_logits[b] if first_logits is not None else None)
            for b in range(B)
        ]

    @torch.no_grad()
    def rollout_closed_loop_batch(
        self,
        example: Any,
        slot_sets: Sequence[frozenset[int]],
        mu_vec_by_t: Mapping[int, torch.Tensor],
        T: int,
        return_first_logits: bool = False,
    ) -> List[RolloutOutput]:
        _, q_embeds = self._question_ids_and_embeds(example.question)
        B = len(slot_sets)
        L_q = q_embeds.shape[1]
        q_b = q_embeds.expand(B, -1, -1)
        cur_mask = torch.ones((B, L_q), device=self.device, dtype=torch.long)
        cur_pos = torch.arange(L_q, device=self.device, dtype=torch.long).unsqueeze(0).expand(B, L_q)

        was_cache = getattr(self.model.llm.config, "use_cache", False)
        self.model.llm.config.use_cache = True
        all_embeds = [q_b]
        try:
            outputs = self.model.llm(
                inputs_embeds=q_b,
                attention_mask=cur_mask,
                position_ids=cur_pos,
                use_cache=True,
                output_hidden_states=True,
            )
            past_kv = outputs.past_key_values
            for step_idx in range(1, T + 1):
                h_last = outputs.hidden_states[-1][:, -1:, :].float()
                z_next = self.model.latent_policy(h_last, temperature=1e-6).mean
                rep_idx = [b for b, ss in enumerate(slot_sets) if step_idx in ss]
                if rep_idx:
                    mu_t = mu_vec_by_t[step_idx].to(device=self.device, dtype=z_next.dtype).view(1, 1, -1)
                    z_next = z_next.clone()
                    z_next[rep_idx] = mu_t
                lat_embed = self._z_to_lat_embed(z_next)
                all_embeds.append(lat_embed)
                cur_mask = torch.cat([cur_mask, torch.ones((B, 1), device=self.device, dtype=torch.long)], dim=1)
                cur_pos = cur_pos[:, -1:] + 1
                outputs = self.model.llm(
                    inputs_embeds=lat_embed,
                    attention_mask=cur_mask,
                    position_ids=cur_pos,
                    past_key_values=past_kv,
                    use_cache=True,
                    output_hidden_states=True,
                )
                past_kv = outputs.past_key_values

            full_embeds = torch.cat(all_embeds + [self.sep_emb.expand(B, -1, -1)], dim=1)
            texts, first_logits = self._decode_generated_batch(full_embeds, return_first_logits=return_first_logits)
        finally:
            self.model.llm.config.use_cache = was_cache
        return [
            self._wrap_output(texts[b], example, T, [], first_logits[b] if first_logits is not None else None)
            for b in range(B)
        ]

    @torch.no_grad()
    def rollout_k0_strip(self, example: Any) -> Tuple[RolloutOutput, Dict[str, Any]]:
        q_ids, q_embeds = self._question_ids_and_embeds(example.question)
        full_embeds = torch.cat([q_embeds, self.sep_emb], dim=1)
        pred_raw, _ = self._greedy_generate_from_full_embeds(full_embeds, return_first_logits=False)
        out = self._wrap_output(pred_raw, example, 0, [], None)
        full_ids = q_ids + [self.sep_id]
        meta = {
            "prompt_token_ids": full_ids,
            "prompt_decoded": self.tok.decode(full_ids, skip_special_tokens=False),
            "n_latent_tokens": 0,
            "n_latent_forwards": 0,
            "delimiters_kept": "prompt_trailing_### + sep_emb('###')",
        }
        return out, meta

    def cleanup(self) -> None:
        cleanup_gpu(self.device)


class Phase2CoLaRStandaloneAdapter:
    """Adapter for Phase2CoLaR (CoLaR+CA 12/4 and CoLaR c=5)."""

    def __init__(self, dataset: str, model_key: str, model_name: str, seed: int, device: torch.device, dtype: torch.dtype):
        from dlm.train.train_phase2_colar import build_colar_model

        spec = MODEL_SPECS[(dataset, model_key)]
        self.dataset = dataset
        self.model_key = model_key
        self.family = "colar"
        self.seed = seed
        self.device = device
        self.dtype = dtype
        self.max_new_tokens = int(spec["max_new_tokens"])
        self.run_dir = Path(spec["run_dir_tmpl"].format(seed=seed))
        self.ckpt_path = self.run_dir / str(spec["ckpt_file"])
        if not self.ckpt_path.exists():
            raise FileNotFoundError(f"Missing checkpoint: {self.ckpt_path}")

        ck = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
        self.cfg = dict(ck["cfg"])
        mods = [m.strip() for m in str(self.cfg["target_modules"]).split(",") if m.strip()]
        self.model = build_colar_model(
            model_name=model_name,
            system=str(self.cfg["system"]),
            c=int(self.cfg["c"]),
            c_prime=int(self.cfg["c_prime"]),
            K=int(self.cfg["K"]),
            refine_steps=int(self.cfg["refine_steps"]),
            lora_r=int(self.cfg["lora_r"]),
            lora_alpha=int(self.cfg["lora_alpha"]),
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
        incompat = self.model.load_state_dict(ck["state_dict"], strict=False)
        self.load_report = verify_loaded_state_dict(
            f"{dataset}:{model_key}:s{seed}", incompat.missing_keys, incompat.unexpected_keys
        )
        self.model.eval()
        if self.model.use_c3a:
            raise NotImplementedError("C3a refinement is not expected for step2 checkpoints")

        self.tok = self.model.tokenizer
        self.max_n_latent_forward = int(self.cfg.get("max_n_latent_forward", 64))
        self.sep_id = int(self.model.thinking_separator_id)
        self.emb_layer = self.model.get_input_embeddings()
        self.sep_emb = self.emb_layer(torch.tensor([[self.sep_id]], device=device, dtype=torch.long)).detach()
        self.embeds_std = float(self.model.embeds_std)
        self.use_c2 = bool(self.model.use_c2)
        self.bias_norm = 0.0
        self.hook_description = "sample_val = latent_policy(h_last, temp=1e-6).mean (pre-embeds_std)"
        self.delimiter_note = (
            "Chunk-0 '###' uses 1/(1+1e-5) scaling in training compress_steps_batch() vs raw unscaled emb "
            "in latent_generate(). k0_strip matches latent_generate() at L=0: [q_text_ending_with_'###', sep_emb('###')] "
            "(unscaled, 0 latent forward passes, 0 latent vectors)."
        )
        self.expected_acc = float(spec["expected_acc"][seed])
        self.no_cot_ref_acc = float(spec["no_cot_ref_acc"])
        print(
            f"[load:{dataset}:{model_key}:s{seed}] ckpt={self.ckpt_path} sys={self.cfg['system']} "
            f"strat={self.cfg.get('chunk_strategy')} c={self.cfg['c']} embeds_std={self.embeds_std} "
            f"use_c2={self.use_c2} missing={self.load_report['n_missing_keys']} "
            f"unexpected={self.load_report['n_unexpected_keys']}",
            flush=True,
        )

    def _question_ids_and_embeds(self, question: str) -> Tuple[List[int], torch.Tensor]:
        suffix = self.model.speed_template.format(self.model.c) + self.model.thinking_separator
        q_text = self.model.question_template.format(question.strip()) + suffix
        q_ids = self.tok(q_text, return_tensors="pt", add_special_tokens=False)["input_ids"].to(self.device)
        return q_ids[0].cpu().tolist(), self.emb_layer(q_ids)

    def _val_to_lat_embed(self, sample_val: torch.Tensor) -> torch.Tensor:
        if self.use_c2:
            return (self.model.latent_policy.combine_slots(sample_val) * self.embeds_std).to(self.dtype)
        return (sample_val * self.embeds_std).to(self.dtype)

    def compute_n_gold_latents(self, example: Any) -> int:
        steps_str = "\n".join(s.strip() for s in example.steps if s.strip()) if example.steps else ""
        ch = self.model.build_chunks_for_batch(
            [steps_str], questions=[example.question], prompts=[example.prompt], step_lists=[example.steps]
        )[0]
        return max(0, len(ch) - 1)

    def decode_chunks_from_z(self, z_list: Sequence[torch.Tensor]) -> Tuple[List[str], str]:
        return [], ""

    def _greedy_generate_from_full_embeds(
        self,
        full_embeds: torch.Tensor,
        return_first_logits: bool = False,
    ) -> Tuple[str, Optional[torch.Tensor]]:
        mask = torch.ones((1, full_embeds.shape[1]), device=self.device, dtype=torch.long)
        first_logits: Optional[torch.Tensor] = None
        if return_first_logits:
            pos = torch.arange(full_embeds.shape[1], device=self.device, dtype=torch.long).unsqueeze(0)
            out0 = self.model.llm(inputs_embeds=full_embeds, attention_mask=mask, position_ids=pos, use_cache=False)
            first_logits = out0.logits[0, -1, :].detach().float().cpu()
        pred_ids = self.model.llm.generate(
            inputs_embeds=full_embeds,
            attention_mask=mask,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            pad_token_id=self.tok.pad_token_id,
            eos_token_id=self.tok.eos_token_id,
        )
        return self.tok.decode(pred_ids[0], skip_special_tokens=True), first_logits

    def _wrap_output(
        self,
        pred_raw: str,
        example: Any,
        n_lat: int,
        z_list: List[torch.Tensor],
        first_logits: Optional[torch.Tensor],
    ) -> RolloutOutput:
        ext, num, mal = canonical_pred_str(pred_raw, self.dataset)
        if self.dataset == "prosqa":
            mal = mal or is_prosqa_malformed(ext, example)
        corr = check_correct(ext, example, self.dataset)
        return RolloutOutput(
            pred_raw=pred_raw,
            pred_extracted=ext,
            pred_num=num,
            malformed=mal,
            correct=corr,
            n_latent=n_lat,
            z_list=z_list,
            first_answer_logits=first_logits,
        )

    @torch.no_grad()
    def rollout_closed_loop(
        self,
        example: Any,
        replace_map: Optional[Mapping[int, torch.Tensor]] = None,
        post_proj_zero_slots: Optional[Set[int]] = None,
        force_stop_k: Optional[int] = None,
        generate_answer: bool = True,
        save_latents: bool = True,
        return_first_logits: bool = False,
    ) -> RolloutOutput:
        if post_proj_zero_slots:
            raise ValueError("post_proj_zero_slots applies only to Route B")
        _, q_embeds = self._question_ids_and_embeds(example.question)
        L_q = q_embeds.shape[1]
        cur_mask = torch.ones((1, L_q), device=self.device, dtype=torch.long)
        cur_pos = torch.arange(L_q, device=self.device, dtype=torch.long).unsqueeze(0)
        max_steps = int(force_stop_k) if force_stop_k is not None else self.max_n_latent_forward

        was_cache = getattr(self.model.llm.config, "use_cache", False)
        self.model.llm.config.use_cache = True
        all_embeds = [q_embeds]
        z_out: List[torch.Tensor] = []
        n_lat = 0
        try:
            outputs = self.model.llm(
                inputs_embeds=q_embeds,
                attention_mask=cur_mask,
                position_ids=cur_pos,
                use_cache=True,
                output_hidden_states=True,
            )
            past_kv = outputs.past_key_values
            for step_idx in range(1, max_steps + 1):
                h_last = outputs.hidden_states[-1][:, -1:, :].float()
                dist = self.model.latent_policy(h_last, temperature=1e-6)
                sample_val = dist.mean
                if replace_map is not None and step_idx in replace_map:
                    sample_val = replace_map[step_idx].to(device=self.device, dtype=sample_val.dtype).view_as(sample_val)
                lat_embed = self._val_to_lat_embed(sample_val)

                all_embeds.append(lat_embed)
                if save_latents:
                    z_out.append(sample_val[0, 0].detach().float().cpu())
                cur_mask = torch.cat([cur_mask, torch.ones((1, 1), device=self.device, dtype=torch.long)], dim=1)
                cur_pos = cur_pos[:, -1:] + 1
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

                if force_stop_k is None:
                    next_tok = int(outputs.logits[0, -1].argmax().item())
                    if next_tok == self.sep_id:
                        break

            pred_raw = ""
            first_logits = None
            if generate_answer:
                full_embeds = torch.cat(all_embeds + [self.sep_emb], dim=1)
                pred_raw, first_logits = self._greedy_generate_from_full_embeds(
                    full_embeds, return_first_logits=return_first_logits
                )
        finally:
            self.model.llm.config.use_cache = was_cache

        return self._wrap_output(pred_raw, example, n_lat, z_out, first_logits)

    @torch.no_grad()
    def rollout_cached_override(
        self,
        example: Any,
        z_seq_override: torch.Tensor,
        post_proj_zero_all: bool = False,
        return_first_logits: bool = False,
    ) -> RolloutOutput:
        if post_proj_zero_all:
            raise ValueError("post_proj_zero_all applies only to Route B")
        _, q_embeds = self._question_ids_and_embeds(example.question)
        T = int(z_seq_override.shape[0])
        if T > 0:
            z_dev = z_seq_override.to(device=self.device, dtype=torch.float32).unsqueeze(0)
            lat_embeds = self._val_to_lat_embed(z_dev)
            z_out = [z_seq_override[t].detach().float().cpu() for t in range(T)]
        else:
            lat_embeds = q_embeds[:, :0, :]
            z_out = []

        full_embeds = torch.cat([q_embeds, lat_embeds, self.sep_emb], dim=1)
        pred_raw, first_logits = self._greedy_generate_from_full_embeds(
            full_embeds, return_first_logits=return_first_logits
        )
        return self._wrap_output(pred_raw, example, T, z_out, first_logits)

    def _decode_generated_batch(
        self,
        full_embeds: torch.Tensor,
        return_first_logits: bool = False,
    ) -> Tuple[List[str], Optional[torch.Tensor]]:
        B, L, _ = full_embeds.shape
        mask = torch.ones((B, L), device=self.device, dtype=torch.long)
        first_logits: Optional[torch.Tensor] = None
        if return_first_logits:
            pos = torch.arange(L, device=self.device, dtype=torch.long).unsqueeze(0).expand(B, L)
            out0 = self.model.llm(inputs_embeds=full_embeds, attention_mask=mask, position_ids=pos, use_cache=False)
            first_logits = out0.logits[:, -1, :].detach().float().cpu()
        pred_ids = self.model.llm.generate(
            inputs_embeds=full_embeds,
            attention_mask=mask,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            pad_token_id=self.tok.pad_token_id,
            eos_token_id=self.tok.eos_token_id,
        )
        eos_id = int(self.tok.eos_token_id)
        texts: List[str] = []
        for b in range(B):
            ids_b = pred_ids[b].cpu().tolist()
            if eos_id in ids_b:
                ids_b = ids_b[: ids_b.index(eos_id) + 1]
            texts.append(self.tok.decode(ids_b, skip_special_tokens=True))
        return texts, first_logits

    @torch.no_grad()
    def rollout_cached_override_batch(
        self,
        example: Any,
        z_seqs: torch.Tensor,
        return_first_logits: bool = False,
    ) -> List[RolloutOutput]:
        _, q_embeds = self._question_ids_and_embeds(example.question)
        B, T, _ = z_seqs.shape
        q_b = q_embeds.expand(B, -1, -1)
        sep_b = self.sep_emb.expand(B, -1, -1)
        if T > 0:
            lat_b = self._val_to_lat_embed(z_seqs.to(device=self.device, dtype=torch.float32))
            full_embeds = torch.cat([q_b, lat_b, sep_b], dim=1)
        else:
            full_embeds = torch.cat([q_b, sep_b], dim=1)
        texts, first_logits = self._decode_generated_batch(full_embeds, return_first_logits=return_first_logits)
        return [
            self._wrap_output(texts[b], example, T, [], first_logits[b] if first_logits is not None else None)
            for b in range(B)
        ]

    @torch.no_grad()
    def rollout_closed_loop_batch(
        self,
        example: Any,
        slot_sets: Sequence[frozenset[int]],
        mu_vec_by_t: Mapping[int, torch.Tensor],
        T: int,
        return_first_logits: bool = False,
    ) -> List[RolloutOutput]:
        _, q_embeds = self._question_ids_and_embeds(example.question)
        B = len(slot_sets)
        L_q = q_embeds.shape[1]
        q_b = q_embeds.expand(B, -1, -1)
        cur_mask = torch.ones((B, L_q), device=self.device, dtype=torch.long)
        cur_pos = torch.arange(L_q, device=self.device, dtype=torch.long).unsqueeze(0).expand(B, L_q)

        was_cache = getattr(self.model.llm.config, "use_cache", False)
        self.model.llm.config.use_cache = True
        all_embeds = [q_b]
        try:
            outputs = self.model.llm(
                inputs_embeds=q_b,
                attention_mask=cur_mask,
                position_ids=cur_pos,
                use_cache=True,
                output_hidden_states=True,
            )
            past_kv = outputs.past_key_values
            for step_idx in range(1, T + 1):
                h_last = outputs.hidden_states[-1][:, -1:, :].float()
                sample_val = self.model.latent_policy(h_last, temperature=1e-6).mean
                rep_idx = [b for b, ss in enumerate(slot_sets) if step_idx in ss]
                if rep_idx:
                    mu_t = mu_vec_by_t[step_idx].to(device=self.device, dtype=sample_val.dtype).view(1, 1, -1)
                    sample_val = sample_val.clone()
                    sample_val[rep_idx] = mu_t
                lat_embed = self._val_to_lat_embed(sample_val)
                all_embeds.append(lat_embed)
                cur_mask = torch.cat([cur_mask, torch.ones((B, 1), device=self.device, dtype=torch.long)], dim=1)
                cur_pos = cur_pos[:, -1:] + 1
                outputs = self.model.llm(
                    inputs_embeds=lat_embed,
                    attention_mask=cur_mask,
                    position_ids=cur_pos,
                    past_key_values=past_kv,
                    use_cache=True,
                    output_hidden_states=True,
                )
                past_kv = outputs.past_key_values

            full_embeds = torch.cat(all_embeds + [self.sep_emb.expand(B, -1, -1)], dim=1)
            texts, first_logits = self._decode_generated_batch(full_embeds, return_first_logits=return_first_logits)
        finally:
            self.model.llm.config.use_cache = was_cache
        return [
            self._wrap_output(texts[b], example, T, [], first_logits[b] if first_logits is not None else None)
            for b in range(B)
        ]

    @torch.no_grad()
    def rollout_k0_strip(self, example: Any) -> Tuple[RolloutOutput, Dict[str, Any]]:
        q_ids, q_embeds = self._question_ids_and_embeds(example.question)
        full_embeds = torch.cat([q_embeds, self.sep_emb], dim=1)
        pred_raw, _ = self._greedy_generate_from_full_embeds(full_embeds, return_first_logits=False)
        out = self._wrap_output(pred_raw, example, 0, [], None)
        full_ids = q_ids + [self.sep_id]
        meta = {
            "prompt_token_ids": full_ids,
            "prompt_decoded": self.tok.decode(full_ids, skip_special_tokens=False),
            "n_latent_tokens": 0,
            "n_latent_forwards": 0,
            "delimiters_kept": "prompt_trailing_### + sep_emb('###') [unscaled, matching latent_generate]",
        }
        return out, meta

    def cleanup(self) -> None:
        cleanup_gpu(self.device)


class CODIStandaloneAdapter:
    """Adapter for CODI (fixed k=6 continuous thoughts, answer_prefix='Answer:')."""

    def __init__(self, dataset: str, model_name: str, seed: int, device: torch.device, dtype: torch.dtype):
        from dlm.train.train_codi import build_codi_model, faithful_codi_kwargs

        spec = MODEL_SPECS[(dataset, "codi")]
        self.dataset = dataset
        self.model_key = "codi"
        self.family = "codi"
        self.seed = seed
        self.device = device
        self.dtype = dtype
        self.max_new_tokens = int(spec["max_new_tokens"])
        self.run_dir = Path(spec["run_dir_tmpl"].format(seed=seed))
        self.ckpt_path = self.run_dir / str(spec["ckpt_file"])
        if not self.ckpt_path.exists():
            raise FileNotFoundError(f"Missing checkpoint: {self.ckpt_path}")

        ck = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
        self.cfg = dict(ck["cfg"])
        self.model = build_codi_model(
            model_name=model_name,
            base_dtype=dtype,
            device=device,
            gradient_checkpointing=False,
            **faithful_codi_kwargs(self.cfg),
        )
        incompat = self.model.load_state_dict(ck["state_dict"], strict=False)
        self.load_report = verify_loaded_state_dict(
            f"{dataset}:codi:s{seed}", incompat.missing_keys, incompat.unexpected_keys
        )
        self.model.eval()

        self.tok = self.model.tokenizer
        self.emb_layer = self.model.get_input_embeddings()
        self.n_latents = int(self.model.n_latents)
        self.max_n_latent_forward = self.n_latents
        self.pref_ids = list(self.model.prefix_ids)
        self.pref_t = torch.tensor(self.pref_ids, device=device, dtype=torch.long).unsqueeze(0)
        self.eos_id = int(self.tok.eos_token_id)
        self.bias_norm = 0.0
        self.hook_description = "post-prj thought vector z at fixed slots t=1..6 between <bot> and <eot>"
        self.generate_from_eot = bool(getattr(self.model, "generate_from_eot", False))
        self.logit_limit = self.model.decode_vocab_limit
        self.max_new_tokens = self.model.decode_budget
        k0_tail_desc = (
            "eot_embed (generate_from_eot=True; no answer prefix appended)"
            if self.generate_from_eot
            else f"eot_embed, emb({self.model.answer_prefix!r})"
        )
        self.delimiter_note = (
            f"CODI uses nn.Parameter bot_embed/eot_embed and answer_prefix={self.model.answer_prefix!r} "
            f"(recipe={getattr(self.model, 'recipe', 'legacy')}, generate_from_eot={self.generate_from_eot}). "
            f"k0_strip feeds [Q, bot_embed, {k0_tail_desc}] directly (0 thought forward passes, 0 thought vectors)."
        )
        metrics = self.run_dir / f"metrics_{dataset}.json"
        self.expected_acc = float(json.loads(metrics.read_text())["answer_accuracy"])
        self.no_cot_ref_acc = float(spec["no_cot_ref_acc"])
        print(
            f"[load:{dataset}:codi:s{seed}] ckpt={self.ckpt_path} n_latents={self.n_latents} "
            f"answer_prefix={self.model.answer_prefix!r} use_proj={self.model.use_proj} "
            f"missing={self.load_report['n_missing_keys']} unexpected={self.load_report['n_unexpected_keys']}",
            flush=True,
        )

    def _prefix_ids_and_embeds(self, question: str) -> Tuple[List[int], torch.Tensor]:
        if hasattr(self.model, "_encode_question"):
            q_ids = self.model._encode_question(question)
        else:
            q_ids = list(self.tok.encode(self.model.question_template.format(question.strip()), add_special_tokens=bool(getattr(self.model, "use_bos", False))))
        q_t = torch.tensor(q_ids, device=self.device, dtype=torch.long).unsqueeze(0)
        q_emb = self.emb_layer(q_t)
        bot = self.model.bot_embed.to(self.dtype)
        return q_ids, torch.cat([q_emb, bot], dim=1)

    def _tail_embeds(self) -> torch.Tensor:
        eot = self.model.eot_embed.to(self.dtype)
        if getattr(self.model, "generate_from_eot", False):
            return eot
        pref_emb = self.emb_layer(self.pref_t)
        return torch.cat([eot, pref_emb], dim=1)

    def _pick_next_logits(self, step_logits: torch.Tensor) -> torch.Tensor:
        limit = getattr(self, "logit_limit", None)
        if limit is not None:
            return step_logits[..., :limit]
        return step_logits

    def compute_n_gold_latents(self, example: Any) -> int:
        return self.n_latents

    def decode_chunks_from_z(self, z_list: Sequence[torch.Tensor]) -> Tuple[List[str], str]:
        return [], ""

    @torch.no_grad()
    def _decode_answer_from_kv(
        self,
        past_kv: Any,
        cur_mask: torch.Tensor,
        cur_pos_last: torch.Tensor,
        return_first_logits: bool = False,
    ) -> Tuple[str, Optional[torch.Tensor]]:
        tail = self._tail_embeds()
        tail_len = tail.shape[1]
        tail_mask = torch.ones((1, tail_len), device=self.device, dtype=torch.long)
        cur_mask = torch.cat([cur_mask, tail_mask], dim=1)
        tail_pos = cur_pos_last[:, -1:] + torch.cumsum(tail_mask, dim=1)
        out = self.model.llm(
            inputs_embeds=tail,
            attention_mask=cur_mask,
            position_ids=tail_pos,
            past_key_values=past_kv,
            use_cache=True,
        )
        past_kv = out.past_key_values
        pos_last = tail_pos[:, -1:]
        first_logits = out.logits[0, -1, :].detach().float().cpu() if return_first_logits else None

        gen_tokens: List[int] = []
        nxt = int(self._pick_next_logits(out.logits[0, -1]).argmax().item())
        gen_tokens.append(nxt)
        if nxt != self.eos_id:
            for _ in range(self.max_new_tokens - 1):
                cur_mask = torch.cat([cur_mask, torch.ones((1, 1), device=self.device, dtype=torch.long)], dim=1)
                pos_last = pos_last[:, -1:] + 1
                nxt_emb = self.emb_layer(torch.tensor([[nxt]], device=self.device, dtype=torch.long))
                out = self.model.llm(
                    inputs_embeds=nxt_emb,
                    attention_mask=cur_mask,
                    position_ids=pos_last,
                    past_key_values=past_kv,
                    use_cache=True,
                )
                past_kv = out.past_key_values
                nxt = int(self._pick_next_logits(out.logits[0, -1]).argmax().item())
                gen_tokens.append(nxt)
                if nxt == self.eos_id:
                    break
        return self.tok.decode(gen_tokens, skip_special_tokens=True), first_logits

    def _wrap_output(
        self,
        pred_raw: str,
        example: Any,
        n_lat: int,
        z_list: List[torch.Tensor],
        first_logits: Optional[torch.Tensor],
    ) -> RolloutOutput:
        ext, num, mal = canonical_pred_str(pred_raw, self.dataset)
        if self.dataset == "prosqa":
            mal = mal or is_prosqa_malformed(ext, example)
        corr = check_correct(ext, example, self.dataset)
        return RolloutOutput(
            pred_raw=pred_raw,
            pred_extracted=ext,
            pred_num=num,
            malformed=mal,
            correct=corr,
            n_latent=n_lat,
            z_list=z_list,
            first_answer_logits=first_logits,
        )

    @torch.no_grad()
    def rollout_closed_loop(
        self,
        example: Any,
        replace_map: Optional[Mapping[int, torch.Tensor]] = None,
        post_proj_zero_slots: Optional[Set[int]] = None,
        force_stop_k: Optional[int] = None,
        generate_answer: bool = True,
        save_latents: bool = True,
        return_first_logits: bool = False,
    ) -> RolloutOutput:
        if post_proj_zero_slots:
            raise ValueError("post_proj_zero_slots applies only to Route B")
        _, prefix_embeds = self._prefix_ids_and_embeds(example.question)
        L_p = prefix_embeds.shape[1]
        cur_mask = torch.ones((1, L_p), device=self.device, dtype=torch.long)
        cur_pos = torch.arange(L_p, device=self.device, dtype=torch.long).unsqueeze(0)
        max_steps = min(self.n_latents, int(force_stop_k)) if force_stop_k is not None else self.n_latents

        was_cache = getattr(self.model.llm.config, "use_cache", False)
        self.model.llm.config.use_cache = True
        z_out: List[torch.Tensor] = []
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
                if replace_map is not None and step_idx in replace_map:
                    z = replace_map[step_idx].to(device=self.device, dtype=self.dtype).view_as(z)
                if save_latents:
                    z_out.append(z[0, 0].detach().float().cpu())

                cur_mask = torch.cat([cur_mask, torch.ones((1, 1), device=self.device, dtype=torch.long)], dim=1)
                pos_last = pos_last[:, -1:] + 1
                out = self.model.llm(
                    inputs_embeds=z,
                    attention_mask=cur_mask,
                    position_ids=pos_last,
                    past_key_values=past_kv,
                    use_cache=True,
                    output_hidden_states=True,
                )
                past_kv = out.past_key_values
                if step_idx < max_steps:
                    z = self.model.prj(out.hidden_states[-1][:, -1:, :].float()).to(self.dtype)

            pred_raw = ""
            first_logits = None
            if generate_answer:
                pred_raw, first_logits = self._decode_answer_from_kv(
                    past_kv, cur_mask, pos_last, return_first_logits=return_first_logits
                )
        finally:
            self.model.llm.config.use_cache = was_cache

        return self._wrap_output(pred_raw, example, max_steps, z_out, first_logits)

    @torch.no_grad()
    def rollout_cached_override(
        self,
        example: Any,
        z_seq_override: torch.Tensor,
        post_proj_zero_all: bool = False,
        return_first_logits: bool = False,
    ) -> RolloutOutput:
        if post_proj_zero_all:
            raise ValueError("post_proj_zero_all applies only to Route B")
        _, prefix_embeds = self._prefix_ids_and_embeds(example.question)
        L_p = prefix_embeds.shape[1]
        T = int(z_seq_override.shape[0])
        cur_mask = torch.ones((1, L_p), device=self.device, dtype=torch.long)
        cur_pos = torch.arange(L_p, device=self.device, dtype=torch.long).unsqueeze(0)
        z_out = [z_seq_override[t].detach().float().cpu() for t in range(T)] if T > 0 else []

        # Step prefix then each z_t incrementally via past_key_values to match
        # rollout_closed_loop kernels exactly (avoids BF16 prefill-vs-decode flips).
        was_cache = getattr(self.model.llm.config, "use_cache", False)
        self.model.llm.config.use_cache = True
        try:
            out = self.model.llm(
                inputs_embeds=prefix_embeds,
                attention_mask=cur_mask,
                position_ids=cur_pos,
                use_cache=True,
            )
            past_kv = out.past_key_values
            pos_last = cur_pos[:, -1:]
            if T > 0:
                z_dev = z_seq_override.to(device=self.device, dtype=self.dtype)
                for step_idx in range(T):
                    z = z_dev[step_idx].view(1, 1, -1).contiguous()
                    cur_mask = torch.cat([cur_mask, torch.ones((1, 1), device=self.device, dtype=torch.long)], dim=1)
                    pos_last = pos_last[:, -1:] + 1
                    out = self.model.llm(
                        inputs_embeds=z,
                        attention_mask=cur_mask,
                        position_ids=pos_last,
                        past_key_values=past_kv,
                        use_cache=True,
                    )
                    past_kv = out.past_key_values
            pred_raw, first_logits = self._decode_answer_from_kv(
                past_kv, cur_mask, pos_last, return_first_logits=return_first_logits
            )
        finally:
            self.model.llm.config.use_cache = was_cache
        return self._wrap_output(pred_raw, example, T, z_out, first_logits)

    @torch.no_grad()
    def _decode_answer_batch_from_kv(
        self,
        past_kv: Any,
        cur_mask: torch.Tensor,
        cur_pos_last: torch.Tensor,
        return_first_logits: bool = False,
    ) -> Tuple[List[str], Optional[torch.Tensor]]:
        B = cur_mask.shape[0]
        tail = self._tail_embeds().expand(B, -1, -1)
        tail_len = tail.shape[1]
        tail_mask = torch.ones((B, tail_len), device=self.device, dtype=torch.long)
        cur_mask = torch.cat([cur_mask, tail_mask], dim=1)
        tail_pos = cur_pos_last[:, -1:] + torch.cumsum(tail_mask, dim=1)
        out = self.model.llm(
            inputs_embeds=tail,
            attention_mask=cur_mask,
            position_ids=tail_pos,
            past_key_values=past_kv,
            use_cache=True,
        )
        past_kv = out.past_key_values
        pos_last = tail_pos[:, -1:]
        first_logits = out.logits[:, -1, :].detach().float().cpu() if return_first_logits else None

        gen_cols: List[torch.Tensor] = []
        nxt = self._pick_next_logits(out.logits[:, -1]).argmax(dim=-1, keepdim=True)
        finished = nxt == self.eos_id
        gen_cols.append(nxt)
        pad_id = int(self.tok.pad_token_id) if self.tok.pad_token_id is not None else self.eos_id
        for _ in range(self.max_new_tokens - 1):
            if bool(finished.all().item()):
                break
            cur_mask = torch.cat([cur_mask, torch.ones((B, 1), device=self.device, dtype=torch.long)], dim=1)
            pos_last = pos_last[:, -1:] + 1
            nxt_emb = self.emb_layer(nxt)
            out = self.model.llm(
                inputs_embeds=nxt_emb,
                attention_mask=cur_mask,
                position_ids=pos_last,
                past_key_values=past_kv,
                use_cache=True,
            )
            past_kv = out.past_key_values
            nxt = self._pick_next_logits(out.logits[:, -1]).argmax(dim=-1, keepdim=True)
            nxt = torch.where(finished, torch.full_like(nxt, pad_id), nxt)
            gen_cols.append(nxt)
            finished = finished | (nxt == self.eos_id)

        gen_mat = torch.cat(gen_cols, dim=1).cpu().tolist()
        texts: List[str] = []
        for ids_b in gen_mat:
            if self.eos_id in ids_b:
                ids_b = ids_b[: ids_b.index(self.eos_id) + 1]
            texts.append(self.tok.decode(ids_b, skip_special_tokens=True))
        return texts, first_logits

    @torch.no_grad()
    def rollout_cached_override_batch(
        self,
        example: Any,
        z_seqs: torch.Tensor,
        return_first_logits: bool = False,
    ) -> List[RolloutOutput]:
        _, prefix_embeds = self._prefix_ids_and_embeds(example.question)
        B, T, _ = z_seqs.shape
        pref_b = prefix_embeds.expand(B, -1, -1)
        if T > 0:
            full_prefix = torch.cat([pref_b, z_seqs.to(device=self.device, dtype=self.dtype)], dim=1)
        else:
            full_prefix = pref_b
        L = full_prefix.shape[1]
        cur_mask = torch.ones((B, L), device=self.device, dtype=torch.long)
        cur_pos = torch.arange(L, device=self.device, dtype=torch.long).unsqueeze(0).expand(B, L)
        was_cache = getattr(self.model.llm.config, "use_cache", False)
        self.model.llm.config.use_cache = True
        try:
            out = self.model.llm(
                inputs_embeds=full_prefix,
                attention_mask=cur_mask,
                position_ids=cur_pos,
                use_cache=True,
            )
            texts, first_logits = self._decode_answer_batch_from_kv(
                out.past_key_values, cur_mask, cur_pos[:, -1:], return_first_logits=return_first_logits
            )
        finally:
            self.model.llm.config.use_cache = was_cache
        return [
            self._wrap_output(texts[b], example, T, [], first_logits[b] if first_logits is not None else None)
            for b in range(B)
        ]

    @torch.no_grad()
    def rollout_closed_loop_batch(
        self,
        example: Any,
        slot_sets: Sequence[frozenset[int]],
        mu_vec_by_t: Mapping[int, torch.Tensor],
        T: int,
        return_first_logits: bool = False,
    ) -> List[RolloutOutput]:
        _, prefix_embeds = self._prefix_ids_and_embeds(example.question)
        B = len(slot_sets)
        L_p = prefix_embeds.shape[1]
        pref_b = prefix_embeds.expand(B, -1, -1)
        cur_mask = torch.ones((B, L_p), device=self.device, dtype=torch.long)
        cur_pos = torch.arange(L_p, device=self.device, dtype=torch.long).unsqueeze(0).expand(B, L_p)
        was_cache = getattr(self.model.llm.config, "use_cache", False)
        self.model.llm.config.use_cache = True
        try:
            out = self.model.llm(
                inputs_embeds=pref_b,
                attention_mask=cur_mask,
                position_ids=cur_pos,
                use_cache=True,
                output_hidden_states=True,
            )
            past_kv = out.past_key_values
            pos_last = cur_pos[:, -1:]
            z = self.model.prj(out.hidden_states[-1][:, -1:, :].float()).to(self.dtype)
            for step_idx in range(1, T + 1):
                rep_idx = [b for b, ss in enumerate(slot_sets) if step_idx in ss]
                if rep_idx:
                    mu_t = mu_vec_by_t[step_idx].to(device=self.device, dtype=self.dtype).view(1, 1, -1)
                    z = z.clone()
                    z[rep_idx] = mu_t
                cur_mask = torch.cat([cur_mask, torch.ones((B, 1), device=self.device, dtype=torch.long)], dim=1)
                pos_last = pos_last[:, -1:] + 1
                out = self.model.llm(
                    inputs_embeds=z,
                    attention_mask=cur_mask,
                    position_ids=pos_last,
                    past_key_values=past_kv,
                    use_cache=True,
                    output_hidden_states=True,
                )
                past_kv = out.past_key_values
                if step_idx < T:
                    z = self.model.prj(out.hidden_states[-1][:, -1:, :].float()).to(self.dtype)
            texts, first_logits = self._decode_answer_batch_from_kv(
                past_kv, cur_mask, pos_last, return_first_logits=return_first_logits
            )
        finally:
            self.model.llm.config.use_cache = was_cache
        return [
            self._wrap_output(texts[b], example, T, [], first_logits[b] if first_logits is not None else None)
            for b in range(B)
        ]

    @torch.no_grad()
    def rollout_k0_strip(self, example: Any) -> Tuple[RolloutOutput, Dict[str, Any]]:
        q_ids, prefix_embeds = self._prefix_ids_and_embeds(example.question)
        tail = self._tail_embeds()
        full_emb = torch.cat([prefix_embeds, tail], dim=1)
        L = full_emb.shape[1]
        cur_mask = torch.ones((1, L), device=self.device, dtype=torch.long)
        cur_pos = torch.arange(L, device=self.device, dtype=torch.long).unsqueeze(0)

        was_cache = getattr(self.model.llm.config, "use_cache", False)
        self.model.llm.config.use_cache = True
        try:
            out = self.model.llm(
                inputs_embeds=full_emb,
                attention_mask=cur_mask,
                position_ids=cur_pos,
                use_cache=True,
            )
            past_kv = out.past_key_values
            pos_last = cur_pos[:, -1:]
            gen_tokens: List[int] = []
            nxt = int(self._pick_next_logits(out.logits[0, -1]).argmax().item())
            gen_tokens.append(nxt)
            if nxt != self.eos_id:
                for _ in range(self.max_new_tokens - 1):
                    cur_mask = torch.cat([cur_mask, torch.ones((1, 1), device=self.device, dtype=torch.long)], dim=1)
                    pos_last = pos_last[:, -1:] + 1
                    nxt_emb = self.emb_layer(torch.tensor([[nxt]], device=self.device, dtype=torch.long))
                    out = self.model.llm(
                        inputs_embeds=nxt_emb,
                        attention_mask=cur_mask,
                        position_ids=pos_last,
                        past_key_values=past_kv,
                        use_cache=True,
                    )
                    past_kv = out.past_key_values
                    nxt = int(self._pick_next_logits(out.logits[0, -1]).argmax().item())
                    gen_tokens.append(nxt)
                    if nxt == self.eos_id:
                        break
            pred_raw = self.tok.decode(gen_tokens, skip_special_tokens=True)
        finally:
            self.model.llm.config.use_cache = was_cache

        roll_out = self._wrap_output(pred_raw, example, 0, [], None)
        gen_from_eot = bool(getattr(self, "generate_from_eot", getattr(self.model, "generate_from_eot", False)))
        ans_prefix = getattr(self.model, "answer_prefix", "Answer:")
        appended_pref = [] if gen_from_eot else self.pref_ids
        meta = {
            "prompt_token_ids": q_ids + [-1, -2] + appended_pref,
            "prompt_decoded": (
                self.tok.decode(q_ids, skip_special_tokens=False)
                + "<BOT_EMBED><EOT_EMBED>"
                + ("" if gen_from_eot else self.tok.decode(self.pref_ids, skip_special_tokens=False))
            ),
            "n_latent_tokens": 0,
            "n_latent_forwards": 0,
            "delimiters_kept": (
                "bot_embed (-1) + eot_embed (-2) only (generate_from_eot=True, no thought vectors)"
                if gen_from_eot
                else f"bot_embed (-1) + eot_embed (-2) + {ans_prefix!r} (no thought vectors)"
            ),
        }
        return roll_out, meta

    def cleanup(self) -> None:
        cleanup_gpu(self.device)


def build_adapter(dataset: str, model_key: str, seed: int, model_name: str, device: torch.device, dtype: torch.dtype):
    if model_key == "route_b":
        return RouteBStandaloneAdapter(dataset, model_name, seed, device, dtype)
    if model_key in ("colar_ca", "colar_c5"):
        return Phase2CoLaRStandaloneAdapter(dataset, model_key, model_name, seed, device, dtype)
    if model_key == "codi":
        return CODIStandaloneAdapter(dataset, model_name, seed, device, dtype)
    raise ValueError(f"Unknown model key: {model_key}")


# ---------------------------------------------------------------------------
# Artifact Path Helpers & Loaders
# ---------------------------------------------------------------------------


def stats_paths(out_dir: Path, dataset: str, model_key: str, seed: int, ref_name: str) -> Tuple[Path, Path]:
    base = out_dir / "stats" / f"{dataset}_{model_key}_s{seed}_{ref_name}"
    return base.with_suffix(".pt"), base.with_suffix(".json")


def baseline_paths(out_dir: Path, dataset: str, model_key: str, seed: int) -> Tuple[Path, Path, Path]:
    base = out_dir / "baseline" / f"{dataset}_{model_key}_s{seed}_test"
    return base.with_suffix(".pt"), base.with_suffix(".jsonl"), out_dir / "baseline" / f"{dataset}_{model_key}_s{seed}_meta.json"


def load_stats(out_dir: Path, dataset: str, model_key: str, seed: int, ref_name: str) -> Dict[str, Any]:
    pt_path, _ = stats_paths(out_dir, dataset, model_key, seed, ref_name)
    if not pt_path.exists():
        raise FileNotFoundError(f"Missing stats file {pt_path}; run --mode stats_cache first.")
    return torch.load(pt_path, map_location="cpu", weights_only=False)


def load_baseline_cache(out_dir: Path, dataset: str, model_key: str, seed: int) -> Tuple[List[torch.Tensor], List[Dict[str, Any]], Dict[str, Any]]:
    pt_path, jl_path, meta_path = baseline_paths(out_dir, dataset, model_key, seed)
    if not (pt_path.exists() and jl_path.exists() and meta_path.exists()):
        raise FileNotFoundError(f"Missing baseline cache for {dataset}:{model_key}:s{seed}; run --mode stats_cache first.")
    payload = torch.load(pt_path, map_location="cpu", weights_only=False)
    rows = read_jsonl(jl_path)
    meta = json.loads(meta_path.read_text())
    return list(payload["z_trajs"]), rows, meta


def _stats_summary_json(
    stats: Mapping[str, Any],
    dataset: str,
    model_key: str,
    seed: int,
    ref_name: str,
    env_info: Mapping[str, Any],
    extra: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "dataset": dataset,
        "model": model_key,
        "seed": seed,
        "ref_name": ref_name,
        "n_examples": int(stats["n_examples"]),
        "dim": int(stats["dim"]),
        "min_count": int(stats["min_count"]),
        "global_count": int(stats["global_count"]),
        "mu_global_norm": float(stats["mu_global_norm"]),
        "count_t": {str(k): int(v) for k, v in sorted(stats["count_t"].items())},
        "norm_mean_t": {str(k): float(v) for k, v in sorted(stats["norm_mean_t"].items())},
        "mu_t_norm": {str(k): float(v) for k, v in sorted(stats["mu_t_norm"].items())},
        "std_rms_t": {str(k): float(v) for k, v in sorted(stats["std_rms_t"].items())},
        "env": dict(env_info),
    }
    if extra:
        out.update(extra)
    return out


# ---------------------------------------------------------------------------
# Mode 1: stats_cache
# ---------------------------------------------------------------------------


def run_stats_cache(
    dataset: str,
    model_key: str,
    seed: int,
    model_name: str,
    out_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    env_info: Mapping[str, Any],
    splits: Mapping[str, List[Any]],
    resume: bool,
) -> Dict[str, Any]:
    val_pt, val_js = stats_paths(out_dir, dataset, model_key, seed, "val")
    tr_pt, tr_js = stats_paths(out_dir, dataset, model_key, seed, "train1k")
    bl_pt, bl_jl, bl_meta = baseline_paths(out_dir, dataset, model_key, seed)
    if resume and all(p.exists() for p in (val_pt, val_js, tr_pt, tr_js, bl_pt, bl_jl, bl_meta)):
        meta = json.loads(bl_meta.read_text())
        print(f"[resume:stats_cache] SKIP {dataset}:{model_key}:s{seed} (acc={meta['test_acc']*100:.2f}%)", flush=True)
        return meta

    val_exs = splits["validation"]
    test_exs = splits["test"]
    tr_exs, tr_indices = sample_train_subset(splits["train"], n=TRAIN_SAMPLE_SIZE, seed=TRAIN_SAMPLE_SEED)
    leak_info = assert_split_disjointness(test_exs, val_exs, tr_exs)
    print(f"[stats_cache:{dataset}:{model_key}:s{seed}] anti-leakage PASS: {leak_info}", flush=True)

    adapter = build_adapter(dataset, model_key, seed, model_name, device, dtype)
    t0 = time.perf_counter()
    try:
        # 1. Validation reference trajectories (no answer decode needed).
        val_trajs: List[torch.Tensor] = []
        for idx, ex in enumerate(val_exs):
            ro = adapter.rollout_closed_loop(ex, generate_answer=False, save_latents=True)
            val_trajs.append(torch.stack(ro.z_list, dim=0) if ro.z_list else torch.zeros((0, 1), dtype=torch.float32))
            if (idx + 1) % 250 == 0 or (idx + 1) == len(val_exs):
                print(f"  [val] {idx+1}/{len(val_exs)} ({time.perf_counter()-t0:.1f}s)", flush=True)
        val_stats = compute_reference_stats(val_trajs, min_count=MIN_REF_COUNT)

        # 2. Train-1000 reference trajectories (RNG seed 42, no answer decode needed).
        tr_trajs: List[torch.Tensor] = []
        for idx, ex in enumerate(tr_exs):
            ro = adapter.rollout_closed_loop(ex, generate_answer=False, save_latents=True)
            tr_trajs.append(torch.stack(ro.z_list, dim=0) if ro.z_list else torch.zeros((0, 1), dtype=torch.float32))
            if (idx + 1) % 250 == 0 or (idx + 1) == len(tr_exs):
                print(f"  [train1k] {idx+1}/{len(tr_exs)} ({time.perf_counter()-t0:.1f}s)", flush=True)
        tr_stats = compute_reference_stats(tr_trajs, min_count=MIN_REF_COUNT)

        agreement = compute_val_vs_train1k_agreement(val_stats, tr_stats, max_t=12)

        # 3. Deterministic baseline test rollouts (full answer decode + Route B chunk decode).
        test_trajs: List[torch.Tensor] = []
        test_rows: List[Dict[str, Any]] = []
        per_ex_roles: List[List[str]] = []
        for idx, ex in enumerate(test_exs):
            ro = adapter.rollout_closed_loop(ex, generate_answer=True, save_latents=True)
            z_tr = torch.stack(ro.z_list, dim=0) if ro.z_list else torch.zeros((0, int(tr_stats["dim"])), dtype=torch.float32)
            test_trajs.append(z_tr)
            dec_chunks, dec_trace = adapter.decode_chunks_from_z(ro.z_list)
            role_tags = [classify_chunk_role(c, dataset) for c in dec_chunks] if dec_chunks else []
            if role_tags:
                per_ex_roles.append(role_tags)
            val_info = score_decoded_trace_validity(dec_trace) if (dataset == "gsm8k" and dec_trace) else {
                "n_pred_steps": 0, "n_valid_steps": 0, "valid_frac": 0.0, "is_all_valid": False
            }
            test_rows.append({
                "idx": int(idx),
                "question_sha256": question_hash(ex.question),
                "pred_raw": ro.pred_raw,
                "pred_ans": ro.pred_extracted,
                "gold_ans": gold_answer_key(ex.answer, dataset),
                "correct": bool(ro.correct),
                "empty_or_malformed": bool(ro.malformed),
                "n_latent_pred": int(ro.n_latent),
                "n_latent_gold": int(adapter.compute_n_gold_latents(ex)),
                "role_tags": role_tags,
                "decoded_chunks": dec_chunks,
                "decoded_trace": dec_trace,
                "valid_frac": float(val_info["valid_frac"]),
                "n_pred_steps": int(val_info["n_pred_steps"]),
                "n_valid_steps": int(val_info["n_valid_steps"]),
                "is_all_valid": bool(val_info["is_all_valid"]),
            })
            if (idx + 1) % 250 == 0 or (idx + 1) == len(test_exs):
                acc_so_far = sum(r["correct"] for r in test_rows) / len(test_rows)
                print(f"  [test] {idx+1}/{len(test_exs)} acc={acc_so_far*100:.2f}% ({time.perf_counter()-t0:.1f}s)", flush=True)

        # Save stats & baseline artifacts atomically.
        val_pt.parent.mkdir(parents=True, exist_ok=True)
        val_payload = dict(val_stats)
        val_payload["question_hashes"] = [question_hash(ex.question) for ex in val_exs]
        val_payload["env"] = dict(env_info)
        torch.save(val_payload, val_pt)
        atomic_write_json(
            val_js,
            _stats_summary_json(val_stats, dataset, model_key, seed, "val", env_info, {
                "anti_leakage": leak_info,
                "val_vs_train1k_agreement": agreement,
            }),
        )

        tr_payload = dict(tr_stats)
        tr_payload["sampled_train_indices"] = tr_indices
        tr_payload["question_hashes"] = [question_hash(ex.question) for ex in tr_exs]
        tr_payload["rng_seed"] = TRAIN_SAMPLE_SEED
        tr_payload["env"] = dict(env_info)
        torch.save(tr_payload, tr_pt)
        atomic_write_json(
            tr_js,
            _stats_summary_json(tr_stats, dataset, model_key, seed, "train1k", env_info, {
                "rng_seed": TRAIN_SAMPLE_SEED,
                "sampled_train_indices_count": len(tr_indices),
                "anti_leakage": leak_info,
                "val_vs_train1k_agreement": agreement,
            }),
        )

        test_acc = sum(1 for r in test_rows if r["correct"]) / len(test_rows)
        exp_acc = adapter.expected_acc
        diff_pp = (test_acc - exp_acc) * 100.0
        mean_L = float(np.mean([r["n_latent_pred"] for r in test_rows]))
        role_parity = aggregate_role_parity(per_ex_roles, dataset) if per_ex_roles else None

        bl_pt.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"z_trajs": test_trajs, "dataset": dataset, "model": model_key, "seed": seed, "env": dict(env_info)}, bl_pt)
        write_jsonl_atomic(bl_jl, test_rows)

        meta = {
            "dataset": dataset,
            "model": model_key,
            "seed": seed,
            "ckpt_path": str(adapter.ckpt_path),
            "codec_ckpt_path": getattr(adapter, "codec_ckpt_path", None),
            "load_report": adapter.load_report,
            "codec_in_proj_bias_norm": float(adapter.bias_norm),
            "codec_in_proj_weight_norm": float(getattr(adapter, "weight_norm", 0.0)),
            "hook_description": adapter.hook_description,
            "delimiter_note": adapter.delimiter_note,
            "n_test": len(test_rows),
            "test_acc": float(test_acc),
            "expected_acc": float(exp_acc),
            "diff_pp": float(diff_pp),
            "reconcile_pass_1pp": abs(diff_pp) <= 1.0 + 1e-9,
            "mean_n_latent_pred": mean_L,
            "mean_valid_frac": float(np.mean([r["valid_frac"] for r in test_rows])) if model_key == "route_b" and dataset == "gsm8k" else None,
            "eq100_rate": float(np.mean([r["is_all_valid"] for r in test_rows])) if model_key == "route_b" and dataset == "gsm8k" else None,
            "role_parity": role_parity,
            "anti_leakage": leak_info,
            "val_vs_train1k_agreement": agreement,
            "wall_sec": float(time.perf_counter() - t0),
            "env": dict(env_info),
        }
        atomic_write_json(bl_meta, meta)
        print(
            f"[done:stats_cache:{dataset}:{model_key}:s{seed}] acc={test_acc*100:.2f}% "
            f"(exp={exp_acc*100:.2f}%, diff={diff_pp:+.2f}pp, pass={meta['reconcile_pass_1pp']}) "
            f"#L={mean_L:.2f} val_tr_cos={agreement['mean_cosine']:.4f} wall={meta['wall_sec']:.1f}s",
            flush=True,
        )
        return meta
    finally:
        del adapter
        cleanup_gpu(device)


# ---------------------------------------------------------------------------
# Mode 2: var_decomp
# ---------------------------------------------------------------------------


def _run_var_decomp_on_trajs(
    dataset: str,
    model_key: str,
    view_name: str,
    trajs_t: Sequence[torch.Tensor],
    rows: Sequence[Mapping[str, Any]],
    ref_tr: Optional[Mapping[str, Any]],
    ref_val: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    trajs_np = [tr.detach().double().cpu().numpy() for tr in trajs_t]
    lengths = [tr.shape[0] for tr in trajs_np]

    slices: Dict[str, Any] = {}
    # 1. Balanced exact #L == 6
    idx_l6 = [i for i, L in enumerate(lengths) if L == 6]
    if len(idx_l6) >= 2:
        slices["balanced_L6_exact"] = compute_anova_decomposition(
            [trajs_np[i] for i in idx_l6], assert_balanced_orth=True
        )
    else:
        slices["balanced_L6_exact"] = {"n_examples": len(idx_l6), "n_pairs": 0}

    # 2. Balanced common prefix t=1..6 across #L >= 6
    idx_ge6 = [i for i, L in enumerate(lengths) if L >= 6]
    if len(idx_ge6) >= 2:
        slices["balanced_prefix6"] = compute_anova_decomposition(
            [trajs_np[i][:6] for i in idx_ge6], assert_balanced_orth=True
        )
    else:
        slices["balanced_prefix6"] = {"n_examples": len(idx_ge6), "n_pairs": 0}

    # 3. Full unbalanced test set (reports explicit cross_term!)
    slices["full_unbalanced"] = compute_anova_decomposition(trajs_np, assert_balanced_orth=False)

    # 4. Reference-based residual energy (only applicable in native hook space).
    fb_tr = FallbackTracker()
    fb_val = FallbackTracker()
    ref_energy: Dict[str, Any] = {}
    if ref_tr is not None:
        ref_energy["train1k"] = compute_ref_residual_energy(trajs_t, ref_tr, min_count=MIN_REF_COUNT, tracker=fb_tr)
    if ref_val is not None:
        ref_energy["val"] = compute_ref_residual_energy(trajs_t, ref_val, min_count=MIN_REF_COUNT, tracker=fb_val)

    # 5. Per-step geometry t=1..6 + pooled t=1..6 + pooled all t.
    geom_by_step: Dict[str, Any] = {}
    pooled_1_6: List[np.ndarray] = []
    pooled_all: List[np.ndarray] = []
    for t1 in range(1, 7):
        vecs = [tr[t1 - 1] for tr in trajs_np if tr.shape[0] >= t1]
        if len(vecs) >= 2:
            mat = np.stack(vecs, axis=0)
            mu_tr_np = resolve_safe_mu_t(ref_tr, t1, MIN_REF_COUNT)[0].double().numpy() if ref_tr is not None else None
            mu_vl_np = resolve_safe_mu_t(ref_val, t1, MIN_REF_COUNT)[0].double().numpy() if ref_val is not None else None
            geom_by_step[str(t1)] = compute_geometry_block(mat, mu_tr_np, mu_vl_np)
            pooled_1_6.extend(vecs)
    for tr in trajs_np:
        pooled_all.extend(list(tr))

    mu_tr_glob = ref_tr["mu_global"].double().numpy() if ref_tr is not None else None
    mu_vl_glob = ref_val["mu_global"].double().numpy() if ref_val is not None else None
    geom_pooled_1_6 = compute_geometry_block(np.stack(pooled_1_6, axis=0), mu_tr_glob, mu_vl_glob) if pooled_1_6 else {"n": 0}
    geom_pooled_all = compute_geometry_block(np.stack(pooled_all, axis=0), mu_tr_glob, mu_vl_glob) if pooled_all else {"n": 0}

    # 6. Role-separated slices for alternating models (Route B & CoLaR+CA).
    role_slices: Dict[str, Any] = {}
    role_geom: Dict[str, Any] = {}
    if model_key in ("route_b", "colar_ca"):
        if dataset == "gsm8k":
            role_a_name, role_b_name = "R12_expr", "R4_res"
        else:
            role_a_name, role_b_name = "odd_premise", "even_commit"

        def _extract_role_trajs(is_role_a: bool) -> List[np.ndarray]:
            out_list: List[np.ndarray] = []
            for tr, r in zip(trajs_np, rows):
                rtags = r.get("role_tags", [])
                if dataset == "gsm8k" and len(rtags) == tr.shape[0]:
                    target_tag = "R12_expr" if is_role_a else "R4_res"
                    idxs = [j for j, tg in enumerate(rtags) if tg == target_tag]
                elif dataset == "prosqa" and len(rtags) == tr.shape[0]:
                    target_tag = "premise" if is_role_a else "commit"
                    idxs = [j for j, tg in enumerate(rtags) if tg == target_tag]
                else:
                    idxs = [j for j in range(tr.shape[0]) if ((j + 1) % 2 == (1 if is_role_a else 0))]
                if idxs:
                    out_list.append(tr[idxs])
            return out_list

        for rname, flag in ((role_a_name, True), (role_b_name, False)):
            rtrajs = _extract_role_trajs(flag)
            role_slices[f"{rname}_full"] = compute_anova_decomposition(rtrajs, assert_balanced_orth=False)
            r_ge3 = [rt[:3] for rt in rtrajs if rt.shape[0] >= 3]
            if len(r_ge3) >= 2:
                role_slices[f"{rname}_bal_first3"] = compute_anova_decomposition(r_ge3, assert_balanced_orth=True)
            else:
                role_slices[f"{rname}_bal_first3"] = {"n_examples": len(r_ge3), "n_pairs": 0}
            flat_r = [v for rt in rtrajs for v in rt]
            if len(flat_r) >= 2:
                role_geom[rname] = compute_geometry_block(np.stack(flat_r, axis=0), None, None)

    return {
        "view_name": view_name,
        "slices": slices,
        "role_slices": role_slices,
        "role_geometry": role_geom,
        "ref_residual_energy": ref_energy,
        "geometry_by_step": geom_by_step,
        "geometry_pooled_1_6": geom_pooled_1_6,
        "geometry_pooled_all": geom_pooled_all,
        "fallbacks_train1k": fb_tr.to_dict(),
        "fallbacks_val": fb_val.to_dict(),
    }


def run_var_decomp(
    dataset: str,
    model_key: str,
    seed: int,
    model_name: str,
    out_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    env_info: Mapping[str, Any],
    resume: bool,
) -> Dict[str, Any]:
    out_path = out_dir / "var_decomp" / f"{dataset}_{model_key}_s{seed}.json"
    if resume and out_path.exists():
        print(f"[resume:var_decomp] SKIP {dataset}:{model_key}:s{seed}", flush=True)
        return json.loads(out_path.read_text())

    trajs, rows, bl_meta = load_baseline_cache(out_dir, dataset, model_key, seed)
    ref_tr = load_stats(out_dir, dataset, model_key, seed, "train1k")
    ref_val = load_stats(out_dir, dataset, model_key, seed, "val")

    views: Dict[str, Any] = {}
    views["hook_space"] = _run_var_decomp_on_trajs(dataset, model_key, "hook_space", trajs, rows, ref_tr, ref_val)

    # Extra post-codec_in_proj view for Route B s0.
    if model_key == "route_b" and seed == 0:
        adapter = build_adapter(dataset, model_key, seed, model_name, device, dtype)
        try:
            post_trajs = [torch.from_numpy(adapter.apply_post_proj(tr)) for tr in trajs]
            views["post_codec_in_proj"] = _run_var_decomp_on_trajs(
                dataset, model_key, "post_codec_in_proj", post_trajs, rows, None, None
            )
            views["post_codec_in_proj"]["codec_in_proj_bias_norm"] = float(adapter.bias_norm)
            views["post_codec_in_proj"]["codec_in_proj_weight_norm"] = float(adapter.weight_norm)
        finally:
            del adapter
            cleanup_gpu(device)

    report = {
        "dataset": dataset,
        "model": model_key,
        "seed": seed,
        "hook_description": bl_meta["hook_description"],
        "n_test": len(rows),
        "views": views,
        "env": dict(env_info),
    }
    atomic_write_json(out_path, report)
    b6 = views["hook_space"]["slices"]["balanced_L6_exact"]
    pw = views["hook_space"]["geometry_pooled_1_6"]["pairwise_cos"]["mean"]
    cs = views["hook_space"]["geometry_pooled_1_6"]["vs_train1k"]["cos_mean"]
    print(
        f"[done:var_decomp:{dataset}:{model_key}:s{seed}] "
        f"L6(n={b6['n_examples']}) T={b6.get('share_time', 0):.3f} I={b6.get('share_inst', 0):.3f} R={b6.get('share_resid', 0):.3f} "
        f"pair_cos={pw:.4f} cos_vs_tr1k={cs:.4f}",
        flush=True,
    )
    return report


# ---------------------------------------------------------------------------
# Mode 3: all_slot (Simultaneous Ablations + Variance-Component Arms)
# ---------------------------------------------------------------------------


def _make_all_slot_row(
    dataset: str,
    model_key: str,
    seed: int,
    condition: str,
    ex_idx: int,
    base_row: Mapping[str, Any],
    ro: RolloutOutput,
    adapter: Any,
    decode_rb: bool,
) -> Dict[str, Any]:
    dec_chunks: List[str] = []
    dec_trace = ""
    vi = {"n_pred_steps": 0, "n_valid_steps": 0, "valid_frac": 0.0, "is_all_valid": False}
    if decode_rb and model_key == "route_b" and ro.z_list:
        dec_chunks, dec_trace = adapter.decode_chunks_from_z(ro.z_list)
        if dataset == "gsm8k":
            vi = score_decoded_trace_validity(dec_trace)
    base_ans = str(base_row["pred_ans"])
    base_corr = bool(base_row["correct"])
    return {
        "dataset": dataset,
        "model": model_key,
        "seed": int(seed),
        "condition": condition,
        "idx": int(ex_idx),
        "pred_raw": ro.pred_raw,
        "pred_ans": ro.pred_extracted,
        "base_ans": base_ans,
        "gold_ans": str(base_row["gold_ans"]),
        "correct": bool(ro.correct),
        "base_correct": base_corr,
        "flipped": (ro.pred_extracted != base_ans),
        "empty_or_malformed": bool(ro.malformed),
        "n_latent_cf": int(ro.n_latent),
        "n_latent_base": int(base_row["n_latent_pred"]),
        "stop_changed": int(ro.n_latent) != int(base_row["n_latent_pred"]),
        "valid_frac": float(vi["valid_frac"]) if (decode_rb and model_key == "route_b" and dataset == "gsm8k") else None,
        "is_all_valid": bool(vi["is_all_valid"]) if (decode_rb and model_key == "route_b" and dataset == "gsm8k") else None,
    }


def run_all_slot(
    dataset: str,
    model_key: str,
    seed: int,
    model_name: str,
    out_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    env_info: Mapping[str, Any],
    splits: Mapping[str, List[Any]],
    resume: bool,
) -> Dict[str, Any]:
    test_exs = splits["test"]
    base_trajs, base_rows, bl_meta = load_baseline_cache(out_dir, dataset, model_key, seed)
    ref_val = load_stats(out_dir, dataset, model_key, seed, "val")
    ref_tr = load_stats(out_dir, dataset, model_key, seed, "train1k")
    is_codi = model_key == "codi"

    conditions: List[str] = ["baseline", "k0_strip"]
    if is_codi:
        conditions.extend(["all_mean_lat_val", "all_mean_lat_train1k", "all_zero"])
    else:
        conditions.extend([
            "all_mean_lat_val_natural",
            "all_mean_lat_val_matched",
            "all_mean_lat_train1k_natural",
            "all_mean_lat_train1k_matched",
            "all_zero_natural",
            "all_zero_matched",
        ])
    if model_key == "route_b" and seed == 0:
        conditions.extend(["all_zero_post_proj_natural", "all_zero_post_proj_matched"])
    if seed == 0:
        conditions.extend([
            "vc_ablate_time",
            "vc_ablate_inst",
            "vc_ablate_resid",
            "vc_isolate_time",
            "vc_isolate_inst",
            "vc_isolate_resid",
            "vc_matched_norm_rand",
        ])

    cond_dir = out_dir / "all_slot"
    cond_dir.mkdir(parents=True, exist_ok=True)
    meta_out = cond_dir / f"{dataset}_{model_key}_s{seed}_meta.json"
    if resume and meta_out.exists() and all((cond_dir / f"{dataset}_{model_key}_s{seed}_{c}.jsonl").exists() for c in conditions):
        print(f"[resume:all_slot] SKIP {dataset}:{model_key}:s{seed}", flush=True)
        return json.loads(meta_out.read_text())

    adapter = build_adapter(dataset, model_key, seed, model_name, device, dtype)
    fallbacks: Dict[str, Any] = {}
    summary_by_cond: Dict[str, Any] = {}
    k0_samples: List[Dict[str, Any]] = []
    isolate_time_check: Optional[Dict[str, Any]] = None
    t0_all = time.perf_counter()

    try:
        for cond in conditions:
            c_path = cond_dir / f"{dataset}_{model_key}_s{seed}_{cond}.jsonl"
            if resume and c_path.exists():
                existing = read_jsonl(c_path)
                if len(existing) == len(test_exs):
                    summary_by_cond[cond] = {
                        "n": len(existing),
                        "acc": float(np.mean([r["correct"] for r in existing])),
                        "flip_rate": float(np.mean([r["flipped"] for r in existing])),
                        "malformed_rate": float(np.mean([r["empty_or_malformed"] for r in existing])),
                        "mean_n_latent_cf": float(np.mean([r["n_latent_cf"] for r in existing])),
                        "stop_changed_rate": float(np.mean([r["stop_changed"] for r in existing])),
                        "reused": True,
                    }
                    print(f"  [resume:all_slot] {cond}: acc={summary_by_cond[cond]['acc']*100:.2f}%", flush=True)
                    continue

            t0 = time.perf_counter()
            fb = FallbackTracker()
            out_rows: List[Dict[str, Any]] = []

            if cond == "baseline":
                # Emit directly from deterministic baseline cache (verified identical in smoke).
                for i, br in enumerate(base_rows):
                    out_rows.append({
                        "dataset": dataset,
                        "model": model_key,
                        "seed": int(seed),
                        "condition": cond,
                        "idx": int(i),
                        "pred_raw": br["pred_raw"],
                        "pred_ans": br["pred_ans"],
                        "base_ans": br["pred_ans"],
                        "gold_ans": br["gold_ans"],
                        "correct": bool(br["correct"]),
                        "base_correct": bool(br["correct"]),
                        "flipped": False,
                        "empty_or_malformed": bool(br["empty_or_malformed"]),
                        "n_latent_cf": int(br["n_latent_pred"]),
                        "n_latent_base": int(br["n_latent_pred"]),
                        "stop_changed": False,
                        "valid_frac": float(br["valid_frac"]) if (model_key == "route_b" and dataset == "gsm8k") else None,
                        "is_all_valid": bool(br["is_all_valid"]) if (model_key == "route_b" and dataset == "gsm8k") else None,
                    })
            else:
                for i, (ex, br, z_base) in enumerate(zip(test_exs, base_rows, base_trajs)):
                    T_base = int(br["n_latent_pred"])
                    dim_z = int(ref_tr["dim"])
                    if cond == "k0_strip":
                        ro, k0_meta = adapter.rollout_k0_strip(ex)
                        if i < 2:
                            k0_samples.append({"idx": i, **k0_meta, "pred_raw": ro.pred_raw, "pred_ans": ro.pred_extracted, "gold_ans": br["gold_ans"], "correct": ro.correct})
                        decode_rb = False
                    elif cond in ("all_mean_lat_val", "all_mean_lat_val_matched"):
                        z_seq = torch.stack([resolve_safe_mu_t(ref_val, t1, MIN_REF_COUNT, fb)[0] for t1 in range(1, T_base + 1)], dim=0) if T_base > 0 else torch.zeros((0, dim_z))
                        ro = adapter.rollout_cached_override(ex, z_seq)
                        decode_rb = True
                    elif cond == "all_mean_lat_val_natural":
                        rmap = {t1: resolve_safe_mu_t(ref_val, t1, MIN_REF_COUNT, fb)[0] for t1 in range(1, adapter.max_n_latent_forward + 1)}
                        ro = adapter.rollout_closed_loop(ex, replace_map=rmap, force_stop_k=None, save_latents=True)
                        decode_rb = True
                    elif cond in ("all_mean_lat_train1k", "all_mean_lat_train1k_matched"):
                        z_seq = torch.stack([resolve_safe_mu_t(ref_tr, t1, MIN_REF_COUNT, fb)[0] for t1 in range(1, T_base + 1)], dim=0) if T_base > 0 else torch.zeros((0, dim_z))
                        ro = adapter.rollout_cached_override(ex, z_seq)
                        decode_rb = True
                    elif cond == "all_mean_lat_train1k_natural":
                        rmap = {t1: resolve_safe_mu_t(ref_tr, t1, MIN_REF_COUNT, fb)[0] for t1 in range(1, adapter.max_n_latent_forward + 1)}
                        ro = adapter.rollout_closed_loop(ex, replace_map=rmap, force_stop_k=None, save_latents=True)
                        decode_rb = True
                    elif cond in ("all_zero", "all_zero_matched"):
                        z_seq = torch.zeros((T_base, dim_z), dtype=torch.float32)
                        ro = adapter.rollout_cached_override(ex, z_seq)
                        decode_rb = True
                    elif cond == "all_zero_natural":
                        z0 = torch.zeros((dim_z,), dtype=torch.float32)
                        rmap = {t1: z0 for t1 in range(1, adapter.max_n_latent_forward + 1)}
                        ro = adapter.rollout_closed_loop(ex, replace_map=rmap, force_stop_k=None, save_latents=True)
                        decode_rb = True
                    elif cond == "all_zero_post_proj_matched":
                        z_seq = torch.zeros((T_base, dim_z), dtype=torch.float32)
                        ro = adapter.rollout_cached_override(ex, z_seq, post_proj_zero_all=True)
                        decode_rb = False
                    elif cond == "all_zero_post_proj_natural":
                        p_slots = set(range(1, adapter.max_n_latent_forward + 1))
                        ro = adapter.rollout_closed_loop(ex, post_proj_zero_slots=p_slots, force_stop_k=None, save_latents=True)
                        decode_rb = False
                    elif cond.startswith("vc_"):
                        if T_base > 0:
                            z_seq = build_variance_component_trajectory(cond, z_base[:T_base], ref_tr, i, MIN_REF_COUNT, fb)
                        else:
                            z_seq = torch.zeros((0, dim_z), dtype=torch.float32)
                        ro = adapter.rollout_cached_override(ex, z_seq)
                        decode_rb = True
                    else:
                        raise ValueError(f"Unhandled condition: {cond}")

                    out_rows.append(_make_all_slot_row(dataset, model_key, seed, cond, i, br, ro, adapter, decode_rb))

            write_jsonl_atomic(c_path, out_rows)
            fallbacks[cond] = fb.to_dict()
            v_vals = [r["valid_frac"] for r in out_rows if r["valid_frac"] is not None]
            e_vals = [r["is_all_valid"] for r in out_rows if r["is_all_valid"] is not None]
            summary_by_cond[cond] = {
                "n": len(out_rows),
                "acc": float(np.mean([r["correct"] for r in out_rows])),
                "flip_rate": float(np.mean([r["flipped"] for r in out_rows])),
                "malformed_rate": float(np.mean([r["empty_or_malformed"] for r in out_rows])),
                "mean_n_latent_cf": float(np.mean([r["n_latent_cf"] for r in out_rows])),
                "stop_changed_rate": float(np.mean([r["stop_changed"] for r in out_rows])),
                "mean_valid_frac": float(np.mean(v_vals)) if v_vals else None,
                "eq100_rate": float(np.mean(e_vals)) if e_vals else None,
                "fallbacks": int(fb.total_fallbacks),
                "wall_sec": float(time.perf_counter() - t0),
            }
            print(
                f"  [all_slot:{dataset}:{model_key}:s{seed}] {cond:<28s} "
                f"acc={summary_by_cond[cond]['acc']*100:6.2f}% flip={summary_by_cond[cond]['flip_rate']*100:6.2f}% "
                f"mal={summary_by_cond[cond]['malformed_rate']*100:5.2f}% #L={summary_by_cond[cond]['mean_n_latent_cf']:.2f} "
                f"fb={fb.total_fallbacks} ({summary_by_cond[cond]['wall_sec']:.1f}s)",
                flush=True,
            )

        # Verify vc_isolate_time == all_mean_lat_train1k(_matched) on s0.
        if seed == 0:
            ref_cond = "all_mean_lat_train1k" if is_codi else "all_mean_lat_train1k_matched"
            rows_iso = read_jsonl(cond_dir / f"{dataset}_{model_key}_s0_vc_isolate_time.jsonl")
            rows_ref = read_jsonl(cond_dir / f"{dataset}_{model_key}_s0_{ref_cond}.jsonl")
            mism = sum(1 for a, b in zip(rows_iso, rows_ref) if a["pred_ans"] != b["pred_ans"])
            isolate_time_check = {
                "ref_condition": ref_cond,
                "n": len(rows_iso),
                "pred_mismatches": int(mism),
                "passed": (mism == 0),
            }
            if mism != 0:
                raise AssertionError(f"vc_isolate_time vs {ref_cond} mismatch on {dataset}:{model_key}:s0: {mism}/{len(rows_iso)}")
            print(f"  [verify] vc_isolate_time == {ref_cond}: 0/{len(rows_iso)} mismatches PASS", flush=True)

        meta = {
            "dataset": dataset,
            "model": model_key,
            "seed": seed,
            "conditions": conditions,
            "summary": summary_by_cond,
            "fallbacks": fallbacks,
            "k0_samples": k0_samples,
            "delimiter_note": adapter.delimiter_note,
            "codec_in_proj_bias_norm": float(adapter.bias_norm),
            "isolate_time_check": isolate_time_check,
            "wall_sec": float(time.perf_counter() - t0_all),
            "env": dict(env_info),
        }
        atomic_write_json(meta_out, meta)
        return meta
    finally:
        del adapter
        cleanup_gpu(device)


# ---------------------------------------------------------------------------
# Mode 4: m_of_t (Cumulative Curves, Dual Semantics, Leave-One-In, Roles)
# ---------------------------------------------------------------------------


def run_batch_verify(
    dataset: str,
    model_key: str,
    seed: int,
    model_name: str,
    out_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    env_info: Mapping[str, Any],
    splits: Mapping[str, List[Any]],
    n_examples: int = 8,
) -> Dict[str, Any]:
    """Prove zero-padding same-length batched subset execution matches bs=1 exactly."""
    test_exs = splits["test"][:n_examples]
    base_trajs, base_rows, _ = load_baseline_cache(out_dir, dataset, model_key, seed)
    ref_val = load_stats(out_dir, dataset, model_key, seed, "val")
    adapter = build_adapter(dataset, model_key, seed, model_name, device, dtype)
    try:
        max_diff_cl = 0.0
        max_diff_co = 0.0
        mis_cl = 0
        mis_co = 0
        n_checked = 0
        t_bs1 = 0.0
        t_bat = 0.0
        for i, ex in enumerate(test_exs):
            br = base_rows[i]
            z_base = base_trajs[i]
            T = int(br["n_latent_pred"])
            if T == 0:
                continue
            specs = build_m_of_t_specs(T, i, model_key, dataset, list(br.get("role_tags", [])), 3)
            uniq_sets = sorted({frozenset(sp["slots"]) for sp in specs}, key=lambda s: (len(s), sorted(s)))
            mu_by_t = {t1: resolve_safe_mu_t(ref_val, t1, MIN_REF_COUNT)[0] for t1 in range(1, T + 1)}

            t0 = time.perf_counter()
            cl_ref = [
                adapter.rollout_closed_loop(ex, replace_map={t1: mu_by_t[t1] for t1 in ss}, force_stop_k=T, generate_answer=True, save_latents=False, return_first_logits=True)
                for ss in uniq_sets
            ]
            z_ov_list = []
            co_ref = []
            for ss in uniq_sets:
                zv = z_base[:T].clone()
                for t1 in ss:
                    zv[t1 - 1] = mu_by_t[t1]
                z_ov_list.append(zv)
                co_ref.append(adapter.rollout_cached_override(ex, zv, return_first_logits=True))
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t_bs1 += time.perf_counter() - t0

            t1_s = time.perf_counter()
            cl_bat = adapter.rollout_closed_loop_batch(ex, uniq_sets, mu_by_t, T, return_first_logits=True)
            co_bat = adapter.rollout_cached_override_batch(ex, torch.stack(z_ov_list, dim=0), return_first_logits=True)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t_bat += time.perf_counter() - t1_s

            for b in range(len(uniq_sets)):
                n_checked += 1
                if cl_ref[b].first_answer_logits is not None and cl_bat[b].first_answer_logits is not None:
                    max_diff_cl = max(max_diff_cl, float((cl_ref[b].first_answer_logits - cl_bat[b].first_answer_logits).abs().max().item()))
                if co_ref[b].first_answer_logits is not None and co_bat[b].first_answer_logits is not None:
                    max_diff_co = max(max_diff_co, float((co_ref[b].first_answer_logits - co_bat[b].first_answer_logits).abs().max().item()))
                if cl_ref[b].pred_extracted != cl_bat[b].pred_extracted:
                    mis_cl += 1
                if co_ref[b].pred_extracted != co_bat[b].pred_extracted:
                    mis_co += 1

        report = {
            "dataset": dataset,
            "model": model_key,
            "seed": seed,
            "n_examples": n_examples,
            "n_subsets_checked": n_checked,
            "max_logit_diff_closed_loop": max_diff_cl,
            "max_logit_diff_cached_override": max_diff_co,
            "pred_mismatches_closed_loop": mis_cl,
            "pred_mismatches_cached_override": mis_co,
            "wall_bs1_sec": t_bs1,
            "wall_batched_sec": t_bat,
            "speedup": t_bs1 / max(t_bat, 1e-9),
            "strict_1e3_pass": bool(max_diff_cl < 1e-3 and max_diff_co < 1e-3 and mis_cl == 0 and mis_co == 0),
            "exact_pred_pass": bool(mis_cl == 0 and mis_co == 0),
            "env": dict(env_info),
        }
        atomic_write_json(out_dir / "smoke" / f"batch_verify_{dataset}_{model_key}_s{seed}.json", report)
        print(
            f"[batch_verify:{dataset}:{model_key}:s{seed}] n_sub={n_checked} "
            f"max_diff=(cl={max_diff_cl:.2e}, co={max_diff_co:.2e}) mis=(cl={mis_cl}, co={mis_co}) "
            f"speedup={report['speedup']:.2f}x ({t_bs1:.2f}s -> {t_bat:.2f}s)",
            flush=True,
        )
        return report
    finally:
        del adapter
        cleanup_gpu(device)


def run_m_of_t(
    dataset: str,
    model_key: str,
    seed: int,
    model_name: str,
    out_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    env_info: Mapping[str, Any],
    splits: Mapping[str, List[Any]],
    resume: bool,
    batched: bool = False,
    batch_chunk_size: int = 32,
) -> Dict[str, Any]:
    mt_dir = out_dir / "m_of_t"
    mt_dir.mkdir(parents=True, exist_ok=True)
    jl_path = mt_dir / f"{dataset}_{model_key}_s{seed}.jsonl"
    meta_path = mt_dir / f"{dataset}_{model_key}_s{seed}_meta.json"
    if resume and meta_path.exists() and jl_path.exists():
        print(f"[resume:m_of_t] SKIP {dataset}:{model_key}:s{seed}", flush=True)
        return json.loads(meta_path.read_text())

    test_exs = splits["test"]
    base_trajs, base_rows, _ = load_baseline_cache(out_dir, dataset, model_key, seed)
    ref_val = load_stats(out_dir, dataset, model_key, seed, "val")
    n_random_perms = 5 if model_key == "codi" else 3

    adapter = build_adapter(dataset, model_key, seed, model_name, device, dtype)
    fb = FallbackTracker()
    t0 = time.perf_counter()
    n_gpu_calls = 0
    n_cache_hits = 0
    n_rows_written = 0

    tmp_jl = jl_path.with_name(f"{jl_path.name}.tmp.{os.getpid()}")
    m0_mismatch = {"closed_loop": 0, "cached_override": 0}
    m1_cl_flips: List[int] = []
    m1_co_flips: List[int] = []
    m1_cl_cflips: List[int] = []
    m1_co_cflips: List[int] = []
    role_skip_counts: Dict[str, int] = {}

    try:
        with tmp_jl.open("w") as f:
            for i, (ex, br, z_base) in enumerate(zip(test_exs, base_rows, base_trajs)):
                T = int(br["n_latent_pred"])
                base_ans = str(br["pred_ans"])
                base_corr = bool(br["correct"])
                role_tags = list(br.get("role_tags", []))
                if T == 0:
                    continue

                specs = build_m_of_t_specs(T, i, model_key, dataset, role_tags, n_random_perms)
                mu_vec_by_t = {
                    t1: resolve_safe_mu_t(ref_val, t1, MIN_REF_COUNT, fb)[0]
                    for t1 in range(1, T + 1)
                }

                if model_key in ("route_b", "colar_ca"):
                    present_types = {sp["subset_type"] for sp in specs}
                    expected_r = (
                        ("role_replace_r4_keep_r12", "role_replace_r12_keep_r4")
                        if dataset == "gsm8k"
                        else ("role_replace_even_keep_odd", "role_replace_odd_keep_even")
                    )
                    for rt in expected_r:
                        if rt not in present_types:
                            role_skip_counts[rt] = role_skip_counts.get(rt, 0) + 1

                memo: Dict[Tuple[str, frozenset[int]], RolloutOutput] = {}
                uniq_sets: List[frozenset[int]] = []
                seen_ss: Set[frozenset[int]] = set()
                for sp in specs:
                    fs = frozenset(sp["slots"])
                    if fs not in seen_ss:
                        seen_ss.add(fs)
                        uniq_sets.append(fs)

                if batched:
                    for semantics in ("closed_loop", "cached_override"):
                        for off in range(0, len(uniq_sets), batch_chunk_size):
                            chunk_ss = uniq_sets[off : off + batch_chunk_size]
                            if semantics == "closed_loop":
                                outs = adapter.rollout_closed_loop_batch(ex, chunk_ss, mu_vec_by_t, T)
                            else:
                                z_ov_list = []
                                for ss in chunk_ss:
                                    zv = z_base[:T].clone()
                                    for t1 in ss:
                                        zv[t1 - 1] = mu_vec_by_t[t1]
                                    z_ov_list.append(zv)
                                outs = adapter.rollout_cached_override_batch(ex, torch.stack(z_ov_list, dim=0))
                            for ss, ro in zip(chunk_ss, outs):
                                memo[(semantics, ss)] = ro
                            n_gpu_calls += 1

                for semantics in ("closed_loop", "cached_override"):
                    seen_emit: Set[frozenset[int]] = set()
                    for sp in specs:
                        slots = sp["slots"]
                        fs = frozenset(slots)
                        key = (semantics, fs)
                        if batched:
                            ro = memo[key]
                            reused = fs in seen_emit
                            seen_emit.add(fs)
                            if reused:
                                n_cache_hits += 1
                        elif key in memo:
                            ro = memo[key]
                            reused = True
                            n_cache_hits += 1
                        else:
                            if semantics == "closed_loop":
                                rmap = {t1: mu_vec_by_t[t1] for t1 in slots}
                                ro = adapter.rollout_closed_loop(
                                    ex, replace_map=rmap, force_stop_k=T, generate_answer=True, save_latents=False
                                )
                            else:
                                z_ov = z_base[:T].clone()
                                for t1 in slots:
                                    z_ov[t1 - 1] = mu_vec_by_t[t1]
                                ro = adapter.rollout_cached_override(ex, z_ov)
                            memo[key] = ro
                            reused = False
                            n_gpu_calls += 1

                        flipped = (ro.pred_extracted != base_ans)
                        cflipped = (bool(ro.correct) != base_corr)
                        if sp["subset_type"] == "baseline" and flipped:
                            m0_mismatch[semantics] += 1

                        if sp["subset_type"] == "random" and sp["m"] == 1:
                            if semantics == "closed_loop":
                                m1_cl_flips.append(int(flipped))
                                m1_cl_cflips.append(int(cflipped))
                            else:
                                m1_co_flips.append(int(flipped))
                                m1_co_cflips.append(int(cflipped))

                        row = {
                            "dataset": dataset,
                            "model": model_key,
                            "seed": int(seed),
                            "idx": int(i),
                            "semantics": semantics,
                            "subset_type": sp["subset_type"],
                            "perm_id": int(sp["perm_id"]),
                            "m": int(sp["m"]),
                            "T": int(T),
                            "is_L6": bool(T == 6),
                            "kept_slot": sp.get("kept_slot"),
                            "role_source": sp.get("role_source"),
                            "slots": slots,
                            "pred_ans": ro.pred_extracted,
                            "base_ans": base_ans,
                            "gold_ans": str(br["gold_ans"]),
                            "correct": bool(ro.correct),
                            "base_correct": base_corr,
                            "flipped": bool(flipped),
                            "correctness_flipped": bool(cflipped),
                            "empty_or_malformed": bool(ro.malformed),
                            "reused_from_cache": bool(reused),
                        }
                        f.write(json.dumps(sanitize_for_json(row)) + "\n")
                        n_rows_written += 1

                if (i + 1) % 200 == 0 or (i + 1) == len(test_exs):
                    f.flush()
                    elapsed = time.perf_counter() - t0
                    rate = (i + 1) / max(elapsed, 1e-6)
                    eta = (len(test_exs) - (i + 1)) / max(rate, 1e-6)
                    print(
                        f"  [m_of_t:{dataset}:{model_key}:s{seed}] {i+1}/{len(test_exs)} "
                        f"batched={batched} gpu_calls={n_gpu_calls} hits={n_cache_hits} "
                        f"m1_cl_aflip={np.mean(m1_cl_flips)*100 if m1_cl_flips else 0:.2f}% "
                        f"m1_cl_cflip={np.mean(m1_cl_cflips)*100 if m1_cl_cflips else 0:.2f}% "
                        f"elapsed={elapsed:.1f}s eta={eta:.1f}s",
                        flush=True,
                    )

        tmp_jl.replace(jl_path)

        m1_cl_rate = float(np.mean(m1_cl_flips)) if m1_cl_flips else float("nan")
        m1_co_rate = float(np.mean(m1_co_flips)) if m1_co_flips else float("nan")
        m1_cl_crate = float(np.mean(m1_cl_cflips)) if m1_cl_cflips else float("nan")
        m1_co_crate = float(np.mean(m1_co_cflips)) if m1_co_cflips else float("nan")
        rq1_ref = RQ1_REF_FLIP.get((dataset, model_key))
        rq1_diff_pp = (m1_cl_crate - rq1_ref) * 100.0 if (rq1_ref is not None and math.isfinite(m1_cl_crate)) else None

        meta = {
            "dataset": dataset,
            "model": model_key,
            "seed": seed,
            "ref_stats": "val",
            "batched": bool(batched),
            "batch_chunk_size": int(batch_chunk_size),
            "n_test": len(test_exs),
            "n_rows": n_rows_written,
            "n_random_perms": n_random_perms,
            "n_gpu_calls": n_gpu_calls,
            "n_cache_hits": n_cache_hits,
            "m0_mismatch": m0_mismatch,
            "role_skip_counts": role_skip_counts,
            "m1_random_closed_loop_answer_flip": m1_cl_rate,
            "m1_random_cached_override_answer_flip": m1_co_rate,
            "m1_random_closed_loop_correctness_flip": m1_cl_crate,
            "m1_random_cached_override_correctness_flip": m1_co_crate,
            "rq1_ref_correctness_flip": rq1_ref,
            "rq1_diff_pp": rq1_diff_pp,
            "fallbacks": fb.to_dict(),
            "wall_sec": float(time.perf_counter() - t0),
            "env": dict(env_info),
        }
        atomic_write_json(meta_path, meta)
        print(
            f"[done:m_of_t:{dataset}:{model_key}:s{seed}] rows={n_rows_written} batched={batched} "
            f"gpu={n_gpu_calls} hits={n_cache_hits} m0_mis={m0_mismatch} "
            f"m1_cl_a={m1_cl_rate*100:.2f}% m1_cl_c={m1_cl_crate*100:.2f}% "
            f"m1_co_c={m1_co_crate*100:.2f}% wall={meta['wall_sec']:.1f}s",
            flush=True,
        )
        return meta
    finally:
        del adapter
        cleanup_gpu(device)


# ---------------------------------------------------------------------------
# Mode 0: smoke (Mandatory Reconciliation, No-Op, k0, Identities & RQ1 Gate)
# ---------------------------------------------------------------------------


def run_smoke(
    dataset: str,
    model_key: str,
    seed: int,
    model_name: str,
    out_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    env_info: Mapping[str, Any],
    splits: Mapping[str, List[Any]],
    n_smoke: int,
    smoke_rq1_n: int,
) -> Dict[str, Any]:
    test_exs = splits["test"][:n_smoke]
    ref_val = load_stats(out_dir, dataset, model_key, seed, "val")
    ref_tr = load_stats(out_dir, dataset, model_key, seed, "train1k")
    base_trajs, base_rows, bl_meta = load_baseline_cache(out_dir, dataset, model_key, seed)

    adapter = build_adapter(dataset, model_key, seed, model_name, device, dtype)
    try:
        max_logit_diff = 0.0
        max_logit_diff_m0_co = 0.0
        noop_mismatches = 0
        m0_cl_mis = 0
        m0_co_mis = 0
        mT_cl_mis = 0
        mT_co_mis = 0
        mT_cl_vs_co_mis = 0
        iso_mis = 0
        k0_samples: List[Dict[str, Any]] = []

        for i in range(len(test_exs)):
            ex = test_exs[i]
            br = base_rows[i]
            z_base = base_trajs[i]
            T = int(br["n_latent_pred"])
            base_ans = str(br["pred_ans"])

            # 1. Exact closed-loop baseline repeat + no-op logit check.
            ro_base = adapter.rollout_closed_loop(ex, force_stop_k=None, generate_answer=True, save_latents=False, return_first_logits=True)
            noop_map = {t1: z_base[t1 - 1] for t1 in range(1, T + 1)}
            ro_noop = adapter.rollout_closed_loop(ex, replace_map=noop_map, force_stop_k=T, generate_answer=True, save_latents=False, return_first_logits=True)
            if ro_base.first_answer_logits is not None and ro_noop.first_answer_logits is not None:
                diff = float((ro_base.first_answer_logits - ro_noop.first_answer_logits).abs().max().item())
                max_logit_diff = max(max_logit_diff, diff)
            if ro_noop.pred_extracted != base_ans or ro_base.pred_extracted != base_ans:
                noop_mismatches += 1

            # 2. m=0 identities (closed_loop and cached_override vs baseline).
            ro_m0_cl = adapter.rollout_closed_loop(ex, replace_map={}, force_stop_k=T, generate_answer=True, save_latents=False, return_first_logits=True)
            ro_m0_co = adapter.rollout_cached_override(ex, z_base[:T], return_first_logits=True)
            if ro_m0_cl.first_answer_logits is not None and ro_m0_co.first_answer_logits is not None:
                diff_m0_co = float((ro_m0_cl.first_answer_logits - ro_m0_co.first_answer_logits).abs().max().item())
                max_logit_diff_m0_co = max(max_logit_diff_m0_co, diff_m0_co)
            if ro_m0_cl.pred_extracted != base_ans:
                m0_cl_mis += 1
            if ro_m0_co.pred_extracted != base_ans:
                m0_co_mis += 1

            # 3. m=T identities (closed_loop vs cached_override all_mean_lat_val).
            val_map = {t1: resolve_safe_mu_t(ref_val, t1, MIN_REF_COUNT)[0] for t1 in range(1, T + 1)}
            val_seq = torch.stack([val_map[t1] for t1 in range(1, T + 1)], dim=0) if T > 0 else torch.zeros((0, int(ref_val["dim"])))
            ro_mT_cl = adapter.rollout_closed_loop(ex, replace_map=val_map, force_stop_k=T, generate_answer=True, save_latents=False)
            ro_mT_co = adapter.rollout_cached_override(ex, val_seq)
            if ro_mT_cl.pred_extracted != ro_mT_co.pred_extracted:
                mT_cl_vs_co_mis += 1

            # 4. vc_isolate_time == all_mean_lat_train1k_matched
            tr_seq = torch.stack([resolve_safe_mu_t(ref_tr, t1, MIN_REF_COUNT)[0] for t1 in range(1, T + 1)], dim=0) if T > 0 else torch.zeros((0, int(ref_tr["dim"])))
            iso_seq = build_variance_component_trajectory("vc_isolate_time", z_base[:T], ref_tr, i, MIN_REF_COUNT) if T > 0 else torch.zeros((0, int(ref_tr["dim"])))
            ro_tr = adapter.rollout_cached_override(ex, tr_seq)
            ro_iso = adapter.rollout_cached_override(ex, iso_seq)
            if ro_tr.pred_extracted != ro_iso.pred_extracted:
                iso_mis += 1

            # 5. k0_strip prompt sanity (print first 2).
            if i < 2:
                ro_k0, k0_meta = adapter.rollout_k0_strip(ex)
                k0_samples.append({
                    "idx": i,
                    **k0_meta,
                    "pred_raw": ro_k0.pred_raw,
                    "pred_ans": ro_k0.pred_extracted,
                    "gold_ans": br["gold_ans"],
                    "correct": ro_k0.correct,
                })

        # Optional RQ1 cross-check on s0 GSM8K-Aug (Route B & CODI) using ALL slots on first smoke_rq1_n examples.
        rq1_check: Optional[Dict[str, Any]] = None
        if smoke_rq1_n > 0 and seed == 0 and dataset == "gsm8k" and (dataset, model_key) in RQ1_REF_FLIP:
            n_chk = min(smoke_rq1_n, len(splits["test"]))
            n_pairs = 0
            n_flips = 0
            t0_r = time.perf_counter()
            for i in range(n_chk):
                ex = splits["test"][i]
                br = base_rows[i]
                T = int(br["n_latent_pred"])
                base_ans = str(br["pred_ans"])
                for t1 in range(1, T + 1):
                    mu_t, _, _ = resolve_safe_mu_t(ref_val, t1, MIN_REF_COUNT)
                    ro = adapter.rollout_closed_loop(ex, replace_map={t1: mu_t}, force_stop_k=T, generate_answer=True, save_latents=False)
                    n_pairs += 1
                    if ro.pred_extracted != base_ans:
                        n_flips += 1
            flip_rate = n_flips / max(1, n_pairs)
            ref = RQ1_REF_FLIP[(dataset, model_key)]
            rq1_check = {
                "n_examples": n_chk,
                "n_pairs": n_pairs,
                "n_flips": n_flips,
                "flip_rate": float(flip_rate),
                "rq1_ref_flip": float(ref),
                "diff_pp": float((flip_rate - ref) * 100.0),
                "wall_sec": float(time.perf_counter() - t0_r),
            }
            print(
                f"  [smoke:rq1_crosscheck:{dataset}:{model_key}:s0] n={n_chk} ({n_pairs} pairs) "
                f"flip={flip_rate*100:.2f}% vs RQ1 ref={ref*100:.2f}% (diff={rq1_check['diff_pp']:+.2f}pp)",
                flush=True,
            )

        report = {
            "dataset": dataset,
            "model": model_key,
            "seed": seed,
            "n_smoke": len(test_exs),
            "baseline_test_acc": bl_meta["test_acc"],
            "expected_acc": bl_meta["expected_acc"],
            "baseline_diff_pp": bl_meta["diff_pp"],
            "reconcile_pass_1pp": bl_meta["reconcile_pass_1pp"],
            "max_logit_diff_noop": float(max_logit_diff),
            "max_logit_diff_m0_co": float(max_logit_diff_m0_co),
            "noop_mismatches": int(noop_mismatches),
            "m0_closed_loop_mismatches": int(m0_cl_mis),
            "m0_cached_override_mismatches": int(m0_co_mis),
            "mT_cl_vs_co_mismatches": int(mT_cl_vs_co_mis),
            "vc_isolate_time_mismatches": int(iso_mis),
            "k0_samples": k0_samples,
            "rq1_crosscheck": rq1_check,
            "load_report": adapter.load_report,
            "codec_in_proj_bias_norm": float(adapter.bias_norm),
            "env": dict(env_info),
        }
        report["passed"] = bool(
            bl_meta["reconcile_pass_1pp"]
            and max_logit_diff < 1e-3
            and max_logit_diff_m0_co < 1e-3
            and noop_mismatches == 0
            and m0_cl_mis == 0
            and m0_co_mis == 0
            and iso_mis == 0
        )
        smoke_path = out_dir / "smoke" / f"{dataset}_{model_key}_s{seed}.json"
        atomic_write_json(smoke_path, report)
        print(
            f"[done:smoke:{dataset}:{model_key}:s{seed}] PASS={report['passed']} "
            f"max_logit_diff={max_logit_diff:.2e} max_m0_co_diff={max_logit_diff_m0_co:.2e} "
            f"noop_mis={noop_mismatches} m0_mis=({m0_cl_mis},{m0_co_mis}) "
            f"mT_cl_vs_co_mis={mT_cl_vs_co_mis} iso_mis={iso_mis}",
            flush=True,
        )
        if not report["passed"]:
            raise RuntimeError(f"Smoke gate FAILED for {dataset}:{model_key}:s{seed}: {json.dumps(sanitize_for_json(report))}")
        return report
    finally:
        del adapter
        cleanup_gpu(device)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Step 2 Multi-Slot Redundancy & Static-Bias Audit")
    p.add_argument("--mode", required=True, choices=["smoke", "stats_cache", "var_decomp", "all_slot", "m_of_t", "batch_verify"])
    p.add_argument("--dataset", required=True, choices=["gsm8k", "prosqa"])
    p.add_argument("--models", nargs="+", required=True, help="Model keys: route_b codi colar_ca colar_c5")
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--model-name", default=DEFAULT_MODEL)
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--require-bf16", action="store_true")
    p.add_argument("--require-full-a100", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--n-smoke", type=int, default=16)
    p.add_argument("--smoke-rq1-n", type=int, default=0)
    p.add_argument("--m-of-t-batched", action="store_true")
    p.add_argument("--batch-chunk-size", type=int, default=32)
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    dtype = dtype_map[args.dtype]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env_info = query_env_info(device, dtype)
    enforce_hardware_guards(env_info, args.require_bf16, args.require_full_a100)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[codi_redundancy_audit] mode={args.mode} dataset={args.dataset} models={args.models} "
        f"seeds={args.seeds} out_dir={out_dir} env={json.dumps(env_info)}",
        flush=True,
    )

    for mk in args.models:
        if (args.dataset, mk) not in MODEL_SPECS:
            raise ValueError(f"Invalid (dataset, model) pair: ({args.dataset}, {mk})")

    splits = load_dataset_all_splits(args.dataset) if args.mode != "var_decomp" else {}

    for mk in args.models:
        out_dir = Path(args.out_dir) / "faithful_codi" if mk == "codi" else Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for seed in args.seeds:
            if args.mode == "stats_cache":
                run_stats_cache(args.dataset, mk, seed, args.model_name, out_dir, device, dtype, env_info, splits, args.resume)
            elif args.mode == "smoke":
                run_smoke(args.dataset, mk, seed, args.model_name, out_dir, device, dtype, env_info, splits, args.n_smoke, args.smoke_rq1_n)
            elif args.mode == "var_decomp":
                run_var_decomp(args.dataset, mk, seed, args.model_name, out_dir, device, dtype, env_info, args.resume)
            elif args.mode == "all_slot":
                run_all_slot(args.dataset, mk, seed, args.model_name, out_dir, device, dtype, env_info, splits, args.resume)
            elif args.mode == "batch_verify":
                run_batch_verify(args.dataset, mk, seed, args.model_name, out_dir, device, dtype, env_info, splits, args.n_smoke)
            elif args.mode == "m_of_t":
                run_m_of_t(args.dataset, mk, seed, args.model_name, out_dir, device, dtype, env_info, splits, args.resume, args.m_of_t_batched, args.batch_chunk_size)


if __name__ == "__main__":
    main()
