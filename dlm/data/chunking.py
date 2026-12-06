"""Reasoning-step chunking utilities for Phase 2: C1 (Step-Aligned) vs. Baseline (Fixed)."""
from __future__ import annotations

import re
from typing import List, Optional, Tuple

_STEP_SPLIT_RE = re.compile(r"^((?:<<|«)\s*[^=<>«»]+?\s*=)([^<>«»]+?\s*(?:>>|»))$")
_LOGIC_SPLIT_RE = re.compile(
    r"^(.+?\b(?:is\s+(?:not\s+)?(?:(?:a|an|the)\s+)?|are\s+(?:not\s+)?))([^\s<>«»]+)$",
    re.I,
)


def split_step_expr_result(step_text: str) -> Optional[Tuple[str, str]]:
    """Split a formatted step '<<expr=val>>' into ('<<expr=', 'val>>')."""
    m = _STEP_SPLIT_RE.match(step_text.strip())
    if not m:
        return None
    return m.group(1), m.group(2)


def split_logic_step_conclusion(step_text: str) -> Optional[Tuple[str, str]]:
    """Split a deduction step like 'Every X is a Y.' into ('Every X is a ', 'Y.')."""
    m = _LOGIC_SPLIT_RE.match(step_text.strip())
    if not m:
        return None
    return m.group(1), m.group(2)


def compute_aware_chunk_tokens(
    steps: List[str],
    tokenizer,
    c_expr: int = 12,
    c_res: int = 4,
    max_cot_len: int = 160,
) -> List[List[int]]:
    """Route B chunking: compress expressions/premises up to c_expr tokens, keep results/conclusions <= c_res."""
    clean_steps = [s.strip() for s in steps if s and s.strip()]
    chunks: List[List[int]] = []
    total_toks = 0
    for idx, step in enumerate(clean_steps):
        if total_toks >= max_cot_len:
            break
        prefix = " " if idx > 0 else ""
        parts = split_step_expr_result(step) or split_logic_step_conclusion(step)
        sub_specs = (
            [(prefix + parts[0], c_expr), (parts[1], c_res)]
            if parts is not None
            else [(prefix + step, c_expr)]
        )
        for text_piece, cap in sub_specs:
            ids = list(tokenizer.encode(text_piece, add_special_tokens=False))
            rem = max_cot_len - total_toks
            if rem <= 0 or not ids:
                break
            ids = ids[:rem]
            for i in range(0, len(ids), cap):
                chunks.append(ids[i : i + cap])
            total_toks += len(ids)
    return chunks


def build_codec_chunks(
    steps: List[str],
    tokenizer,
    strategy: str = "fixed",
    R: int = 5,
    c_expr: int = 12,
    c_res: int = 4,
    max_cot_len: int = 160,
) -> List[List[int]]:
    """Shared chunk builder for Stage-1 codecs and Stage-2 generators (identical tokens/boundaries)."""
    clean_steps = [s.strip() for s in steps if s and s.strip()]
    if not clean_steps:
        return []
    if strategy == "fixed":
        joined = " ".join(clean_steps)
        t_ids = list(tokenizer.encode(joined, add_special_tokens=False))[:max_cot_len]
        return fixed_chunk_tokens(t_ids, c=R)
    if strategy == "compute_aware":
        return compute_aware_chunk_tokens(
            clean_steps, tokenizer, c_expr=c_expr, c_res=c_res, max_cot_len=max_cot_len
        )
    raise ValueError(f"Unknown chunk strategy {strategy!r}; expected 'fixed' or 'compute_aware'")


def fixed_chunk_tokens(token_ids: List[int], c: int) -> List[List[int]]:
    """Vanilla CoLaR chunking: fixed c tokens per chunk, crossing step boundaries."""
    if not token_ids:
        return []
    return [token_ids[i : i + c] for i in range(0, len(token_ids), c)]


def step_aligned_chunk_tokens(
    step_token_lists: List[List[int]],
    c_prime: int,
    merge_whole_steps: bool = True,
) -> List[List[int]]:
    """Component C1 chunking: chunks never cross step boundaries, capped at c_prime tokens.

    Per next_phase_experiment_plan.md: within a step, chunks have <= c_prime tokens;
    consecutive short steps are merged whole only when their combined length <= c_prime.
    """
    chunks: List[List[int]] = []
    cur_merged: List[int] = []
    for step_tokens in step_token_lists:
        if not step_tokens:
            continue
        if not merge_whole_steps or len(step_tokens) > c_prime:
            if cur_merged:
                chunks.append(cur_merged)
                cur_merged = []
            for i in range(0, len(step_tokens), c_prime):
                chunks.append(step_tokens[i : i + c_prime])
        else:
            if cur_merged and len(cur_merged) + len(step_tokens) <= c_prime:
                cur_merged = cur_merged + step_tokens
            else:
                if cur_merged:
                    chunks.append(cur_merged)
                cur_merged = list(step_tokens)
    if cur_merged:
        chunks.append(cur_merged)
    return chunks


def build_chunk_indices(
    step_spans: List[Tuple[int, int]],
    total_tokens: int,
    strategy: str = "fixed",
    chunk_size: int = 5,
) -> List[Tuple[int, int]]:
    """
    Returns a list of (start_idx, end_idx) token spans for each chunk.
    
    strategy:
      - 'fixed': chunks of size chunk_size, completely agnostic to step boundaries.
      - 'step_aligned': chunks constrained within each (start, end) step span, capped at chunk_size.
    """
    if strategy == "fixed":
        spans = []
        for i in range(0, total_tokens, chunk_size):
            spans.append((i, min(i + chunk_size, total_tokens)))
        return spans
    elif strategy == "step_aligned":
        spans = []
        for s_start, s_end in step_spans:
            step_len = s_end - s_start
            if step_len <= 0:
                continue
            for i in range(s_start, s_end, chunk_size):
                spans.append((i, min(i + chunk_size, s_end)))
        return spans
    else:
        raise ValueError(f"Unknown chunking strategy: {strategy!r}")
