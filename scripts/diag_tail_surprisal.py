"""CPU-only diagnostic script for inspecting tail_surprisal chunking on cached GSM8K-Aug & GSM8K-Aug-NL."""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from collections import Counter
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

from dlm.data.surprisal_chunking import (
    SurprisalChunkStore,
    compute_atomic_cut_mask,
    segment_by_tail_surprisal,
    surprisal_cache_filename,
)

_NUM_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")
_UNSIGNED_NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
_EXPR_OP_RE = re.compile(r"[+\-*/]")


def _step_bounds(total_len: int, step_end_cuts: Set[int]) -> List[Tuple[int, int]]:
    if total_len <= 0:
        return []
    cuts = sorted(c for c in step_end_cuts if 0 < c < total_len)
    bounds = [0] + cuts + [total_len]
    return [(a, b) for a, b in zip(bounds[:-1], bounds[1:]) if a < b]


def _decode_pieces(c_ids: Sequence[int], tokenizer) -> List[str]:
    return [tokenizer.decode([int(tid)], skip_special_tokens=False) for tid in c_ids]


def _is_single_number_aug_step(step_text: str) -> bool:
    lhs = step_text.split("=")[0] if "=" in step_text else step_text
    return len(_UNSIGNED_NUM_RE.findall(lhs)) <= 1


def _is_single_number_nl_step(step_text: str) -> bool:
    return len(_UNSIGNED_NUM_RE.findall(step_text)) <= 1


def _aug_expr_token_len(step_pieces: Sequence[str]) -> int:
    for idx, pc in enumerate(step_pieces):
        if "=" in pc:
            return idx + 1
    return len(step_pieces)


def classify_aug_tail_boundary(setup_text: str, tail_text: str) -> str:
    """Classify a split (>=2 chunks) GSM8K-Aug step tail boundary into exhaustive buckets.

    Buckets:
      - `clean_after_eq`: tail has no `=`, setup ends with `=` (isolates `val>>`)
      - `clean_at_eq`: tail starts with `=` and has no operators/operands before `=` (isolates `=val>>`)
      - `before_eq_with_op`: tail contains `=` preceded by arithmetic operator(s) (`+`, `-`, `*`, `/`)
      - `before_eq_operand_only`: tail contains `=` preceded by non-empty operand/digits without operators
      - `other`: `=` is not at/after boundary in standard form (e.g., missing `=` or `=` inside setup with trailing content)
    """
    tail_s = tail_text.lstrip()
    setup_s = setup_text.rstrip()
    if "=" not in tail_s:
        if setup_s.endswith("="):
            return "clean_after_eq"
        return "other"
    before_eq, _ = tail_s.split("=", 1)
    if before_eq.strip() == "":
        return "clean_at_eq"
    if _EXPR_OP_RE.search(before_eq):
        return "before_eq_with_op"
    return "before_eq_operand_only"


def locate_nl_target_number_tokens(
    step_pieces: Sequence[str],
) -> Optional[Dict[str, object]]:
    """Locate the computed numeric value in an NL step and map it to relative token indices [t_lo, t_hi).

    Uses the first number after the last `=` when `=` is followed by a number;
    otherwise falls back to the last numeric match in the step.
    """
    joined = "".join(step_pieces)
    eq_pos = joined.rfind("=")
    has_eq = eq_pos >= 0
    match = None
    source = "none"
    if has_eq:
        after_eq = joined[eq_pos + 1 :]
        m = _NUM_RE.search(after_eq)
        if m is not None:
            char_s = eq_pos + 1 + m.start()
            char_e = eq_pos + 1 + m.end()
            match = (char_s, char_e, m.group(0))
            source = "after_eq"
    if match is None:
        matches = list(_NUM_RE.finditer(joined))
        if matches:
            m = matches[-1]
            match = (m.start(), m.end(), m.group(0))
            source = "last_num"
    if match is None:
        return None

    char_s, char_e, num_str = match
    tok_idxs: List[int] = []
    cur = 0
    for idx, pc in enumerate(step_pieces):
        nxt = cur + len(pc)
        if cur < char_e and nxt > char_s:
            tok_idxs.append(idx)
        cur = nxt
    if not tok_idxs:
        return None
    return {
        "num_str": num_str,
        "source": source,
        "has_eq": has_eq,
        "t_lo": min(tok_idxs),
        "t_hi": max(tok_idxs) + 1,
        "trailing_tokens": len(step_pieces) - (max(tok_idxs) + 1),
    }


def _pack_setup_left_to_right(
    nlls: Sequence[float],
    valid_cuts: Set[int],
    start: int,
    end: int,
    tau_setup: float,
    r_min: int,
    r_setup_max: int,
    track_reasons: Optional[Counter] = None,
) -> List[Tuple[int, int]]:
    spans: List[Tuple[int, int]] = []
    cur = start
    while cur < end:
        rem = end - cur
        if rem < 2 * r_min and rem <= r_setup_max:
            spans.append((cur, end))
            if track_reasons is not None:
                track_reasons["end_rem"] += 1
            break
        cum = 0.0
        last_valid: Optional[int] = None
        chosen: Optional[int] = None
        reason = "fallback_valid"
        limit = min(end, cur + r_setup_max)
        for t in range(cur, limit):
            cum += float(nlls[t])
            cp = t + 1
            if cp == end:
                if rem <= r_setup_max:
                    chosen = end
                    reason = "end_fit"
                    break
                continue
            if cp - cur >= r_min and cp in valid_cuts:
                if end - cp >= r_min or rem > r_setup_max:
                    last_valid = cp
                    if cum >= tau_setup:
                        chosen = cp
                        reason = "tau_setup"
                        break
        if chosen is None:
            if last_valid is not None:
                chosen = last_valid
                reason = "r_setup_max"
            else:
                chosen = limit
                reason = "hard_limit"
        if track_reasons is not None:
            track_reasons[reason] += 1
        spans.append((cur, chosen))
        cur = chosen
    return spans


def segment_step_peak_anchored_tail(
    nlls: Sequence[float],
    token_pieces: Sequence[str],
    valid_cuts: Set[int],
    a: int,
    b: int,
    tau_tail: float,
    tau_setup: float,
    r_min: int = 2,
    r_tail_max: int = 6,
    r_setup_max: int = 12,
    trim_short_stopwords: bool = False,
    stop_nll_max: float = 1.5,
) -> List[Tuple[int, int]]:
    """Peak-anchored tail segmentation that anchors on the last numeric/high-NLL token.

    Trailing non-numeric low-surprisal tokens after the anchor are excluded from triggering
    `tau_tail` early, and are either kept in the tail (if `b - tail_cut <= r_tail_max` and
    not strictly trimmed) or split into a trailing chunk respecting `r_setup_max`.
    """
    L = b - a
    if L <= 0:
        return []
    if L < 2 * r_min and L <= r_setup_max:
        return [(a, b)]

    # 1. Locate last numeric token in [a, b); fallback to last high-NLL / argmax token near end.
    anchor: Optional[int] = None
    for t in range(b - 1, a - 1, -1):
        if any(ch.isdigit() for ch in token_pieces[t]):
            anchor = t
            break
    if anchor is None:
        win_lo = max(a, b - r_tail_max)
        for t in range(b - 1, win_lo - 1, -1):
            if float(nlls[t]) >= 1.0:
                anchor = t
                break
        if anchor is None:
            anchor = max(range(win_lo, b), key=lambda idx: float(nlls[idx]))

    p_lo = anchor
    p_hi = anchor + 1
    while p_lo > a and p_lo not in valid_cuts:
        p_lo -= 1
    while p_hi < b and p_hi not in valid_cuts:
        p_hi += 1

    # 2. Decide whether trailing [p_hi, b) must be trimmed into a post-tail chunk.
    post_cut = b
    if b - p_lo > r_tail_max and b - p_hi >= r_min:
        for c in range(p_hi, b - r_min + 1):
            if c in valid_cuts:
                post_cut = c
                break
    elif trim_short_stopwords and b - p_hi >= r_min and p_hi in valid_cuts and p_hi - a >= 2 * r_min:
        if max(float(nlls[t]) for t in range(p_hi, b)) <= stop_nll_max:
            post_cut = p_hi

    # 3. Isolate tail [tail_cut, post_cut) anchored so p_lo lies inside the tail when feasible.
    L_eff = post_cut - a
    tail_cut: Optional[int] = None
    if L_eff >= 2 * r_min:
        lo_tail = max(a + r_min, post_cut - r_tail_max)
        hi_tail = min(p_lo, post_cut - r_min)
        if lo_tail <= hi_tail:
            # Accumulate anchor NLLs only (ignoring trailing stopwords after p_hi).
            tail_cum = sum(float(nlls[k]) for k in range(hi_tail + 1, min(p_hi, post_cut)))
            best_valid: Optional[int] = None
            for idx in range(hi_tail, lo_tail - 1, -1):
                tail_cum += float(nlls[idx])
                if idx in valid_cuts:
                    best_valid = idx
                    if tail_cum >= tau_tail:
                        tail_cut = idx
                        break
            if tail_cut is None and best_valid is not None and L_eff > r_setup_max:
                tail_cut = best_valid
        else:
            # Anchor itself is earlier than r_tail_max from post_cut; standard backward fallback.
            best_valid = None
            tail_cum = 0.0
            for idx in range(post_cut - 1, lo_tail - 1, -1):
                tail_cum += float(nlls[idx])
                if idx <= post_cut - r_min and idx in valid_cuts:
                    best_valid = idx
                    if tail_cum >= tau_tail:
                        tail_cut = idx
                        break
            if tail_cut is None and best_valid is not None and L_eff > r_setup_max:
                tail_cut = best_valid

    setup_end = tail_cut if tail_cut is not None else post_cut
    spans = _pack_setup_left_to_right(
        nlls, valid_cuts, a, setup_end, tau_setup=tau_setup, r_min=r_min, r_setup_max=r_setup_max
    )
    if tail_cut is not None:
        spans.append((tail_cut, post_cut))
    if post_cut < b:
        spans.extend(
            _pack_setup_left_to_right(
                nlls, valid_cuts, post_cut, b, tau_setup=1e6, r_min=r_min, r_setup_max=r_setup_max
            )
        )
    return spans


def segment_by_peak_anchored_tail(
    nlls: Sequence[float],
    token_pieces: Sequence[str],
    tau_tail: float,
    tau_setup: float,
    r_min: int = 2,
    r_tail_max: int = 6,
    r_setup_max: int = 12,
    step_end_cuts: Optional[Set[int]] = None,
    valid_cuts: Optional[Set[int]] = None,
    trim_short_stopwords: bool = False,
    stop_nll_max: float = 1.5,
) -> List[Tuple[int, int]]:
    T = len(nlls)
    if T == 0:
        return []
    if valid_cuts is None:
        valid_cuts = compute_atomic_cut_mask(list(range(T)), token_pieces=token_pieces)
    spans: List[Tuple[int, int]] = []
    for a, b in _step_bounds(T, step_end_cuts or set()):
        spans.extend(
            segment_step_peak_anchored_tail(
                nlls,
                token_pieces,
                valid_cuts,
                a,
                b,
                tau_tail=tau_tail,
                tau_setup=tau_setup,
                r_min=r_min,
                r_tail_max=r_tail_max,
                r_setup_max=r_setup_max,
                trim_short_stopwords=trim_short_stopwords,
                stop_nll_max=stop_nll_max,
            )
        )
    return spans


def _hist_dict(lengths: Sequence[int], max_bin: int = 12) -> Dict[str, int]:
    c = Counter(lengths)
    return {str(k): int(c.get(k, 0)) for k in range(1, max_bin + 1)}


def _safe_rate(num: int, den: int) -> float:
    return float(num / den) if den > 0 else 0.0


def audit_gsm8k_aug(
    store: SurprisalChunkStore,
    tokenizer,
    tau_tail: float,
    tau_setup: float,
    r_min: int = 2,
    r_tail_max: int = 6,
    r_setup_max: int = 12,
    collect_examples: bool = False,
) -> Dict[str, object]:
    """Run Part 1 GSM8K-Aug boundary & `=`-alignment audit on one split."""
    n_ex = len(store)
    n_steps = 0
    n_chunks = 0
    crossings = 0

    step_chunk_counts = Counter()
    setup_lens: List[int] = []
    tail_lens: List[int] = []
    single_lens: List[int] = []
    all_lens: List[int] = []

    boundary_counts = Counter()
    n_split_steps = 0
    n_l_le4_steps = 0
    n_l_le4_split = 0
    n_single_num_steps = 0
    n_single_num_split = 0

    example_records: Dict[str, List[Dict[str, object]]] = {
        "first_3": [],
        "before_eq": [],
        "single_num": [],
    }

    for i in range(n_ex):
        c_ids, nlls, sc = store.get_entry_by_index(i)
        if not c_ids:
            continue
        vc = store.get_atomic_cuts_by_index(i, c_ids, tokenizer)
        pieces = _decode_pieces(c_ids, tokenizer)
        spans = segment_by_tail_surprisal(
            nlls,
            tau_tail=tau_tail,
            tau_setup=tau_setup,
            r_min=r_min,
            r_tail_max=r_tail_max,
            r_setup_max=r_setup_max,
            step_end_cuts=sc,
            valid_cuts=vc,
        )
        n_chunks += len(spans)
        for a, b in spans:
            all_lens.append(b - a)
            if any(a < c < b for c in sc):
                crossings += 1

        step_bounds = _step_bounds(len(c_ids), sc)
        ex_steps_meta: List[Dict[str, object]] = []
        ex_has_before_eq = False
        ex_has_single_num = False

        for sa, sb in step_bounds:
            n_steps += 1
            step_spans = [(a, b) for (a, b) in spans if sa <= a and b <= sb]
            k = len(step_spans)
            step_chunk_counts["1" if k == 1 else ("2" if k == 2 else ">=3")] += 1
            step_chunk_counts[f"exact_{k}"] += 1

            step_len = sb - sa
            step_txt = tokenizer.decode(c_ids[sa:sb], skip_special_tokens=True)
            is_single_num = _is_single_number_aug_step(step_txt)
            if step_len <= 4:
                n_l_le4_steps += 1
                if k >= 2:
                    n_l_le4_split += 1
            if is_single_num:
                n_single_num_steps += 1
                ex_has_single_num = True
                if k >= 2:
                    n_single_num_split += 1

            bcat = "single_chunk"
            if k == 1:
                single_lens.append(step_spans[0][1] - step_spans[0][0])
            else:
                n_split_steps += 1
                for a, b in step_spans[:-1]:
                    setup_lens.append(b - a)
                ta, tb = step_spans[-1]
                tail_lens.append(tb - ta)
                setup_txt = tokenizer.decode(c_ids[sa:ta], skip_special_tokens=True)
                tail_txt = tokenizer.decode(c_ids[ta:tb], skip_special_tokens=True)
                bcat = classify_aug_tail_boundary(setup_txt, tail_txt)
                boundary_counts[bcat] += 1
                if bcat in ("before_eq_with_op", "before_eq_operand_only"):
                    ex_has_before_eq = True

            if collect_examples:
                ex_steps_meta.append(
                    {
                        "step_text": step_txt,
                        "step_len": step_len,
                        "is_single_num": is_single_num,
                        "boundary_class": bcat,
                        "chunks": [
                            {
                                "text": tokenizer.decode(c_ids[a:b], skip_special_tokens=True),
                                "len": b - a,
                                "tokens": [[pieces[t], round(float(nlls[t]), 4)] for t in range(a, b)],
                            }
                            for a, b in step_spans
                        ],
                    }
                )

        if collect_examples:
            rec = {"example_idx": i, "n_chunks": len(spans), "steps": ex_steps_meta}
            if len(example_records["first_3"]) < 3:
                example_records["first_3"].append(rec)
            elif ex_has_before_eq and len(example_records["before_eq"]) < 2:
                example_records["before_eq"].append(rec)
            elif ex_has_single_num and len(example_records["single_num"]) < 2:
                example_records["single_num"].append(rec)

    clean_tot = boundary_counts["clean_after_eq"] + boundary_counts["clean_at_eq"]
    before_tot = boundary_counts["before_eq_with_op"] + boundary_counts["before_eq_operand_only"]

    out: Dict[str, object] = {
        "n_examples": n_ex,
        "n_steps": n_steps,
        "n_chunks": n_chunks,
        "mean_num_latents": n_chunks / max(1, n_ex),
        "mean_steps_per_example": n_steps / max(1, n_ex),
        "step_crossing_rate": _safe_rate(crossings, n_chunks),
        "step_chunk_count_breakdown": {
            "count_1": int(step_chunk_counts["1"]),
            "count_2": int(step_chunk_counts["2"]),
            "count_ge3": int(step_chunk_counts[">=3"]),
            "frac_1": _safe_rate(step_chunk_counts["1"], n_steps),
            "frac_2": _safe_rate(step_chunk_counts["2"], n_steps),
            "frac_ge3": _safe_rate(step_chunk_counts[">=3"], n_steps),
        },
        "chunk_length_histograms": {
            "setup_of_split": _hist_dict(setup_lens, r_setup_max),
            "tail_of_split": _hist_dict(tail_lens, r_setup_max),
            "single_chunk_step": _hist_dict(single_lens, r_setup_max),
            "all_chunks": _hist_dict(all_lens, r_setup_max),
            "mean_len_setup": sum(setup_lens) / max(1, len(setup_lens)),
            "mean_len_tail": sum(tail_lens) / max(1, len(tail_lens)),
            "mean_len_single": sum(single_lens) / max(1, len(single_lens)),
        },
        "tail_boundary_alignment": {
            "n_split_steps": n_split_steps,
            "clean_at_or_after_eq": int(clean_tot),
            "clean_after_eq_val_only": int(boundary_counts["clean_after_eq"]),
            "clean_at_eq_eq_val": int(boundary_counts["clean_at_eq"]),
            "before_eq_total": int(before_tot),
            "before_eq_with_op": int(boundary_counts["before_eq_with_op"]),
            "before_eq_operand_only": int(boundary_counts["before_eq_operand_only"]),
            "other": int(boundary_counts["other"]),
            "frac_of_split_clean_eq": _safe_rate(clean_tot, n_split_steps),
            "frac_of_split_clean_after_eq": _safe_rate(boundary_counts["clean_after_eq"], n_split_steps),
            "frac_of_split_clean_at_eq": _safe_rate(boundary_counts["clean_at_eq"], n_split_steps),
            "frac_of_split_before_eq_total": _safe_rate(before_tot, n_split_steps),
            "frac_of_split_before_eq_with_op": _safe_rate(boundary_counts["before_eq_with_op"], n_split_steps),
            "frac_of_split_before_eq_operand_only": _safe_rate(boundary_counts["before_eq_operand_only"], n_split_steps),
            "frac_of_split_other": _safe_rate(boundary_counts["other"], n_split_steps),
            "frac_of_all_steps_clean_eq": _safe_rate(clean_tot, n_steps),
            "frac_of_all_steps_before_eq": _safe_rate(before_tot, n_steps),
        },
        "short_and_single_number_steps": {
            "l_le4_steps": n_l_le4_steps,
            "l_le4_split_into_2plus": n_l_le4_split,
            "l_le4_split_rate": _safe_rate(n_l_le4_split, n_l_le4_steps),
            "single_num_lhs_steps": n_single_num_steps,
            "single_num_lhs_split_into_2plus": n_single_num_split,
            "single_num_lhs_split_rate": _safe_rate(n_single_num_split, n_single_num_steps),
            "single_num_lhs_kept_1_rate": _safe_rate(n_single_num_steps - n_single_num_split, n_single_num_steps),
        },
    }
    if collect_examples:
        seen = set()
        picked: List[Dict[str, object]] = []
        for bucket in ("first_3", "before_eq", "single_num"):
            for rec in example_records[bucket]:
                if rec["example_idx"] not in seen and len(picked) < 5:
                    seen.add(rec["example_idx"])
                    picked.append(rec)
        out["examples"] = picked
    return out


def audit_gsm8k_nl(
    store: SurprisalChunkStore,
    tokenizer,
    tau_tail: float,
    tau_setup: float,
    r_min: int = 2,
    r_tail_max: int = 6,
    r_setup_max: int = 12,
    raw_steps_per_ex: Optional[Sequence[int]] = None,
    collect_examples: bool = False,
) -> Dict[str, object]:
    """Run Part 2 GSM8K-Aug-NL prose result-capture & `#L` breakdown audit on one split."""
    n_ex = len(store)
    n_steps = 0
    n_chunks = 0
    crossings = 0

    clauses_per_ex: List[int] = []
    step_lens: List[int] = []
    step_chunk_counts = Counter()
    setup_split_reasons = Counter()

    num_outcomes = Counter()
    eq_num_outcomes = Counter()
    no_eq_num_outcomes = Counter()
    stranded_trailing_lens: List[int] = []
    n_no_num_steps = 0

    examples_picked: List[Dict[str, object]] = []

    for i in range(n_ex):
        c_ids, nlls, sc = store.get_entry_by_index(i)
        if not c_ids:
            clauses_per_ex.append(0)
            continue
        vc = store.get_atomic_cuts_by_index(i, c_ids, tokenizer)
        pieces = _decode_pieces(c_ids, tokenizer)
        step_bounds = _step_bounds(len(c_ids), sc)
        clauses_per_ex.append(len(step_bounds))

        spans: List[Tuple[int, int]] = []
        ex_steps_meta: List[Dict[str, object]] = []
        ex_has_stranded = False

        for sa, sb in step_bounds:
            n_steps += 1
            step_len = sb - sa
            step_lens.append(step_len)

            # Reconstruct step spans cleanly (identical to segment_by_tail_surprisal) while recording setup cut reasons.
            local_spans = segment_by_tail_surprisal(
                nlls[sa:sb],
                tau_tail=tau_tail,
                tau_setup=tau_setup,
                r_min=r_min,
                r_tail_max=r_tail_max,
                r_setup_max=r_setup_max,
                step_end_cuts=set(),
                valid_cuts={c - sa for c in vc if sa < c < sb},
            )
            step_spans = [(sa + a, sa + b) for a, b in local_spans]
            spans.extend(step_spans)
            k = len(step_spans)
            step_chunk_counts["1" if k == 1 else ("2" if k == 2 else ">=3")] += 1
            step_chunk_counts[f"exact_{k}"] += 1

            if k >= 2:
                _pack_setup_left_to_right(
                    nlls,
                    vc,
                    sa,
                    step_spans[-1][0],
                    tau_setup=tau_setup,
                    r_min=r_min,
                    r_setup_max=r_setup_max,
                    track_reasons=setup_split_reasons,
                )

            loc = locate_nl_target_number_tokens(pieces[sa:sb])
            outcome = "no_numeric"
            if loc is None:
                n_no_num_steps += 1
            else:
                abs_lo = sa + int(loc["t_lo"])
                abs_hi = sa + int(loc["t_hi"])
                if k == 1:
                    outcome = "single_chunk"
                else:
                    ta, tb = step_spans[-1]
                    if ta <= abs_lo and abs_hi <= tb:
                        outcome = "captured_in_tail"
                    elif abs_hi <= ta:
                        outcome = "stranded_in_setup"
                        ex_has_stranded = True
                        stranded_trailing_lens.append(int(loc["trailing_tokens"]))
                    else:
                        outcome = "boundary_split"
                num_outcomes[outcome] += 1
                if loc["has_eq"]:
                    eq_num_outcomes[outcome] += 1
                else:
                    no_eq_num_outcomes[outcome] += 1

            if collect_examples:
                step_txt = tokenizer.decode(c_ids[sa:sb], skip_special_tokens=True)
                ex_steps_meta.append(
                    {
                        "step_text": step_txt,
                        "step_len": step_len,
                        "target_num": loc["num_str"] if loc else None,
                        "trailing_tokens": loc["trailing_tokens"] if loc else None,
                        "result_outcome": outcome,
                        "chunks": [
                            {
                                "text": tokenizer.decode(c_ids[a:b], skip_special_tokens=True),
                                "len": b - a,
                                "tokens": [[pieces[t], round(float(nlls[t]), 4)] for t in range(a, b)],
                            }
                            for a, b in step_spans
                        ],
                    }
                )

        n_chunks += len(spans)
        for a, b in spans:
            if any(a < c < b for c in sc):
                crossings += 1

        if collect_examples and (i < 3 or (ex_has_stranded and len(examples_picked) < 5)):
            if all(r["example_idx"] != i for r in examples_picked) and len(examples_picked) < 5:
                examples_picked.append({"example_idx": i, "n_chunks": len(spans), "steps": ex_steps_meta})

    n_num_total = sum(num_outcomes.values())
    n_num_split = n_num_total - num_outcomes["single_chunk"]
    n_eq_split = sum(eq_num_outcomes.values()) - eq_num_outcomes["single_chunk"]
    sorted_sl = sorted(step_lens)
    sorted_cl = sorted(clauses_per_ex)

    out: Dict[str, object] = {
        "n_examples": n_ex,
        "n_clauses_steps": n_steps,
        "n_chunks": n_chunks,
        "mean_num_latents": n_chunks / max(1, n_ex),
        "step_crossing_rate": _safe_rate(crossings, n_chunks),
        "prose_result_capture": {
            "n_total_steps": n_steps,
            "n_no_numeric_steps": n_no_num_steps,
            "n_numeric_steps": n_num_total,
            "n_split_numeric_steps": n_num_split,
            "all_numeric_counts": {
                "captured_in_tail": int(num_outcomes["captured_in_tail"]),
                "stranded_in_setup": int(num_outcomes["stranded_in_setup"]),
                "single_chunk": int(num_outcomes["single_chunk"]),
                "boundary_split": int(num_outcomes["boundary_split"]),
            },
            "of_split_numeric_steps": {
                "captured_in_tail_rate": _safe_rate(num_outcomes["captured_in_tail"], n_num_split),
                "stranded_in_setup_rate": _safe_rate(num_outcomes["stranded_in_setup"], n_num_split),
                "boundary_split_rate": _safe_rate(num_outcomes["boundary_split"], n_num_split),
            },
            "of_all_numeric_steps": {
                "captured_in_tail_rate": _safe_rate(num_outcomes["captured_in_tail"], n_num_total),
                "stranded_in_setup_rate": _safe_rate(num_outcomes["stranded_in_setup"], n_num_total),
                "single_chunk_rate": _safe_rate(num_outcomes["single_chunk"], n_num_total),
                "tail_or_single_rate": _safe_rate(
                    num_outcomes["captured_in_tail"] + num_outcomes["single_chunk"], n_num_total
                ),
            },
            "eq_numeric_steps_of_split": {
                "n_split": n_eq_split,
                "captured_in_tail_rate": _safe_rate(eq_num_outcomes["captured_in_tail"], n_eq_split),
                "stranded_in_setup_rate": _safe_rate(eq_num_outcomes["stranded_in_setup"], n_eq_split),
            },
            "non_eq_numeric_steps": dict(no_eq_num_outcomes),
            "stranded_trailing_token_stats": {
                "count": len(stranded_trailing_lens),
                "mean_trailing_tokens": (
                    sum(stranded_trailing_lens) / len(stranded_trailing_lens) if stranded_trailing_lens else 0.0
                ),
                "ge_2_trailing_tokens_rate": _safe_rate(
                    sum(1 for x in stranded_trailing_lens if x >= 2), len(stranded_trailing_lens)
                ),
            },
        },
        "num_latents_breakdown": {
            "mean_clauses_per_example": n_steps / max(1, n_ex),
            "mean_raw_steps_per_example": (
                sum(raw_steps_per_ex) / len(raw_steps_per_ex) if raw_steps_per_ex else None
            ),
            "clauses_per_example_p50": sorted_cl[len(sorted_cl) // 2] if sorted_cl else 0,
            "clauses_per_example_max": sorted_cl[-1] if sorted_cl else 0,
            "mean_chunks_per_clause": n_chunks / max(1, n_steps),
            "clause_split_counts": {
                "count_1": int(step_chunk_counts["1"]),
                "count_2": int(step_chunk_counts["2"]),
                "count_ge3": int(step_chunk_counts[">=3"]),
                "frac_1": _safe_rate(step_chunk_counts["1"], n_steps),
                "frac_2": _safe_rate(step_chunk_counts["2"], n_steps),
                "frac_ge2": _safe_rate(step_chunk_counts["2"] + step_chunk_counts[">=3"], n_steps),
                "frac_ge3": _safe_rate(step_chunk_counts[">=3"], n_steps),
            },
            "clause_token_length_stats": {
                "mean": sum(step_lens) / max(1, len(step_lens)),
                "p50": sorted_sl[len(sorted_sl) // 2] if sorted_sl else 0,
                "p90": sorted_sl[min(len(sorted_sl) - 1, int(0.9 * len(sorted_sl)))] if sorted_sl else 0,
                "max": sorted_sl[-1] if sorted_sl else 0,
                "frac_gt_12_tokens": _safe_rate(sum(1 for x in step_lens if x > 12), len(step_lens)),
                "frac_gt_18_tokens": _safe_rate(sum(1 for x in step_lens if x > 18), len(step_lens)),
            },
            "setup_chunk_termination_reasons": dict(setup_split_reasons),
        },
    }
    if collect_examples:
        out["examples"] = examples_picked
    return out


def _evaluate_regime_on_store(
    store: SurprisalChunkStore,
    tokenizer,
    is_nl: bool,
    segment_fn: Callable,
) -> Dict[str, object]:
    """Compute Part 3 metrics on one dev store for an arbitrary segmenter function."""
    n_ex = len(store)
    n_chunks = 0
    n_steps = 0
    n_single_num = 0
    n_single_num_kept_1 = 0
    n_expr_ge6 = 0
    n_expr_ge6_ge2_setup = 0
    n_num_steps = 0
    n_num_split = 0
    n_result_in_tail = 0
    n_result_single_chunk = 0
    n_clean_eq_split = 0
    n_clean_eq_all = 0

    for i in range(n_ex):
        c_ids, nlls, sc = store.get_entry_by_index(i)
        if not c_ids:
            continue
        vc = store.get_atomic_cuts_by_index(i, c_ids, tokenizer)
        pieces = _decode_pieces(c_ids, tokenizer)
        spans = segment_fn(c_ids, nlls, sc, vc, pieces)
        n_chunks += len(spans)

        for sa, sb in _step_bounds(len(c_ids), sc):
            n_steps += 1
            step_spans = [(a, b) for (a, b) in spans if sa <= a and b <= sb]
            k = len(step_spans)
            step_pieces = pieces[sa:sb]
            step_txt = "".join(step_pieces)

            is_sn = _is_single_number_nl_step(step_txt) if is_nl else _is_single_number_aug_step(step_txt)
            if is_sn:
                n_single_num += 1
                if k == 1:
                    n_single_num_kept_1 += 1

            if is_nl:
                loc = locate_nl_target_number_tokens(step_pieces)
                expr_len = int(loc["t_lo"]) if loc is not None else len(step_pieces)
                if loc is not None:
                    n_num_steps += 1
                    abs_lo = sa + int(loc["t_lo"])
                    abs_hi = sa + int(loc["t_hi"])
                    if k == 1:
                        n_result_single_chunk += 1
                    else:
                        n_num_split += 1
                        ta, tb = step_spans[-1]
                        if ta <= abs_lo and abs_hi <= tb:
                            n_result_in_tail += 1
            else:
                expr_len = _aug_expr_token_len(step_pieces)
                n_num_steps += 1
                if k == 1:
                    n_result_single_chunk += 1
                else:
                    n_num_split += 1
                    ta, tb = step_spans[-1]
                    setup_txt = "".join(pieces[sa:ta])
                    tail_txt = "".join(pieces[ta:tb])
                    bcat = classify_aug_tail_boundary(setup_txt, tail_txt)
                    # Check numeric result isolation (tail ends with numeric result + >>)
                    loc = locate_nl_target_number_tokens(step_pieces)
                    if loc is not None:
                        abs_lo = sa + int(loc["t_lo"])
                        abs_hi = sa + int(loc["t_hi"])
                        if ta <= abs_lo and abs_hi <= tb:
                            n_result_in_tail += 1
                    if bcat in ("clean_after_eq", "clean_at_eq"):
                        n_clean_eq_split += 1
                        n_clean_eq_all += 1

            if expr_len >= 6:
                n_expr_ge6 += 1
                n_setup_chunks = k - 1 if k >= 2 else 1
                if k >= 3 and n_setup_chunks >= 2:
                    n_expr_ge6_ge2_setup += 1

    res = {
        "mean_num_latents": n_chunks / max(1, n_ex),
        "single_num_kept_1_rate": _safe_rate(n_single_num_kept_1, n_single_num),
        "n_single_num": n_single_num,
        "expr_ge6_ge2_setup_rate": _safe_rate(n_expr_ge6_ge2_setup, n_expr_ge6),
        "n_expr_ge6": n_expr_ge6,
        "result_in_tail_of_split_rate": _safe_rate(n_result_in_tail, n_num_split),
        "result_in_tail_or_single_rate": _safe_rate(n_result_in_tail + n_result_single_chunk, n_num_steps),
        "n_num_split": n_num_split,
        "n_num_steps": n_num_steps,
    }
    if not is_nl:
        res["clean_eq_of_split_rate"] = _safe_rate(n_clean_eq_split, n_num_split)
        res["clean_eq_of_all_rate"] = _safe_rate(n_clean_eq_all, n_num_steps)
    return res


def simulate_regime_grid(
    aug_val: SurprisalChunkStore,
    nl_val: SurprisalChunkStore,
    tokenizer,
    baseline_tau_tail: float,
    baseline_tau_setup: float,
) -> Dict[str, object]:
    """Run Part 3 2D (tau_tail, tau_setup) x r_tail_max + peak-anchored simulation on dev splits."""
    grid_configs: List[Dict[str, object]] = []

    # 1. Baseline tail_surprisal across (r_setup_max, r_tail_max, tau_tail, tau_setup)
    aug_grid_params = [
        # (r_setup_max, r_tail_max, tau_tail, tau_setup, tag)
        (12, 6, baseline_tau_tail, baseline_tau_setup, "baseline_r6"),
        (12, 6, 0.001, baseline_tau_setup, "low_tail_r6"),
        (12, 6, 0.05, baseline_tau_setup, "mid_tail_r6"),
        (12, 6, 0.25, 25.0, "balanced_r6"),
        (12, 6, 1.0, 15.0, "high_tail_low_setup_r6"),
        (12, 4, baseline_tau_tail, baseline_tau_setup, "baseline_r4"),
        (12, 4, 0.001, baseline_tau_setup, "low_tail_r4"),
        (12, 4, 0.10, 25.0, "balanced_r4"),
        (12, 4, 0.50, 15.0, "high_tail_low_setup_r4"),
        (12, 3, baseline_tau_tail, baseline_tau_setup, "baseline_r3"),
        (12, 3, 0.001, baseline_tau_setup, "low_tail_r3"),
        (12, 3, 0.05, 25.0, "balanced_r3"),
        (12, 3, 0.50, 15.0, "high_tail_low_setup_r3"),
        # Higher r_setup_max regimes for NL #L ~ 6.5-8.0
        (16, 4, 0.50, baseline_tau_setup, "nl_rsm16_r4"),
        (16, 4, 2.00, baseline_tau_setup, "nl_rsm16_r4_t2"),
        (16, 3, 2.00, baseline_tau_setup, "nl_rsm16_r3_t2"),
        (20, 4, 0.50, baseline_tau_setup, "nl_rsm20_r4"),
        (20, 4, 2.00, baseline_tau_setup, "nl_rsm20_r4_t2"),
        (20, 3, 0.50, baseline_tau_setup, "nl_rsm20_r3"),
    ]

    for rsm, rtm, tt, ts, tag in aug_grid_params:
        def _seg(c_ids, nlls, sc, vc, pcs, _rsm=rsm, _rtm=rtm, _tt=tt, _ts=ts):
            return segment_by_tail_surprisal(
                nlls,
                tau_tail=_tt,
                tau_setup=_ts,
                r_min=2,
                r_tail_max=_rtm,
                r_setup_max=_rsm,
                step_end_cuts=sc,
                valid_cuts=vc,
            )

        aug_m = _evaluate_regime_on_store(aug_val, tokenizer, is_nl=False, segment_fn=_seg)
        nl_m = _evaluate_regime_on_store(nl_val, tokenizer, is_nl=True, segment_fn=_seg)
        grid_configs.append(
            {
                "variant": "tail_surprisal",
                "tag": tag,
                "r_setup_max": rsm,
                "r_tail_max": rtm,
                "tau_tail": tt,
                "tau_setup": ts,
                "aug_dev": aug_m,
                "nl_dev": nl_m,
            }
        )

    # 2. Peak-anchored tail variants (anchor at last numeric/high-NLL token, trim trailing stopwords)
    peak_params = [
        (12, 6, 0.005, baseline_tau_setup, False, "peak_keep_short_rsm12_r6"),
        (12, 4, 0.005, baseline_tau_setup, False, "peak_keep_short_rsm12_r4"),
        (12, 3, 0.005, baseline_tau_setup, False, "peak_keep_short_rsm12_r3"),
        (12, 4, 0.10, 25.0, False, "peak_keep_short_rsm12_r4_bal"),
        (12, 4, 0.005, baseline_tau_setup, True, "peak_trim_stop_rsm12_r4"),
        (16, 4, 0.50, baseline_tau_setup, False, "peak_keep_short_rsm16_r4"),
        (16, 4, 2.00, baseline_tau_setup, False, "peak_keep_short_rsm16_r4_t2"),
        (20, 4, 0.50, baseline_tau_setup, False, "peak_keep_short_rsm20_r4"),
        (20, 4, 0.50, baseline_tau_setup, True, "peak_trim_stop_rsm20_r4"),
    ]

    for rsm, rtm, tt, ts, trim_sw, tag in peak_params:
        def _seg_peak(c_ids, nlls, sc, vc, pcs, _rsm=rsm, _rtm=rtm, _tt=tt, _ts=ts, _trim=trim_sw):
            return segment_by_peak_anchored_tail(
                nlls,
                pcs,
                tau_tail=_tt,
                tau_setup=_ts,
                r_min=2,
                r_tail_max=_rtm,
                r_setup_max=_rsm,
                step_end_cuts=sc,
                valid_cuts=vc,
                trim_short_stopwords=_trim,
            )

        aug_m = _evaluate_regime_on_store(aug_val, tokenizer, is_nl=False, segment_fn=_seg_peak)
        nl_m = _evaluate_regime_on_store(nl_val, tokenizer, is_nl=True, segment_fn=_seg_peak)
        grid_configs.append(
            {
                "variant": "peak_anchored_trim" if trim_sw else "peak_anchored_keep",
                "tag": tag,
                "r_setup_max": rsm,
                "r_tail_max": rtm,
                "tau_tail": tt,
                "tau_setup": ts,
                "aug_dev": aug_m,
                "nl_dev": nl_m,
            }
        )

    # Check theoretical NL floor with r_setup_max=12
    nl_rsm12_min_l = min(
        c["nl_dev"]["mean_num_latents"] for c in grid_configs if c["r_setup_max"] == 12
    )
    return {
        "nl_rsm12_min_achieved_latents": nl_rsm12_min_l,
        "configs": grid_configs,
        "aug_matched_6p3_6p5": [
            c for c in grid_configs if 6.25 <= c["aug_dev"]["mean_num_latents"] <= 6.55
        ],
        "nl_matched_6p5_8p0": [
            c for c in grid_configs if 6.50 <= c["nl_dev"]["mean_num_latents"] <= 8.05
        ],
    }


def format_diagnostic_report(report: Dict[str, object]) -> str:
    lines: List[str] = []
    meta = report["meta"]
    lines.append("=" * 88)
    lines.append("TAIL-SURPRISAL CPU DIAGNOSTIC REPORT")
    lines.append(
        f"tau_tail={meta['tau_tail']} | tau_setup={meta['tau_setup']} | "
        f"r_min={meta['r_min']} | r_tail_max={meta['r_tail_max']} | r_setup_max={meta['r_setup_max']} | "
        f"wall={meta['wall_clock_sec']:.2f}s"
    )
    lines.append("=" * 88)

    # Part 1
    lines.append("\n[1] GSM8K-Aug Boundary & `=`-Alignment Audit")
    for sp in ("validation", "test"):
        d = report["gsm8k_aug"][sp]
        scb = d["step_chunk_count_breakdown"]
        tba = d["tail_boundary_alignment"]
        ssn = d["short_and_single_number_steps"]
        hl = d["chunk_length_histograms"]
        lines.append(
            f"\n-- Aug {sp} (n_ex={d['n_examples']}, n_steps={d['n_steps']}, n_chunks={d['n_chunks']}, "
            f"#L={d['mean_num_latents']:.3f}, step_cross={d['step_crossing_rate']*100:.2f}%) --"
        )
        lines.append(
            f"  Step chunks: 1={scb['count_1']} ({scb['frac_1']*100:.2f}%) | "
            f"2={scb['count_2']} ({scb['frac_2']*100:.2f}%) | "
            f">=3={scb['count_ge3']} ({scb['frac_ge3']*100:.2f}%)"
        )
        lines.append(
            f"  Tail align (of {tba['n_split_steps']} split steps): "
            f"(a) clean@= {tba['clean_at_or_after_eq']} ({tba['frac_of_split_clean_eq']*100:.2f}%: "
            f"val>>={tba['frac_of_split_clean_after_eq']*100:.2f}%, =val>>={tba['frac_of_split_clean_at_eq']*100:.2f}%) | "
            f"(b) before= {tba['before_eq_total']} ({tba['frac_of_split_before_eq_total']*100:.2f}%: "
            f"with_op={tba['frac_of_split_before_eq_with_op']*100:.2f}%, operand_only={tba['frac_of_split_before_eq_operand_only']*100:.2f}%) | "
            f"other={tba['other']} ({tba['frac_of_split_other']*100:.2f}%)"
        )
        lines.append(
            f"  (c) Short L<=4 steps: {ssn['l_le4_split_into_2plus']}/{ssn['l_le4_steps']} split | "
            f"Single-num LHS (<<x=x>>) steps: {ssn['single_num_lhs_split_into_2plus']}/{ssn['single_num_lhs_steps']} "
            f"split ({ssn['single_num_lhs_split_rate']*100:.2f}%), {ssn['single_num_lhs_kept_1_rate']*100:.2f}% kept as 1"
        )
        lines.append(
            f"  Length hist (L=2..12) setup  (mean={hl['mean_len_setup']:.2f}): "
            + " ".join(f"{k}:{hl['setup_of_split'][str(k)]}" for k in range(1, 13))
        )
        lines.append(
            f"  Length hist (L=2..12) tail   (mean={hl['mean_len_tail']:.2f}): "
            + " ".join(f"{k}:{hl['tail_of_split'][str(k)]}" for k in range(1, 13))
        )
        lines.append(
            f"  Length hist (L=2..12) single (mean={hl['mean_len_single']:.2f}): "
            + " ".join(f"{k}:{hl['single_chunk_step'][str(k)]}" for k in range(1, 13))
        )

    lines.append("\n-- 5 Concrete Tokenized Examples (GSM8K-Aug validation) --")
    for ex in report["gsm8k_aug"]["validation"].get("examples", []):
        lines.append(f"  Aug Val Ex {ex['example_idx']} (#L={ex['n_chunks']}):")
        for s in ex["steps"]:
            ch_str = " | ".join(f"{c['text']!r} (L={c['len']}, toks={c['tokens']})" for c in s["chunks"])
            lines.append(f"    [{s['boundary_class']}] {s['step_text']!r} -> {ch_str}")

    # Part 2
    lines.append("\n[2] GSM8K-Aug-NL Prose Result-Capture & #L Audit")
    for sp in ("validation", "test"):
        d = report["gsm8k_nl"][sp]
        prc = d["prose_result_capture"]
        nlb = d["num_latents_breakdown"]
        spl = prc["of_split_numeric_steps"]
        all_n = prc["of_all_numeric_steps"]
        csc = nlb["clause_split_counts"]
        clt = nlb["clause_token_length_stats"]
        lines.append(
            f"\n-- NL {sp} (n_ex={d['n_examples']}, n_clauses={d['n_clauses_steps']}, n_chunks={d['n_chunks']}, "
            f"#L={d['mean_num_latents']:.3f}, step_cross={d['step_crossing_rate']*100:.2f}%) --"
        )
        lines.append(
            f"  Numeric result capture (of {prc['n_split_numeric_steps']} split numeric steps): "
            f"tail={spl['captured_in_tail_rate']*100:.2f}% | "
            f"stranded_in_setup={spl['stranded_in_setup_rate']*100:.2f}% | "
            f"boundary_split={spl['boundary_split_rate']*100:.2f}% "
            f"(no_num_steps={prc['n_no_numeric_steps']})"
        )
        lines.append(
            f"  Numeric result capture (of {prc['n_numeric_steps']} all numeric steps): "
            f"tail={all_n['captured_in_tail_rate']*100:.2f}% | "
            f"stranded_in_setup={all_n['stranded_in_setup_rate']*100:.2f}% | "
            f"single_chunk={all_n['single_chunk_rate']*100:.2f}% | "
            f"tail_or_single={all_n['tail_or_single_rate']*100:.2f}%"
        )
        lines.append(
            f"  Stranded trailing words: n={prc['stranded_trailing_token_stats']['count']}, "
            f"mean_trailing_toks={prc['stranded_trailing_token_stats']['mean_trailing_tokens']:.2f}, "
            f">=2_toks={prc['stranded_trailing_token_stats']['ge_2_trailing_tokens_rate']*100:.2f}%"
        )
        raw_str = (
            f"raw_steps/ex={nlb['mean_raw_steps_per_example']:.3f}, "
            if nlb["mean_raw_steps_per_example"] is not None
            else ""
        )
        lines.append(
            f"  #L breakdown: {raw_str}clauses/ex={nlb['mean_clauses_per_example']:.3f} "
            f"(p50={nlb['clauses_per_example_p50']}, max={nlb['clauses_per_example_max']}) x "
            f"chunks/clause={nlb['mean_chunks_per_clause']:.3f} | "
            f"clause len mean={clt['mean']:.2f} (p50={clt['p50']}, p90={clt['p90']}, max={clt['max']}, "
            f">12={clt['frac_gt_12_tokens']*100:.1f}%, >18={clt['frac_gt_18_tokens']*100:.1f}%)"
        )
        lines.append(
            f"  Clause chunks: 1={csc['frac_1']*100:.2f}% | 2={csc['frac_2']*100:.2f}% | "
            f">=3={csc['frac_ge3']*100:.2f}% (>=2 total: {csc['frac_ge2']*100:.2f}%) | "
            f"setup_reasons={nlb['setup_chunk_termination_reasons']}"
        )

    lines.append("\n-- 5 Concrete Tokenized Examples (GSM8K-Aug-NL validation) --")
    for ex in report["gsm8k_nl"]["validation"].get("examples", []):
        lines.append(f"  NL Val Ex {ex['example_idx']} (#L={ex['n_chunks']}):")
        for s in ex["steps"]:
            ch_str = " | ".join(f"{c['text']!r} (L={c['len']}, toks={c['tokens']})" for c in s["chunks"])
            lines.append(
                f"    [{s['result_outcome']} num={s['target_num']} trail={s['trailing_tokens']}] "
                f"{s['step_text']!r} -> {ch_str}"
            )

    # Part 3
    lines.append("\n[3] 2D (tau_tail, tau_setup) x r_tail_max & Peak-Anchored Regime Simulation (Dev)")
    sim = report["regime_simulation"]
    lines.append(
        f"  Note: With r_setup_max=12 (<EOC> cap), NL dev #L has a floor of {sim['nl_rsm12_min_achieved_latents']:.3f} "
        f"(cannot reach 6.5-8.0 without raising r_setup_max to 16-20)."
    )
    hdr = (
        f"  {'Variant':<19} {'Tag':<28} {'rsm':>3} {'rtm':>3} {'tau_t':>6} {'tau_s':>6} | "
        f"{'Aug#L':>6} {'1num':>6} {'L>=6s2':>6} {'Clean=':>6} | "
        f"{'NL#L':>6} {'1num':>6} {'L>=6s2':>6} {'TailNum':>7}"
    )
    lines.append(hdr)
    lines.append("  " + "-" * (len(hdr) - 2))
    for c in sim["configs"]:
        am = c["aug_dev"]
        nm = c["nl_dev"]
        lines.append(
            f"  {c['variant']:<19} {c['tag']:<28} {c['r_setup_max']:>3} {c['r_tail_max']:>3} "
            f"{c['tau_tail']:>6.3f} {c['tau_setup']:>6.2f} | "
            f"{am['mean_num_latents']:>6.3f} {am['single_num_kept_1_rate']*100:>5.1f}% "
            f"{am['expr_ge6_ge2_setup_rate']*100:>5.1f}% {am.get('clean_eq_of_split_rate', 0.0)*100:>5.1f}% | "
            f"{nm['mean_num_latents']:>6.3f} {nm['single_num_kept_1_rate']*100:>5.1f}% "
            f"{nm['expr_ge6_ge2_setup_rate']*100:>5.1f}% {nm['result_in_tail_of_split_rate']*100:>6.1f}%"
        )
    return "\n".join(lines) + "\n"


def _resolve_raw_steps_counts(is_nl: bool, split: str, nl_dir: Optional[str]) -> Optional[List[int]]:
    try:
        if is_nl:
            from dlm.data.gsm8k_aug import load_gsm8k_nl_splits

            exs = load_gsm8k_nl_splits(local_dir=nl_dir, mode="cot", seed=0)[split]
        else:
            from dlm.data.gsm8k_aug import load_gsm8k_aug_splits

            exs = load_gsm8k_aug_splits(mode="cot", seed=0)[split]
        return [len(ex.steps) for ex in exs]
    except Exception:
        return None


def main():
    p = argparse.ArgumentParser(description="CPU-only diagnostic for cached tail_surprisal splits")
    p.add_argument("--cache-dir", default="outputs/surprisal_cache_tail")
    p.add_argument("--model-name", default="/mnt/beegfs/bulk/mirror/jsz45/colar/models/llms/Llama-3.2-1B-Instruct")
    p.add_argument("--tau-tail", type=float, default=None)
    p.add_argument("--tau-setup", type=float, default=None)
    p.add_argument("--r-min", type=int, default=2)
    p.add_argument("--r-tail-max", type=int, default=6)
    p.add_argument("--r-setup-max", type=int, default=12)
    p.add_argument("--gsm8k-nl-dir", default=None)
    p.add_argument("--out-json", default="outputs/tail_surp_cpu_diag.json")
    p.add_argument("--out-txt", default="outputs/tail_surp_cpu_diag.txt")
    args = p.parse_args()

    t0 = time.perf_counter()
    cache_dir = Path(args.cache_dir)
    cal_p = cache_dir / "calibration_summary.json"
    tau_tail = args.tau_tail
    tau_setup = args.tau_setup
    if cal_p.exists():
        cal = json.loads(cal_p.read_text())
        ts_cfg = cal.get("gsm8k", {}).get("tail_surprisal", {})
        if tau_tail is None:
            tau_tail = float(ts_cfg.get("tau_tail", 0.005))
        if tau_setup is None:
            tau_setup = float(ts_cfg.get("tau_setup", 37.158203125))
    if tau_tail is None:
        tau_tail = 0.005
    if tau_setup is None:
        tau_setup = 37.158203125

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    aug_val = SurprisalChunkStore.load(cache_dir / surprisal_cache_filename("gsm8k", "validation", 160, False))
    aug_test = SurprisalChunkStore.load(cache_dir / surprisal_cache_filename("gsm8k", "test", 160, False))
    nl_val = SurprisalChunkStore.load(cache_dir / surprisal_cache_filename("gsm8k_nl", "validation", 512, True))
    nl_test = SurprisalChunkStore.load(cache_dir / surprisal_cache_filename("gsm8k_nl", "test", 512, True))

    aug_val_res = audit_gsm8k_aug(
        aug_val, tok, tau_tail, tau_setup, args.r_min, args.r_tail_max, args.r_setup_max, collect_examples=True
    )
    aug_test_res = audit_gsm8k_aug(
        aug_test, tok, tau_tail, tau_setup, args.r_min, args.r_tail_max, args.r_setup_max, collect_examples=False
    )

    nl_val_raw = _resolve_raw_steps_counts(True, "validation", args.gsm8k_nl_dir)
    nl_test_raw = _resolve_raw_steps_counts(True, "test", args.gsm8k_nl_dir)
    nl_val_res = audit_gsm8k_nl(
        nl_val,
        tok,
        tau_tail,
        tau_setup,
        args.r_min,
        args.r_tail_max,
        args.r_setup_max,
        raw_steps_per_ex=nl_val_raw,
        collect_examples=True,
    )
    nl_test_res = audit_gsm8k_nl(
        nl_test,
        tok,
        tau_tail,
        tau_setup,
        args.r_min,
        args.r_tail_max,
        args.r_setup_max,
        raw_steps_per_ex=nl_test_raw,
        collect_examples=False,
    )

    sim_res = simulate_regime_grid(aug_val, nl_val, tok, tau_tail, tau_setup)

    report = {
        "meta": {
            "cache_dir": str(cache_dir),
            "model_name": args.model_name,
            "tau_tail": tau_tail,
            "tau_setup": tau_setup,
            "r_min": args.r_min,
            "r_tail_max": args.r_tail_max,
            "r_setup_max": args.r_setup_max,
            "wall_clock_sec": time.perf_counter() - t0,
        },
        "gsm8k_aug": {"validation": aug_val_res, "test": aug_test_res},
        "gsm8k_nl": {"validation": nl_val_res, "test": nl_test_res},
        "regime_simulation": sim_res,
    }

    txt = format_diagnostic_report(report)
    out_json = Path(args.out_json)
    out_txt = Path(args.out_txt)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2))
    out_txt.write_text(txt)
    print(txt, flush=True)


if __name__ == "__main__":
    main()
