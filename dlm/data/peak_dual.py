"""Track 3 (Wave 2): Peak-Anchored Atom Router for Quantized {4, 12/16} Modes.

Note: ``clause_delimited=False`` uses numeric peak-anchoring without equation-template tags.
``clause_delimited=True`` (``nl_clause_pd``) explicitly splits on universal punctuation plus
the ``'='`` equation delimiter heuristic and must be disclosed as such (not "template-free").
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Set, Tuple

from dlm.data.surprisal_chunking import SurprisalChunkStore, compute_atomic_cut_mask, spans_to_chunks

MODE_COMMIT = 0  # Fixed R=4 (or R=6 in clause_delimited) slot decoder
MODE_SETUP = 1   # Fixed R=12/16/20 slot decoder
_CLAUSE_HARD_DELIMS = frozenset(".;\n")
_CLAUSE_COMMA = ","
_CLAUSE_EQ = "="


def _step_bounds(total_len: int, step_end_cuts: Set[int]) -> List[Tuple[int, int]]:
    if total_len <= 0:
        return []
    cuts = sorted(c for c in step_end_cuts if 0 < c < total_len)
    bounds = [0] + cuts + [total_len]
    return [(a, b) for a, b in zip(bounds[:-1], bounds[1:]) if a < b]


def _clause_bounds_for_step(
    token_pieces: Sequence[str],
    valid_cuts: Set[int],
    a: int,
    b: int,
    r_min: int = 2,
    min_comma: int = 12,
) -> List[Tuple[int, int, bool]]:
    """Split step [a, b) at universal punctuation/clause boundaries (., ;, =, newline).

    All cuts are snapped to `valid_cuts` (atomic word/number preservation).
    Returns `(ca, cb, ends_at_eq)` tuples covering `[a, b)` with zero step crossing.
    """
    if b - a <= 0:
        return []
    cuts: List[Tuple[int, bool]] = []
    last = a
    for c in range(a + 1, b):
        if c not in valid_cuts:
            continue
        left_pc = token_pieces[c - 1]
        is_hard = any(ch in _CLAUSE_HARD_DELIMS for ch in left_pc)
        is_comma = _CLAUSE_COMMA in left_pc
        is_eq = _CLAUSE_EQ in left_pc
        if not (is_hard or is_comma or is_eq):
            continue
        mp = min_comma if (is_comma and not is_hard and not is_eq) else r_min
        if (c - last) >= mp and (b - c) >= mp:
            cuts.append((c, is_eq))
            last = c
    pts = [(a, False)] + cuts + [(b, False)]
    return [(x, y, next_is_eq) for (x, _), (y, next_is_eq) in zip(pts[:-1], pts[1:]) if x < y]


def _pack_setup_left_to_right(
    nlls: Sequence[float],
    valid_cuts: Set[int],
    start: int,
    end: int,
    tau_setup: float,
    r_min: int,
    r_setup_max: int,
) -> List[Tuple[int, int]]:
    spans: List[Tuple[int, int]] = []
    cur = start
    while cur < end:
        rem = end - cur
        if rem < 2 * r_min and rem <= r_setup_max:
            spans.append((cur, end))
            break
        cum = 0.0
        last_valid: Optional[int] = None
        chosen: Optional[int] = None
        limit = min(end, cur + r_setup_max)
        for t in range(cur, limit):
            cum += float(nlls[t])
            cp = t + 1
            if cp == end:
                if rem <= r_setup_max:
                    chosen = end
                    break
                continue
            if cp - cur >= r_min and cp in valid_cuts:
                if end - cp >= r_min or rem > r_setup_max:
                    last_valid = cp
                    if cum >= tau_setup:
                        chosen = cp
                        break
        if chosen is None:
            chosen = last_valid if last_valid is not None else limit
        spans.append((cur, chosen))
        cur = chosen
    return spans


def segment_step_peak_dual(
    nlls: Sequence[float],
    token_pieces: Sequence[str],
    valid_cuts: Set[int],
    a: int,
    b: int,
    tau_tail: float,
    tau_setup: float,
    r_min: int = 2,
    r_commit_max: int = 4,
    r_setup_max: int = 12,
) -> List[Tuple[int, int]]:
    """Template-free peak-anchored atom segmentation for one clause/step [a, b).

    Anchors the compact commit span (<= r_commit_max) on the last numeric or high-surprisal
    predicate atom in [a, b), snapped to atomic word/number boundaries, excluding trailing
    low-surprisal stopwords from triggering tau_tail prematurely.
    """
    L = b - a
    if L <= 0:
        return []
    if L <= r_commit_max:
        return [(a, b)]
    if L < 2 * r_min and L <= r_setup_max:
        return [(a, b)]

    # 1. Locate last numeric token in [a, b); fallback to last high-NLL / argmax atom near end.
    anchor: Optional[int] = None
    for t in range(b - 1, a - 1, -1):
        if any(ch.isdigit() for ch in token_pieces[t]):
            anchor = t
            break
    if anchor is None:
        win_lo = max(a, b - r_commit_max)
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

    # 2. Trim trailing low-surprisal stopwords only when needed to keep atom + tail <= r_commit_max.
    post_cut = b
    if b - p_lo > r_commit_max and b - p_hi >= r_min:
        for c in range(p_hi, b - r_min + 1):
            if c in valid_cuts:
                post_cut = c
                break

    # 3. Isolate commit span [tail_cut, post_cut) anchored on [p_lo, p_hi).
    L_eff = post_cut - a
    tail_cut: Optional[int] = None
    if L_eff >= 2 * r_min and (p_hi - p_lo) <= r_commit_max:
        lo_tail = max(a + r_min, post_cut - r_commit_max)
        hi_tail = min(p_lo, post_cut - r_min)
        if lo_tail <= hi_tail:
            # Exclude trailing stopwords after p_hi from triggering tau_tail early.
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


def segment_by_peak_dual(
    nlls: Sequence[float],
    token_pieces: Sequence[str],
    tau_tail: float,
    tau_setup: float,
    r_min: int = 2,
    r_commit_max: int = 4,
    r_setup_max: int = 12,
    step_end_cuts: Optional[Set[int]] = None,
    valid_cuts: Optional[Set[int]] = None,
    clause_delimited: bool = False,
    clause_min_comma: int = 12,
) -> Tuple[List[Tuple[int, int]], List[int]]:
    """Segment an entire CoT sequence and assign quantized decoder mode {0: commit(4/6), 1: setup(12/16/20)}."""
    T = len(nlls)
    if T == 0:
        return [], []
    if valid_cuts is None:
        valid_cuts = compute_atomic_cut_mask(list(range(T)), token_pieces=token_pieces)

    spans: List[Tuple[int, int]] = []
    for a, b in _step_bounds(T, step_end_cuts or set()):
        if not clause_delimited:
            spans.extend(
                segment_step_peak_dual(
                    nlls,
                    token_pieces,
                    valid_cuts,
                    a,
                    b,
                    tau_tail=tau_tail,
                    tau_setup=tau_setup,
                    r_min=r_min,
                    r_commit_max=r_commit_max,
                    r_setup_max=r_setup_max,
                )
            )
            continue

        for ca, cb, ends_at_eq in _clause_bounds_for_step(
            token_pieces, valid_cuts, a, b, r_min=r_min, min_comma=clause_min_comma
        ):
            if ends_at_eq and (cb - ca) <= r_setup_max:
                spans.append((ca, cb))
            elif ends_at_eq:
                spans.extend(
                    _pack_setup_left_to_right(
                        nlls, valid_cuts, ca, cb, tau_setup=tau_setup, r_min=r_min, r_setup_max=r_setup_max
                    )
                )
            else:
                spans.extend(
                    segment_step_peak_dual(
                        nlls,
                        token_pieces,
                        valid_cuts,
                        ca,
                        cb,
                        tau_tail=tau_tail,
                        tau_setup=tau_setup,
                        r_min=r_min,
                        r_commit_max=r_commit_max,
                        r_setup_max=r_setup_max,
                    )
                )
    modes = [MODE_COMMIT if (e - s) <= r_commit_max else MODE_SETUP for (s, e) in spans]
    return spans, modes


def calibrate_peak_dual_taus(
    entries: Sequence[Tuple[Sequence[int], Sequence[float], Set[int]]],
    tokenizer,
    target_mean_chunks: float = 6.4,
    r_min: int = 2,
    r_commit_max: int = 4,
    r_setup_max: int = 12,
    clause_delimited: bool = False,
    clause_min_comma: int = 12,
) -> Tuple[float, float, float]:
    """Calibrate `(tau_tail, tau_setup)` on a dev split to match `target_mean_chunks`."""
    n = max(1, len(entries))
    tok_cache: Dict[int, str] = {}
    precomputed: List[Tuple[Sequence[float], List[str], Set[int], Set[int]]] = []
    for c_ids, nlls, sc in entries:
        pieces: List[str] = []
        for tid in c_ids:
            ti = int(tid)
            pc = tok_cache.get(ti)
            if pc is None:
                pc = tokenizer.decode([ti], skip_special_tokens=False)
                tok_cache[ti] = pc
            pieces.append(pc)
        vc = compute_atomic_cut_mask(c_ids, token_pieces=pieces)
        precomputed.append((nlls, pieces, sc, vc))

    def _mean_chunks(t_tail: float, t_setup: float) -> float:
        tot = 0
        for nlls, pieces, sc, vc in precomputed:
            sp, _ = segment_by_peak_dual(
                nlls,
                pieces,
                tau_tail=t_tail,
                tau_setup=t_setup,
                r_min=r_min,
                r_commit_max=r_commit_max,
                r_setup_max=r_setup_max,
                step_end_cuts=sc,
                valid_cuts=vc,
                clause_delimited=clause_delimited,
                clause_min_comma=clause_min_comma,
            )
            tot += len(sp)
        return tot / n

    # Phase 1: Binary search tau_tail against baseline tau_setup=37.16 (or 1e6 if unreachable).
    base_setup = 37.158203125
    target_p1 = target_mean_chunks - 0.05
    lo_t, hi_t = 0.001, 5.0
    m_lo = _mean_chunks(lo_t, base_setup)
    m_hi = _mean_chunks(hi_t, base_setup)
    if m_lo <= target_p1:
        best_tt = lo_t
    elif m_hi >= target_p1:
        best_tt = hi_t
    else:
        best_tt = 0.5 * (lo_t + hi_t)
        best_m = _mean_chunks(best_tt, base_setup)
        for _ in range(36):
            mid = 0.5 * (lo_t + hi_t)
            m_mid = _mean_chunks(mid, base_setup)
            if abs(m_mid - target_p1) < abs(best_m - target_p1):
                best_tt, best_m = mid, m_mid
            if m_mid > target_p1:
                lo_t = mid
            else:
                hi_t = mid

    # Phase 2: Fine-tune tau_setup so dev #L hits target_mean_chunks accurately.
    lo_s, hi_s = 2.0, 100.0
    m_s_lo = _mean_chunks(best_tt, lo_s)
    m_s_hi = _mean_chunks(best_tt, hi_s)
    if m_s_lo <= target_mean_chunks:
        best_ts = lo_s
    elif m_s_hi >= target_mean_chunks:
        best_ts = hi_s
    else:
        best_ts = 0.5 * (lo_s + hi_s)
        best_m = _mean_chunks(best_tt, best_ts)
        for _ in range(36):
            mid = 0.5 * (lo_s + hi_s)
            m_mid = _mean_chunks(best_tt, mid)
            if abs(m_mid - target_mean_chunks) < abs(best_m - target_mean_chunks):
                best_ts, best_m = mid, m_mid
            if m_mid > target_mean_chunks:
                lo_s = mid
            else:
                hi_s = mid

    return best_tt, best_ts, _mean_chunks(best_tt, best_ts)


class PeakDualChunkStore:
    """Wrapper over SurprisalChunkStore performing template-free peak_dual chunk+mode routing."""

    def __init__(self, base_store: SurprisalChunkStore):
        self.base = base_store
        self._pieces_cache: Dict[int, List[str]] = {}

    def _get_pieces(self, idx: int, c_ids: Sequence[int], tokenizer) -> List[str]:
        pcs = self._pieces_cache.get(idx)
        if pcs is not None:
            return pcs
        pcs = []
        for tid in c_ids:
            ti = int(tid)
            pc = self.base._tok_str_cache.get(ti)
            if pc is None:
                pc = tokenizer.decode([ti], skip_special_tokens=False)
                self.base._tok_str_cache[ti] = pc
            pcs.append(pc)
        self._pieces_cache[idx] = pcs
        return pcs

    def get_spans_chunks_modes(
        self,
        prompt: str,
        steps: Sequence[str],
        tokenizer,
        tau_tail: float,
        tau_setup: float,
        r_min: int = 2,
        r_commit_max: int = 4,
        r_setup_max: int = 12,
        is_nl: bool = False,
        clause_delimited: bool = False,
        clause_min_comma: int = 12,
    ) -> Tuple[List[int], List[Tuple[int, int]], List[List[int]], List[int], Set[int], List[float]]:
        from dlm.data.surprisal_chunking import make_example_cache_key

        key = make_example_cache_key(prompt, steps, is_nl=is_nl)
        idx = self.base._key_to_idx.get(key)
        if idx is None:
            raise KeyError("Example missing from SurprisalChunkStore; precompute surprisal cache first.")
        c_ids, nlls, step_cuts = self.base.get_entry_by_index(idx)
        pieces = self._get_pieces(idx, c_ids, tokenizer)
        vc = self.base.get_atomic_cuts_by_index(idx, c_ids, tokenizer)
        spans, modes = segment_by_peak_dual(
            nlls,
            pieces,
            tau_tail=tau_tail,
            tau_setup=tau_setup,
            r_min=r_min,
            r_commit_max=r_commit_max,
            r_setup_max=r_setup_max,
            step_end_cuts=step_cuts,
            valid_cuts=vc,
            clause_delimited=clause_delimited,
            clause_min_comma=clause_min_comma,
        )
        chunks = spans_to_chunks(c_ids, spans)
        return c_ids, spans, chunks, modes, step_cuts, nlls

    def get_chunks_and_modes(
        self,
        prompt: str,
        steps: Sequence[str],
        tokenizer,
        tau_tail: float,
        tau_setup: float,
        r_min: int = 2,
        r_commit_max: int = 4,
        r_setup_max: int = 12,
        is_nl: bool = False,
        clause_delimited: bool = False,
        clause_min_comma: int = 12,
    ) -> Tuple[List[List[int]], List[int]]:
        _, _, chunks, modes, _, _ = self.get_spans_chunks_modes(
            prompt,
            steps,
            tokenizer=tokenizer,
            tau_tail=tau_tail,
            tau_setup=tau_setup,
            r_min=r_min,
            r_commit_max=r_commit_max,
            r_setup_max=r_setup_max,
            is_nl=is_nl,
            clause_delimited=clause_delimited,
            clause_min_comma=clause_min_comma,
        )
        return chunks, modes
