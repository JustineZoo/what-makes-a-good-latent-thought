"""Causal surprisal-based variable-length chunking and precomputation store."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn.functional as F

_MULTI_STEP_RE = re.compile(r"<<[^<>]+>>|«[^«»]+»")
_NL_SENT_SPLIT_RE = re.compile(r"(?<=[.?!;])\s+(?=[A-Z])|\n+")


def parse_reasoning_steps(steps: Sequence[str], is_nl: bool = False) -> List[str]:
    """Parse reasoning steps while preserving exact text content when joined by spaces.

    - For templated GSM8K-Aug (`is_nl=False`), preserves `<<expr=val>>` step boundaries
      and splits flat multi-step strings containing multiple `<<...>>` blocks.
    - For untemplated GSM8K-Aug-NL (`is_nl=True`), respects provided step boundaries
      and splits multi-sentence/clause strings at sentence/semicolon/newline boundaries
      (never splitting inside decimal numbers).
    """
    raw = [str(s).strip() for s in steps if s and str(s).strip()]
    if not raw:
        return []
    out: List[str] = []
    for s in raw:
        if is_nl:
            parts = [p.strip() for p in _NL_SENT_SPLIT_RE.split(s) if p and p.strip()]
            out.extend(parts if parts else [s])
        else:
            matches = _MULTI_STEP_RE.findall(s)
            if len(matches) > 1 and "".join(matches).replace(" ", "") == s.replace(" ", ""):
                out.extend(m.strip() for m in matches if m.strip())
            else:
                out.append(s)
    return out


def tokenize_steps_with_boundaries(
    steps: Sequence[str],
    tokenizer,
    max_cot_len: int = 512,
    is_nl: bool = False,
) -> Tuple[List[int], Set[int], List[Tuple[int, int]], str]:
    """Tokenize joined steps once and map step ends to 1-indexed token cut positions."""
    clean_steps = parse_reasoning_steps(steps, is_nl=is_nl)
    if not clean_steps:
        return [], set(), [], ""

    joined = " ".join(clean_steps)
    try:
        enc = tokenizer(joined, add_special_tokens=False, return_offsets_mapping=True)
        c_ids = [int(t) for t in enc["input_ids"]][:max_cot_len]
        offsets = [(int(cs), int(ce)) for (cs, ce) in enc["offset_mapping"]][:max_cot_len]
    except (TypeError, NotImplementedError, KeyError):
        c_ids = [int(t) for t in tokenizer.encode(joined, add_special_tokens=False)][:max_cot_len]
        offsets = []
        ch_cur = 0
        for tid in c_ids:
            piece = tokenizer.decode([tid], skip_special_tokens=True)
            step_w = max(1, len(piece))
            offsets.append((ch_cur, ch_cur + step_w))
            ch_cur += step_w

    step_end_chars: Set[int] = set()
    cursor = 0
    for si, st in enumerate(clean_steps):
        if si > 0:
            cursor += 1  # joining space
        cursor += len(st)
        if si < len(clean_steps) - 1:
            step_end_chars.add(cursor - 1)

    T = len(c_ids)
    step_end_cuts: Set[int] = set()
    for t_idx, (cs, ce) in enumerate(offsets):
        cut_pos = t_idx + 1
        if cut_pos >= T:
            continue
        if any(cs <= ch < ce for ch in step_end_chars):
            step_end_cuts.add(cut_pos)

    return c_ids, step_end_cuts, offsets, joined


def segment_by_causal_surprisal(
    nlls: Sequence[float],
    tau: float,
    r_min: int = 2,
    r_max: int = 8,
    step_end_cuts: Optional[Set[int]] = None,
) -> List[Tuple[int, int]]:
    """Strictly causal greedy segmentation using cumulative surprisal.

    At token index `t`, the decision to cut after `t` (boundary `cut_pos = t + 1`)
    uses ONLY `nlls[start : t + 1]`, chunk length `t - start + 1`, and (for
    `step_aligned_surprisal`) whether `cut_pos` terminates the current step.
    """
    T = len(nlls)
    if T == 0:
        return []
    cuts = step_end_cuts if step_end_cuts is not None else set()
    spans: List[Tuple[int, int]] = []
    start = 0
    cum = 0.0
    for t in range(T):
        cum += float(nlls[t])
        cur_len = t - start + 1
        cut_pos = t + 1
        at_step_end = cut_pos in cuts
        if at_step_end or cur_len >= r_max or (cur_len >= r_min and cum >= tau):
            spans.append((start, cut_pos))
            start = cut_pos
            cum = 0.0
    if start < T:
        spans.append((start, T))
    return spans


def compute_atomic_cut_mask(
    token_ids: Sequence[int],
    tokenizer=None,
    token_pieces: Optional[Sequence[str]] = None,
) -> Set[int]:
    """Return 1-indexed cut positions `1 <= c < T` that preserve atomic words and numbers.

    Strictly template-free: inspects only decoded token pieces (never template brackets or equals regexes)
    and forbids cuts inside contiguous alphanumeric spans (`200|0`, `un|templated`) or
    decimal/thousands numeric spans (`1|.|5`, `/.|5`, `1|,|200`).
    """
    if token_pieces is None:
        if tokenizer is None:
            raise ValueError("Either tokenizer or token_pieces must be provided to compute_atomic_cut_mask")
        token_pieces = [tokenizer.decode([int(tid)], skip_special_tokens=False) for tid in token_ids]
    T = len(token_pieces)
    if T <= 1:
        return set()

    # Precompute previous/next non-empty char around each token boundary for multi-token decimals/commas.
    prev_char: List[str] = [""] * T
    last = ""
    for i in range(T):
        prev_char[i] = last
        if token_pieces[i]:
            last = token_pieces[i][-1]

    next_char: List[str] = [""] * T
    nxt = ""
    for i in range(T - 1, -1, -1):
        next_char[i] = nxt
        if token_pieces[i]:
            nxt = token_pieces[i][0]

    valid: Set[int] = set()
    for c in range(1, T):
        L = token_pieces[c - 1]
        R = token_pieces[c]
        if not L or not R:
            valid.add(c)
            continue
        lc = L[-1]
        rc = R[0]
        if lc.isalnum() and rc.isalnum():
            continue
        if lc == "." and rc.isdigit():
            continue
        if lc == "," and rc.isdigit():
            before_comma = L[-2] if len(L) >= 2 else prev_char[c - 1]
            if before_comma.isdigit():
                continue
        if lc.isdigit() and rc in ".,":
            after_sep = R[1] if len(R) >= 2 else next_char[c]
            if after_sep.isdigit():
                continue
        valid.add(c)
    return valid


def _segment_step_tail_surprisal(
    nlls: Sequence[float],
    valid_cuts: Set[int],
    a: int,
    b: int,
    tau_tail: float,
    tau_setup: float,
    r_min: int = 2,
    r_tail_max: int = 6,
    r_setup_max: int = 12,
) -> List[Tuple[int, int]]:
    """Segment one step `[a, b)` via backward tail-commit isolation + left-to-right setup packing."""
    L = b - a
    if L <= 0:
        return []

    tail_cut: Optional[int] = None
    if L >= 2 * r_min:
        lo_tail = max(a + r_min, b - r_tail_max)
        hi_tail = b - r_min
        best_valid: Optional[int] = None
        tail_cum = 0.0
        for idx in range(b - 1, lo_tail - 1, -1):
            tail_cum += float(nlls[idx])
            if idx <= hi_tail and idx in valid_cuts:
                best_valid = idx
                if tail_cum >= tau_tail:
                    tail_cut = idx
                    break
        if tail_cut is None and best_valid is not None and L > r_setup_max:
            tail_cut = best_valid

    setup_end = tail_cut if tail_cut is not None else b
    spans: List[Tuple[int, int]] = []
    cur = a
    while cur < setup_end:
        rem = setup_end - cur
        if rem < 2 * r_min and rem <= r_setup_max:
            spans.append((cur, setup_end))
            break
        cum = 0.0
        last_valid: Optional[int] = None
        chosen: Optional[int] = None
        limit = min(setup_end, cur + r_setup_max)
        for t in range(cur, limit):
            cum += float(nlls[t])
            cp = t + 1
            if cp == setup_end:
                if rem <= r_setup_max:
                    chosen = setup_end
                    break
                continue
            if cp - cur >= r_min and cp in valid_cuts:
                if setup_end - cp >= r_min or rem > r_setup_max:
                    last_valid = cp
                    if cum >= tau_setup:
                        chosen = cp
                        break
        if chosen is None:
            chosen = last_valid if last_valid is not None else limit
        spans.append((cur, chosen))
        cur = chosen

    if tail_cut is not None:
        spans.append((tail_cut, b))
    return spans


def segment_by_tail_surprisal(
    nlls: Sequence[float],
    tau_tail: float,
    tau_setup: float,
    r_min: int = 2,
    r_tail_max: int = 6,
    r_setup_max: int = 12,
    step_end_cuts: Optional[Set[int]] = None,
    token_ids: Optional[Sequence[int]] = None,
    tokenizer=None,
    token_pieces: Optional[Sequence[str]] = None,
    valid_cuts: Optional[Set[int]] = None,
) -> List[Tuple[int, int]]:
    """Step-aligned, atomic-snapped segmentation isolating the conclusion tail before packing setup."""
    T = len(nlls)
    if T == 0:
        return []
    if valid_cuts is None:
        if token_pieces is None and token_ids is None:
            valid_cuts = set(range(1, T))
        else:
            valid_cuts = compute_atomic_cut_mask(
                token_ids if token_ids is not None else [],
                tokenizer=tokenizer,
                token_pieces=token_pieces,
            )

    cuts = sorted(c for c in (step_end_cuts or set()) if 0 < c < T)
    bounds = [0] + cuts + [T]
    spans: List[Tuple[int, int]] = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        spans.extend(
            _segment_step_tail_surprisal(
                nlls,
                valid_cuts,
                a,
                b,
                tau_tail=tau_tail,
                tau_setup=tau_setup,
                r_min=r_min,
                r_tail_max=r_tail_max,
                r_setup_max=r_setup_max,
            )
        )
    return spans


def calibrate_tail_surprisal_taus(
    entries: Sequence[Tuple[Sequence[int], Sequence[float], Set[int]]],
    tokenizer=None,
    token_pieces_list: Optional[Sequence[Sequence[str]]] = None,
    target_mean_chunks: float = 6.312,
    r_min: int = 2,
    r_tail_max: int = 6,
    r_setup_max: int = 12,
    setup_target_delta: float = 0.03,
) -> Tuple[float, float, float]:
    """Calibrate `(tau_tail, tau_setup)` on dev split to match `target_mean_chunks`."""
    n = max(1, len(entries))
    precomputed: List[Tuple[Sequence[float], Set[int], Set[int]]] = []
    for i, (c_ids, nlls, step_cuts) in enumerate(entries):
        pcs = token_pieces_list[i] if token_pieces_list is not None else None
        vc = compute_atomic_cut_mask(c_ids, tokenizer=tokenizer, token_pieces=pcs)
        precomputed.append((nlls, step_cuts, vc))

    def _mean_chunks(t_tail: float, t_setup: float) -> float:
        tot = 0
        for nlls, sc, vc in precomputed:
            tot += len(
                segment_by_tail_surprisal(
                    nlls,
                    tau_tail=t_tail,
                    tau_setup=t_setup,
                    r_min=r_min,
                    r_tail_max=r_tail_max,
                    r_setup_max=r_setup_max,
                    step_end_cuts=sc,
                    valid_cuts=vc,
                )
            )
        return tot / n

    # Phase 1: Calibrate tau_tail (with unconstrained tau_setup) to hit target_mean_chunks.
    lo_t, hi_t = 0.005, 5.0
    m_lo = _mean_chunks(lo_t, 1e6)
    m_hi = _mean_chunks(hi_t, 1e6)
    if m_lo <= target_mean_chunks:
        best_tt = lo_t
    elif m_hi >= target_mean_chunks:
        best_tt = hi_t
    else:
        best_tt = 0.5 * (lo_t + hi_t)
        best_m = _mean_chunks(best_tt, 1e6)
        for _ in range(40):
            mid = 0.5 * (lo_t + hi_t)
            m_mid = _mean_chunks(mid, 1e6)
            if abs(m_mid - target_mean_chunks) < abs(best_m - target_mean_chunks):
                best_tt, best_m = mid, m_mid
            if m_mid > target_mean_chunks:
                lo_t = mid
            else:
                hi_t = mid

    # Phase 2: Calibrate tau_setup so long/high-entropy setups split while keeping dev #L ~ target + delta.
    target_full = target_mean_chunks + setup_target_delta
    lo_s, hi_s = 10.0, 100.0
    m_s_lo = _mean_chunks(best_tt, lo_s)
    m_s_hi = _mean_chunks(best_tt, hi_s)
    if m_s_lo <= target_full:
        best_ts = lo_s
    elif m_s_hi >= target_full:
        best_ts = hi_s
    else:
        best_ts = 0.5 * (lo_s + hi_s)
        best_m = _mean_chunks(best_tt, best_ts)
        for _ in range(36):
            mid = 0.5 * (lo_s + hi_s)
            m_mid = _mean_chunks(best_tt, mid)
            if abs(m_mid - target_full) < abs(best_m - target_full):
                best_ts, best_m = mid, m_mid
            if m_mid > target_full:
                lo_s = mid
            else:
                hi_s = mid

    return best_tt, best_ts, _mean_chunks(best_tt, best_ts)


def spans_to_chunks(token_ids: Sequence[int], spans: Sequence[Tuple[int, int]]) -> List[List[int]]:
    return [list(token_ids[a:b]) for (a, b) in spans if b > a]


def calibrate_surprisal_tau(
    nll_sequences: Sequence[Sequence[float]],
    step_cuts_list: Sequence[Optional[Set[int]]],
    target_mean_chunks: float = 6.312,
    r_min: int = 2,
    r_max: int = 8,
    step_aligned: bool = True,
    lo: float = 0.0,
    hi: float = 100.0,
    steps: int = 40,
) -> Tuple[float, float]:
    """Binary search `tau` strictly on a dev/val split to match `target_mean_chunks`."""
    n = max(1, len(nll_sequences))

    def _mean_chunks(th: float) -> float:
        tot = 0
        for nlls, sc in zip(nll_sequences, step_cuts_list):
            cuts = sc if step_aligned else None
            tot += len(segment_by_causal_surprisal(nlls, th, r_min=r_min, r_max=r_max, step_end_cuts=cuts))
        return tot / n

    m_lo = _mean_chunks(lo)
    m_hi = _mean_chunks(hi)
    if m_lo <= target_mean_chunks:
        return lo, m_lo
    if m_hi >= target_mean_chunks:
        return hi, m_hi

    best_th = 0.5 * (lo + hi)
    best_m = _mean_chunks(best_th)
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        m_mid = _mean_chunks(mid)
        if abs(m_mid - target_mean_chunks) < abs(best_m - target_mean_chunks):
            best_th, best_m = mid, m_mid
        if m_mid > target_mean_chunks:
            lo = mid
        else:
            hi = mid
    return best_th, best_m


def classify_chunk_role(
    chunk_text: str,
    span: Tuple[int, int],
    step_end_cuts: Set[int],
    eq_cuts: Optional[Set[int]] = None,
    is_nl: bool = False,
) -> str:
    """Assign an interpretable step-role label to a dynamic chunk for diagnostics."""
    a, b = span
    crosses_step = any(a < c < b for c in step_end_cuts)
    if crosses_step:
        return "cross_step"
    if is_nl:
        if "=" in chunk_text or re.search(r"\d", chunk_text):
            return "nl_math"
        return "nl_prose"
    if eq_cuts is not None:
        has_eq_boundary = any(a < c <= b for c in eq_cuts)
        before_eq = any(c >= b for c in eq_cuts if not any(sc < c and sc >= b for sc in step_end_cuts))
        if "=" in chunk_text:
            if "<<" in chunk_text or any(op in chunk_text for op in "+-*/"):
                return "expr_and_res" if (">>" in chunk_text or "»" in chunk_text) else "expr"
            return "res"
        if ">>" in chunk_text or "»" in chunk_text:
            return "res"
        if has_eq_boundary or before_eq:
            return "expr"
    if "=" in chunk_text and (">>" in chunk_text or "»" in chunk_text):
        return "expr_and_res" if ("<<" in chunk_text or any(op in chunk_text for op in "+-*/")) else "res"
    if ">>" in chunk_text or "»" in chunk_text:
        return "res"
    return "expr"


def make_example_cache_key(prompt: str, steps: Sequence[str], is_nl: bool = False) -> bytes:
    clean_steps = parse_reasoning_steps(steps, is_nl=is_nl)
    payload = (prompt + "\x00" + "\x01".join(clean_steps)).encode("utf-8")
    return hashlib.blake2b(payload, digest_size=16).digest()


@torch.no_grad()
def compute_causal_token_nlls(
    base_model,
    tokenizer,
    examples: Sequence[object],
    device: torch.device,
    batch_size: int = 16,
    max_cot_len: int = 512,
    max_q_len: int = 512,
    is_nl: bool = False,
    log_every: int = 0,
) -> List[Dict[str, object]]:
    """Compute strictly causal per-token NLLs `s_t = -log p_base(x_t | prompt, x_<t)`."""
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad_id is None:
        pad_id = 0
    records: List[Dict[str, object]] = []
    was_use_cache = getattr(base_model.config, "use_cache", False)
    base_model.config.use_cache = False
    base_model.eval()

    try:
        n_ex = len(examples)
        prepared: List[Tuple[int, List[int], List[int], bytes, List[int], List[int]]] = []
        for idx, ex in enumerate(examples):
            p_ids = [int(t) for t in tokenizer.encode(ex.prompt, add_special_tokens=True)][:max_q_len]
            c_ids, step_cuts, _, _ = tokenize_steps_with_boundaries(
                ex.steps, tokenizer, max_cot_len=max_cot_len, is_nl=is_nl
            )
            key = make_example_cache_key(ex.prompt, ex.steps, is_nl=is_nl)
            prepared.append((idx, p_ids, c_ids, key, sorted(step_cuts), p_ids + c_ids))

        # Process sorted by sequence length to minimize padding overhead, then restore original order.
        prepared.sort(key=lambda x: len(x[5]))
        ordered_records: List[Optional[Dict[str, object]]] = [None] * n_ex

        for batch_i, start in enumerate(range(0, n_ex, batch_size), start=1):
            batch_items = prepared[start : start + batch_size]
            max_len = max((len(x[5]) for x in batch_items), default=1)
            B = len(batch_items)
            input_ids = torch.full((B, max_len), pad_id, device=device, dtype=torch.long)
            attn_mask = torch.zeros((B, max_len), device=device, dtype=torch.long)
            for b, item in enumerate(batch_items):
                r = item[5]
                if r:
                    input_ids[b, : len(r)] = torch.tensor(r, device=device, dtype=torch.long)
                    attn_mask[b, : len(r)] = 1
            pos_ids = (attn_mask.long().cumsum(-1) - 1).clamp(min=0)

            logits = base_model(
                input_ids=input_ids,
                attention_mask=attn_mask,
                position_ids=pos_ids,
                use_cache=False,
            ).logits

            for b, (orig_idx, p_ids, c_ids, key, step_cuts, _) in enumerate(batch_items):
                p_len = len(p_ids)
                c_len = len(c_ids)
                if c_len == 0 or p_len == 0:
                    nlls = []
                else:
                    nll = F.cross_entropy(
                        logits[b, p_len - 1 : p_len - 1 + c_len, :].float(),
                        input_ids[b, p_len : p_len + c_len],
                        reduction="none",
                    )
                    nlls = [float(x) for x in nll.cpu().tolist()]
                ordered_records[orig_idx] = {
                    "key": key,
                    "c_ids": c_ids,
                    "nlls": nlls,
                    "step_cuts": step_cuts,
                }

            if log_every > 0 and (batch_i % log_every == 0 or start + B >= n_ex):
                print(f"  [surprisal_nll] {min(start + B, n_ex):,}/{n_ex:,}", flush=True)
        records = [r for r in ordered_records if r is not None]
    finally:
        base_model.config.use_cache = was_use_cache

    return records


class SurprisalChunkStore:
    """Compact CSR cache of per-token causal NLLs and step boundaries for fast dynamic chunking."""

    def __init__(
        self,
        keys: List[bytes],
        flat_c_ids: torch.Tensor,
        flat_nlls: torch.Tensor,
        tok_offsets: torch.Tensor,
        flat_step_cuts: torch.Tensor,
        cut_offsets: torch.Tensor,
        meta: Optional[Dict[str, object]] = None,
    ):
        self.keys = keys
        self.flat_c_ids = flat_c_ids
        self.flat_nlls = flat_nlls
        self.tok_offsets = tok_offsets
        self.flat_step_cuts = flat_step_cuts
        self.cut_offsets = cut_offsets
        self.meta = meta or {}
        self._key_to_idx: Dict[bytes, int] = {}
        self._atomic_cuts_cache: Dict[int, Set[int]] = {}
        self._tok_str_cache: Dict[int, str] = {}
        for i, k in enumerate(keys):
            if k not in self._key_to_idx:
                self._key_to_idx[k] = i

    @classmethod
    def from_records(cls, records: Sequence[Dict[str, object]], meta: Optional[Dict[str, object]] = None) -> "SurprisalChunkStore":
        keys: List[bytes] = []
        c_parts: List[torch.Tensor] = []
        nll_parts: List[torch.Tensor] = []
        cut_parts: List[torch.Tensor] = []
        tok_offs = [0]
        cut_offs = [0]
        for rec in records:
            keys.append(rec["key"])
            c = torch.tensor(rec["c_ids"], dtype=torch.int32)
            n = torch.tensor(rec["nlls"], dtype=torch.float32)
            sc = torch.tensor(rec["step_cuts"], dtype=torch.int32)
            c_parts.append(c)
            nll_parts.append(n)
            cut_parts.append(sc)
            tok_offs.append(tok_offs[-1] + int(c.numel()))
            cut_offs.append(cut_offs[-1] + int(sc.numel()))

        flat_c = torch.cat(c_parts) if c_parts else torch.zeros(0, dtype=torch.int32)
        flat_n = torch.cat(nll_parts) if nll_parts else torch.zeros(0, dtype=torch.float32)
        flat_cuts = torch.cat(cut_parts) if cut_parts else torch.zeros(0, dtype=torch.int32)
        return cls(
            keys=keys,
            flat_c_ids=flat_c,
            flat_nlls=flat_n,
            tok_offsets=torch.tensor(tok_offs, dtype=torch.int64),
            flat_step_cuts=flat_cuts,
            cut_offsets=torch.tensor(cut_offs, dtype=torch.int64),
            meta=meta,
        )

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "keys": self.keys,
                "flat_c_ids": self.flat_c_ids,
                "flat_nlls": self.flat_nlls,
                "tok_offsets": self.tok_offsets,
                "flat_step_cuts": self.flat_step_cuts,
                "cut_offsets": self.cut_offsets,
                "meta": self.meta,
            },
            p,
        )

    @classmethod
    def load(cls, path: str | Path) -> "SurprisalChunkStore":
        payload = torch.load(path, map_location="cpu", weights_only=False)
        return cls(
            keys=list(payload["keys"]),
            flat_c_ids=payload["flat_c_ids"],
            flat_nlls=payload["flat_nlls"],
            tok_offsets=payload["tok_offsets"],
            flat_step_cuts=payload["flat_step_cuts"],
            cut_offsets=payload["cut_offsets"],
            meta=dict(payload.get("meta", {})),
        )

    @classmethod
    def merge(cls, stores: Sequence["SurprisalChunkStore"], meta: Optional[Dict[str, object]] = None) -> "SurprisalChunkStore":
        keys: List[bytes] = []
        c_parts, n_parts, cut_parts = [], [], []
        tok_offs = [0]
        cut_offs = [0]
        for st in stores:
            keys.extend(st.keys)
            c_parts.append(st.flat_c_ids)
            n_parts.append(st.flat_nlls)
            cut_parts.append(st.flat_step_cuts)
            base_t = tok_offs[-1]
            base_c = cut_offs[-1]
            tok_offs.extend((st.tok_offsets[1:] + base_t).tolist())
            cut_offs.extend((st.cut_offsets[1:] + base_c).tolist())
        return cls(
            keys=keys,
            flat_c_ids=torch.cat(c_parts) if c_parts else torch.zeros(0, dtype=torch.int32),
            flat_nlls=torch.cat(n_parts) if n_parts else torch.zeros(0, dtype=torch.float32),
            tok_offsets=torch.tensor(tok_offs, dtype=torch.int64),
            flat_step_cuts=torch.cat(cut_parts) if cut_parts else torch.zeros(0, dtype=torch.int32),
            cut_offsets=torch.tensor(cut_offs, dtype=torch.int64),
            meta=meta,
        )

    def __len__(self) -> int:
        return len(self.keys)

    def has_example(self, prompt: str, steps: Sequence[str], is_nl: bool = False) -> bool:
        return make_example_cache_key(prompt, steps, is_nl=is_nl) in self._key_to_idx

    def get_entry_by_index(self, idx: int) -> Tuple[List[int], List[float], Set[int]]:
        t0, t1 = int(self.tok_offsets[idx]), int(self.tok_offsets[idx + 1])
        c0, c1 = int(self.cut_offsets[idx]), int(self.cut_offsets[idx + 1])
        c_ids = [int(x) for x in self.flat_c_ids[t0:t1].tolist()]
        nlls = [float(x) for x in self.flat_nlls[t0:t1].tolist()]
        step_cuts = {int(x) for x in self.flat_step_cuts[c0:c1].tolist()}
        return c_ids, nlls, step_cuts

    def get_entry(self, prompt: str, steps: Sequence[str], is_nl: bool = False) -> Tuple[List[int], List[float], Set[int]]:
        key = make_example_cache_key(prompt, steps, is_nl=is_nl)
        idx = self._key_to_idx.get(key)
        if idx is None:
            raise KeyError("Example missing from SurprisalChunkStore; precompute surprisal cache first.")
        return self.get_entry_by_index(idx)

    def get_atomic_cuts_by_index(self, idx: int, c_ids: Sequence[int], tokenizer) -> Set[int]:
        cached = self._atomic_cuts_cache.get(idx)
        if cached is not None:
            return cached
        pieces: List[str] = []
        for tid in c_ids:
            tid_i = int(tid)
            piece = self._tok_str_cache.get(tid_i)
            if piece is None:
                piece = tokenizer.decode([tid_i], skip_special_tokens=False)
                self._tok_str_cache[tid_i] = piece
            pieces.append(piece)
        vc = compute_atomic_cut_mask(c_ids, token_pieces=pieces)
        self._atomic_cuts_cache[idx] = vc
        return vc

    def get_spans_and_chunks(
        self,
        prompt: str,
        steps: Sequence[str],
        strategy: str,
        tau: float,
        r_min: int = 2,
        r_max: int = 8,
        is_nl: bool = False,
        tokenizer=None,
        tau_setup: float = 40.0,
        r_tail_max: int = 6,
    ) -> Tuple[List[int], List[Tuple[int, int]], List[List[int]], Set[int], List[float]]:
        if strategy not in ("step_aligned_surprisal", "unaligned_surprisal", "tail_surprisal"):
            raise ValueError(f"Unsupported surprisal strategy {strategy!r}")
        key = make_example_cache_key(prompt, steps, is_nl=is_nl)
        idx = self._key_to_idx.get(key)
        if idx is None:
            raise KeyError("Example missing from SurprisalChunkStore; precompute surprisal cache first.")
        c_ids, nlls, step_cuts = self.get_entry_by_index(idx)
        if strategy == "tail_surprisal":
            if tokenizer is None:
                raise ValueError("tokenizer is required on SurprisalChunkStore.get_spans_and_chunks for strategy='tail_surprisal'")
            vc = self.get_atomic_cuts_by_index(idx, c_ids, tokenizer)
            spans = segment_by_tail_surprisal(
                nlls,
                tau_tail=tau,
                tau_setup=tau_setup,
                r_min=r_min,
                r_tail_max=r_tail_max,
                r_setup_max=r_max,
                step_end_cuts=step_cuts,
                valid_cuts=vc,
            )
        else:
            cuts = step_cuts if strategy == "step_aligned_surprisal" else None
            spans = segment_by_causal_surprisal(nlls, tau=tau, r_min=r_min, r_max=r_max, step_end_cuts=cuts)
        chunks = spans_to_chunks(c_ids, spans)
        return c_ids, spans, chunks, step_cuts, nlls

    def get_chunks(
        self,
        prompt: str,
        steps: Sequence[str],
        strategy: str,
        tau: float,
        r_min: int = 2,
        r_max: int = 8,
        is_nl: bool = False,
        tokenizer=None,
        tau_setup: float = 40.0,
        r_tail_max: int = 6,
    ) -> List[List[int]]:
        _, _, chunks, _, _ = self.get_spans_and_chunks(
            prompt,
            steps,
            strategy=strategy,
            tau=tau,
            r_min=r_min,
            r_max=r_max,
            is_nl=is_nl,
            tokenizer=tokenizer,
            tau_setup=tau_setup,
            r_tail_max=r_tail_max,
        )
        return chunks


def surprisal_cache_filename(dataset_tag: str, split: str, max_cot_len: int, is_nl: bool) -> str:
    nl_flag = "nl" if is_nl else "aug"
    return f"surprisal_{dataset_tag}_{nl_flag}_{split}_len{max_cot_len}.pt"
