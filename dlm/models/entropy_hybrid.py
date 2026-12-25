"""Track 4 (Wave 2): Entropy-Gated Hybrid Latent/Token Compression & Generation."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from dlm.data.gsm8k_aug import format_prompt
from dlm.data.surprisal_chunking import (
    SurprisalChunkStore,
    compute_atomic_cut_mask,
    make_example_cache_key,
    tokenize_steps_with_boundaries,
)
from dlm.models.phase2_colar import LatentPolicy, get_position_ids_from_attention_mask

ACTION_LATENT = 0
ACTION_DISCRETE = 1
ACTION_STOP = 2


def _step_bounds(total_len: int, step_end_cuts: Set[int]) -> List[Tuple[int, int]]:
    if total_len <= 0:
        return []
    cuts = sorted(c for c in step_end_cuts if 0 < c < total_len)
    bounds = [0] + cuts + [total_len]
    return [(a, b) for a, b in zip(bounds[:-1], bounds[1:]) if a < b]


def segment_entropy_hybrid(
    entropies: Sequence[float],
    token_ids: Sequence[int],
    theta_h: float,
    r_max: int = 12,
    step_end_cuts: Optional[Set[int]] = None,
    valid_cuts: Optional[Set[int]] = None,
    tokenizer=None,
    token_pieces: Optional[Sequence[str]] = None,
) -> List[Tuple[str, List[int]]]:
    """Segment CoT tokens into contiguous low-entropy latent chunks (<= r_max) and discrete high-entropy tokens.

    Enforces step_crossing_rate == 0.0 and atomic word/number snapping: if any sub-token inside
    an atomic unit has entropy > theta_h (or the unit exceeds r_max), the entire atomic unit
    is emitted as explicit discrete tokens. Otherwise contiguous low-entropy atomic units within
    a step are packed into latent spans of length <= r_max.
    """
    T = len(token_ids)
    if T == 0:
        return []
    if len(entropies) != T:
        raise ValueError(f"entropies length ({len(entropies)}) != token_ids length ({T})")

    if valid_cuts is None:
        if token_pieces is None and tokenizer is None:
            valid_cuts = set(range(1, T))
        else:
            valid_cuts = compute_atomic_cut_mask(token_ids, tokenizer=tokenizer, token_pieces=token_pieces)

    items: List[Tuple[str, List[int]]] = []
    for a, b in _step_bounds(T, step_end_cuts or set()):
        # Split step [a, b) into atomic units using valid_cuts
        unit_cuts = [c for c in sorted(valid_cuts) if a < c < b]
        u_bounds = [a] + unit_cuts + [b]
        lat_buf: List[int] = []

        for us, ue in zip(u_bounds[:-1], u_bounds[1:]):
            u_len = ue - us
            if u_len <= 0:
                continue
            max_ent = max(float(entropies[t]) for t in range(us, ue))
            is_high_ent = (max_ent > theta_h) or (u_len > r_max)
            if is_high_ent:
                if lat_buf:
                    items.append(("latent", lat_buf))
                    lat_buf = []
                for t in range(us, ue):
                    items.append(("discrete", [int(token_ids[t])]))
            else:
                if lat_buf and len(lat_buf) + u_len > r_max:
                    items.append(("latent", lat_buf))
                    lat_buf = []
                lat_buf.extend(int(token_ids[t]) for t in range(us, ue))
        if lat_buf:
            items.append(("latent", lat_buf))
    return items


def calibrate_entropy_threshold(
    entries: Sequence[Tuple[Sequence[int], Sequence[float], Set[int]]],
    tokenizer,
    target_mean_latents: float = 6.5,
    r_max: int = 12,
    n_grid: int = 80,
) -> Tuple[float, float, float, float]:
    """Calibrate theta_h on dev split via global sweep (handling unimodal #L(theta_h) curve).

    Returns `(best_theta_h, achieved_mean_latents, achieved_mean_discrete, peak_mean_latents)`.
    When multiple thresholds approach `target_mean_latents`, prefers the higher `theta_h`
    (fewer discrete tokens / higher latent compression).
    """
    n = max(1, len(entries))
    all_ents: List[float] = []
    precomputed: List[Tuple[Sequence[int], Sequence[float], Set[int], Set[int]]] = []
    tok_cache: Dict[int, str] = {}

    for c_ids, ents, sc in entries:
        pieces: List[str] = []
        for tid in c_ids:
            ti = int(tid)
            pc = tok_cache.get(ti)
            if pc is None:
                pc = tokenizer.decode([ti], skip_special_tokens=False)
                tok_cache[ti] = pc
            pieces.append(pc)
        vc = compute_atomic_cut_mask(c_ids, token_pieces=pieces)
        precomputed.append((c_ids, ents, sc, vc))
        all_ents.extend(float(x) for x in ents)

    if not all_ents:
        return 1.0, 0.0, 0.0, 0.0

    sorted_e = sorted(all_ents)
    m_e = len(sorted_e)
    cands = sorted(
        {
            sorted_e[min(m_e - 1, max(0, int(q * (m_e - 1))))]
            for q in [i / max(1, n_grid) for i in range(n_grid + 1)]
        }
        | {0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0}
    )

    stats: List[Tuple[float, float, float]] = []
    for th in cands:
        n_lat, n_disc = 0, 0
        for c_ids, ents, sc, vc in precomputed:
            items = segment_entropy_hybrid(
                ents, c_ids, theta_h=th, r_max=r_max, step_end_cuts=sc, valid_cuts=vc
            )
            for kind, _ in items:
                if kind == "latent":
                    n_lat += 1
                else:
                    n_disc += 1
        stats.append((th, n_lat / n, n_disc / n))

    # Refine locally around best candidates.
    stats_sorted_err = sorted(stats, key=lambda x: (abs(x[1] - target_mean_latents), -x[0]))
    best_idx = cands.index(stats_sorted_err[0][0])
    lo_ref = cands[max(0, best_idx - 2)]
    hi_ref = cands[min(len(cands) - 1, best_idx + 2)]
    if hi_ref > lo_ref:
        for k in range(1, 25):
            th = lo_ref + (hi_ref - lo_ref) * (k / 25.0)
            n_lat, n_disc = 0, 0
            for c_ids, ents, sc, vc in precomputed:
                items = segment_entropy_hybrid(
                    ents, c_ids, theta_h=th, r_max=r_max, step_end_cuts=sc, valid_cuts=vc
                )
                for kind, _ in items:
                    if kind == "latent":
                        n_lat += 1
                    else:
                        n_disc += 1
            stats.append((th, n_lat / n, n_disc / n))

    peak_l = max(s[1] for s in stats)
    best_th, best_l, best_d = min(stats, key=lambda x: (round(abs(x[1] - target_mean_latents), 4), -x[0]))
    return float(best_th), float(best_l), float(best_d), float(peak_l)


@torch.no_grad()
def compute_causal_token_entropies(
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
    """Compute strictly causal per-token Shannon entropies H(p(x_t | prompt, x_<t))."""
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad_id is None:
        pad_id = 0
    was_use_cache = getattr(base_model.config, "use_cache", False)
    base_model.config.use_cache = False
    base_model.eval()

    records: List[Dict[str, object]] = []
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
                    ents: List[float] = []
                else:
                    sl = logits[b, p_len - 1 : p_len - 1 + c_len, :].float()
                    log_p = F.log_softmax(sl, dim=-1)
                    ent = -(log_p.exp() * log_p).sum(dim=-1).clamp(min=0.0)
                    ents = [float(x) for x in ent.cpu().tolist()]
                ordered_records[orig_idx] = {
                    "key": key,
                    "c_ids": c_ids,
                    "nlls": ents,  # Stored in SurprisalChunkStore flat_nlls buffer
                    "step_cuts": step_cuts,
                }

            if log_every > 0 and (batch_i % log_every == 0 or start + B >= n_ex):
                print(f"  [entropy_cache] {min(start + B, n_ex):,}/{n_ex:,}", flush=True)
        records = [r for r in ordered_records if r is not None]
    finally:
        base_model.config.use_cache = was_use_cache
    return records


class EntropyHybridStore:
    """Wrapper over SurprisalChunkStore storing causal Shannon entropies for hybrid segmentation."""

    def __init__(self, base_store: SurprisalChunkStore):
        self.base = base_store

    def get_hybrid_items(
        self,
        prompt: str,
        steps: Sequence[str],
        tokenizer,
        theta_h: float,
        r_max: int = 12,
        is_nl: bool = False,
    ) -> List[Tuple[str, List[int]]]:
        key = make_example_cache_key(prompt, steps, is_nl=is_nl)
        idx = self.base._key_to_idx.get(key)
        if idx is None:
            raise KeyError("Example missing from EntropyHybridStore; precompute entropy cache first.")
        c_ids, ents, step_cuts = self.base.get_entry_by_index(idx)
        vc = self.base.get_atomic_cuts_by_index(idx, c_ids, tokenizer)
        return segment_entropy_hybrid(
            ents,
            c_ids,
            theta_h=theta_h,
            r_max=r_max,
            step_end_cuts=step_cuts,
            valid_cuts=vc,
        )


@dataclass
class EntropyHybridCodecConfig:
    model_name: str = "meta-llama/Llama-3.2-1B-Instruct"
    R: int = 5
    d_z: int = 256
    max_cot_len: int = 160
    beta: float = 0.05
    free_bits: float = 0.25
    lora_r: int = 128
    lora_alpha: int = 32
    k_pool_queries: int = 4
    r_max: int = 12
    theta_h: float = 1.0
    is_nl: bool = False


class EntropyHybridCodec(nn.Module):
    """K=4 cross-attention pooling encoder + <EOC> decoder for low-entropy latent spans (<= r_max)."""

    def __init__(self, encoder: nn.Module, decoder: nn.Module, cfg: EntropyHybridCodecConfig):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.cfg = cfg

        hidden_size = encoder.config.hidden_size
        k_q = max(1, int(cfg.k_pool_queries))
        n_heads = 8 if hidden_size % 8 == 0 else (4 if hidden_size % 4 == 0 else 1)
        self.pool_queries = nn.Parameter(torch.randn(1, k_q, hidden_size) * 0.02)
        self.pool_norm = nn.LayerNorm(hidden_size)
        self.pool_attn = nn.MultiheadAttention(embed_dim=hidden_size, num_heads=n_heads, batch_first=True)
        self.pool_proj = nn.Linear(k_q * hidden_size, hidden_size)

        self.to_mu = nn.Linear(hidden_size, cfg.d_z)
        self.to_logvar = nn.Linear(hidden_size, cfg.d_z)
        nn.init.constant_(self.to_logvar.bias, -4.0)
        self.latent_in = nn.Linear(cfg.d_z, hidden_size)

        self.offset_pos = nn.Embedding(int(cfg.r_max) + 2, hidden_size)
        self.eoc_head = nn.Linear(hidden_size, 1)
        nn.init.normal_(self.eoc_head.weight, std=0.02)
        nn.init.zeros_(self.eoc_head.bias)
        dec_vocab = getattr(decoder.config, "vocab_size", None) or decoder.get_output_embeddings().weight.shape[0]
        self.eoc_token_id = int(dec_vocab)

        self.register_buffer("z_mean", torch.zeros(cfg.d_z))
        self.register_buffer("z_std", torch.ones(cfg.d_z))

    def _encode_active_chunks(self, chunk_ids: torch.Tensor, chunk_mask: torch.Tensor) -> torch.Tensor:
        hidden_size = self.encoder.config.hidden_size
        n_total = chunk_ids.shape[0]
        device = chunk_ids.device
        pooled_flat = torch.zeros((n_total, hidden_size), device=device, dtype=torch.float32)
        active = chunk_mask.sum(dim=-1) > 0
        if not active.any():
            return pooled_flat

        act_ids = chunk_ids[active]
        act_mask = chunk_mask[active]
        pairs = torch.cat([act_ids, act_mask], dim=1)
        uniq_pairs, inv = torch.unique(pairs, dim=0, return_inverse=True)
        half = act_ids.shape[1]
        u_ids = uniq_pairs[:, :half]
        u_mask = uniq_pairs[:, half:]

        pos_ids = (u_mask.long().cumsum(-1) - 1).clamp(min=0)
        out = self.encoder(
            input_ids=u_ids,
            attention_mask=u_mask,
            position_ids=pos_ids,
            output_hidden_states=True,
        )
        h_uniq = out.hidden_states[-1].float()
        with torch.amp.autocast(device.type if device.type in ("cuda", "cpu") else "cpu", enabled=False):
            kv = self.pool_norm(h_uniq)
            q = self.pool_queries.float().expand(h_uniq.shape[0], -1, -1)
            attn_out, _ = self.pool_attn(q, kv, kv, key_padding_mask=(~u_mask.bool()), need_weights=False)
            pooled_uniq = self.pool_proj(attn_out.reshape(h_uniq.shape[0], -1))
        pooled_flat[active] = pooled_uniq[inv]
        return pooled_flat

    def encode_chunk_list(
        self, chunks: List[List[int]], pad_id: int = 0
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        device = next(self.encoder.parameters()).device
        d_z = self.cfg.d_z
        if not chunks:
            empty = torch.zeros((0, d_z), device=device, dtype=torch.float32)
            zero = torch.tensor(0.0, device=device)
            return empty, empty, {"reg_loss": zero, "kl_loss": zero}

        max_len = max(len(c) for c in chunks)
        c_ids = torch.full((len(chunks), max_len), pad_id, device=device, dtype=torch.long)
        c_mask = torch.zeros((len(chunks), max_len), device=device, dtype=torch.long)
        for i, ch in enumerate(chunks):
            if ch:
                c_ids[i, : len(ch)] = torch.tensor(ch, device=device, dtype=torch.long)
                c_mask[i, : len(ch)] = 1

        pooled = self._encode_active_chunks(c_ids, c_mask)
        mu = self.to_mu(pooled.to(self.to_mu.weight.dtype)).float()
        logvar = self.to_logvar(pooled.to(self.to_logvar.weight.dtype)).float().clamp(-8.0, 8.0)
        std = torch.exp(0.5 * logvar)
        z = mu + std * torch.randn_like(std) if self.training else mu
        kl_elem = 0.5 * (mu.pow(2) + logvar.exp() - 1.0 - logvar)
        kl_loss = torch.clamp(kl_elem, min=self.cfg.free_bits).mean()
        return z, mu, {"reg_loss": self.cfg.beta * kl_loss, "kl_loss": kl_loss.detach()}

    @torch.no_grad()
    def encode_chunk_list_standardized(self, chunks: List[List[int]], pad_id: int = 0) -> torch.Tensor:
        _, mu, _ = self.encode_chunk_list(chunks, pad_id=pad_id)
        return (mu - self.z_mean.float()) / self.z_std.float()

    def unstandardize(self, z_norm: torch.Tensor) -> torch.Tensor:
        return z_norm * self.z_std + self.z_mean

    def decode_chunk_logits(self, z_flat: torch.Tensor, out_len: int) -> torch.Tensor:
        M = z_flat.shape[0]
        device = z_flat.device
        dec_dtype = self.decoder.get_input_embeddings().weight.dtype
        if M == 0:
            v = self.decoder.get_output_embeddings().weight.shape[0] + 1
            return torch.zeros((0, out_len, v), device=device, dtype=dec_dtype)

        z_emb = self.latent_in(z_flat.to(self.latent_in.weight.dtype)).unsqueeze(1).to(dec_dtype)
        idx = torch.arange(out_len, device=device)
        queries = self.offset_pos(idx).unsqueeze(0).expand(M, -1, -1).to(dec_dtype)
        seq_emb = torch.cat([z_emb, queries], dim=1)
        seq_mask = torch.ones((M, 1 + out_len), device=device, dtype=torch.long)
        pos_ids = torch.arange(1 + out_len, device=device, dtype=torch.long).unsqueeze(0).expand(M, -1)

        out = self.decoder(
            inputs_embeds=seq_emb,
            attention_mask=seq_mask,
            position_ids=pos_ids,
            output_hidden_states=True,
        )
        h_target = out.hidden_states[-1][:, -out_len:, :]
        vocab_logits = self.decoder.get_output_embeddings()(h_target)
        eoc_logit = self.eoc_head(h_target.to(self.eoc_head.weight.dtype)).to(vocab_logits.dtype)
        return torch.cat([vocab_logits, eoc_logit], dim=-1)

    def compute_chunk_local_loss(
        self, chunks: List[List[int]], pad_id: int = 0
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        z, _, stats = self.encode_chunk_list(chunks, pad_id=pad_id)
        if not chunks:
            zero = torch.tensor(0.0, device=z.device, requires_grad=True)
            return zero, zero.detach(), stats
        out_len = int(self.cfg.r_max) + 1
        max_ch = int(self.cfg.r_max)
        logits = self.decode_chunk_logits(z, out_len=out_len)
        labels = torch.full((len(chunks), out_len), -100, device=z.device, dtype=torch.long)
        for i, ch in enumerate(chunks):
            seq = ch[:max_ch] + [self.eoc_token_id]
            labels[i, : len(seq)] = torch.tensor(seq, device=z.device, dtype=torch.long)
        recon_loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=-100)
        return recon_loss + stats["reg_loss"], recon_loss.detach(), stats

    @torch.no_grad()
    def decode_chunk_ids_and_text(self, z_flat: torch.Tensor, tokenizer) -> Tuple[List[List[int]], str]:
        if z_flat.shape[0] == 0:
            return [], ""
        out_len = int(self.cfg.r_max) + 1
        max_tokens = int(self.cfg.r_max)
        logits = self.decode_chunk_logits(z_flat, out_len=out_len)
        pred_ids = logits.argmax(dim=-1).cpu().tolist()
        eos_id = getattr(tokenizer, "eos_token_id", None)
        eoc_id = self.eoc_token_id
        chunks_out: List[List[int]] = []
        flat_out: List[int] = []
        for row in pred_ids:
            trimmed = []
            for tid in row:
                tid_i = int(tid)
                if tid_i == eoc_id or (eos_id is not None and tid_i == eos_id) or tid_i >= eoc_id:
                    break
                trimmed.append(tid_i)
                if len(trimmed) >= max_tokens:
                    break
            chunks_out.append(trimmed)
            flat_out.extend(trimmed)
        return chunks_out, tokenizer.decode(flat_out, skip_special_tokens=True)


class EntropyHybridGenerator(nn.Module):
    """Stage-2 autoregressive generator emitting continuous latents and explicit discrete tokens."""

    def __init__(
        self,
        llm: nn.Module,
        tokenizer,
        codec: EntropyHybridCodec,
        codec_tokenizer,
        hybrid_store: Optional[EntropyHybridStore] = None,
        embeds_std: float = 0.018,
        ce_weight: float = 1.0,
        action_weight: float = 1.0,
        embed_modeling_weight: float = 1.0,
        entropy_weight: float = -1e-6,
        lp_intermediate_size: int = 2048,
        max_cot_len: int = 160,
        max_q_len: int = 512,
    ):
        super().__init__()
        self.llm = llm
        self.tokenizer = tokenizer
        self.codec = codec
        self.codec_tokenizer = codec_tokenizer
        self.hybrid_store = hybrid_store
        for p in self.codec.parameters():
            p.requires_grad_(False)
        self.codec.eval()

        self.R = int(codec.cfg.R)
        self.d_z = int(codec.cfg.d_z)
        self.ce_weight = ce_weight
        self.action_weight = action_weight
        self.embed_modeling_weight = embed_modeling_weight
        self.entropy_weight = entropy_weight
        self.max_cot_len = max_cot_len
        self.max_q_len = max_q_len

        self.question_template = "Question: {} Let's think step by step:"
        self.speed_template = "(Thinking speed: {})"
        self.thinking_separator = "###"
        self.thinking_separator_id = tokenizer.convert_tokens_to_ids(self.thinking_separator)
        assert self.thinking_separator_id is not None and self.thinking_separator_id != tokenizer.unk_token_id
        self.answer_template = "Answer:{}"

        hidden_size = llm.config.hidden_size
        self.codec_in_proj = nn.Linear(self.d_z, hidden_size)
        nn.init.normal_(self.codec_in_proj.weight, std=embeds_std / math.sqrt(self.d_z))
        nn.init.zeros_(self.codec_in_proj.bias)

        self.latent_policy = LatentPolicy(
            feature_size=hidden_size,
            intermediate_size=lp_intermediate_size,
            deterministic=False,
            out_dim=self.d_z,
        )
        self.action_head = nn.Sequential(
            nn.Linear(hidden_size, min(512, hidden_size)),
            nn.GELU(),
            nn.Linear(min(512, hidden_size), 3),
        )

    def train(self, mode: bool = True):
        super().train(mode)
        self.codec.eval()
        return self

    def _prepare_texts(self, texts: List[str], padding_side: str) -> Tuple[torch.Tensor, torch.Tensor]:
        orig_side = getattr(self.tokenizer, "padding_side", "right")
        self.tokenizer.padding_side = padding_side
        try:
            enc = self.tokenizer(texts, return_tensors="pt", add_special_tokens=False, padding=True)
        finally:
            self.tokenizer.padding_side = orig_side
        device = next(self.llm.parameters()).device
        return enc["input_ids"].to(device), enc["attention_mask"].to(device)

    def _encode_hybrid_batch(
        self,
        steps_list: List[str],
        sep_embed: torch.Tensor,
        questions: Optional[List[str]] = None,
        prompts: Optional[List[str]] = None,
        step_lists: Optional[List[List[str]]] = None,
        items_override: Optional[List[List[Tuple[str, List[int]]]]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = len(steps_list)
        device = sep_embed.device
        dtype = sep_embed.dtype
        H = sep_embed.shape[-1]
        emb_layer = self.llm.get_input_embeddings()
        c_pad = self.codec_tokenizer.pad_token_id if self.codec_tokenizer.pad_token_id is not None else 0
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0

        items_per_ex: List[List[Tuple[str, List[int]]]] = []
        if items_override is not None:
            items_per_ex = list(items_override)
        else:
            if self.hybrid_store is None:
                raise ValueError("hybrid_store is required when items_override is None")
            for b, s in enumerate(steps_list):
                p_b = prompts[b] if prompts is not None else format_prompt(questions[b] if questions is not None else "")
                ex_steps = list(step_lists[b]) if step_lists is not None else ([s] if s and s.strip() else [])
                items_per_ex.append(
                    self.hybrid_store.get_hybrid_items(
                        p_b,
                        ex_steps,
                        tokenizer=self.codec_tokenizer,
                        theta_h=float(self.codec.cfg.theta_h),
                        r_max=int(self.codec.cfg.r_max),
                        is_nl=bool(self.codec.cfg.is_nl),
                    )
                )

        flat_lat_chunks = [toks for items in items_per_ex for kind, toks in items if kind == "latent"]
        with torch.no_grad():
            z_flat = self.codec.encode_chunk_list_standardized(flat_lat_chunks, pad_id=c_pad).float()

        max_steps = 1 + max((len(items) for items in items_per_ex), default=0)
        steps_mask = torch.zeros((B, max_steps), device=device, dtype=torch.long)
        steps_labels = torch.full((B, max_steps), -100, device=device, dtype=torch.long)
        action_targets = torch.full((B, max_steps), -100, device=device, dtype=torch.long)
        z_input = torch.zeros((B, max_steps, self.d_z), device=device, dtype=torch.float32)
        z_targets = torch.zeros((B, max_steps, self.d_z), device=device, dtype=torch.float32)
        z_target_mask = torch.zeros((B, max_steps), device=device, dtype=torch.bool)
        is_latent_pos = torch.zeros((B, max_steps), device=device, dtype=torch.bool)
        is_sep_pos = torch.zeros((B, max_steps), device=device, dtype=torch.bool)
        tok_input_ids = torch.full((B, max_steps), pad_id, device=device, dtype=torch.long)

        lat_off = 0
        for b, items in enumerate(items_per_ex):
            n_it = len(items)
            pad_left = max_steps - (1 + n_it)
            steps_mask[b, pad_left:] = 1
            is_sep_pos[b, pad_left] = True
            steps_labels[b, pad_left] = self.thinking_separator_id

            for j, (kind, toks) in enumerate(items):
                pos = pad_left + 1 + j
                pred_pos = pad_left + j
                if kind == "latent":
                    z_j = z_flat[lat_off]
                    lat_off += 1
                    is_latent_pos[b, pos] = True
                    z_input[b, pos] = z_j
                    action_targets[b, pred_pos] = ACTION_LATENT
                    z_targets[b, pred_pos] = z_j
                    z_target_mask[b, pred_pos] = True
                else:
                    tid = int(toks[0])
                    tok_input_ids[b, pos] = tid
                    steps_labels[b, pos] = tid
                    action_targets[b, pred_pos] = ACTION_DISCRETE

            action_targets[b, pad_left + n_it] = ACTION_STOP

        lat_embeds = self.codec_in_proj(z_input.to(self.codec_in_proj.weight.dtype)).to(dtype)
        tok_embeds = emb_layer(tok_input_ids).to(dtype)
        steps_embeds = torch.where(is_latent_pos.unsqueeze(-1), lat_embeds, tok_embeds)
        sep_b = sep_embed.expand(B, max_steps, H)
        steps_embeds = torch.where(is_sep_pos.unsqueeze(-1), sep_b, steps_embeds)
        return steps_embeds, steps_mask, steps_labels, action_targets, z_targets, z_target_mask

    def forward(
        self,
        questions: List[str],
        steps_list: List[str],
        answers: List[str],
        prompts: Optional[List[str]] = None,
        step_lists: Optional[List[List[str]]] = None,
        items_override: Optional[List[List[Tuple[str, List[int]]]]] = None,
    ) -> Dict[str, torch.Tensor]:
        emb_layer = self.llm.get_input_embeddings()
        q_texts = [f"{self.question_template.format(q)}{self.speed_template.format(self.R)}" for q in questions]
        q_ids, q_mask = self._prepare_texts(q_texts, padding_side="left")
        q_embeds = emb_layer(q_ids)

        eos_str = self.tokenizer.eos_token or ""
        a_texts = [f"{self.thinking_separator}{self.answer_template.format(a)}{eos_str}" for a in answers]
        a_ids, a_mask = self._prepare_texts(a_texts, padding_side="right")
        a_embeds = emb_layer(a_ids)

        steps_embeds, steps_mask, steps_labels, action_targets, z_targets, z_target_mask = self._encode_hybrid_batch(
            steps_list,
            sep_embed=a_embeds[:, 0:1, :],
            questions=questions,
            prompts=prompts,
            step_lists=step_lists,
            items_override=items_override,
        )

        L_q = q_embeds.shape[1]
        L_s = steps_embeds.shape[1]
        inputs_embeds = torch.cat([q_embeds, steps_embeds, a_embeds], dim=1)
        if self.training and not inputs_embeds.requires_grad:
            inputs_embeds = inputs_embeds.requires_grad_(True)
        attention_mask = torch.cat([q_mask, steps_mask, a_mask], dim=1)
        position_ids = get_position_ids_from_attention_mask(attention_mask)

        labels = torch.cat([q_ids, steps_labels, a_ids], dim=1)
        labels[labels == self.tokenizer.pad_token_id] = -100
        labels[:, :L_q] = -100

        outputs = self.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            labels=labels,
            output_hidden_states=True,
        )
        ce_loss = outputs.loss

        steps_hidden = outputs.hidden_states[-1][:, L_q : L_q + L_s, :].float()
        action_logits = self.action_head(steps_hidden)
        action_loss = F.cross_entropy(action_logits.reshape(-1, 3), action_targets.reshape(-1), ignore_index=-100)

        dists = self.latent_policy(steps_hidden)
        pred_z = dists.rsample()
        lat_mse = F.mse_loss(pred_z, z_targets.detach(), reduction="none").mean(dim=-1)
        entropy = dists.entropy().mean(dim=-1)

        z_mask_f = z_target_mask.float()
        z_denom = z_mask_f.sum().clamp(min=1.0)
        embed_modeling_loss = (lat_mse * z_mask_f).sum() / z_denom if z_target_mask.any() else torch.tensor(0.0, device=ce_loss.device)
        entropy_mean = (entropy * z_mask_f).sum() / z_denom if z_target_mask.any() else torch.tensor(0.0, device=ce_loss.device)

        total_loss = (
            self.ce_weight * ce_loss
            + self.action_weight * action_loss
            + self.embed_modeling_weight * embed_modeling_loss
            + self.entropy_weight * entropy_mean
        )
        return {
            "total_loss": total_loss,
            "ce_loss": ce_loss.detach(),
            "action_loss": action_loss.detach(),
            "embed_modeling_loss": embed_modeling_loss.detach(),
            "entropy": entropy_mean.detach(),
            "n_tokens": attention_mask.sum().detach(),
        }

    @torch.no_grad()
    def teacher_forced_hybrid(
        self,
        questions: List[str],
        steps_list: List[str],
        answers: List[str],
        prompts: Optional[List[str]] = None,
        step_lists: Optional[List[List[str]]] = None,
    ) -> Tuple[List[List[Tuple[str, object]]], List[List[Tuple[str, object]]]]:
        """Return teacher-forced predicted items `[('latent', z) | ('discrete', tid)]` aligned to gold items."""
        emb_layer = self.llm.get_input_embeddings()
        q_texts = [f"{self.question_template.format(q)}{self.speed_template.format(self.R)}" for q in questions]
        q_ids, q_mask = self._prepare_texts(q_texts, padding_side="left")
        q_embeds = emb_layer(q_ids)

        eos_str = self.tokenizer.eos_token or ""
        a_texts = [f"{self.thinking_separator}{self.answer_template.format(a)}{eos_str}" for a in answers]
        a_ids, _ = self._prepare_texts(a_texts, padding_side="right")
        a_embeds = emb_layer(a_ids)

        steps_embeds, steps_mask, steps_labels, action_targets, z_targets, _ = self._encode_hybrid_batch(
            steps_list, sep_embed=a_embeds[:, 0:1, :], questions=questions, prompts=prompts, step_lists=step_lists
        )
        L_q = q_embeds.shape[1]
        L_s = steps_embeds.shape[1]

        qs_embeds = torch.cat([q_embeds, steps_embeds], dim=1)
        qs_mask = torch.cat([q_mask, steps_mask], dim=1)
        qs_pos = get_position_ids_from_attention_mask(qs_mask)
        out = self.llm(
            inputs_embeds=qs_embeds,
            attention_mask=qs_mask,
            position_ids=qs_pos,
            use_cache=False,
            output_hidden_states=True,
        )
        h_pred = out.hidden_states[-1][:, L_q : L_q + L_s, :].float()
        tf_z = self.latent_policy(h_pred, temperature=1e-6).mean
        tf_toks = out.logits[:, L_q : L_q + L_s, :].argmax(dim=-1)

        gold_traces: List[List[Tuple[str, object]]] = []
        tf_traces: List[List[Tuple[str, object]]] = []
        for b in range(len(questions)):
            valid_idx = (steps_mask[b] == 1).nonzero(as_tuple=True)[0]
            g_b: List[Tuple[str, object]] = []
            t_b: List[Tuple[str, object]] = []
            for p in valid_idx[:-1].tolist():
                act = int(action_targets[b, p].item())
                if act == ACTION_LATENT:
                    g_b.append(("latent", z_targets[b, p]))
                    t_b.append(("latent", tf_z[b, p]))
                elif act == ACTION_DISCRETE:
                    g_tid = int(steps_labels[b, p + 1].item())
                    p_tid = int(tf_toks[b, p].item())
                    g_b.append(("discrete", g_tid))
                    t_b.append(("discrete", p_tid))
            gold_traces.append(g_b)
            tf_traces.append(t_b)
        return gold_traces, tf_traces

    @torch.no_grad()
    def latent_generate(
        self,
        questions: List[str],
        max_n_latent_forward: int = 96,
        max_new_tokens: int = 24,
        latent_temperature: float = 0.0,
        do_sample_answer: bool = False,
        greedy_eol: bool = True,
        return_latent_info: bool = False,
        return_hybrid_trace: bool = False,
    ) -> Tuple[object, ...]:
        """Autoregressive hybrid rollout emitting continuous latents and explicit discrete tokens."""
        B = len(questions)
        device = next(self.llm.parameters()).device
        emb_layer = self.llm.get_input_embeddings()
        dtype = emb_layer.weight.dtype

        suffix = self.speed_template.format(self.R) + self.thinking_separator
        q_texts = [self.question_template.format(q) + suffix for q in questions]
        q_ids, q_mask = self._prepare_texts(q_texts, padding_side="left")
        q_pos = get_position_ids_from_attention_mask(q_mask)
        q_embeds = emb_layer(q_ids)

        was_use_cache = getattr(self.llm.config, "use_cache", False)
        self.llm.config.use_cache = True
        try:
            outputs = self.llm(
                inputs_embeds=q_embeds,
                attention_mask=q_mask,
                position_ids=q_pos,
                use_cache=True,
                output_hidden_states=True,
            )
            all_inputs_embeds = [q_embeds]
            all_attention_mask = q_mask
            current_pos = q_pos[:, -1:]
            past_key_values = outputs.past_key_values
            is_done = torch.zeros((B, 1), device=device, dtype=torch.bool)
            n_latent_forward = torch.zeros((B, 1), device=device, dtype=torch.long)
            n_discrete_forward = torch.zeros((B, 1), device=device, dtype=torch.long)
            traces: List[List[Tuple[str, object]]] = [[] for _ in range(B)]

            for _ in range(max_n_latent_forward):
                h_last = outputs.hidden_states[-1][:, -1:, :].float()
                act = self.action_head(h_last[:, 0, :]).argmax(dim=-1)  # (B,)
                last_logits = outputs.logits[:, -1, :]
                if greedy_eol:
                    next_tok = last_logits.argmax(dim=-1)
                else:
                    next_tok = torch.multinomial(torch.softmax(last_logits, dim=-1), num_samples=1).squeeze(-1)

                step_stop = (act == ACTION_STOP) | ((act == ACTION_DISCRETE) & (next_tok == self.thinking_separator_id))
                is_done = is_done | step_stop.unsqueeze(1)
                if is_done.all():
                    break

                dist = self.latent_policy(h_last, temperature=max(latent_temperature, 1e-6))
                z_next = dist.mean if latent_temperature == 0.0 else dist.rsample()
                lat_embed = self.codec_in_proj(z_next.to(self.codec_in_proj.weight.dtype)).to(dtype)
                tok_embed = emb_layer(next_tok.unsqueeze(1)).to(dtype)
                is_disc = (act == ACTION_DISCRETE).view(B, 1, 1)
                step_embed = torch.where(is_disc, tok_embed, lat_embed)

                for b in range(B):
                    if not bool(is_done[b, 0].item()):
                        if int(act[b].item()) == ACTION_DISCRETE:
                            traces[b].append(("discrete", int(next_tok[b].item())))
                            n_discrete_forward[b, 0] += 1
                        else:
                            traces[b].append(("latent", z_next[b, 0].detach()))
                            n_latent_forward[b, 0] += 1

                all_inputs_embeds.append(step_embed)
                not_done_long = (~is_done).long()
                all_attention_mask = torch.cat([all_attention_mask, not_done_long], dim=1)
                current_pos = current_pos + not_done_long

                outputs = self.llm(
                    inputs_embeds=step_embed,
                    attention_mask=all_attention_mask,
                    position_ids=current_pos,
                    past_key_values=past_key_values,
                    use_cache=True,
                    output_hidden_states=True,
                )
                past_key_values = outputs.past_key_values

            sep_ids = torch.full((B, 1), self.thinking_separator_id, device=device, dtype=torch.long)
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

            gen_kwargs = {
                "max_new_tokens": max_new_tokens,
                "do_sample": do_sample_answer,
                "pad_token_id": self.tokenizer.pad_token_id,
                "eos_token_id": self.tokenizer.eos_token_id,
            }
            if do_sample_answer:
                gen_kwargs["top_p"] = 0.9
                gen_kwargs["temperature"] = 1.0

            pred_ids = self.llm.generate(
                inputs_embeds=full_embeds,
                attention_mask=compact_mask,
                **gen_kwargs,
            )
            kv_cot_lens = compact_mask.sum(dim=1)
            if return_hybrid_trace:
                return pred_ids, n_latent_forward, n_discrete_forward, traces, kv_cot_lens
            if not return_latent_info:
                return pred_ids, n_latent_forward
            z_dummy = torch.zeros((B, 0, self.d_z), device=device, dtype=torch.float32)
            return pred_ids, n_latent_forward, z_dummy, kv_cot_lens
        finally:
            self.llm.config.use_cache = was_use_cache


def decode_hybrid_traces(
    traces: Sequence[Sequence[Tuple[str, object]]],
    codec: EntropyHybridCodec,
    codec_tokenizer,
) -> List[str]:
    """Decode interleaved ('latent', z_norm) and ('discrete', tok_id) sequences into CoT strings."""
    flat_z = [
        codec.unstandardize(val)
        for tr in traces
        for kind, val in tr
        if kind == "latent"
    ]
    decoded_chunks: List[List[int]] = []
    if flat_z:
        decoded_chunks, _ = codec.decode_chunk_ids_and_text(torch.stack(flat_z, dim=0), codec_tokenizer)

    out_texts: List[str] = []
    lat_off = 0
    for tr in traces:
        ids: List[int] = []
        for kind, val in tr:
            if kind == "latent":
                ids.extend(decoded_chunks[lat_off])
                lat_off += 1
            else:
                ids.append(int(val))
        out_texts.append(codec_tokenizer.decode(ids, skip_special_tokens=True) if ids else "")
    return out_texts


def load_frozen_entropy_hybrid_codec(
    ckpt_path: str,
    device: torch.device,
    base_dtype,
    model_name_override: Optional[str] = None,
    allow_failed_gate: bool = False,
) -> EntropyHybridCodec:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if payload.get("gate_passed") is not True and not allow_failed_gate:
        raise RuntimeError(
            f"EntropyHybrid codec {ckpt_path} did not pass reconstruction gate "
            f"(gate_passed={payload.get('gate_passed')!r})."
        )
    cfg = EntropyHybridCodecConfig(**payload["cfg"])
    if model_name_override:
        cfg.model_name = model_name_override

    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM

    mods = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=0.05,
        target_modules=mods,
    )

    def _base():
        m = AutoModelForCausalLM.from_pretrained(cfg.model_name, dtype=base_dtype)
        m.config.use_cache = False
        return get_peft_model(m, lora_cfg)

    codec = EntropyHybridCodec(_base(), _base(), cfg)
    codec.load_state_dict(payload["state_dict"])
    codec.to(device).eval()
    for p in codec.parameters():
        p.requires_grad_(False)
    return codec
