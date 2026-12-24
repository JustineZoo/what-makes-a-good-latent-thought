"""Phase 1b & Track M: LoRA LLM Latent Codec and Autoregressive Flow-Matching Generator."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from dlm.models.heads import MARHead


@dataclass
class LLMCodecConfig:
    model_name: str = "meta-llama/Llama-3.2-1B-Instruct"
    R: int = 4
    d_z: int = 256
    max_cot_len: int = 160
    beta: float = 0.05
    free_bits: float = 0.25
    lora_r: int = 128
    lora_alpha: int = 32
    chunk_local: bool = False
    causal_with_question: bool = False
    residual_colar: bool = False
    lambda_res: float = 0.0
    embeds_std: float = 0.018
    chunk_strategy: str = "fixed"
    c_expr: int = 12
    c_res: int = 4
    chunk_local_decode: bool = False
    use_eoc_codec: bool = False
    k_pool_queries: int = 4
    r_min: int = 2
    r_max: int = 8
    r_tail_max: int = 6
    surprisal_tau: float = 0.0
    surprisal_tau_setup: float = 40.0
    surprisal_is_nl: bool = False


class LLMLatentCodec(nn.Module):
    """Two-stage continuous latent codec built on a LoRA-adapted causal LLM."""

    def __init__(self, encoder: nn.Module, decoder: nn.Module, cfg: LLMCodecConfig):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.cfg = cfg

        hidden_size = encoder.config.hidden_size
        self.use_chunk_local_decode = bool(
            cfg.chunk_local_decode
            or cfg.residual_colar
            or cfg.chunk_strategy == "compute_aware"
            or cfg.use_eoc_codec
        )
        if cfg.use_eoc_codec:
            cfg.chunk_local = True
            k_q = max(1, int(cfg.k_pool_queries))
            n_heads = 8 if hidden_size % 8 == 0 else (4 if hidden_size % 4 == 0 else 1)
            self.pool_queries = nn.Parameter(torch.randn(1, k_q, hidden_size) * 0.02)
            self.pool_norm = nn.LayerNorm(hidden_size)
            self.pool_attn = nn.MultiheadAttention(embed_dim=hidden_size, num_heads=n_heads, batch_first=True)
            self.pool_proj = nn.Linear(k_q * hidden_size, hidden_size)
            self.eoc_head = nn.Linear(hidden_size, 1)
            nn.init.normal_(self.eoc_head.weight, std=0.02)
            nn.init.zeros_(self.eoc_head.bias)
            dec_vocab = getattr(decoder.config, "vocab_size", None) or decoder.get_output_embeddings().weight.shape[0]
            self.eoc_token_id = int(dec_vocab)
        else:
            self.eoc_token_id = None

        if cfg.residual_colar:
            cfg.chunk_local = True
            cfg.d_z = hidden_size
            self.to_residual = nn.Linear(hidden_size, hidden_size)
            nn.init.normal_(self.to_residual.weight, std=(cfg.embeds_std * 0.01) / math.sqrt(hidden_size))
            nn.init.zeros_(self.to_residual.bias)
            self.latent_in: nn.Module = nn.Identity()
            z_mean_init = torch.zeros(hidden_size)
            z_std_init = torch.full((hidden_size,), cfg.embeds_std)
        else:
            self.to_mu = nn.Linear(hidden_size, cfg.d_z)
            self.to_logvar = nn.Linear(hidden_size, cfg.d_z)
            nn.init.constant_(self.to_logvar.bias, -4.0)
            self.latent_in = nn.Linear(cfg.d_z, hidden_size)
            z_mean_init = torch.zeros(cfg.d_z)
            z_std_init = torch.ones(cfg.d_z)

        max_chunks = (cfg.max_cot_len + max(1, cfg.R) - 1) // max(1, cfg.R) + 4
        self.chunk_pos = nn.Embedding(max_chunks, hidden_size)
        if cfg.use_eoc_codec:
            n_offsets = max(cfg.R, cfg.c_expr, cfg.c_res, cfg.r_max, int(getattr(cfg, "r_tail_max", 6))) + 2
        else:
            n_offsets = max(cfg.R, cfg.c_expr, cfg.c_res) + 2 if self.use_chunk_local_decode else cfg.R
        self.offset_pos = nn.Embedding(n_offsets, hidden_size)

        self.register_buffer("z_mean", z_mean_init)
        self.register_buffer("z_std", z_std_init)

    def _encode_active_chunks(
        self, chunk_ids: torch.Tensor, chunk_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode flattened (N, L_c) chunks independently via deduplicated chunk-local forward.

        Returns `(pooled_flat, base_pool_flat, active_mask)` in `(N, H)` float32 + `(N,)` bool.
        """
        hidden_size = self.encoder.config.hidden_size
        n_total = chunk_ids.shape[0]
        device = chunk_ids.device
        pooled_flat = torch.zeros((n_total, hidden_size), device=device, dtype=torch.float32)
        base_flat = torch.zeros((n_total, hidden_size), device=device, dtype=torch.float32)
        active = chunk_mask.sum(dim=-1) > 0
        if not active.any():
            return pooled_flat, base_flat, active

        act_ids = chunk_ids[active]
        act_mask = chunk_mask[active]
        pairs = torch.cat([act_ids, act_mask], dim=1)
        uniq_pairs, inv = torch.unique(pairs, dim=0, return_inverse=True)
        half = act_ids.shape[1]
        u_ids = uniq_pairs[:, :half]
        u_mask = uniq_pairs[:, half:]

        if getattr(self.cfg, "use_eoc_codec", False):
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
        else:
            out = self.encoder(
                input_ids=u_ids,
                attention_mask=u_mask,
                output_hidden_states=True,
            )
            h_uniq = out.hidden_states[-1].float()
            m_uniq = u_mask.unsqueeze(-1).float()
            denom_uniq = u_mask.sum(dim=-1, keepdim=True).float().clamp(min=1.0)
            pooled_uniq = (h_uniq * m_uniq).sum(dim=1) / denom_uniq
        pooled_flat[active] = pooled_uniq[inv]

        u_emb = self.encoder.get_input_embeddings()(u_ids).float()
        m_uniq = u_mask.unsqueeze(-1).float()
        denom_uniq = u_mask.sum(dim=-1, keepdim=True).float().clamp(min=1.0)
        base_uniq = (u_emb * m_uniq).sum(dim=1) / (denom_uniq.sqrt() + 1e-5)
        base_flat[active] = base_uniq[inv]
        return pooled_flat, base_flat, active

    def encode_chunk_list(
        self, chunks: List[List[int]], pad_id: int = 0
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Encode variable-length active chunks (M, L_c) independently -> `(z, mu, stats)`."""
        device = next(self.encoder.parameters()).device
        d_z = self.cfg.d_z
        if not chunks:
            empty = torch.zeros((0, d_z), device=device, dtype=torch.float32)
            zero = torch.tensor(0.0, device=device)
            return empty, empty, {"reg_loss": zero, "rel_res_rms": zero, "res_ratio": zero}

        max_len = max(len(c) for c in chunks)
        c_ids = torch.full((len(chunks), max_len), pad_id, device=device, dtype=torch.long)
        c_mask = torch.zeros((len(chunks), max_len), device=device, dtype=torch.long)
        for i, ch in enumerate(chunks):
            if ch:
                c_ids[i, : len(ch)] = torch.tensor(ch, device=device, dtype=torch.long)
                c_mask[i, : len(ch)] = 1

        pooled, base_emb, active = self._encode_active_chunks(c_ids, c_mask)
        if self.cfg.residual_colar:
            delta = self.to_residual(pooled.to(self.to_residual.weight.dtype)).float()
            z = base_emb + delta
            act_delta = delta[active] if active.any() else delta
            act_base = base_emb[active] if active.any() else base_emb
            norm_mse = (act_delta / self.cfg.embeds_std).pow(2).mean()
            res_ratio = (
                act_delta.norm(dim=-1) / act_base.norm(dim=-1).clamp(min=1e-6)
            ).mean().detach()
            stats = {
                "reg_loss": self.cfg.lambda_res * norm_mse,
                "norm_mse": norm_mse.detach(),
                "res_ratio": res_ratio,
            }
            return z, z, stats

        mu = self.to_mu(pooled.to(self.to_mu.weight.dtype)).float()
        logvar = self.to_logvar(pooled.to(self.to_logvar.weight.dtype)).float().clamp(-8.0, 8.0)
        std = torch.exp(0.5 * logvar)
        z = mu + std * torch.randn_like(std) if self.training else mu
        # Mask empty [] chunks out of KL and latent outputs to match residual_colar handling.
        if not active.all():
            act_f = active.unsqueeze(-1).float()
            z = z * act_f
            mu = mu * act_f
        kl_elem = 0.5 * (mu.pow(2) + logvar.exp() - 1.0 - logvar)
        act_kl = kl_elem[active] if active.any() else kl_elem
        # Per-element mean KL (matches per-dim free_bits clamp; differs from rate.py's sum-over-dims by d_z).
        kl_loss = torch.clamp(act_kl, min=self.cfg.free_bits).mean()
        zero = torch.tensor(0.0, device=device)
        return z, mu, {"reg_loss": self.cfg.beta * kl_loss, "kl_loss": kl_loss.detach(), "res_ratio": zero}

    @torch.no_grad()
    def encode_chunk_list_standardized(
        self, chunks: List[List[int]], pad_id: int = 0
    ) -> torch.Tensor:
        _, mu, _ = self.encode_chunk_list(chunks, pad_id=pad_id)
        return (mu - self.z_mean.float()) / self.z_std.float()

    def decode_chunk_logits(self, z_flat: torch.Tensor, out_len: int) -> torch.Tensor:
        """Pure chunk-local decode: reconstruct `out_len` tokens from each chunk latent `z_flat` (M, d_z)."""
        M = z_flat.shape[0]
        device = z_flat.device
        dec_dtype = self.decoder.get_input_embeddings().weight.dtype
        use_eoc = bool(getattr(self.cfg, "use_eoc_codec", False))
        if M == 0:
            v = self.decoder.get_output_embeddings().weight.shape[0] + (1 if use_eoc else 0)
            return torch.zeros((0, out_len, v), device=device, dtype=dec_dtype)

        z_in = self._map_latent_in(z_flat)
        z_emb = z_in.unsqueeze(1).to(dec_dtype)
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
        if use_eoc:
            eoc_logit = self.eoc_head(h_target.to(self.eoc_head.weight.dtype)).to(vocab_logits.dtype)
            return torch.cat([vocab_logits, eoc_logit], dim=-1)
        return vocab_logits

    @torch.no_grad()
    def decode_chunk_ids_and_text(
        self,
        z_flat: torch.Tensor,
        tokenizer,
        max_decode_len: Optional[int] = None,
    ) -> Tuple[List[List[int]], str]:
        """Decode chunk latents `(M, d_z)` to chunk token IDs (truncated at `<EOC>`/eos) and joined text."""
        if z_flat.shape[0] == 0:
            return [], ""
        use_eoc = bool(getattr(self.cfg, "use_eoc_codec", False))
        if use_eoc:
            out_len = max_decode_len or (int(self.cfg.r_max) + 1)
            max_tokens = int(self.cfg.r_max)
        else:
            out_len = max_decode_len or (max(self.cfg.R, self.cfg.c_expr, self.cfg.c_res) + 1)
            max_tokens = out_len
        logits = self.decode_chunk_logits(z_flat, out_len=out_len)
        pred_ids = logits.argmax(dim=-1).cpu().tolist()
        eos_id = getattr(tokenizer, "eos_token_id", None)
        eoc_id = self.eoc_token_id if use_eoc else None
        chunks_out: List[List[int]] = []
        flat_out: List[int] = []
        for row in pred_ids:
            trimmed = []
            for tid in row:
                tid_i = int(tid)
                if eoc_id is not None and tid_i == eoc_id:
                    break
                if eos_id is not None and tid_i == eos_id:
                    break
                if eoc_id is not None and tid_i >= eoc_id:
                    break
                trimmed.append(tid_i)
                if len(trimmed) >= max_tokens:
                    break
            chunks_out.append(trimmed)
            flat_out.extend(trimmed)
        return chunks_out, tokenizer.decode(flat_out, skip_special_tokens=True)

    def compute_chunk_local_loss(
        self, chunks: List[List[int]], eos_id: int, pad_id: int = 0
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Train chunk-local encoder + decoder directly on a batch of active chunks."""
        z, _, stats = self.encode_chunk_list(chunks, pad_id=pad_id)
        if not chunks:
            zero = torch.tensor(0.0, device=z.device, requires_grad=True)
            return zero, zero.detach(), stats
        use_eoc = bool(getattr(self.cfg, "use_eoc_codec", False))
        if use_eoc:
            out_len = int(self.cfg.r_max) + 1
            stop_id = int(self.eoc_token_id)
            max_ch = int(self.cfg.r_max)
        else:
            out_len = max(len(c) for c in chunks) + 1
            stop_id = eos_id
            max_ch = out_len - 1
        logits = self.decode_chunk_logits(z, out_len=out_len)
        labels = torch.full((len(chunks), out_len), -100, device=z.device, dtype=torch.long)
        for i, ch in enumerate(chunks):
            ch_trim = ch[:max_ch]
            seq = ch_trim + [stop_id]
            labels[i, : len(seq)] = torch.tensor(seq, device=z.device, dtype=torch.long)
        recon_loss = F.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]),
            labels.reshape(-1),
            ignore_index=-100,
        )
        total_loss = recon_loss + stats["reg_loss"]
        return total_loss, recon_loss.detach(), stats

    def encode_posterior(
        self,
        cot_ids: torch.Tensor,
        cot_mask: torch.Tensor,
        q_ids: Optional[torch.Tensor] = None,
        q_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode (B, L_cot) token IDs -> (mu, logvar) of shape (B, m, d_z)."""
        B, L = cot_ids.shape
        R = self.cfg.R
        pad = (-L) % R
        if pad > 0:
            pad_id = getattr(self.encoder.config, "pad_token_id", 0) or 0
            cot_ids = F.pad(cot_ids, (0, pad), value=pad_id)
            cot_mask = F.pad(cot_mask, (0, pad), value=0)

        m = cot_ids.shape[1] // R
        if getattr(self.cfg, "chunk_local", False):
            # Isolate each R-token chunk independently so encoder sees ONLY its own chunk.
            chunk_ids = cot_ids.reshape(B * m, R)
            chunk_mask = cot_mask.reshape(B * m, R)
            pooled_flat, base_flat, _ = self._encode_active_chunks(chunk_ids, chunk_mask)
            if getattr(self.cfg, "residual_colar", False):
                delta_flat = self.to_residual(pooled_flat.to(self.to_residual.weight.dtype)).float()
                z = (base_flat + delta_flat).view(B, m, -1)
                return z, torch.full_like(z, -20.0)
            pooled = pooled_flat.view(B, m, -1).to(self.to_mu.weight.dtype)
        else:
            if getattr(self.cfg, "causal_with_question", False) and q_ids is not None and q_mask is not None:
                # Left-align question padding so active [q | cot] tokens are contiguous with causal masking.
                pad_id = getattr(self.encoder.config, "pad_token_id", 0) or 0
                L_q = q_ids.shape[1]
                q_left_ids = torch.full((B, L_q), pad_id, device=cot_ids.device, dtype=q_ids.dtype)
                q_left_mask = torch.zeros((B, L_q), device=cot_ids.device, dtype=q_mask.dtype)
                for b in range(B):
                    valid = q_mask[b].bool()
                    n_v = int(valid.sum().item())
                    if n_v > 0:
                        q_left_ids[b, L_q - n_v :] = q_ids[b][valid]
                        q_left_mask[b, L_q - n_v :] = 1
                full_ids = torch.cat([q_left_ids, cot_ids], dim=1)
                full_mask = torch.cat([q_left_mask, cot_mask], dim=1)
                pos_ids = (full_mask.long().cumsum(-1) - 1).clamp(min=0)
                out = self.encoder(
                    input_ids=full_ids,
                    attention_mask=full_mask,
                    position_ids=pos_ids,
                    output_hidden_states=True,
                )
                h = out.hidden_states[-1][:, L_q:, :]  # (B, m*R, H)
            else:
                out = self.encoder(
                    input_ids=cot_ids,
                    attention_mask=cot_mask,
                    output_hidden_states=True,
                )
                h = out.hidden_states[-1]  # (B, m*R, H)
            mask_view = cot_mask.view(B, m, R, 1).to(h.dtype)
            counts = mask_view.sum(dim=2).clamp(min=1.0)
            pooled = (h.view(B, m, R, -1) * mask_view).sum(dim=2) / counts  # (B, m, H)
        if not torch.is_autocast_enabled():
            pooled = pooled.to(self.to_mu.weight.dtype)
        mu = self.to_mu(pooled)
        logvar = self.to_logvar(pooled).clamp(-8.0, 8.0)
        return mu, logvar

    @torch.no_grad()
    def encode_standardized(
        self,
        cot_ids: torch.Tensor,
        cot_mask: torch.Tensor,
        q_ids: Optional[torch.Tensor] = None,
        q_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        mu, _ = self.encode_posterior(cot_ids, cot_mask, q_ids=q_ids, q_mask=q_mask)
        return (mu - self.z_mean) / self.z_std

    def unstandardize(self, z_norm: torch.Tensor) -> torch.Tensor:
        return z_norm * self.z_std + self.z_mean

    def _map_latent_in(self, z: torch.Tensor) -> torch.Tensor:
        if isinstance(self.latent_in, nn.Identity):
            return z
        return self.latent_in(z.to(self.latent_in.weight.dtype))

    def decode_logits(
        self,
        z: torch.Tensor,
        q_ids: torch.Tensor,
        q_mask: torch.Tensor,
        out_len: int,
    ) -> torch.Tensor:
        """Reconstruct out_len CoT tokens from latents z (B, m, d_z) and question."""
        B, m, _ = z.shape
        device = z.device
        q_emb = self.decoder.get_input_embeddings()(q_ids)
        z_emb = self._map_latent_in(z).to(q_emb.dtype)

        idx = torch.arange(out_len, device=device)
        q_queries = self.chunk_pos(idx // self.cfg.R) + self.offset_pos(idx % self.cfg.R)
        q_queries = q_queries.unsqueeze(0).expand(B, -1, -1).to(q_emb.dtype)

        seq_emb = torch.cat([q_emb, z_emb, q_queries], dim=1)
        extra_len = seq_emb.shape[1] - q_emb.shape[1]
        extra_mask = torch.ones((B, extra_len), device=device, dtype=q_mask.dtype)
        seq_mask = torch.cat([q_mask, extra_mask], dim=1)
        pos_ids = (seq_mask.long().cumsum(-1) - 1).clamp(min=0)

        out = self.decoder(
            inputs_embeds=seq_emb,
            attention_mask=seq_mask,
            position_ids=pos_ids,
            output_hidden_states=True,
        )
        h_target = out.hidden_states[-1][:, -out_len:, :]
        return self.decoder.get_output_embeddings()(h_target)

    def compute_loss(
        self,
        q_ids: torch.Tensor,
        q_mask: torch.Tensor,
        cot_ids: torch.Tensor,
        cot_mask: torch.Tensor,
        labels: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode_posterior(cot_ids, cot_mask, q_ids=q_ids, q_mask=q_mask)
        std = torch.exp(0.5 * logvar)
        z = mu + std * torch.randn_like(std) if self.training else mu

        logits = self.decode_logits(z, q_ids, q_mask, out_len=labels.shape[1])
        recon_loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            labels.reshape(-1),
            ignore_index=-100,
        )
        kl_elem = 0.5 * (mu.pow(2) + logvar.exp() - 1.0 - logvar)
        kl_loss = torch.clamp(kl_elem, min=self.cfg.free_bits).mean()
        total_loss = recon_loss + self.cfg.beta * kl_loss
        return total_loss, recon_loss.detach(), kl_loss.detach()


class LLMLatentGenerator(nn.Module):
    """Causal LLM + LoRA with MAR rectified-flow head over frozen codec latents."""

    def __init__(
        self,
        backbone: nn.Module,
        d_z: int = 256,
        head_inner_steps: int = 4,
    ):
        super().__init__()
        self.backbone = backbone
        self.d_z = d_z
        self.head_inner_steps = head_inner_steps

        hidden_size = backbone.config.hidden_size
        self.bos_latent = nn.Parameter(torch.randn(1, 1, hidden_size) * 0.02)
        self.in_proj = nn.Linear(d_z, hidden_size)
        self.out_proj = nn.Linear(hidden_size, d_z)
        self.head = MARHead(d=d_z)

    def _predict_cond(
        self, q_ids: torch.Tensor, q_mask: torch.Tensor, prefix_z: Optional[torch.Tensor], n_steps: int
    ) -> torch.Tensor:
        B = q_ids.shape[0]
        q_emb = self.backbone.get_input_embeddings()(q_ids)
        bos = self.bos_latent.expand(B, 1, -1).to(q_emb.dtype)
        parts = [q_emb, bos]
        if prefix_z is not None and prefix_z.shape[1] > 0:
            parts.append(self.in_proj(prefix_z).to(q_emb.dtype))
        seq_emb = torch.cat(parts, dim=1)
        extra_len = seq_emb.shape[1] - q_emb.shape[1]
        extra_mask = torch.ones((B, extra_len), device=q_ids.device, dtype=q_mask.dtype)
        seq_mask = torch.cat([q_mask, extra_mask], dim=1)
        pos_ids = (seq_mask.long().cumsum(-1) - 1).clamp(min=0)

        out = self.backbone(
            inputs_embeds=seq_emb,
            attention_mask=seq_mask,
            position_ids=pos_ids,
            output_hidden_states=True,
        )
        h = out.hidden_states[-1][:, -n_steps:, :]
        return self.out_proj(h.float())

    def fit_step(
        self, q_ids: torch.Tensor, q_mask: torch.Tensor, target_z: torch.Tensor
    ) -> torch.Tensor:
        B, m, _ = target_z.shape
        prefix = target_z[:, :-1, :] if m > 1 else None
        cond = self._predict_cond(q_ids, q_mask, prefix, n_steps=m)
        return self.head.loss(cond.reshape(B * m, self.d_z), target_z.reshape(B * m, self.d_z))

    @torch.no_grad()
    def teacher_forced_sample(
        self, q_ids: torch.Tensor, q_mask: torch.Tensor, target_z: torch.Tensor, steps: Optional[int] = None
    ) -> torch.Tensor:
        """Position 0 is first-emission probe (no prefix); 1..m-1 are teacher-forced."""
        B, m, _ = target_z.shape
        prefix = target_z[:, :-1, :] if m > 1 else None
        cond = self._predict_cond(q_ids, q_mask, prefix, n_steps=m)
        n_flow = steps or self.head_inner_steps
        return self.head.sample(cond.reshape(B * m, self.d_z), steps=n_flow).view(B, m, self.d_z)

    @torch.no_grad()
    def sample(
        self, q_ids: torch.Tensor, q_mask: torch.Tensor, n_latents: int, steps: Optional[int] = None
    ) -> torch.Tensor:
        """Free-running autoregressive latent rollout from question alone."""
        B = q_ids.shape[0]
        n_flow = steps or self.head_inner_steps
        q_emb = self.backbone.get_input_embeddings()(q_ids)
        seq_emb = torch.cat([q_emb, self.bos_latent.expand(B, 1, -1).to(q_emb.dtype)], dim=1)
        seq_mask = torch.cat(
            [q_mask, torch.ones((B, 1), device=q_ids.device, dtype=q_mask.dtype)], dim=1
        )

        emitted = []
        for _ in range(n_latents):
            pos_ids = (seq_mask.long().cumsum(-1) - 1).clamp(min=0)
            out = self.backbone(
                inputs_embeds=seq_emb,
                attention_mask=seq_mask,
                position_ids=pos_ids,
                output_hidden_states=True,
            )
            h_last = out.hidden_states[-1][:, -1, :].float()
            z_next = self.head.sample(self.out_proj(h_last), steps=n_flow)
            emitted.append(z_next)
            z_step_emb = self.in_proj(z_next).unsqueeze(1).to(q_emb.dtype)
            seq_emb = torch.cat([seq_emb, z_step_emb], dim=1)
            seq_mask = torch.cat(
                [seq_mask, torch.ones((B, 1), device=q_ids.device, dtype=q_mask.dtype)], dim=1
            )
        return torch.stack(emitted, dim=1)
