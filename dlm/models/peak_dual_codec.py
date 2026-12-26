"""Track 3 (Wave 2): Peak-Dual Quantized {4, 12/16} Slot Codec & Stage-2 Generator Wrapper."""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from dlm.data.gsm8k_aug import format_prompt
from dlm.data.peak_dual import MODE_COMMIT, MODE_SETUP, PeakDualChunkStore
from dlm.models.codec_colar_gen import CodecTargetCoLaR


@dataclass
class PeakDualCodecConfig:
    model_name: str = "meta-llama/Llama-3.2-1B-Instruct"
    R: int = 5
    d_z: int = 256
    max_cot_len: int = 160
    beta: float = 0.05
    free_bits: float = 0.25
    lora_r: int = 128
    lora_alpha: int = 32
    chunk_strategy: str = "peak_dual"
    chunk_local: bool = True
    chunk_local_decode: bool = True
    use_eoc_codec: bool = True
    residual_colar: bool = False
    k_pool_queries: int = 4
    r_min: int = 2
    r_commit_max: int = 4
    r_setup_max: int = 12
    r_max: int = 12
    surprisal_tau: float = 0.0
    surprisal_tau_setup: float = 37.0
    surprisal_is_nl: bool = False
    mode_loss_weight: float = 0.1
    clause_delimited: bool = False
    clause_min_comma: int = 12


class PeakDualLatentCodec(nn.Module):
    """Chunk-local K-query pooling encoder + quantized {R=4 commit, R=12/16 setup} slot decoders."""

    def __init__(self, encoder: nn.Module, decoder: nn.Module, cfg: PeakDualCodecConfig):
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

        self.mode_head = nn.Linear(cfg.d_z, 2)
        self.mode_embed = nn.Embedding(2, hidden_size)
        self.commit_offset_pos = nn.Embedding(int(cfg.r_commit_max) + 2, hidden_size)
        self.setup_offset_pos = nn.Embedding(int(cfg.r_setup_max) + 2, hidden_size)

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

    def predict_modes(self, z_flat: torch.Tensor) -> torch.Tensor:
        if z_flat.shape[0] == 0:
            return torch.zeros((0,), device=z_flat.device, dtype=torch.long)
        logits = self.mode_head(z_flat.to(self.mode_head.weight.dtype))
        return logits.argmax(dim=-1)

    def decode_mode_logits(self, z_flat: torch.Tensor, mode: int) -> torch.Tensor:
        """Route `z_flat` (M, d_z) to fixed R=4 (commit) or fixed R=12/16 (setup) slot decoder."""
        M = z_flat.shape[0]
        device = z_flat.device
        dec_dtype = self.decoder.get_input_embeddings().weight.dtype
        max_slots = int(self.cfg.r_commit_max) if mode == MODE_COMMIT else int(self.cfg.r_setup_max)
        out_len = max_slots + 1
        if M == 0:
            v = self.decoder.get_output_embeddings().weight.shape[0] + 1
            return torch.zeros((0, out_len, v), device=device, dtype=dec_dtype)

        z_in = self.latent_in(z_flat.to(self.latent_in.weight.dtype))
        m_emb = self.mode_embed(torch.tensor(mode, device=device, dtype=torch.long)).unsqueeze(0)
        z_emb = (z_in + m_emb.to(z_in.dtype)).unsqueeze(1).to(dec_dtype)

        idx = torch.arange(out_len, device=device)
        pos_tbl = self.commit_offset_pos if mode == MODE_COMMIT else self.setup_offset_pos
        queries = pos_tbl(idx).unsqueeze(0).expand(M, -1, -1).to(dec_dtype)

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

    def compute_peak_dual_loss(
        self,
        chunks: List[List[int]],
        modes: List[int],
        pad_id: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        z, _, stats = self.encode_chunk_list(chunks, pad_id=pad_id)
        device = z.device
        if not chunks:
            zero = torch.tensor(0.0, device=device, requires_grad=True)
            return zero, zero.detach(), {**stats, "mode_acc": zero.detach()}

        mode_t = torch.tensor(modes, device=device, dtype=torch.long)
        mode_logits = self.mode_head(z.to(self.mode_head.weight.dtype)).float()
        mode_loss = F.cross_entropy(mode_logits, mode_t)
        mode_acc = (mode_logits.argmax(dim=-1) == mode_t).float().mean().detach()

        ce_sum = torch.tensor(0.0, device=device)
        tok_count = 0
        for mode_val, max_slots in ((MODE_COMMIT, int(self.cfg.r_commit_max)), (MODE_SETUP, int(self.cfg.r_setup_max))):
            idxs = [i for i, m in enumerate(modes) if m == mode_val]
            if not idxs:
                continue
            idx_t = torch.tensor(idxs, device=device, dtype=torch.long)
            out_len = max_slots + 1
            logits = self.decode_mode_logits(z[idx_t], mode=mode_val)
            labels = torch.full((len(idxs), out_len), -100, device=device, dtype=torch.long)
            for row_i, orig_i in enumerate(idxs):
                ch_trim = chunks[orig_i][:max_slots]
                seq = ch_trim + [self.eoc_token_id]
                labels[row_i, : len(seq)] = torch.tensor(seq, device=device, dtype=torch.long)
            n_valid = int((labels != -100).sum().item())
            if n_valid > 0:
                ce_sum = ce_sum + F.cross_entropy(
                    logits.float().reshape(-1, logits.shape[-1]),
                    labels.reshape(-1),
                    ignore_index=-100,
                    reduction="sum",
                )
                tok_count += n_valid

        recon_loss = ce_sum / max(1, tok_count)
        total_loss = recon_loss + stats["reg_loss"] + float(self.cfg.mode_loss_weight) * mode_loss
        stats_out = {**stats, "mode_loss": mode_loss.detach(), "mode_acc": mode_acc}
        return total_loss, recon_loss.detach(), stats_out

    @torch.no_grad()
    def decode_chunk_ids_and_text(
        self,
        z_flat: torch.Tensor,
        tokenizer,
        modes: Optional[Sequence[int]] = None,
    ) -> Tuple[List[List[int]], str]:
        """Decode chunk latents using quantized R=4 (commit) or R=12/16 (setup) slot decoders."""
        M = z_flat.shape[0]
        if M == 0:
            return [], ""
        if modes is None:
            mode_list = [int(x) for x in self.predict_modes(z_flat).cpu().tolist()]
        else:
            mode_list = [int(x) for x in modes]

        eos_id = getattr(tokenizer, "eos_token_id", None)
        eoc_id = self.eoc_token_id
        chunks_out: List[List[int]] = [[] for _ in range(M)]

        for mode_val, max_slots in ((MODE_COMMIT, int(self.cfg.r_commit_max)), (MODE_SETUP, int(self.cfg.r_setup_max))):
            idxs = [i for i, m in enumerate(mode_list) if m == mode_val]
            if not idxs:
                continue
            idx_t = torch.tensor(idxs, device=z_flat.device, dtype=torch.long)
            logits = self.decode_mode_logits(z_flat[idx_t], mode=mode_val)
            pred_ids = logits.argmax(dim=-1).cpu().tolist()
            for row, orig_i in zip(pred_ids, idxs):
                trimmed: List[int] = []
                for tid in row:
                    tid_i = int(tid)
                    if tid_i == eoc_id or (eos_id is not None and tid_i == eos_id) or tid_i >= eoc_id:
                        break
                    trimmed.append(tid_i)
                    if len(trimmed) >= max_slots:
                        break
                chunks_out[orig_i] = trimmed

        flat_out = [tid for ch in chunks_out for tid in ch]
        return chunks_out, tokenizer.decode(flat_out, skip_special_tokens=True)


class PeakDualCodecTargetCoLaR(CodecTargetCoLaR):
    """Stage-2 CoLaR generator wrapper using PeakDualChunkStore for chunk targets."""

    def __init__(self, *args, peak_dual_store: PeakDualChunkStore, **kwargs):
        super().__init__(*args, **kwargs)
        self.peak_dual_store = peak_dual_store

    def _encode_steps_with_frozen_codec(
        self,
        steps_list: List[str],
        sep_embed: torch.Tensor,
        rng: Optional[random.Random] = None,
        questions: Optional[List[str]] = None,
        prompts: Optional[List[str]] = None,
        step_lists: Optional[List[List[str]]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = len(steps_list)
        device = sep_embed.device
        dtype = sep_embed.dtype
        H = sep_embed.shape[-1]
        py_rng = rng or random
        c_pad = self.codec_tokenizer.pad_token_id if self.codec_tokenizer.pad_token_id is not None else 0

        tau_t = float(self.codec.cfg.surprisal_tau)
        tau_s = float(self.codec.cfg.surprisal_tau_setup)
        r_min = int(self.codec.cfg.r_min)
        r_commit = int(self.codec.cfg.r_commit_max)
        r_setup = int(self.codec.cfg.r_setup_max)
        is_nl = bool(self.codec.cfg.surprisal_is_nl)
        clause_delimited = bool(getattr(self.codec.cfg, "clause_delimited", False))
        clause_min_comma = int(getattr(self.codec.cfg, "clause_min_comma", 12))

        chunk_id_lists: List[List[List[int]]] = []
        for b, s in enumerate(steps_list):
            p_b = prompts[b] if prompts is not None else format_prompt(questions[b] if questions is not None else "")
            ex_steps = list(step_lists[b]) if step_lists is not None else ([s] if s and s.strip() else [])
            chs, _ = self.peak_dual_store.get_chunks_and_modes(
                p_b,
                ex_steps,
                tokenizer=self.codec_tokenizer,
                tau_tail=tau_t,
                tau_setup=tau_s,
                r_min=r_min,
                r_commit_max=r_commit,
                r_setup_max=r_setup,
                is_nl=is_nl,
                clause_delimited=clause_delimited,
                clause_min_comma=clause_min_comma,
            )
            chunk_id_lists.append(chs)

        max_chunks = 1 + max((len(ch) for ch in chunk_id_lists), default=0)
        steps_mask = torch.zeros((B, max_chunks), device=device, dtype=torch.long)
        steps_labels = torch.full((B, max_chunks), -100, device=device, dtype=torch.long)
        z_input = torch.zeros((B, max_chunks, self.d_z), device=device, dtype=torch.float32)
        z_targets = torch.zeros((B, max_chunks, self.d_z), device=device, dtype=torch.float32)
        is_sep_pos = torch.zeros((B, max_chunks), device=device, dtype=torch.bool)

        flat_chunks = [ch for chs in chunk_id_lists for ch in chs]
        with torch.no_grad():
            z_flat = self.codec.encode_chunk_list_standardized(flat_chunks, pad_id=c_pad).float()
            z_sep = self.codec.encode_chunk_list_standardized([[self.codec_sep_id]], pad_id=c_pad)[0].float()

        z_cot_per_ex: List[torch.Tensor] = []
        offset = 0
        for chs in chunk_id_lists:
            n_ch = len(chs)
            z_cot_per_ex.append(z_flat[offset : offset + n_ch])
            offset += n_ch

        for b, chunks in enumerate(chunk_id_lists):
            n_ch = len(chunks)
            pad_left = max_chunks - (1 + n_ch)
            steps_mask[b, pad_left:] = 1
            is_sep_pos[b, pad_left] = True
            steps_labels[b, pad_left] = self.thinking_separator_id

            z_ex = z_cot_per_ex[b]
            for j, ch_ids in enumerate(chunks):
                pos = pad_left + 1 + j
                steps_labels[b, pos] = py_rng.choice(ch_ids)
                z_input[b, pos] = z_ex[j]

            for j in range(n_ch):
                z_targets[b, pad_left + j] = z_ex[j]
            z_targets[b, pad_left + n_ch] = z_sep

        steps_embeds = self.codec_in_proj(z_input.to(self.codec_in_proj.weight.dtype)).to(dtype)
        sep_b = sep_embed.expand(B, max_chunks, H)
        steps_embeds = torch.where(is_sep_pos.unsqueeze(-1), sep_b, steps_embeds)
        return steps_embeds, steps_mask, steps_labels, z_targets


def load_frozen_peak_dual_codec(
    ckpt_path: str,
    device: torch.device,
    base_dtype,
    model_name_override: Optional[str] = None,
    allow_failed_gate: bool = False,
) -> PeakDualLatentCodec:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if payload.get("gate_passed") is not True and not allow_failed_gate:
        raise RuntimeError(
            f"PeakDual codec checkpoint {ckpt_path} did not pass reconstruction gate (gate_passed={payload.get('gate_passed')!r})."
        )
    cfg = PeakDualCodecConfig(**payload["cfg"])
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

    codec = PeakDualLatentCodec(_base(), _base(), cfg)
    codec.load_state_dict(payload["state_dict"])
    codec.to(device).eval()
    for p in codec.parameters():
        p.requires_grad_(False)
    return codec
