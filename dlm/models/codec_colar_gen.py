"""CoLaR-recipe Stage-2 generator trained on frozen chunk-local codec latents as targets."""
from __future__ import annotations

import math
import random
import re
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from dlm.data.chunking import build_codec_chunks
from dlm.data.gsm8k_aug import format_prompt
from dlm.models.llm_codec import LLMLatentCodec
from dlm.models.phase2_colar import LatentPolicy, get_position_ids_from_attention_mask

_STEP_TOKEN_SPLIT_RE = re.compile(r"<<[^<>]+>>|«[^«»]+»|\S+")
_SENTENCE_SPLIT_RE = re.compile(r"[^.?!\n]+[.?!]?")


class CodecTargetCoLaR(nn.Module):
    """Train a CoLaR-recipe causal generator targeting frozen LLMLatentCodec latents."""

    def __init__(
        self,
        llm: nn.Module,
        tokenizer,
        codec: LLMLatentCodec,
        codec_tokenizer,
        embeds_std: float = 0.018,
        ce_weight: float = 1.0,
        embed_modeling_weight: float = 1.0,
        entropy_weight: float = -1e-6,
        lp_intermediate_size: int = 2048,
        deterministic: bool = False,
        max_cot_len: int = 160,
        max_q_len: int = 512,
        surprisal_store: Optional[object] = None,
    ):
        super().__init__()
        self.llm = llm
        self.tokenizer = tokenizer
        self.codec = codec
        self.codec_tokenizer = codec_tokenizer
        self.surprisal_store = surprisal_store
        for p in self.codec.parameters():
            p.requires_grad_(False)
        self.codec.eval()

        self.R = int(codec.cfg.R)
        self.d_z = int(codec.cfg.d_z)
        self.residual_colar = bool(getattr(codec.cfg, "residual_colar", False))
        self.embeds_std = float(getattr(codec.cfg, "embeds_std", embeds_std)) if self.residual_colar else embeds_std
        self.ce_weight = ce_weight
        self.embed_modeling_weight = embed_modeling_weight
        self.entropy_weight = entropy_weight
        self.max_cot_len = max_cot_len
        self.max_q_len = max_q_len

        self.question_template = "Question: {} Let's think step by step:"
        self.speed_template = "(Thinking speed: {})"
        self.thinking_separator = "###"
        self.thinking_separator_id = tokenizer.convert_tokens_to_ids(self.thinking_separator)
        assert self.thinking_separator_id is not None and self.thinking_separator_id != tokenizer.unk_token_id, (
            "Tokenizer must map '###' to a single non-UNK token ID"
        )
        self.codec_sep_id = codec_tokenizer.convert_tokens_to_ids(self.thinking_separator)
        assert self.codec_sep_id is not None and self.codec_sep_id != getattr(codec_tokenizer, "unk_token_id", None)
        self.answer_template = "Answer:{}"

        hidden_size = llm.config.hidden_size
        if self.residual_colar:
            self.codec_in_proj: nn.Module = nn.Identity()
        else:
            self.codec_in_proj = nn.Linear(self.d_z, hidden_size)
            nn.init.normal_(self.codec_in_proj.weight, std=embeds_std / math.sqrt(self.d_z))
            nn.init.zeros_(self.codec_in_proj.bias)

        self.latent_policy = LatentPolicy(
            feature_size=hidden_size,
            intermediate_size=lp_intermediate_size,
            deterministic=deterministic,
            out_dim=self.d_z,
        )

    def train(self, mode: bool = True):
        """Keep the frozen Stage-1 codec deterministic even across generator train/eval toggles."""
        super().train(mode)
        self.codec.eval()
        return self

    def _prepare_texts(self, texts: List[str], padding_side: str) -> Tuple[torch.Tensor, torch.Tensor]:
        orig_side = getattr(self.tokenizer, "padding_side", "right")
        self.tokenizer.padding_side = padding_side
        try:
            enc = self.tokenizer(
                texts,
                return_tensors="pt",
                add_special_tokens=False,
                padding=True,
            )
        finally:
            self.tokenizer.padding_side = orig_side
        device = next(self.llm.parameters()).device
        return enc["input_ids"].to(device), enc["attention_mask"].to(device)

    def _encode_steps_with_frozen_codec(
        self,
        steps_list: List[str],
        sep_embed: torch.Tensor,
        rng: Optional[random.Random] = None,
        questions: Optional[List[str]] = None,
        prompts: Optional[List[str]] = None,
        step_lists: Optional[List[List[str]]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode batch CoT steps via frozen codec into left-padded inputs + shifted d_z targets."""
        B = len(steps_list)
        device = sep_embed.device
        dtype = sep_embed.dtype
        H = sep_embed.shape[-1]
        R = self.R
        py_rng = rng or random
        c_pad = self.codec_tokenizer.pad_token_id if self.codec_tokenizer.pad_token_id is not None else 0

        strategy = getattr(self.codec.cfg, "chunk_strategy", "fixed")
        is_surprisal = strategy in ("step_aligned_surprisal", "unaligned_surprisal", "tail_surprisal")
        use_eoc = bool(getattr(self.codec.cfg, "use_eoc_codec", False))
        use_var_chunks = bool(
            getattr(self.codec.cfg, "chunk_local_decode", False)
            or self.residual_colar
            or strategy == "compute_aware"
            or is_surprisal
            or use_eoc
        )

        chunk_id_lists: List[List[List[int]]] = []
        raw_tok_lists: List[List[int]] = []
        if use_var_chunks:
            c_expr = int(getattr(self.codec.cfg, "c_expr", 12))
            c_res = int(getattr(self.codec.cfg, "c_res", 4))
            tau_s = float(getattr(self.codec.cfg, "surprisal_tau", 0.0))
            tau_setup_s = float(getattr(self.codec.cfg, "surprisal_tau_setup", 40.0))
            r_min_s = int(getattr(self.codec.cfg, "r_min", 2))
            r_max_s = int(getattr(self.codec.cfg, "r_max", 8))
            r_tail_max_s = int(getattr(self.codec.cfg, "r_tail_max", 6))
            is_nl_s = bool(getattr(self.codec.cfg, "surprisal_is_nl", False))
            for b, s in enumerate(steps_list):
                if is_surprisal:
                    if self.surprisal_store is None:
                        raise ValueError(f"surprisal_store is required on CodecTargetCoLaR for strategy={strategy!r}")
                    p_b = prompts[b] if prompts is not None else format_prompt(questions[b] if questions is not None else "")
                    ex_steps = list(step_lists[b]) if step_lists is not None else ([s] if s and s.strip() else [])
                    chunk_id_lists.append(
                        self.surprisal_store.get_chunks(
                            p_b,
                            ex_steps,
                            strategy=strategy,
                            tau=tau_s,
                            r_min=r_min_s,
                            r_max=r_max_s,
                            is_nl=is_nl_s,
                            tokenizer=self.codec_tokenizer,
                            tau_setup=tau_setup_s,
                            r_tail_max=r_tail_max_s,
                        )
                    )
                    continue
                if step_lists is not None:
                    ex_steps = list(step_lists[b])
                elif strategy == "compute_aware" and s and s.strip():
                    if "<<" in s or "«" in s:
                        ex_steps = _STEP_TOKEN_SPLIT_RE.findall(s)
                    elif "\n" in s:
                        ex_steps = [ln.strip() for ln in s.splitlines() if ln.strip()]
                    else:
                        ex_steps = [m.strip() for m in _SENTENCE_SPLIT_RE.findall(s) if m.strip()]
                else:
                    ex_steps = [s] if s and s.strip() else []
                chunk_id_lists.append(
                    build_codec_chunks(
                        ex_steps,
                        self.codec_tokenizer,
                        strategy=strategy,
                        R=R,
                        c_expr=c_expr,
                        c_res=c_res,
                        max_cot_len=self.max_cot_len,
                    )
                )
        else:
            for s in steps_list:
                t_ids = (
                    list(self.codec_tokenizer.encode(s, add_special_tokens=False))[: self.max_cot_len]
                    if s and s.strip()
                    else []
                )
                raw_tok_lists.append(t_ids)
                chunk_id_lists.append([t_ids[i : i + R] for i in range(0, len(t_ids), R)])

        # Sequence of steps has Chunk 0 ('###') followed by len(chunks) compressed chunks.
        max_chunks = 1 + max((len(ch) for ch in chunk_id_lists), default=0)
        steps_mask = torch.zeros((B, max_chunks), device=device, dtype=torch.long)
        steps_labels = torch.full((B, max_chunks), -100, device=device, dtype=torch.long)

        z_input = torch.zeros((B, max_chunks, self.d_z), device=device, dtype=torch.float32)
        z_targets = torch.zeros((B, max_chunks, self.d_z), device=device, dtype=torch.float32)
        is_sep_pos = torch.zeros((B, max_chunks), device=device, dtype=torch.bool)

        if use_var_chunks:
            flat_chunks = [ch for chs in chunk_id_lists for ch in chs]
            with torch.no_grad():
                z_flat = self.codec.encode_chunk_list_standardized(flat_chunks, pad_id=c_pad).float()
                if self.residual_colar:
                    z_sep = sep_embed[0, 0].detach().float() / self.embeds_std
                else:
                    z_sep = self.codec.encode_chunk_list_standardized([[self.codec_sep_id]], pad_id=c_pad)[0].float()
            z_cot_per_ex: List[torch.Tensor] = []
            offset = 0
            for chs in chunk_id_lists:
                n_ch = len(chs)
                z_cot_per_ex.append(z_flat[offset : offset + n_ch])
                offset += n_ch
        else:
            # Pad all CoT token sequences to a uniform multiple of R for a single batched codec forward.
            max_cot_toks = max((len(t) for t in raw_tok_lists), default=0)
            max_cot_chunks = (max_cot_toks + R - 1) // R
            pad_cot_len = max(R, max_cot_chunks * R)
            cot_ids = torch.full((B, pad_cot_len), c_pad, device=device, dtype=torch.long)
            cot_mask = torch.zeros((B, pad_cot_len), device=device, dtype=torch.long)
            for b, t_ids in enumerate(raw_tok_lists):
                if t_ids:
                    cot_ids[b, : len(t_ids)] = torch.tensor(t_ids, device=device, dtype=torch.long)
                    cot_mask[b, : len(t_ids)] = 1

            qc_ids, qc_mask = None, None
            if getattr(self.codec.cfg, "causal_with_question", False):
                q_codec_texts = list(prompts) if prompts is not None else [format_prompt(q) for q in (questions or [""] * B)]
                orig_c_side = getattr(self.codec_tokenizer, "padding_side", "right")
                self.codec_tokenizer.padding_side = "right"
                try:
                    qc_enc = self.codec_tokenizer(
                        q_codec_texts,
                        return_tensors="pt",
                        add_special_tokens=True,
                        padding=True,
                    )
                finally:
                    self.codec_tokenizer.padding_side = orig_c_side
                qc_ids = qc_enc["input_ids"][:, : self.max_q_len].to(device)
                qc_mask = qc_enc["attention_mask"][:, : self.max_q_len].to(device)

            with torch.no_grad():
                z_cot_all = self.codec.encode_standardized(
                    cot_ids, cot_mask, q_ids=qc_ids, q_mask=qc_mask
                ).float()  # (B, pad_cot_len//R, d_z)

                sep_ids = torch.full((1, R), c_pad, device=device, dtype=torch.long)
                sep_mask = torch.zeros((1, R), device=device, dtype=torch.long)
                sep_ids[0, 0] = self.codec_sep_id
                sep_mask[0, 0] = 1
                z_sep = self.codec.encode_standardized(sep_ids, sep_mask)[0, 0].float()  # (d_z,)
            z_cot_per_ex = [z_cot_all[b, : len(chunk_id_lists[b])] for b in range(B)]

        for b, chunks in enumerate(chunk_id_lists):
            n_ch = len(chunks)
            n_tot = 1 + n_ch
            pad_left = max_chunks - n_tot

            steps_mask[b, pad_left:] = 1
            # Chunk 0 ('###')
            is_sep_pos[b, pad_left] = True
            steps_labels[b, pad_left] = self.thinking_separator_id

            z_ex = z_cot_per_ex[b]
            for j, ch_ids in enumerate(chunks):
                pos = pad_left + 1 + j
                steps_labels[b, pos] = py_rng.choice(ch_ids)
                z_input[b, pos] = z_ex[j]

            # Shifted targets: position p predicts chunk p+1 latent (or z_sep at final CoT chunk).
            for j in range(n_ch):
                z_targets[b, pad_left + j] = z_ex[j]
            z_targets[b, pad_left + n_ch] = z_sep

        if self.residual_colar:
            # Identity in token-embedding space: unstandardize unit z back to CoLaR embedding scale.
            steps_embeds = (z_input * self.embeds_std).to(dtype)
        else:
            # Map non-separator latent inputs through trainable codec_in_proj (with gradients enabled!).
            steps_embeds = self.codec_in_proj(z_input.to(self.codec_in_proj.weight.dtype)).to(dtype)
        sep_b = sep_embed.expand(B, max_chunks, H)
        steps_embeds = torch.where(is_sep_pos.unsqueeze(-1), sep_b, steps_embeds)
        return steps_embeds, steps_mask, steps_labels, z_targets

    @torch.no_grad()
    def teacher_forced_latents(
        self,
        questions: List[str],
        steps_list: List[str],
        answers: List[str],
        prompts: Optional[List[str]] = None,
        step_lists: Optional[List[List[str]]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(gold_z, tf_z, z_mask)` aligned 1-to-1 with real CoT chunks (excluding Chunk 0 '###')."""
        B = len(questions)
        device = next(self.llm.parameters()).device
        emb_layer = self.llm.get_input_embeddings()

        q_texts = [f"{self.question_template.format(q)}{self.speed_template.format(self.R)}" for q in questions]
        q_ids, q_mask = self._prepare_texts(q_texts, padding_side="left")
        q_embeds = emb_layer(q_ids)

        eos_str = self.tokenizer.eos_token or ""
        a_texts = [f"{self.thinking_separator}{self.answer_template.format(a)}{eos_str}" for a in answers]
        a_ids, a_mask = self._prepare_texts(a_texts, padding_side="right")
        a_embeds = emb_layer(a_ids)

        steps_embeds, steps_mask, _, z_targets = self._encode_steps_with_frozen_codec(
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
        tf_pred = self.latent_policy(h_pred, temperature=1e-6).mean  # position p predicts chunk p+1

        gold_rows, tf_rows, mask_rows = [], [], []
        max_real = max(1, L_s - 1)
        for b in range(B):
            valid_idx = (steps_mask[b] == 1).nonzero(as_tuple=True)[0]
            real_idx = valid_idx[1:] if valid_idx.numel() > 1 else valid_idx[:0]
            n_r = real_idx.numel()
            pad_r = max_real - n_r
            pred_idx = (real_idx - 1).clamp(min=0)
            g_b = torch.cat([z_targets[b, pred_idx], torch.zeros((pad_r, self.d_z), device=device, dtype=torch.float32)], dim=0)
            t_b = torch.cat([tf_pred[b, pred_idx], torch.zeros((pad_r, self.d_z), device=device, dtype=torch.float32)], dim=0)
            m_b = torch.cat(
                [torch.ones(n_r, device=device, dtype=torch.long), torch.zeros(pad_r, device=device, dtype=torch.long)],
                dim=0,
            )
            gold_rows.append(g_b)
            tf_rows.append(t_b)
            mask_rows.append(m_b)

        return torch.stack(gold_rows, dim=0), torch.stack(tf_rows, dim=0), torch.stack(mask_rows, dim=0)

    def forward(
        self,
        questions: List[str],
        steps_list: List[str],
        answers: List[str],
        rng: Optional[random.Random] = None,
        prompts: Optional[List[str]] = None,
        step_lists: Optional[List[List[str]]] = None,
    ) -> Dict[str, torch.Tensor]:
        emb_layer = self.llm.get_input_embeddings()

        q_texts = [f"{self.question_template.format(q)}{self.speed_template.format(self.R)}" for q in questions]
        q_ids, q_mask = self._prepare_texts(q_texts, padding_side="left")
        q_embeds = emb_layer(q_ids)

        eos_str = self.tokenizer.eos_token or ""
        a_texts = [f"{self.thinking_separator}{self.answer_template.format(a)}{eos_str}" for a in answers]
        a_ids, a_mask = self._prepare_texts(a_texts, padding_side="right")
        a_embeds = emb_layer(a_ids)

        steps_embeds, steps_mask, steps_labels, z_targets = self._encode_steps_with_frozen_codec(
            steps_list,
            sep_embed=a_embeds[:, 0:1, :],
            rng=rng,
            questions=questions,
            prompts=prompts,
            step_lists=step_lists,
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
        dists = self.latent_policy(steps_hidden)
        pred_z = dists.rsample()
        lat_mse = F.mse_loss(pred_z, z_targets.detach(), reduction="none").mean(dim=-1)
        entropy = dists.entropy().mean(dim=-1)

        mask_f = steps_mask.float().clamp(min=0.0)
        denom = mask_f.sum().clamp(min=1.0)
        embed_modeling_loss = (lat_mse * mask_f).sum() / denom
        entropy_mean = (entropy * mask_f).sum() / denom

        total_loss = (
            self.ce_weight * ce_loss
            + self.embed_modeling_weight * embed_modeling_loss
            + self.entropy_weight * entropy_mean
        )
        return {
            "total_loss": total_loss,
            "ce_loss": ce_loss.detach(),
            "embed_modeling_loss": embed_modeling_loss.detach(),
            "entropy": entropy_mean.detach(),
            "n_tokens": attention_mask.sum().detach(),
        }

    @torch.no_grad()
    def latent_generate(
        self,
        questions: List[str],
        max_n_latent_forward: int = 160,
        max_new_tokens: int = 24,
        latent_temperature: float = 0.0,
        do_sample_answer: bool = False,
        greedy_eol: bool = True,
        return_latent_info: bool = False,
    ) -> Tuple[torch.Tensor, ...]:
        """CoLaR-recipe autoregressive rollout emitting frozen-codec-space latents until '###'."""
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
            all_z_latents: List[torch.Tensor] = []
            all_attention_mask = q_mask
            current_pos = q_pos[:, -1:]
            past_key_values = outputs.past_key_values
            is_done = torch.zeros((B, 1), device=device, dtype=torch.bool)
            n_latent_forward = torch.zeros((B, 1), device=device, dtype=torch.long)

            for _ in range(max_n_latent_forward):
                h_last = outputs.hidden_states[-1][:, -1:, :].float()
                dist = self.latent_policy(h_last, temperature=max(latent_temperature, 1e-6))
                z_next = dist.mean if latent_temperature == 0.0 else dist.rsample()
                if self.residual_colar:
                    lat_embed = (z_next * self.embeds_std).to(dtype)
                else:
                    lat_embed = self.codec_in_proj(z_next.to(self.codec_in_proj.weight.dtype)).to(dtype)

                all_inputs_embeds.append(lat_embed)
                all_z_latents.append(z_next)
                not_done_long = (~is_done).long()
                all_attention_mask = torch.cat([all_attention_mask, not_done_long], dim=1)
                current_pos = current_pos + not_done_long
                n_latent_forward += not_done_long

                outputs = self.llm(
                    inputs_embeds=lat_embed,
                    attention_mask=all_attention_mask,
                    position_ids=current_pos,
                    past_key_values=past_key_values,
                    use_cache=True,
                    output_hidden_states=True,
                )
                past_key_values = outputs.past_key_values

                last_logits = outputs.logits[:, -1]
                if greedy_eol:
                    next_tok = last_logits.argmax(dim=-1, keepdim=True)
                else:
                    probs = torch.softmax(last_logits, dim=-1)
                    next_tok = torch.multinomial(probs, num_samples=1)

                is_done = is_done | (next_tok == self.thinking_separator_id)
                if is_done.all():
                    break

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
            if not return_latent_info:
                return pred_ids, n_latent_forward

            z_seq = (
                torch.cat(all_z_latents, dim=1)
                if all_z_latents
                else torch.zeros((B, 0, self.d_z), device=device, dtype=torch.float32)
            )
            kv_cot_lens = compact_mask.sum(dim=1)
            return pred_ids, n_latent_forward, z_seq, kv_cot_lens
        finally:
            self.llm.config.use_cache = was_use_cache
