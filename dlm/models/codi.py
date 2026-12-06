"""CODI: Compressing Chain-of-Thought into Continuous Space via Self-Distillation.

Implements Shen et al. (2025, arXiv:2502.21074) for Llama-3.2-1B-Instruct with:
  - Joint Teacher SFT (explicit CoT -> Answer) & Student SFT (<bot> -> n_latents -> <eot> -> Answer)
  - 2-layer GELU + LayerNorm latent projector (`prj`) across continuous thought steps
  - Multi-layer smooth-L1 hidden-state distillation on the final answer prompt token (':'),
    normalized by teacher hidden-state standard deviation (with zero mid-sequence padding).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from dlm.models.phase2_colar import get_position_ids_from_attention_mask


class CODI(nn.Module):
    """Self-distilled continuous CoT model (fixed `n_latents` thoughts, default 6)."""

    def __init__(
        self,
        llm: nn.Module,
        tokenizer,
        n_latents: int = 6,
        student_weight: float = 1.0,
        teacher_weight: float = 1.0,
        kd_weight: float = 20.0,
        use_proj: bool = True,
        answer_prefix: str = "Answer:",
    ):
        super().__init__()
        self.llm = llm
        self.tokenizer = tokenizer
        self.n_latents = max(1, int(n_latents))
        self.student_weight = float(student_weight)
        self.teacher_weight = float(teacher_weight)
        self.kd_weight = float(kd_weight)
        self.use_proj = bool(use_proj)
        self.question_template = "Question: {} Let's think step by step:"
        self.answer_prefix = answer_prefix

        self.prefix_ids: List[int] = list(tokenizer.encode(answer_prefix, add_special_tokens=False))
        assert len(self.prefix_ids) >= 1, f"Answer prefix {answer_prefix!r} must tokenize to >=1 token"
        # Distillation probes the final prefix token (':') right before answer generation.
        self.student_distill_offset = len(self.prefix_ids)  # relative to [<eot>, *prefix_ids, ...]

        hidden_size = int(llm.config.hidden_size)
        self.bot_embed = nn.Parameter(torch.randn(1, 1, hidden_size, dtype=torch.float32) * 0.02)
        self.eot_embed = nn.Parameter(torch.randn(1, 1, hidden_size, dtype=torch.float32) * 0.02)

        if self.use_proj:
            self.prj: nn.Module = nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.GELU(),
                nn.Linear(hidden_size, hidden_size),
                nn.LayerNorm(hidden_size),
            )
        else:
            self.prj = nn.Identity()

    def get_input_embeddings(self):
        return self.llm.get_input_embeddings()

    def _pad_id(self) -> int:
        return self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0

    def _eos_id(self) -> int:
        return self.tokenizer.eos_token_id if self.tokenizer.eos_token_id is not None else self._pad_id()

    def _build_teacher_inputs(
        self,
        q_ids_list: List[List[int]],
        steps_list: List[str],
        answers: List[str],
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, List[int]]:
        """Right-pad [Q, steps, prefix, answer, eos] with zero mid-sequence PAD tokens."""
        pad_id = self._pad_id()
        eos_id = self._eos_id()
        seqs: List[List[int]] = []
        lbls: List[List[int]] = []
        distill_indices: List[int] = []

        for q_ids, step_str, ans in zip(q_ids_list, steps_list, answers):
            s_clean = " ".join(s.strip() for s in step_str.splitlines() if s.strip())
            s_ids = list(self.tokenizer.encode(s_clean, add_special_tokens=False)) if s_clean else []
            a_ids = list(self.tokenizer.encode(str(ans).strip(), add_special_tokens=False)) + [eos_id]
            seq = q_ids + s_ids + self.prefix_ids + a_ids
            lbl = ([-100] * len(q_ids)) + s_ids + self.prefix_ids + a_ids
            distill_indices.append(len(q_ids) + len(s_ids) + len(self.prefix_ids) - 1)
            seqs.append(seq)
            lbls.append(lbl)

        max_len = max(len(s) for s in seqs)
        B = len(seqs)
        t_ids = torch.full((B, max_len), pad_id, device=device, dtype=torch.long)
        t_mask = torch.zeros((B, max_len), device=device, dtype=torch.long)
        t_lbl = torch.full((B, max_len), -100, device=device, dtype=torch.long)
        for b, (s, l) in enumerate(zip(seqs, lbls)):
            n = len(s)
            t_ids[b, :n] = torch.tensor(s, device=device, dtype=torch.long)
            t_mask[b, :n] = 1
            t_lbl[b, :n] = torch.tensor(l, device=device, dtype=torch.long)
        t_pos = get_position_ids_from_attention_mask(t_mask)
        return t_ids, t_mask, t_pos, t_lbl, distill_indices

    def _left_pad_questions(
        self,
        q_ids_list: List[List[int]],
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        pad_id = self._pad_id()
        max_q = max(len(q) for q in q_ids_list)
        B = len(q_ids_list)
        q_ids = torch.full((B, max_q), pad_id, device=device, dtype=torch.long)
        q_mask = torch.zeros((B, max_q), device=device, dtype=torch.long)
        for b, q in enumerate(q_ids_list):
            n = len(q)
            q_ids[b, max_q - n :] = torch.tensor(q, device=device, dtype=torch.long)
            q_mask[b, max_q - n :] = 1
        return q_ids, q_mask

    def _build_student_answer_inputs(
        self,
        answers: List[str],
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Right-pad [prefix, answer, eos] (excluding <eot>) and labels matching it."""
        pad_id = self._pad_id()
        eos_id = self._eos_id()
        seqs = [
            self.prefix_ids + list(self.tokenizer.encode(str(a).strip(), add_special_tokens=False)) + [eos_id]
            for a in answers
        ]
        max_a = max(len(s) for s in seqs)
        B = len(seqs)
        a_ids = torch.full((B, max_a), pad_id, device=device, dtype=torch.long)
        a_mask = torch.zeros((B, max_a), device=device, dtype=torch.long)
        a_lbl = torch.full((B, max_a), -100, device=device, dtype=torch.long)
        for b, s in enumerate(seqs):
            n = len(s)
            t = torch.tensor(s, device=device, dtype=torch.long)
            a_ids[b, :n] = t
            a_mask[b, :n] = 1
            a_lbl[b, :n] = t
        return a_ids, a_mask, a_lbl

    def _can_use_cache(self) -> bool:
        return not bool(getattr(self.llm, "is_gradient_checkpointing", False))

    def _run_student_thoughts(
        self,
        prefix_embeds: torch.Tensor,
        prefix_mask: torch.Tensor,
        prefix_pos: torch.Tensor,
        dtype: torch.dtype,
        use_cache: bool,
        latents_out: Optional[List[torch.Tensor]] = None,
    ) -> Tuple[Optional[object], Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
        """Run `<bot>` + `n_latents` recurrent thoughts via KV cache or full-sequence fallback."""
        B = prefix_embeds.shape[0]
        device = prefix_embeds.device
        one_mask = torch.ones((B, 1), device=device, dtype=torch.long)

        if use_cache:
            out = self.llm(
                inputs_embeds=prefix_embeds,
                attention_mask=prefix_mask,
                position_ids=prefix_pos,
                use_cache=True,
                output_hidden_states=True,
            )
            past_kv = out.past_key_values
            cur_mask = prefix_mask
            cur_pos = prefix_pos[:, -1:]
            z = self.prj(out.hidden_states[-1][:, -1:, :].float()).to(dtype)

            for _ in range(self.n_latents):
                if latents_out is not None:
                    latents_out.append(z)
                cur_mask = torch.cat([cur_mask, one_mask], dim=1)
                cur_pos = cur_pos + 1
                out = self.llm(
                    inputs_embeds=z,
                    attention_mask=cur_mask,
                    position_ids=cur_pos,
                    past_key_values=past_kv,
                    use_cache=True,
                    output_hidden_states=True,
                )
                past_kv = out.past_key_values
                z = self.prj(out.hidden_states[-1][:, -1:, :].float()).to(dtype)
            return past_kv, None, cur_mask, cur_pos

        # Gradient-checkpointing-safe fallback when `use_cache=False`: concatenate thoughts.
        cur_embeds = prefix_embeds
        cur_mask = prefix_mask
        cur_pos_full = prefix_pos
        out = self.llm(
            inputs_embeds=cur_embeds,
            attention_mask=cur_mask,
            position_ids=cur_pos_full,
            use_cache=False,
            output_hidden_states=True,
        )
        z = self.prj(out.hidden_states[-1][:, -1:, :].float()).to(dtype)
        for _ in range(self.n_latents):
            if latents_out is not None:
                latents_out.append(z)
            cur_embeds = torch.cat([cur_embeds, z], dim=1)
            cur_mask = torch.cat([cur_mask, one_mask], dim=1)
            cur_pos_full = torch.cat([cur_pos_full, cur_pos_full[:, -1:] + 1], dim=1)
            out = self.llm(
                inputs_embeds=cur_embeds,
                attention_mask=cur_mask,
                position_ids=cur_pos_full,
                use_cache=False,
                output_hidden_states=True,
            )
            z = self.prj(out.hidden_states[-1][:, -1:, :].float()).to(dtype)
        return None, cur_embeds, cur_mask, cur_pos_full

    @torch.no_grad()
    def extract_student_latents(self, questions: List[str]) -> torch.Tensor:
        """Roll out `[Q, <bot>]` and return the `n_latents` student thought embeddings `(B, K, H)`."""
        B = len(questions)
        emb_layer = self.get_input_embeddings()
        device = emb_layer.weight.device
        dtype = emb_layer.weight.dtype

        q_ids_list = [
            list(self.tokenizer.encode(self.question_template.format(q.strip()), add_special_tokens=False))
            for q in questions
        ]
        q_ids, q_mask = self._left_pad_questions(q_ids_list, device=device)
        q_embeds = emb_layer(q_ids)
        bot = self.bot_embed.to(dtype).expand(B, 1, -1)
        prefix_embeds = torch.cat([q_embeds, bot], dim=1)
        prefix_mask = torch.cat([q_mask, torch.ones((B, 1), device=device, dtype=torch.long)], dim=1)
        prefix_pos = get_position_ids_from_attention_mask(prefix_mask)

        latents_out: List[torch.Tensor] = []
        was_cache = getattr(self.llm.config, "use_cache", False)
        self.llm.config.use_cache = True
        try:
            self._run_student_thoughts(
                prefix_embeds, prefix_mask, prefix_pos, dtype=dtype, use_cache=True, latents_out=latents_out
            )
        finally:
            self.llm.config.use_cache = was_cache
        return torch.cat(latents_out, dim=1) if latents_out else q_embeds[:, :0, :]

    def forward(
        self,
        questions: List[str],
        steps_list: List[str],
        answers: List[str],
    ) -> Dict[str, torch.Tensor]:
        B = len(questions)
        emb_layer = self.get_input_embeddings()
        device = emb_layer.weight.device
        dtype = emb_layer.weight.dtype

        q_ids_list = [
            list(self.tokenizer.encode(self.question_template.format(q.strip()), add_special_tokens=False))
            for q in questions
        ]

        # 1. Teacher forward on [Q, steps, Answer:, ans, eos]
        t_ids, t_mask, t_pos, t_lbl, t_distill_idx = self._build_teacher_inputs(
            q_ids_list, steps_list, answers, device=device
        )
        t_out = self.llm(
            input_ids=t_ids,
            attention_mask=t_mask,
            position_ids=t_pos,
            labels=t_lbl,
            use_cache=False,
            output_hidden_states=True,
        )
        teacher_loss = t_out.loss
        # Hidden states across all transformer layers (exclude embedding layer 0): (B, n_layers, T, H)
        t_stack = torch.stack(t_out.hidden_states[1:], dim=1)
        b_idx = torch.arange(B, device=device)
        t_distill = t_stack[b_idx, :, torch.tensor(t_distill_idx, device=device), :]  # (B, n_layers, H)

        # 2. Student forward: [left-pad Q, <bot>] -> n_latents thoughts -> [<eot>, Answer:, ans, eos]
        q_ids, q_mask = self._left_pad_questions(q_ids_list, device=device)
        q_embeds = emb_layer(q_ids)
        bot = self.bot_embed.to(dtype).expand(B, 1, -1)
        prefix_embeds = torch.cat([q_embeds, bot], dim=1)
        if self.training and not prefix_embeds.requires_grad:
            prefix_embeds = prefix_embeds.requires_grad_(True)
        prefix_mask = torch.cat([q_mask, torch.ones((B, 1), device=device, dtype=torch.long)], dim=1)
        prefix_pos = get_position_ids_from_attention_mask(prefix_mask)

        use_cache = self._can_use_cache()
        was_cache = getattr(self.llm.config, "use_cache", False)
        self.llm.config.use_cache = use_cache
        try:
            past_kv, full_embeds, cur_mask, cur_pos = self._run_student_thoughts(
                prefix_embeds, prefix_mask, prefix_pos, dtype=dtype, use_cache=use_cache
            )

            a_ids, a_mask, a_lbl = self._build_student_answer_inputs(answers, device=device)
            a_embeds = emb_layer(a_ids)
            eot = self.eot_embed.to(dtype).expand(B, 1, -1)
            stu_tail_embeds = torch.cat([eot, a_embeds], dim=1)
            stu_tail_mask = torch.cat([torch.ones((B, 1), device=device, dtype=torch.long), a_mask], dim=1)
            stu_lbl = torch.cat([torch.full((B, 1), -100, device=device, dtype=torch.long), a_lbl], dim=1)

            if use_cache:
                full_stu_mask = torch.cat([cur_mask, stu_tail_mask], dim=1)
                tail_pos = cur_pos + torch.cumsum(stu_tail_mask, dim=1)
                s_out = self.llm(
                    inputs_embeds=stu_tail_embeds,
                    attention_mask=full_stu_mask,
                    position_ids=tail_pos,
                    past_key_values=past_kv,
                    labels=stu_lbl,
                    use_cache=False,
                    output_hidden_states=True,
                )
                s_distill_pos = self.student_distill_offset
            else:
                assert full_embeds is not None
                prefix_thought_len = full_embeds.shape[1]
                all_embeds = torch.cat([full_embeds, stu_tail_embeds], dim=1)
                full_stu_mask = torch.cat([cur_mask, stu_tail_mask], dim=1)
                tail_pos = cur_pos[:, -1:] + torch.cumsum(stu_tail_mask, dim=1)
                all_pos = torch.cat([cur_pos, tail_pos], dim=1)
                all_lbl = torch.cat(
                    [torch.full((B, prefix_thought_len), -100, device=device, dtype=torch.long), stu_lbl],
                    dim=1,
                )
                s_out = self.llm(
                    inputs_embeds=all_embeds,
                    attention_mask=full_stu_mask,
                    position_ids=all_pos,
                    labels=all_lbl,
                    use_cache=False,
                    output_hidden_states=True,
                )
                s_distill_pos = prefix_thought_len + self.student_distill_offset
        finally:
            self.llm.config.use_cache = was_cache

        student_loss = s_out.loss
        s_stack = torch.stack(s_out.hidden_states[1:], dim=1)
        s_distill = s_stack[:, :, s_distill_pos, :]

        # 3. Teacher-normalized smooth-L1 distillation across all non-embedding layers
        t_det = t_distill.detach().float()
        t_std = t_det.std().clamp(min=1e-6)
        kd_loss = F.smooth_l1_loss(s_distill.float(), t_det) / t_std

        total_loss = (
            self.student_weight * student_loss
            + self.teacher_weight * teacher_loss
            + self.kd_weight * kd_loss
        )
        return {
            "total_loss": total_loss,
            "student_loss": student_loss.detach(),
            "teacher_loss": teacher_loss.detach(),
            "kd_loss": kd_loss.detach(),
        }

    @torch.no_grad()
    def codi_generate(
        self,
        questions: List[str],
        max_new_tokens: int = 24,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Greedy student rollout: [Q, <bot>] -> n_latents thoughts -> [<eot>, Answer:] -> greedy answer."""
        B = len(questions)
        emb_layer = self.get_input_embeddings()
        device = emb_layer.weight.device
        dtype = emb_layer.weight.dtype

        q_ids_list = [
            list(self.tokenizer.encode(self.question_template.format(q.strip()), add_special_tokens=False))
            for q in questions
        ]
        q_ids, q_mask = self._left_pad_questions(q_ids_list, device=device)
        q_embeds = emb_layer(q_ids)
        bot = self.bot_embed.to(dtype).expand(B, 1, -1)
        prefix_embeds = torch.cat([q_embeds, bot], dim=1)
        prefix_mask = torch.cat([q_mask, torch.ones((B, 1), device=device, dtype=torch.long)], dim=1)
        prefix_pos = get_position_ids_from_attention_mask(prefix_mask)

        was_cache = getattr(self.llm.config, "use_cache", False)
        self.llm.config.use_cache = True
        try:
            past_kv, _, cur_mask, cur_pos = self._run_student_thoughts(
                prefix_embeds, prefix_mask, prefix_pos, dtype=dtype, use_cache=True
            )
            eot = self.eot_embed.to(dtype).expand(B, 1, -1)
            pref_t = torch.tensor(self.prefix_ids, device=device, dtype=torch.long).unsqueeze(0).expand(B, -1)
            pref_embeds = emb_layer(pref_t)
            prompt_tail_embeds = torch.cat([eot, pref_embeds], dim=1)
            tail_len = prompt_tail_embeds.shape[1]
            tail_mask = torch.ones((B, tail_len), device=device, dtype=torch.long)
            cur_mask = torch.cat([cur_mask, tail_mask], dim=1)
            tail_pos = cur_pos + torch.cumsum(tail_mask, dim=1)

            out = self.llm(
                inputs_embeds=prompt_tail_embeds,
                attention_mask=cur_mask,
                position_ids=tail_pos,
                past_key_values=past_kv,
                use_cache=True,
            )
            past_kv = out.past_key_values
            cur_pos = tail_pos[:, -1:]
            # Match CoLaR/Token-MTP KV-cache accounting: count prompt + latents + answer prefix before decoding answer tokens.
            pre_answer_kv_lens = cur_mask.sum(dim=1)

            eos_id = self._eos_id()
            pad_id = self._pad_id()
            gen_tokens: List[torch.Tensor] = []
            finished = torch.zeros((B, 1), device=device, dtype=torch.bool)
            next_tok = out.logits[:, -1].argmax(dim=-1, keepdim=True)
            gen_tokens.append(next_tok)
            finished = finished | (next_tok == eos_id)

            for _ in range(max_new_tokens - 1):
                if finished.all():
                    break
                cur_mask = torch.cat([cur_mask, torch.ones((B, 1), device=device, dtype=torch.long)], dim=1)
                cur_pos = cur_pos + 1
                next_emb = emb_layer(next_tok)
                out = self.llm(
                    inputs_embeds=next_emb,
                    attention_mask=cur_mask,
                    position_ids=cur_pos,
                    past_key_values=past_kv,
                    use_cache=True,
                )
                past_kv = out.past_key_values
                next_tok = out.logits[:, -1].argmax(dim=-1, keepdim=True)
                next_tok = torch.where(finished, torch.full_like(next_tok, pad_id), next_tok)
                gen_tokens.append(next_tok)
                finished = finished | (next_tok == eos_id)
        finally:
            self.llm.config.use_cache = was_cache

        pred_ids = torch.cat(gen_tokens, dim=1) if gen_tokens else torch.empty((B, 0), device=device, dtype=torch.long)
        n_lat = torch.full((B, 1), self.n_latents, device=device, dtype=torch.long)
        return pred_ids, n_lat, pre_answer_kv_lens
