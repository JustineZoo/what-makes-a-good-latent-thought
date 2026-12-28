"""CODI: Compressing Chain-of-Thought into Continuous Space via Self-Distillation.

Implements Shen et al. (2025, arXiv:2502.21074v3) and official `zhenyi4/codi` (`2c23146`) with two
explicit recipes:
  - `recipe="faithful"` (default for new training in `train_codi.py`):
      * Excludes final CoT step (`include_last_cot=False`, paper §3.5 / Table 2)
      * Per-layer teacher-std-normalized SmoothL1 distillation over all hidden states (incl. layer 0,
        paper §3.5 / official `src/model.py`)
      * BOS-prepended question prompt (`use_bos=True`), `"The answer is: {ans}"` with leading space,
        dataset-matched newline delimiters (`use_newline_delims=True` on ProntoQA/ProsQA, `False` on GSM8K)
      * Exact pre-answer distill token position: `' '` for numeric (`' 42' -> [' ', '42']`, matching
        official `src/model.py`), `':'` for space-fused answers (`' True' -> [' True']`, matching
        paper §3.4 / Fig. A1 and fixing official git's Llama-3.2 boolean position bug)
      * Frozen resized `<bot>`/`<eot>` embeddings (`orig_vocab_size + 1, +2`) + 2-layer GELU + LayerNorm `prj`
      * Greedy generation starting from `[<eot>]` (official `test.py`), slicing off dummy vocab tokens
      * Preserves full `attention_mask` + explicit `position_ids` (equivalent to official `fix_attn_mask=True`)
  - `recipe="legacy"` (default constructor arg for backward-compatible loading of earlier checkpoints).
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
        answer_prefix: Optional[str] = None,
        recipe: str = "legacy",
        include_last_cot: Optional[bool] = None,
        use_bos: Optional[bool] = None,
        per_layer_std: Optional[bool] = None,
        include_embed_layer_kd: Optional[bool] = None,
        prj_dim: Optional[int] = None,
        prj_dropout: float = 0.0,
        prj_no_ln: bool = False,
        freeze_special_embeds: Optional[bool] = None,
        use_newline_delims: Optional[bool] = None,
        leading_space_answer: Optional[bool] = None,
        generate_from_eot: Optional[bool] = None,
        protocol: str = "v1",
        orig_vocab_size: Optional[int] = None,
        pad_token_id: Optional[int] = None,
    ):
        super().__init__()
        if recipe not in ("legacy", "faithful"):
            raise ValueError(f"Unsupported CODI recipe: {recipe!r} (expected 'faithful' or 'legacy')")
        faithful = recipe == "faithful"

        self.llm = llm
        self.tokenizer = tokenizer
        self.recipe = recipe
        self.n_latents = max(1, int(n_latents))
        self.student_weight = float(student_weight)
        self.teacher_weight = float(teacher_weight)
        self.kd_weight = float(kd_weight)
        self.use_proj = bool(use_proj)
        self.include_last_cot = (not faithful) if include_last_cot is None else bool(include_last_cot)
        self.use_bos = faithful if use_bos is None else bool(use_bos)
        self.per_layer_std = faithful if per_layer_std is None else bool(per_layer_std)
        self.include_embed_layer_kd = faithful if include_embed_layer_kd is None else bool(include_embed_layer_kd)
        self.prj_dropout = float(prj_dropout)
        self.prj_no_ln = bool(prj_no_ln)
        self.freeze_special_embeds = faithful if freeze_special_embeds is None else bool(freeze_special_embeds)
        self.use_newline_delims = False if use_newline_delims is None else bool(use_newline_delims)
        self.leading_space_answer = faithful if leading_space_answer is None else bool(leading_space_answer)
        self.generate_from_eot = faithful if generate_from_eot is None else bool(generate_from_eot)
        if protocol not in ("v1", "v2"):
            raise ValueError(f"Unknown CODI protocol {protocol}")
        self.protocol = protocol
        self.decode_budget = (256 if protocol == "v2" else 32) if self.generate_from_eot else 24
        self.decode_vocab_limit = None
        if self.generate_from_eot and orig_vocab_size is not None:
            # Upstream test.py slices resized vocab minus EOT (orig + 3 - 1).
            self.decode_vocab_limit = orig_vocab_size + (2 if protocol == "v2" else 0)
        self._explicit_pad_token_id = int(pad_token_id) if pad_token_id is not None else None
        self.orig_vocab_size = int(orig_vocab_size) if orig_vocab_size is not None else None

        if faithful:
            self.question_template = "{}\n" if self.use_newline_delims else "{}"
            default_prefix = "The answer is:"
        else:
            self.question_template = "Question: {} Let's think step by step:"
            default_prefix = "Answer:"
        self.answer_prefix = default_prefix if answer_prefix is None else answer_prefix

        self.prefix_ids: List[int] = list(tokenizer.encode(self.answer_prefix, add_special_tokens=False))
        assert len(self.prefix_ids) >= 1, f"Answer prefix {self.answer_prefix!r} must tokenize to >=1 token"
        # Legacy offset points to the final prefix token (':'); faithful computes per-example offset.
        self.student_distill_offset = len(self.prefix_ids)

        hidden_size = int(llm.config.hidden_size)
        self.prj_dim = hidden_size if prj_dim is None else int(prj_dim)

        emb_weight = llm.get_input_embeddings().weight
        if self.freeze_special_embeds and self.orig_vocab_size is not None and emb_weight.shape[0] >= self.orig_vocab_size + 3:
            bot_init = emb_weight[self.orig_vocab_size + 1].detach().float().clone().view(1, 1, hidden_size)
            eot_init = emb_weight[self.orig_vocab_size + 2].detach().float().clone().view(1, 1, hidden_size)
        else:
            bot_init = torch.randn(1, 1, hidden_size, dtype=torch.float32) * 0.02
            eot_init = torch.randn(1, 1, hidden_size, dtype=torch.float32) * 0.02
        self.bot_embed = nn.Parameter(bot_init, requires_grad=(not self.freeze_special_embeds))
        self.eot_embed = nn.Parameter(eot_init, requires_grad=(not self.freeze_special_embeds))

        if self.use_proj:
            layers: List[nn.Module] = []
            if self.prj_dropout > 0.0:
                layers.append(nn.Dropout(self.prj_dropout))
            layers.extend(
                [
                    nn.Linear(hidden_size, self.prj_dim),
                    nn.GELU(),
                    nn.Linear(self.prj_dim, hidden_size),
                ]
            )
            if not self.prj_no_ln:
                layers.append(nn.LayerNorm(hidden_size))
            self.prj: nn.Module = nn.Sequential(*layers)
        else:
            self.prj = nn.Identity()

    def get_input_embeddings(self):
        return self.llm.get_input_embeddings()

    def _pad_id(self) -> int:
        if self._explicit_pad_token_id is not None:
            return self._explicit_pad_token_id
        return self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0

    def _eos_id(self) -> int:
        return self.tokenizer.eos_token_id if self.tokenizer.eos_token_id is not None else self._pad_id()

    def _encode_question(self, question: str) -> List[int]:
        q_text = self.question_template.format(question.strip())
        ids = list(self.tokenizer.encode(q_text, add_special_tokens=self.use_bos))
        if self.use_bos:
            bos_id = getattr(self.tokenizer, "bos_token_id", None)
            if bos_id is not None and (not ids or ids[0] != bos_id):
                ids = [int(bos_id)] + ids
        return ids

    def _format_cot_text(self, step_str: str) -> str:
        lines = [s.strip() for s in step_str.splitlines() if s.strip()]
        if not self.include_last_cot:
            lines = lines[:-1]
        if not lines:
            return ""
        if self.use_newline_delims:
            return "\n".join(lines) + "\n"
        return " ".join(lines)

    def _encode_answer_with_distill_offset(self, answer: str) -> Tuple[List[int], int]:
        """Return `(answer_ids_without_eos, first_nonspace_offset)` after `self.prefix_ids`.

        Under `leading_space_answer=True`:
          - Numeric `'42'` -> `[' ', '42']` -> offset=1 (distills `' '`, predicting `'42'`,
            matching official `zhenyi4/codi` `src/model.py`).
          - Boolean `'True'` -> `[' True']` -> offset=0 (distills `':'`, predicting `' True'`,
            matching paper §3.4 / Fig. A1 and fixing official git's Llama-3.2 boolean bug).
        """
        a_str = str(answer).strip()
        text = f" {a_str}" if self.leading_space_answer else a_str
        a_core = list(self.tokenizer.encode(text, add_special_tokens=False))
        offset = 0
        if self.leading_space_answer and len(a_core) >= 2:
            # Skip standalone whitespace token(s) so distillation lands on the token predicting answer[0].
            while offset < len(a_core) - 1 and self.tokenizer.decode([a_core[offset]]).strip() == "":
                offset += 1
        return a_core, offset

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
            s_clean = self._format_cot_text(step_str)
            s_ids = list(self.tokenizer.encode(s_clean, add_special_tokens=False)) if s_clean else []
            a_core, ans_off = self._encode_answer_with_distill_offset(ans)
            a_ids = a_core + [eos_id]
            seq = q_ids + s_ids + self.prefix_ids + a_ids
            lbl = ([-100] * len(q_ids)) + s_ids + self.prefix_ids + a_ids
            distill_indices.append(len(q_ids) + len(s_ids) + len(self.prefix_ids) + ans_off - 1)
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
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[int]]:
        """Right-pad [prefix, answer, eos] (excluding <eot>) and labels matching it."""
        pad_id = self._pad_id()
        eos_id = self._eos_id()
        seqs: List[List[int]] = []
        distill_offsets: List[int] = []
        for a in answers:
            a_core, ans_off = self._encode_answer_with_distill_offset(a)
            seqs.append(self.prefix_ids + a_core + [eos_id])
            # Relative to [<eot>, *prefix_ids, *a_core, eos]: index of token predicting first nonspace answer token.
            distill_offsets.append(len(self.prefix_ids) + ans_off)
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
        return a_ids, a_mask, a_lbl, distill_offsets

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

        q_ids_list = [self._encode_question(q) for q in questions]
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

    def _compute_kd_loss(self, s_distill: torch.Tensor, t_distill: torch.Tensor) -> torch.Tensor:
        """Compute teacher-std-normalized SmoothL1 distillation `(B, n_layers, H)` -> scalar."""
        t_det = t_distill.detach().float()
        s_flt = s_distill.float()
        if self.per_layer_std:
            # Matches paper §3.5 and official `zhenyi4/codi` `src/model.py`: per-layer std normalization.
            n_layers = t_det.shape[1]
            kd_sum = s_flt.new_zeros(())
            for j in range(n_layers):
                t_j = t_det[:, j, :]
                s_j = s_flt[:, j, :]
                kd_sum = kd_sum + F.smooth_l1_loss(s_j, t_j) / t_j.std().clamp(min=1e-6)
            return kd_sum / float(n_layers)
        t_std = t_det.std().clamp(min=1e-6)
        return F.smooth_l1_loss(s_flt, t_det) / t_std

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

        q_ids_list = [self._encode_question(q) for q in questions]

        # 1. Teacher forward on [Q, steps, prefix, ans, eos]
        t_ids, t_mask, t_pos, t_lbl, t_distill_idx = self._build_teacher_inputs(
            q_ids_list, steps_list, answers, device=device
        )
        teacher_inputs = dict(input_ids=t_ids, attention_mask=t_mask, position_ids=t_pos,
                              use_cache=False, output_hidden_states=True)
        if self.protocol == "v2" and self.recipe == "faithful":
            # Upstream uses distinct dropout realizations for KD targets and teacher CE.
            with torch.no_grad():
                t_out = self.llm(**teacher_inputs)
            teacher_loss = self.llm(**teacher_inputs, labels=t_lbl).loss
        else:
            t_out = self.llm(**teacher_inputs, labels=t_lbl)
            teacher_loss = t_out.loss
        hs_start = 0 if self.include_embed_layer_kd else 1
        t_stack = torch.stack(t_out.hidden_states[hs_start:], dim=1)
        b_idx = torch.arange(B, device=device)
        t_distill = t_stack[b_idx, :, torch.tensor(t_distill_idx, device=device), :]  # (B, n_layers, H)

        # 2. Student forward: [left-pad Q, <bot>] -> n_latents thoughts -> [<eot>, prefix, ans, eos]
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

            a_ids, a_mask, a_lbl, s_distill_offsets = self._build_student_answer_inputs(answers, device=device)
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
                s_distill_idx = torch.tensor(s_distill_offsets, device=device, dtype=torch.long)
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
                s_distill_idx = torch.tensor(
                    [prefix_thought_len + off for off in s_distill_offsets], device=device, dtype=torch.long
                )
        finally:
            self.llm.config.use_cache = was_cache

        student_loss = s_out.loss
        s_stack = torch.stack(s_out.hidden_states[hs_start:], dim=1)
        s_distill = s_stack[b_idx, :, s_distill_idx, :]

        # 3. Teacher-normalized smooth-L1 distillation
        kd_loss = self._compute_kd_loss(s_distill, t_distill)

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
        max_new_tokens: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Greedy student rollout.

        - Faithful (`generate_from_eot=True`): [Q, <bot>] -> n_latents -> [<eot>] -> greedy decode
          (matching official `test.py` with `remove_eos=True`, slicing off dummy resized vocab tokens).
        - Legacy (`generate_from_eot=False`): [Q, <bot>] -> n_latents -> [<eot>, Answer:] -> greedy decode.
        """
        if max_new_tokens is None:
            max_new_tokens = self.decode_budget
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        B = len(questions)
        emb_layer = self.get_input_embeddings()
        device = emb_layer.weight.device
        dtype = emb_layer.weight.dtype

        q_ids_list = [self._encode_question(q) for q in questions]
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
            if self.generate_from_eot:
                prompt_tail_embeds = eot
            else:
                pref_t = torch.tensor(self.prefix_ids, device=device, dtype=torch.long).unsqueeze(0).expand(B, -1)
                prompt_tail_embeds = torch.cat([eot, emb_layer(pref_t)], dim=1)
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
            # Match CoLaR/Token-MTP KV-cache accounting: count prompt + latents + pre-decode tail.
            pre_answer_kv_lens = cur_mask.sum(dim=1)

            eos_id = self._eos_id()
            pad_id = self._pad_id()
            logit_limit = self.decode_vocab_limit

            def _pick_next(step_logits: torch.Tensor) -> torch.Tensor:
                sl = step_logits[:, :logit_limit] if logit_limit is not None else step_logits
                return sl.argmax(dim=-1, keepdim=True)

            gen_tokens: List[torch.Tensor] = []
            finished = torch.zeros((B, 1), device=device, dtype=torch.bool)
            next_tok = _pick_next(out.logits[:, -1])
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
                next_tok = _pick_next(out.logits[:, -1])
                next_tok = torch.where(finished, torch.full_like(next_tok, pad_id), next_tok)
                gen_tokens.append(next_tok)
                finished = finished | (next_tok == eos_id)
        finally:
            self.llm.config.use_cache = was_cache

        pred_ids = torch.cat(gen_tokens, dim=1) if gen_tokens else torch.empty((B, 0), device=device, dtype=torch.long)
        n_lat = torch.full((B, 1), self.n_latents, device=device, dtype=torch.long)
        return pred_ids, n_lat, pre_answer_kv_lens
