"""Phase 2c: Discrete Token-MTP baseline on Llama-3.2-1B-Instruct.

Emits c discrete tokens per sequential forward pass via c parallel slot-residual
projections feeding into Llama's shared LM head, snapping predictions to exact
vocabulary IDs between forward passes (zero continuous trajectory drift).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from dlm.models.phase2_colar import get_position_ids_from_attention_mask


class Phase2TokenMTP(nn.Module):
    """Causal LLM wrapper supporting c-token discrete multi-token prediction."""

    def __init__(
        self,
        llm: nn.Module,
        tokenizer,
        c: int = 5,
        mtp_hidden: int = 1024,
        ans_loss_weight: float = 1.0,
    ):
        super().__init__()
        assert c >= 1, "c must be >= 1"
        self.llm = llm
        self.tokenizer = tokenizer
        self.c = c
        self.mtp_hidden = mtp_hidden
        self.ans_loss_weight = ans_loss_weight

        self.question_template = "Question: {} Let's think step by step:"
        self.speed_template = "(Thinking speed: {})"
        self.thinking_separator = "###"
        self.thinking_separator_id = tokenizer.convert_tokens_to_ids(self.thinking_separator)
        assert (
            self.thinking_separator_id is not None
            and self.thinking_separator_id != getattr(tokenizer, "unk_token_id", None)
        ), "Tokenizer must map '###' to a single non-UNK token ID"
        self.answer_template = "Answer:{}"

        hidden_size = llm.config.hidden_size
        self.mtp_trunk = nn.Sequential(
            nn.Linear(hidden_size, mtp_hidden),
            nn.GELU(),
            nn.LayerNorm(mtp_hidden),
        )
        self.slot_projs = nn.ModuleList([nn.Linear(mtp_hidden, hidden_size) for _ in range(self.c)])
        # Zero-init residual projections so every head starts on Llama's pretrained LM-head manifold.
        for proj in self.slot_projs:
            nn.init.zeros_(proj.weight)
            nn.init.zeros_(proj.bias)

    def get_input_embeddings(self):
        return self.llm.get_input_embeddings()

    def get_output_embeddings(self):
        if hasattr(self.llm, "get_output_embeddings") and self.llm.get_output_embeddings() is not None:
            return self.llm.get_output_embeddings()
        return self.llm.lm_head

    def _encode_prompt_ids(self, question: str) -> List[int]:
        prefix = f"{self.question_template.format(question)}{self.speed_template.format(self.c)}"
        return list(self.tokenizer.encode(prefix, add_special_tokens=False)) + [self.thinking_separator_id]

    def _left_pad_ids(self, seqs: List[List[int]], device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        max_len = max(1, max(len(s) for s in seqs))
        ids, masks = [], []
        for s in seqs:
            pad_n = max_len - len(s)
            ids.append([pad_id] * pad_n + s)
            masks.append([0] * pad_n + [1] * len(s))
        return (
            torch.tensor(ids, device=device, dtype=torch.long),
            torch.tensor(masks, device=device, dtype=torch.long),
        )

    def forward(
        self,
        questions: List[str],
        steps_list: List[str],
        answers: List[str],
    ) -> Dict[str, torch.Tensor]:
        B = len(questions)
        device = next(self.llm.parameters()).device
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        eos_id = self.tokenizer.eos_token_id

        seqs: List[List[int]] = []
        body_spans: List[Tuple[int, int]] = []  # (body_anchor_start, body_end_exclusive)
        ans_spans: List[Tuple[int, int]] = []  # (ans_anchor_start, seq_len_minus_1)

        for q, steps_str, ans in zip(questions, steps_list, answers):
            q_ids = self._encode_prompt_ids(q)
            steps_ids = list(self.tokenizer.encode(steps_str, add_special_tokens=False)) if steps_str and steps_str.strip() else []
            body_ids = steps_ids + [self.thinking_separator_id]
            ans_ids = list(self.tokenizer.encode(self.answer_template.format(ans), add_special_tokens=False))
            if eos_id is not None:
                ans_ids = ans_ids + [eos_id]

            seq = q_ids + body_ids + ans_ids
            seqs.append(seq)

            l_q = len(q_ids)
            l_b = len(body_ids)
            # Positions l_q - 1 .. l_q + l_b - 2 predict body tokens; l_q + l_b - 1 ('###') predicts ans_ids[0].
            body_spans.append((l_q - 1, l_q + l_b))
            ans_spans.append((l_q + l_b - 1, len(seq) - 1))

        max_len = max(len(s) for s in seqs)
        input_ids = torch.full((B, max_len), pad_id, device=device, dtype=torch.long)
        attention_mask = torch.zeros((B, max_len), device=device, dtype=torch.long)
        body_targets = torch.full((B, self.c, max_len), -100, device=device, dtype=torch.long)
        ans_targets = torch.full((B, max_len), -100, device=device, dtype=torch.long)

        for b, seq in enumerate(seqs):
            s_t = torch.tensor(seq, device=device, dtype=torch.long)
            input_ids[b, : len(seq)] = s_t
            attention_mask[b, : len(seq)] = 1

            anchor_start, body_end = body_spans[b]
            for pos in range(anchor_start, body_end - 1):
                for k in range(self.c):
                    tgt_idx = pos + 1 + k
                    if tgt_idx < body_end:
                        body_targets[b, k, pos] = seq[tgt_idx]

            ans_start, ans_last_anchor = ans_spans[b]
            for pos in range(ans_start, ans_last_anchor):
                ans_targets[b, pos] = seq[pos + 1]

        outputs = self.llm(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        h_all = outputs.hidden_states[-1].float()
        trunk_all = self.mtp_trunk(h_all)
        lm_head = self.get_output_embeddings()
        head_dtype = lm_head.weight.dtype

        slot_losses: List[torch.Tensor] = []
        for k in range(self.c):
            t_k = body_targets[:, k, :]
            active_b, active_p = (t_k != -100).nonzero(as_tuple=True)
            if active_b.numel() == 0:
                continue
            h_k = h_all[active_b, active_p] + self.slot_projs[k](trunk_all[active_b, active_p])
            logits_k = lm_head(h_k.to(head_dtype)).float()
            slot_losses.append(F.cross_entropy(logits_k, t_k[active_b, active_p]))

        mtp_loss = (
            torch.stack(slot_losses).mean()
            if slot_losses
            else torch.zeros((), device=device, dtype=torch.float32)
        )

        ans_b, ans_p = (ans_targets != -100).nonzero(as_tuple=True)
        if ans_b.numel() > 0:
            # Train base LM head directly on answer tokens to match self.llm.generate() at inference.
            logits_ans = lm_head(h_all[ans_b, ans_p].to(head_dtype)).float()
            ans_loss = F.cross_entropy(logits_ans, ans_targets[ans_b, ans_p])
        else:
            ans_loss = torch.zeros((), device=device, dtype=torch.float32)

        total_loss = mtp_loss + self.ans_loss_weight * ans_loss
        return {
            "total_loss": total_loss,
            "ce_loss": ans_loss.detach(),
            "mtp_loss": mtp_loss.detach(),
        }

    @torch.no_grad()
    def mtp_generate(
        self,
        questions: List[str],
        max_n_mtp_forward: int = 64,
        max_new_tokens: int = 24,
        temperature: float = 0.0,
        do_sample_answer: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Autoregressive c-token discrete rollout with exact argmax token snapping."""
        B = len(questions)
        device = next(self.llm.parameters()).device
        lm_head = self.get_output_embeddings()
        head_dtype = lm_head.weight.dtype
        eos_id = self.tokenizer.eos_token_id

        prompt_seqs = [self._encode_prompt_ids(q) for q in questions]
        q_ids, q_mask = self._left_pad_ids(prompt_seqs, device=device)
        q_pos = get_position_ids_from_attention_mask(q_mask)

        was_use_cache = getattr(self.llm.config, "use_cache", False)
        self.llm.config.use_cache = True
        try:
            out = self.llm(
                input_ids=q_ids,
                attention_mask=q_mask,
                position_ids=q_pos,
                use_cache=True,
                output_hidden_states=True,
            )
            past_key_values = out.past_key_values
            h_last = out.hidden_states[-1][:, -1, :].float()
            all_attn_mask = q_mask
            current_pos = q_pos[:, -1:]

            is_done = torch.zeros(B, device=device, dtype=torch.bool)
            n_forward = torch.zeros((B, 1), device=device, dtype=torch.long)
            cot_tokens: List[List[int]] = [[] for _ in range(B)]

            for _ in range(max_n_mtp_forward):
                trunk_last = self.mtp_trunk(h_last)
                step_toks = []
                for k in range(self.c):
                    h_k = h_last + self.slot_projs[k](trunk_last)
                    logits_k = lm_head(h_k.to(head_dtype)).float()
                    if temperature <= 0.0:
                        tok_k = logits_k.argmax(dim=-1)
                    else:
                        probs_k = torch.softmax(logits_k / temperature, dim=-1)
                        tok_k = torch.multinomial(probs_k, num_samples=1).squeeze(-1)
                    step_toks.append(tok_k)
                step_mat = torch.stack(step_toks, dim=1)  # (B, c)

                step_list = step_mat.tolist()
                for b in range(B):
                    if is_done[b]:
                        continue
                    n_forward[b, 0] += 1
                    row_toks = step_list[b]
                    stop_idx: Optional[int] = None
                    for j, tid in enumerate(row_toks):
                        if tid == self.thinking_separator_id or (eos_id is not None and tid == eos_id):
                            stop_idx = j
                            break
                    if stop_idx is not None:
                        cot_tokens[b].extend(row_toks[:stop_idx] + [self.thinking_separator_id])
                        is_done[b] = True
                    else:
                        cot_tokens[b].extend(row_toks)

                if is_done.all():
                    break

                active_mask = (~is_done).long().unsqueeze(1).expand(B, self.c)
                all_attn_mask = torch.cat([all_attn_mask, active_mask], dim=1)
                pos_offsets = torch.arange(1, self.c + 1, device=device, dtype=torch.long).unsqueeze(0)
                step_pos = current_pos + active_mask * pos_offsets
                current_pos = step_pos[:, -1:]

                out = self.llm(
                    input_ids=step_mat,
                    attention_mask=all_attn_mask,
                    position_ids=step_pos,
                    past_key_values=past_key_values,
                    use_cache=True,
                    output_hidden_states=True,
                )
                past_key_values = out.past_key_values
                h_last = out.hidden_states[-1][:, -1, :].float()

            # Reconstruct exact snapped prefix ending cleanly at '###' with zero middle padding.
            full_seqs: List[List[int]] = []
            for p_ids, c_toks in zip(prompt_seqs, cot_tokens):
                if c_toks and c_toks[-1] == self.thinking_separator_id:
                    full_seqs.append(p_ids + c_toks)
                else:
                    full_seqs.append(p_ids + c_toks + [self.thinking_separator_id])

            kv_cot_lens = torch.tensor([len(s) for s in full_seqs], device=device, dtype=torch.long)
            full_ids, full_mask = self._left_pad_ids(full_seqs, device=device)

            gen_kwargs = {
                "max_new_tokens": max_new_tokens,
                "do_sample": do_sample_answer,
                "pad_token_id": self.tokenizer.pad_token_id,
                "eos_token_id": eos_id,
            }
            if do_sample_answer:
                gen_kwargs["top_p"] = 0.9
                gen_kwargs["temperature"] = 1.0

            gen_out = self.llm.generate(
                input_ids=full_ids,
                attention_mask=full_mask,
                **gen_kwargs,
            )
            pred_ids = gen_out[:, full_ids.shape[1] :]
            return pred_ids, n_forward, kv_cot_lens
        finally:
            self.llm.config.use_cache = was_use_cache
