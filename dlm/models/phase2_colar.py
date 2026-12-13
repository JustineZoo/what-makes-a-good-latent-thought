"""True Phase 2a: Drop-in C1 (Step-Aligned Chunking), C2 (Factorized Sub-Slots), and C3a (Within-Latent Refinement) inside Native CoLaR."""
from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from dlm.data.chunking import build_codec_chunks, fixed_chunk_tokens, step_aligned_chunk_tokens
from dlm.data.gsm8k_aug import format_prompt


def get_position_ids_from_attention_mask(attention_mask: torch.Tensor) -> torch.Tensor:
    return torch.clamp_min(torch.cumsum(attention_mask, dim=1) - 1, 0)


def sinusoidal_timestep_embedding(timesteps: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
    """Create sinusoidal timestep embeddings (B,) or (N,) -> (N, dim)."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(0, half, dtype=torch.float32, device=timesteps.device) / max(1, half)
    )
    args = timesteps.float().unsqueeze(-1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2 == 1:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


class LatentPolicy(nn.Module):
    """Exact native CoLaR Gaussian LatentPolicy head (parameterizable output dim)."""

    def __init__(
        self,
        feature_size: int,
        intermediate_size: int = 2048,
        deterministic: bool = False,
        out_dim: Optional[int] = None,
    ):
        super().__init__()
        self.deterministic = deterministic
        target_dim = out_dim or feature_size
        self.fc = nn.Sequential(
            nn.Linear(feature_size, intermediate_size),
            nn.GELU(),
            nn.Linear(intermediate_size, intermediate_size),
            nn.LayerNorm(intermediate_size),
        )
        self.mean = nn.Linear(intermediate_size, target_dim)
        if not deterministic:
            self.log_std = nn.Linear(intermediate_size, target_dim)

    def forward(self, x: torch.Tensor, temperature: float = 1.0) -> torch.distributions.Normal:
        h = self.fc(x)
        mean = self.mean(h)
        if self.deterministic:
            return torch.distributions.Normal(mean, torch.ones_like(mean) * 1e-9)
        std = self.log_std(h).clamp(-10.0, 4.0).exp() * temperature
        return torch.distributions.Normal(mean, std)


class FactorizedLatentPolicy(nn.Module):
    """Component C2: Shared trunk with K parallel sub-slot Gaussian policy heads emitted in one forward pass."""

    def __init__(
        self,
        feature_size: int,
        n_slots: int = 4,
        intermediate_size: int = 2048,
        deterministic: bool = False,
    ):
        super().__init__()
        self.feature_size = feature_size
        self.n_slots = n_slots
        self.deterministic = deterministic
        # Preserve CoLaR's full intermediate_size trunk capacity and factorize output sub-slots
        self.fc = nn.Sequential(
            nn.Linear(feature_size, intermediate_size),
            nn.GELU(),
            nn.Linear(intermediate_size, intermediate_size),
            nn.LayerNorm(intermediate_size),
        )
        self.slot_means = nn.ModuleList([nn.Linear(intermediate_size, feature_size) for _ in range(n_slots)])
        if not deterministic:
            self.slot_log_stds = nn.ModuleList([nn.Linear(intermediate_size, feature_size) for _ in range(n_slots)])

    def forward(self, x: torch.Tensor, temperature: float = 1.0) -> torch.distributions.Normal:
        # x: (B, L, H) -> Normal over (B, L, K, H)
        h = self.fc(x)
        means = [self.slot_means[k](h) for k in range(self.n_slots)]
        mean = torch.stack(means, dim=-2)
        if self.deterministic:
            return torch.distributions.Normal(mean, torch.ones_like(mean) * 1e-9)
        stds = [self.slot_log_stds[k](h).clamp(-10.0, 4.0).exp() * temperature for k in range(self.n_slots)]
        std = torch.stack(stds, dim=-2)
        return torch.distributions.Normal(mean, std)

    def combine_slots(self, sub_embeds: torch.Tensor) -> torch.Tensor:
        """Combine (..., K, H) sub-slot embeddings into one (..., H) latent preserving norm."""
        return sub_embeds.sum(dim=-2) / math.sqrt(self.n_slots)


def build_step_chunks(
    steps_str: str,
    tokenizer,
    thinking_separator_id: int,
    use_c1: bool = False,
    c: int = 5,
    c_prime: int = 6,
    merge_whole_steps: bool = True,
    identical_tokens: bool = False,
    chunk_strategy: str = "fixed",
    c_expr: int = 12,
    c_res: int = 4,
    max_cot_len: int = 160,
) -> List[List[int]]:
    """Build chunk token-ID lists for one example.

    Chunk 0 is always [thinking_separator_id] ('###').
    Remaining chunks use fixed stride c, C1 step-aligned <= c_prime, or Route-B compute_aware boundaries.
    """
    chunks: List[List[int]] = [[thinking_separator_id]]
    if not steps_str or not steps_str.strip():
        return chunks

    if chunk_strategy == "compute_aware":
        raw_steps = [s.strip() for s in steps_str.split("\n") if s.strip()]
        if raw_steps:
            chunks.extend(
                build_codec_chunks(
                    raw_steps,
                    tokenizer,
                    strategy="compute_aware",
                    c_expr=c_expr,
                    c_res=c_res,
                    max_cot_len=max_cot_len,
                )
            )
        return chunks

    if use_c1 or identical_tokens:
        raw_steps = [s.strip() for s in steps_str.split("\n") if s.strip()]
        step_encs = [tokenizer.encode(s, add_special_tokens=False) for s in raw_steps]
        step_encs = [enc for enc in step_encs if enc]
        if max_cot_len and max_cot_len > 0:
            budget = max_cot_len
            capped_encs = []
            for enc in step_encs:
                if budget <= 0:
                    break
                capped_encs.append(enc[:budget])
                budget -= len(enc[:budget])
            step_encs = capped_encs
        if use_c1:
            chunks.extend(step_aligned_chunk_tokens(step_encs, c_prime=c_prime, merge_whole_steps=merge_whole_steps))
        else:
            flat_ids = [tid for enc in step_encs for tid in enc]
            if flat_ids:
                chunks.extend(fixed_chunk_tokens(flat_ids, c=c))
    else:
        ids = tokenizer.encode(steps_str, add_special_tokens=False)
        if max_cot_len and max_cot_len > 0:
            ids = ids[:max_cot_len]
        if ids:
            chunks.extend(fixed_chunk_tokens(ids, c=c))
    return chunks


def sqrt_mean_pool_chunk(token_embeds: torch.Tensor) -> torch.Tensor:
    """token_embeds: (N, H) -> (H,) compressed via CoLaR's exact sqrt-mean formula."""
    n = token_embeds.shape[0]
    if n == 0:
        raise ValueError("Cannot pool empty chunk")
    return token_embeds.sum(dim=0) / (math.sqrt(n) + 1e-5)


def chunk_to_sub_slots(token_embeds: torch.Tensor, K: int) -> torch.Tensor:
    """Partition chunk embeddings (N, H) into (K, H) sub-slot embeddings.

    Algebraically exact for ALL N >= 1:
      sum_j sub_slots[j] / sqrt(K) == sqrt_mean_pool_chunk(token_embeds)
    with uniform token weights across the chunk (no uneven span distortion).
    """
    n, H = token_embeds.shape
    if n == 1:
        return token_embeds.expand(K, H) / math.sqrt(K)
    if n < K:
        idx = [(j * n) // K for j in range(K)]
        picked = token_embeds[idx]
        scale = math.sqrt(K) / (math.sqrt(n) + 1e-5)
        counts = torch.bincount(torch.tensor(idx, device=token_embeds.device), minlength=n).float()
        w = (1.0 / counts[idx]).unsqueeze(-1).to(picked.dtype) * scale
        return picked * w

    slot_scale = math.sqrt(K) / (math.sqrt(n) + 1e-5)
    slots = []
    for j in range(K):
        lo = (j * n) // K
        hi = ((j + 1) * n) // K
        slots.append(token_embeds[lo:hi].sum(dim=0) * slot_scale)
    return torch.stack(slots, dim=0)


class Phase2CoLaR(nn.Module):
    """Clean, modular native CoLaR implementation supporting Vanilla, C1, C2, and C3a combinations."""

    def __init__(
        self,
        llm: nn.Module,
        tokenizer,
        system: str = "colar",
        c: int = 5,
        c_prime: int = 6,
        K: int = 4,
        refine_steps: int = 4,
        embeds_std: float = 0.018,
        ce_weight: float = 1.0,
        embed_modeling_weight: float = 1.0,
        entropy_weight: float = -1e-6,
        lp_intermediate_size: int = 2048,
        deterministic: bool = False,
        identical_tokens: bool = False,
        chunk_strategy: Optional[str] = None,
        c_expr: int = 12,
        c_res: int = 4,
        max_cot_len: int = 160,
        surprisal_store: Optional[object] = None,
        surprisal_tau: float = 0.0,
        surprisal_tau_setup: float = 40.0,
        r_min: int = 2,
        r_max: int = 8,
        r_tail_max: int = 6,
        surprisal_is_nl: bool = False,
    ):
        super().__init__()
        self.llm = llm
        self.tokenizer = tokenizer
        self.system = system
        self.use_c1 = "c1" in system
        self.use_c2 = "c2" in system
        self.use_c3a = "c3a" in system
        if chunk_strategy is not None:
            self.chunk_strategy = chunk_strategy
        elif "compute_aware" in system:
            self.chunk_strategy = "compute_aware"
        elif "tail_surprisal" in system:
            self.chunk_strategy = "tail_surprisal"
        elif "step_surprisal" in system or "step_aligned_surprisal" in system:
            self.chunk_strategy = "step_aligned_surprisal"
        else:
            self.chunk_strategy = "fixed"
        self.c = c
        self.c_prime = c_prime
        self.c_expr = c_expr
        self.c_res = c_res
        self.max_cot_len = max_cot_len
        self.surprisal_store = surprisal_store
        self.surprisal_tau = float(surprisal_tau)
        self.surprisal_tau_setup = float(surprisal_tau_setup)
        self.r_min = int(r_min)
        self.r_max = int(r_max)
        self.r_tail_max = int(r_tail_max)
        self.surprisal_is_nl = bool(surprisal_is_nl)
        self.K = K if self.use_c2 else 1
        self.refine_steps = max(1, refine_steps)
        self.embeds_std = embeds_std
        self.ce_weight = ce_weight
        self.embed_modeling_weight = embed_modeling_weight
        self.entropy_weight = entropy_weight
        self.identical_tokens = identical_tokens

        self.question_template = "Question: {} Let's think step by step:"
        self.speed_template = "(Thinking speed: {})"
        self.thinking_separator = "###"
        self.thinking_separator_id = tokenizer.convert_tokens_to_ids(self.thinking_separator)
        assert self.thinking_separator_id is not None and self.thinking_separator_id != tokenizer.unk_token_id, (
            "Tokenizer must map '###' to a single non-UNK token ID"
        )
        self.answer_template = "Answer:{}"

        hidden_size = llm.config.hidden_size
        if self.use_c2:
            self.latent_policy = FactorizedLatentPolicy(
                feature_size=hidden_size,
                n_slots=self.K,
                intermediate_size=lp_intermediate_size,
                deterministic=deterministic,
            )
        else:
            self.latent_policy = LatentPolicy(
                feature_size=hidden_size,
                intermediate_size=lp_intermediate_size,
                deterministic=deterministic,
            )

        if self.use_c3a:
            t_dim = min(256, hidden_size)
            self.c3a_t_dim = t_dim
            self.c3a_query_token = nn.Parameter(torch.randn(1, 1, hidden_size) * self.embeds_std)
            self.c3a_time_mlp = nn.Sequential(
                nn.Linear(t_dim, hidden_size),
                nn.SiLU(),
                nn.Linear(hidden_size, hidden_size),
            )
            nn.init.zeros_(self.c3a_time_mlp[-1].weight)
            nn.init.zeros_(self.c3a_time_mlp[-1].bias)
            self.c3a_in_proj = nn.Linear(hidden_size, hidden_size)
            nn.init.zeros_(self.c3a_in_proj.weight)
            nn.init.zeros_(self.c3a_in_proj.bias)

    def get_input_embeddings(self):
        return self.llm.get_input_embeddings()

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

    def build_chunks_for_batch(
        self,
        steps_list: List[str],
        questions: Optional[List[str]] = None,
        prompts: Optional[List[str]] = None,
        step_lists: Optional[List[List[str]]] = None,
    ) -> List[List[List[int]]]:
        """Build `[sep_chunk, ...cot_chunks]` per example according to `self.chunk_strategy`."""
        if self.chunk_strategy in ("step_aligned_surprisal", "tail_surprisal"):
            if self.surprisal_store is None:
                raise ValueError(
                    f"surprisal_store is required on Phase2CoLaR for chunk_strategy={self.chunk_strategy!r}"
                )
            per_ex: List[List[List[int]]] = []
            for b, s in enumerate(steps_list):
                p_b = (
                    prompts[b]
                    if prompts is not None
                    else format_prompt(questions[b] if questions is not None else "")
                )
                ex_steps = (
                    list(step_lists[b])
                    if step_lists is not None
                    else ([ln.strip() for ln in s.split("\n") if ln.strip()] if s and s.strip() else [])
                )
                chunks: List[List[int]] = [[self.thinking_separator_id]]
                if ex_steps:
                    chunks.extend(
                        self.surprisal_store.get_chunks(
                            p_b,
                            ex_steps,
                            strategy=self.chunk_strategy,
                            tau=self.surprisal_tau,
                            r_min=self.r_min,
                            r_max=self.r_max,
                            is_nl=self.surprisal_is_nl,
                            tokenizer=self.tokenizer,
                            tau_setup=self.surprisal_tau_setup,
                            r_tail_max=self.r_tail_max,
                        )
                    )
                per_ex.append(chunks)
            return per_ex

        return [
            build_step_chunks(
                s,
                self.tokenizer,
                self.thinking_separator_id,
                use_c1=self.use_c1,
                c=self.c,
                c_prime=self.c_prime,
                merge_whole_steps=True,
                identical_tokens=self.identical_tokens,
                chunk_strategy=self.chunk_strategy,
                c_expr=self.c_expr,
                c_res=self.c_res,
                max_cot_len=self.max_cot_len,
            )
            for s in steps_list
        ]

    def compress_steps_batch(
        self,
        steps_list: List[str],
        answer_sep_embed: torch.Tensor,
        rng: Optional[random.Random] = None,
        questions: Optional[List[str]] = None,
        prompts: Optional[List[str]] = None,
        step_lists: Optional[List[List[str]]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Encode variable-length step chunks (Vanilla fixed-c, C1, compute_aware, or step_aligned_surprisal) with left padding."""
        B = len(steps_list)
        device = answer_sep_embed.device
        dtype = answer_sep_embed.dtype
        H = answer_sep_embed.shape[-1]
        emb_layer = self.get_input_embeddings()
        py_rng = rng or random

        per_ex_chunks = self.build_chunks_for_batch(
            steps_list, questions=questions, prompts=prompts, step_lists=step_lists
        )
        max_chunks = max(len(ch) for ch in per_ex_chunks)

        steps_embeds = torch.zeros((B, max_chunks, H), device=device, dtype=dtype)
        steps_mask = torch.zeros((B, max_chunks), device=device, dtype=torch.long)
        steps_labels = torch.full((B, max_chunks), -100, device=device, dtype=torch.long)
        sub_slots_all = (
            torch.zeros((B, max_chunks, self.K, H), device=device, dtype=dtype) if self.use_c2 else None
        )

        for b, chunks in enumerate(per_ex_chunks):
            pad_left = max_chunks - len(chunks)
            for j, ch_ids in enumerate(chunks):
                pos = pad_left + j
                t_tensor = torch.tensor(ch_ids, device=device, dtype=torch.long)
                tok_embs = emb_layer(t_tensor)
                steps_embeds[b, pos] = sqrt_mean_pool_chunk(tok_embs)
                steps_mask[b, pos] = 1
                steps_labels[b, pos] = py_rng.choice(ch_ids)
                if sub_slots_all is not None:
                    sub_slots_all[b, pos] = chunk_to_sub_slots(tok_embs, self.K)

        if sub_slots_all is not None:
            sep_sub = (answer_sep_embed / math.sqrt(self.K)).unsqueeze(2).expand(B, 1, self.K, H)
            shifted_sub_targets = torch.cat([sub_slots_all[:, 1:, :, :], sep_sub], dim=1)
        else:
            shifted_sub_targets = None

        return steps_embeds, steps_mask, steps_labels, shifted_sub_targets

    def _c3a_query_embed(self, z_noisy_unit: torch.Tensor, sigma: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """Build refinement query token embedding on the Llama manifold from unit-scale z_noisy & sigma.

        Uses a learned clean query token + (1 - sigma)-gated z_noisy projection so sigma=1.0
        never injects raw Gaussian noise into Llama's residual stream.
        """
        if self.use_c2 and z_noisy_unit.dim() == 4:
            z_comb = self.latent_policy.combine_slots(z_noisy_unit.float())
        else:
            z_comb = z_noisy_unit.float()
        B, L, H = z_comb.shape
        t_sin = sinusoidal_timestep_embedding(sigma.reshape(-1), self.c3a_t_dim)
        t_feat = self.c3a_time_mlp(t_sin).view(B, L, H)
        gate = (1.0 - sigma).clamp(min=0.0, max=1.0).unsqueeze(-1)
        z_proj = self.c3a_in_proj(z_comb) * gate * self.embeds_std
        base_q = self.c3a_query_token.float().expand(B, L, H)
        return (base_q + z_proj + t_feat * self.embeds_std).to(dtype)

    def _build_c3a_train_mask(
        self,
        q_mask: torch.Tensor,
        steps_mask: torch.Tensor,
        a_mask: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Build 4D additive causal mask (B, 1, L_tot, L_tot) over [Q, CleanSteps, NoisedQueries, Answer].

        Strict non-leakage invariants:
          - Query t attends ONLY to valid clean tokens strictly before CleanStep t (< L_q + t) and self.
          - Clean tokens [Q, CleanSteps] and Answer attend only causally among clean tokens (never to NoisedQueries).
          - Diagonal self-attention is always enabled to prevent NaN softmax on padded rows.
        """
        B = q_mask.shape[0]
        L_q = q_mask.shape[1]
        L_s = steps_mask.shape[1]
        L_a = a_mask.shape[1]
        L_qs = L_q + L_s
        L_qsn = L_qs + L_s
        L_tot = L_qsn + L_a
        device = q_mask.device

        idx = torch.arange(L_tot, device=device)
        row = idx[:, None]
        col = idx[None, :]

        # Clean [Q, CleanSteps] causal block
        clean_qs_ok = (row < L_qs) & (col <= row)
        # NoisedQuery block [L_qs .. L_qsn - 1]: query t = row - L_qs attends to col < L_q + t + 1 (wait: CleanStep t itself IS at L_q + t, which predicts chunk t+1; must NOT see CleanStep t when refining target of CleanStep t!)
        # Note: target of CleanStep t IS CleanStep t+1 (already at col = L_q + t + 1); Wait:
        # CleanStep t IS the clean previous latent chunk_t! To predict gold_embeds[:, t] = CleanStep t+1,
        # the clean prefix BEFORE gold_embeds[:, t] IS [0 .. L_q + t] inclusive (question + chunks 0..t)!
        # Let's verify: in non-C3a CoLaR, steps_outputs[:, t] is at position L_q + t, which causally attends to col <= L_q + t!
        # Wait: if query t attends to col <= L_q + t (i.e. CleanStep t) AND is predicting CleanStep t+1, it NEVER sees CleanStep t+1!
        # Let t_idx = row - L_qs (0 .. L_s - 1). Last clean allowed index = L_q + t_idx.
        t_idx = row - L_qs
        nq_ok = (row >= L_qs) & (row < L_qsn) & ((col <= L_q + t_idx) | (col == row))
        # Answer block [L_qsn .. L_tot - 1]: attends to Clean [Q, CleanSteps] and causal Answer
        ans_ok = (row >= L_qsn) & ((col < L_qs) | ((col >= L_qsn) & (col <= row)))

        struct_ok = (clean_qs_ok | nq_ok | ans_ok).unsqueeze(0).expand(B, L_tot, L_tot)
        key_valid = torch.cat([q_mask, steps_mask, steps_mask, a_mask], dim=1).bool()  # (B, L_tot)
        allow = struct_ok & key_valid.unsqueeze(1)
        # Always allow self-attention on diagonal to keep padded rows finite
        diag = (row == col).unsqueeze(0).expand(B, L_tot, L_tot)
        allow = allow | diag

        mask_val = -1e4 if dtype == torch.float16 else torch.finfo(dtype).min
        add_mask = torch.zeros((B, 1, L_tot, L_tot), device=device, dtype=dtype)
        add_mask.masked_fill_(~allow.unsqueeze(1), mask_val)
        return add_mask

    def forward(
        self,
        questions: List[str],
        steps_list: List[str],
        answers: List[str],
        rng: Optional[random.Random] = None,
        prompts: Optional[List[str]] = None,
        step_lists: Optional[List[List[str]]] = None,
    ) -> Dict[str, torch.Tensor]:
        B = len(questions)
        emb_layer = self.get_input_embeddings()

        speed_suffix = self.speed_template.format(self.c)
        q_texts = [self.question_template.format(q) + speed_suffix for q in questions]
        q_ids, q_mask = self._prepare_texts(q_texts, padding_side="left")
        q_embeds = emb_layer(q_ids)

        eos_str = self.tokenizer.eos_token or ""
        a_texts = [self.thinking_separator + self.answer_template.format(a) + eos_str for a in answers]
        a_ids, a_mask = self._prepare_texts(a_texts, padding_side="right")
        a_embeds = emb_layer(a_ids)

        steps_embeds, steps_mask, steps_labels, shifted_sub_targets = self.compress_steps_batch(
            steps_list,
            answer_sep_embed=a_embeds[:, 0:1, :],
            rng=rng,
            questions=questions,
            prompts=prompts,
            step_lists=step_lists,
        )

        L_q = q_embeds.shape[1]
        L_s = steps_embeds.shape[1]
        L_a = a_embeds.shape[1]

        if not self.use_c3a:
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
            steps_outputs = outputs.hidden_states[-1][:, L_q : L_q + L_s, :].float()
            dists = self.latent_policy(steps_outputs)

            mask_f = steps_mask.float().clamp(min=0.0)
            denom = mask_f.sum().clamp(min=1.0)

            if self.use_c2:
                pred_sub = dists.rsample()
                target_sub = shifted_sub_targets.detach().float() / self.embeds_std
                lat_mse = F.mse_loss(pred_sub, target_sub, reduction="none").mean(dim=(-1, -2))
                entropy = dists.entropy().mean(dim=(-1, -2))
            else:
                pred_emb = dists.rsample()
                gold_embeds = inputs_embeds[:, L_q + 1 : L_q + L_s + 1, :].detach().float() / self.embeds_std
                lat_mse = F.mse_loss(pred_emb, gold_embeds, reduction="none").mean(dim=-1)
                entropy = dists.entropy().mean(dim=-1)
        else:
            # C3a: Clean [Q, Steps, Answer] + NoisedQueries for per-latent T-step x0-denoising refinement
            clean_next_embeds = torch.cat([steps_embeds[:, 1:, :], a_embeds[:, 0:1, :]], dim=1)
            if self.use_c2:
                target_unit = shifted_sub_targets.detach().float() / self.embeds_std
            else:
                target_unit = clean_next_embeds.detach().float() / self.embeds_std

            # Sample sigma from the exact T-step inference grid {1.0, 0.75, 0.50, 0.25} with p(1.0)=0.4
            grid = torch.tensor([1.0, 1.0, 0.75, 0.50, 0.25], device=q_embeds.device, dtype=torch.float32)
            idx = torch.randint(0, len(grid), (B, L_s), device=q_embeds.device)
            sigma = grid[idx]
            noise = torch.randn_like(target_unit)
            sig_view = sigma.unsqueeze(-1).unsqueeze(-1) if self.use_c2 else sigma.unsqueeze(-1)
            z_noisy_unit = (1.0 - sig_view) * target_unit + sig_view * noise
            nq_embeds = self._c3a_query_embed(z_noisy_unit, sigma, dtype=q_embeds.dtype)

            inputs_embeds = torch.cat([q_embeds, steps_embeds, nq_embeds, a_embeds], dim=1)
            if self.training and not inputs_embeds.requires_grad:
                inputs_embeds = inputs_embeds.requires_grad_(True)

            clean_qs_mask = torch.cat([q_mask, steps_mask], dim=1)
            clean_qs_pos = get_position_ids_from_attention_mask(clean_qs_mask)
            nq_pos = clean_qs_pos[:, L_q : L_q + L_s] + 1
            ans_base = clean_qs_pos[:, -1:] + 1
            a_pos = ans_base + get_position_ids_from_attention_mask(a_mask)
            position_ids = torch.cat([clean_qs_pos, nq_pos, a_pos], dim=1)

            attn_4d = self._build_c3a_train_mask(q_mask, steps_mask, a_mask, dtype=q_embeds.dtype)

            L_qsn = L_q + 2 * L_s
            L_tot = L_qsn + L_a
            outputs = self.llm(
                inputs_embeds=inputs_embeds,
                attention_mask=attn_4d,
                position_ids=position_ids,
                output_hidden_states=True,
            )
            # Supervise exact CoLaR CE on [Q[-1], CleanSteps[0..-1], Answer[0..-2]] -> [steps_labels, a_ids],
            # skipping NoisedQueries so CleanSteps[-1] receives full EOL '###' supervision.
            ce_logits = torch.cat(
                [outputs.logits[:, L_q - 1 : L_q + L_s, :], outputs.logits[:, L_qsn : L_tot - 1, :]],
                dim=1,
            )
            ce_targets = torch.cat([steps_labels, a_ids], dim=1).clone()
            ce_targets[ce_targets == self.tokenizer.pad_token_id] = -100
            ce_loss = F.cross_entropy(
                ce_logits.reshape(-1, ce_logits.size(-1)).float(),
                ce_targets.reshape(-1),
                ignore_index=-100,
            )

            # Dual supervision: clean prefix latent prediction (anchor) + C3a noised-query refinement
            clean_hidden = outputs.hidden_states[-1][:, L_q : L_q + L_s, :].float()
            nq_hidden = outputs.hidden_states[-1][:, L_q + L_s : L_q + 2 * L_s, :].float()
            clean_dists = self.latent_policy(clean_hidden)
            nq_dists = self.latent_policy(nq_hidden)

            mask_f = steps_mask.float().clamp(min=0.0)
            denom = mask_f.sum().clamp(min=1.0)
            pred_clean = clean_dists.rsample()
            pred_x0 = nq_dists.rsample()
            if self.use_c2:
                lat_clean = F.mse_loss(pred_clean, target_unit, reduction="none").mean(dim=(-1, -2))
                lat_nq = F.mse_loss(pred_x0, target_unit, reduction="none").mean(dim=(-1, -2))
                lat_mse = 0.5 * lat_clean + 0.5 * lat_nq
                entropy = 0.5 * clean_dists.entropy().mean(dim=(-1, -2)) + 0.5 * nq_dists.entropy().mean(dim=(-1, -2))
            else:
                lat_clean = F.mse_loss(pred_clean, target_unit, reduction="none").mean(dim=-1)
                lat_nq = F.mse_loss(pred_x0, target_unit, reduction="none").mean(dim=-1)
                lat_mse = 0.5 * lat_clean + 0.5 * lat_nq
                entropy = 0.5 * clean_dists.entropy().mean(dim=-1) + 0.5 * nq_dists.entropy().mean(dim=-1)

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
        }

    @torch.no_grad()
    def latent_generate(
        self,
        questions: List[str],
        max_n_latent_forward: int = 64,
        max_new_tokens: int = 24,
        latent_temperature: float = 0.0,
        do_sample_answer: bool = False,
        greedy_eol: bool = True,
        return_latent_info: bool = False,
    ) -> Tuple[torch.Tensor, ...]:
        """Autoregressive latent rollout matching CoLaR's inference loop (plus C3a T-step refinement)."""
        B = len(questions)
        device = next(self.llm.parameters()).device
        emb_layer = self.get_input_embeddings()
        dtype = emb_layer.weight.dtype
        H = emb_layer.weight.shape[-1]

        suffix = self.speed_template.format(self.c) + self.thinking_separator
        q_texts = [self.question_template.format(q) + suffix for q in questions]
        q_ids, q_mask = self._prepare_texts(q_texts, padding_side="left")
        q_pos = get_position_ids_from_attention_mask(q_mask)
        q_embeds = emb_layer(q_ids)

        was_use_cache = getattr(self.llm.config, "use_cache", False)
        if not self.use_c3a:
            self.llm.config.use_cache = True
        try:
            if not self.use_c3a:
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

                for _ in range(max_n_latent_forward):
                    h_last = outputs.hidden_states[-1][:, -1:, :].float()
                    dist = self.latent_policy(h_last, temperature=max(latent_temperature, 1e-6))
                    sample_val = dist.mean if latent_temperature == 0.0 else dist.rsample()

                    if self.use_c2:
                        lat_embed = self.latent_policy.combine_slots(sample_val) * self.embeds_std
                    else:
                        lat_embed = sample_val * self.embeds_std
                    lat_embed = lat_embed.to(dtype)

                    all_inputs_embeds.append(lat_embed)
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
            else:
                # C3a inference: keep clean prefix cache-free so inner T steps never mutate DynamicCache
                self.llm.config.use_cache = False
                prefix_embeds = q_embeds
                all_attention_mask = q_mask
                current_pos = q_pos[:, -1:]
                is_done = torch.zeros((B, 1), device=device, dtype=torch.bool)
                n_latent_forward = torch.zeros((B, 1), device=device, dtype=torch.long)

                det_rngs = [torch.Generator(device=device).manual_seed(0) for _ in range(B)]
                row_shape = (1, self.K, H) if self.use_c2 else (1, H)
                T = self.refine_steps

                for _ in range(max_n_latent_forward):
                    not_done_long = (~is_done).long()
                    q_pos_next = current_pos + not_done_long
                    seq_mask = torch.cat([all_attention_mask, not_done_long], dim=1)
                    pos_seq = get_position_ids_from_attention_mask(seq_mask)

                    if latent_temperature == 0.0:
                        z_unit = torch.stack(
                            [torch.randn(row_shape, generator=det_rngs[b], device=device, dtype=torch.float32) for b in range(B)],
                            dim=0,
                        )
                    else:
                        z_unit = torch.randn((B, *row_shape), device=device, dtype=torch.float32) * latent_temperature

                    x0_hat = torch.zeros_like(z_unit)
                    for step_i in range(T):
                        sigma_val = 1.0 - step_i / T
                        sigma_t = torch.full((B, 1), sigma_val, device=device, dtype=torch.float32)
                        nq_emb = self._c3a_query_embed(z_unit, sigma_t, dtype=dtype)
                        out_ref = self.llm(
                            inputs_embeds=torch.cat([prefix_embeds, nq_emb], dim=1),
                            attention_mask=seq_mask,
                            position_ids=pos_seq,
                            use_cache=False,
                            output_hidden_states=True,
                        )
                        h_ref = out_ref.hidden_states[-1][:, -1:, :].float()
                        x0_hat = self.latent_policy(h_ref, temperature=1e-6).mean
                        z_unit = z_unit - (1.0 / T) * (z_unit - x0_hat) / sigma_val

                    if self.use_c2:
                        lat_embed = (self.latent_policy.combine_slots(x0_hat) * self.embeds_std).to(dtype)
                    else:
                        lat_embed = (x0_hat * self.embeds_std).to(dtype)

                    prefix_embeds = torch.cat([prefix_embeds, lat_embed], dim=1)
                    all_attention_mask = seq_mask
                    current_pos = q_pos_next
                    n_latent_forward += not_done_long

                    # Check EOL separator token on clean committed latent prefix
                    out_clean = self.llm(
                        inputs_embeds=prefix_embeds,
                        attention_mask=all_attention_mask,
                        position_ids=pos_seq,
                        use_cache=False,
                    )
                    last_logits = out_clean.logits[:, -1]
                    if greedy_eol:
                        next_tok = last_logits.argmax(dim=-1, keepdim=True)
                    else:
                        probs = torch.softmax(last_logits, dim=-1)
                        next_tok = torch.multinomial(probs, num_samples=1)

                    is_done = is_done | (next_tok == self.thinking_separator_id)
                    if is_done.all():
                        break

                all_inputs_embeds = [prefix_embeds]

            sep_ids = torch.full((B, 1), self.thinking_separator_id, device=device, dtype=torch.long)
            sep_emb = emb_layer(sep_ids)
            raw_embeds = torch.cat(all_inputs_embeds, dim=1)

            # Compact finished-sample interior zeros so generate() receives contiguous left-padded prompts.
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

            q_len = q_embeds.shape[1]
            lat_embeds = raw_embeds[:, q_len:, :]
            lat_mask = all_attention_mask[:, q_len:].unsqueeze(-1).to(lat_embeds.dtype)
            lat_embeds = lat_embeds * lat_mask
            # Active KV-cache tokens up through '###' (prompt + valid latents + final sep).
            kv_cot_lens = compact_mask.sum(dim=1)
            return pred_ids, n_latent_forward, lat_embeds, kv_cot_lens
        finally:
            self.llm.config.use_cache = was_use_cache

    @torch.no_grad()
    def teacher_forced_latents(
        self,
        questions: List[str],
        steps_list: List[str],
        answers: List[str],
        prompts: Optional[List[str]] = None,
        step_lists: Optional[List[List[str]]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute gold compressed step embeddings and teacher-forced predictions.

        Returns right-aligned-after-sep `(gold_comp, tf_comp, comp_mask)`
        excluding Chunk 0 ('###'), so every index aligns with latent rollouts.
        """
        device = next(self.llm.parameters()).device
        emb_layer = self.get_input_embeddings()
        dtype = emb_layer.weight.dtype

        q_texts = [self.question_template.format(q) + self.speed_template.format(self.c) for q in questions]
        q_ids, q_mask = self._prepare_texts(q_texts, padding_side="left")
        q_embeds = emb_layer(q_ids)

        eos_str = self.tokenizer.eos_token or ""
        a_texts = [self.thinking_separator + self.answer_template.format(a) + eos_str for a in answers]
        a_ids, a_mask = self._prepare_texts(a_texts, padding_side="right")
        a_embeds = emb_layer(a_ids)

        steps_embeds, steps_mask, _, _ = self.compress_steps_batch(
            steps_list,
            answer_sep_embed=a_embeds[:, 0:1, :],
            questions=questions,
            prompts=prompts,
            step_lists=step_lists,
        )
        L_q = q_embeds.shape[1]
        L_s = steps_embeds.shape[1]

        if not self.use_c3a:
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
            h_pred = out.hidden_states[-1][:, L_q : L_q + L_s - 1, :].float()
            raw_pred = self.latent_policy(h_pred, temperature=1e-6).mean
            tf_lat = (
                self.latent_policy.combine_slots(raw_pred) * self.embeds_std
                if self.use_c2
                else raw_pred * self.embeds_std
            )
        else:
            B, _, H = steps_embeds.shape
            row_shape = (L_s, self.K, H) if self.use_c2 else (L_s, H)
            z_unit = torch.stack(
                [torch.randn(row_shape, generator=torch.Generator(device=device).manual_seed(0), device=device, dtype=torch.float32) for _ in range(B)],
                dim=0,
            )
            x0_hat = torch.zeros_like(z_unit)
            clean_qs_mask = torch.cat([q_mask, steps_mask], dim=1)
            clean_qs_pos = get_position_ids_from_attention_mask(clean_qs_mask)
            nq_pos = clean_qs_pos[:, L_q : L_q + L_s] + 1
            ans_base = clean_qs_pos[:, -1:] + 1
            a_pos = ans_base + get_position_ids_from_attention_mask(a_mask)
            pos_ids = torch.cat([clean_qs_pos, nq_pos, a_pos], dim=1)
            attn_4d = self._build_c3a_train_mask(q_mask, steps_mask, a_mask, dtype=dtype)
            T = self.refine_steps
            for step_i in range(T):
                sigma_val = 1.0 - step_i / T
                sigma_t = torch.full((B, L_s), sigma_val, device=device, dtype=torch.float32)
                nq_emb = self._c3a_query_embed(z_unit, sigma_t, dtype=dtype)
                inp = torch.cat([q_embeds, steps_embeds, nq_emb, a_embeds], dim=1)
                out = self.llm(
                    inputs_embeds=inp,
                    attention_mask=attn_4d,
                    position_ids=pos_ids,
                    use_cache=False,
                    output_hidden_states=True,
                )
                h_ref = out.hidden_states[-1][:, L_q + L_s : L_q + 2 * L_s, :].float()
                x0_hat = self.latent_policy(h_ref, temperature=1e-6).mean
                z_unit = z_unit - (1.0 / T) * (z_unit - x0_hat) / sigma_val
            x0_steps = x0_hat[:, :-1]
            tf_lat = (
                self.latent_policy.combine_slots(x0_steps) * self.embeds_std
                if self.use_c2
                else x0_steps * self.embeds_std
            )

        # Strip left-padded leading entries up to Chunk 0 ('###')? Return steps_embeds[:, 1:] & mask[:, 1:] cleanly.
        # Note left padding puts Chunk 0 before Steps 1..N; align active Steps 1..N to the left for probe decoding.
        B, _, H = steps_embeds.shape
        gold_rows, tf_rows, mask_rows = [], [], []
        max_real = max(1, L_s - 1)
        for b in range(B):
            valid_idx = (steps_mask[b] == 1).nonzero(as_tuple=True)[0]
            # Index 0 of valid_idx is Chunk 0 ('###'); remaining valid_idx[1:] are reasoning chunks.
            real_idx = valid_idx[1:] if valid_idx.numel() > 1 else valid_idx[:0]
            n_r = real_idx.numel()
            pad_r = max_real - n_r
            g_b = torch.cat([steps_embeds[b, real_idx], torch.zeros((pad_r, H), device=device, dtype=dtype)], dim=0)
            # Target for chunk j in real_idx is predicted at position real_idx[j] - 1.
            pred_idx = (real_idx - 1).clamp(min=0)
            t_b = torch.cat([tf_lat[b, pred_idx].to(dtype), torch.zeros((pad_r, H), device=device, dtype=dtype)], dim=0)
            m_b = torch.cat(
                [torch.ones(n_r, device=device, dtype=torch.long), torch.zeros(pad_r, device=device, dtype=torch.long)],
                dim=0,
            )
            gold_rows.append(g_b)
            tf_rows.append(t_b)
            mask_rows.append(m_b)

        return torch.stack(gold_rows, dim=0), torch.stack(tf_rows, dim=0), torch.stack(mask_rows, dim=0)
