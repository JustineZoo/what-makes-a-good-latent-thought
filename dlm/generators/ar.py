"""Concept-space autoregressive generator with EntitySlotBuffer and GRUMemoryBuffer."""
from __future__ import annotations

import torch
import torch.nn as nn

from dlm.models.backbone import LearnedPositionalEmbedding, TransformerBlock
from dlm.models.heads import HEADS
from .base import Generator


class GRUMemoryBuffer(nn.Module):
    """
    Dense recurrent baseline (526,848 parameters at d_model=256).
    Carries a single, unfactorized continuous hidden state across emissions.
    """
    def __init__(self, d_model: int = 256):
        super().__init__()
        self.d_model = d_model
        # nn.GRUCell(256, 256) has 394,752 parameters
        self.cell = nn.GRUCell(d_model, d_model)
        self.init_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)

    def init_state(self, cond: torch.Tensor) -> torch.Tensor:
        # Ground initial state on mean-pooled prompt representations
        return torch.tanh(self.init_proj(cond.mean(dim=1)))

    def forward(self, h_t: torch.Tensor, state: torch.Tensor):
        if h_t.dim() == 3:
            h_t = h_t.squeeze(1)
        next_state = self.cell(h_t, state)
        h_cond = self.norm(h_t + self.out_proj(next_state))
        return h_cond, next_state


class EntitySlotBuffer(nn.Module):
    """
    Maintains explicit coordinate slots for permutation entities (693,509 parameters at d_model=256, n_slots=5).
    Initializes slots dynamically from prompt context and sharpens routing via tau=0.1.
    """
    def __init__(self, d_model: int = 256, n_slots: int = 5, n_heads: int = 4, tau: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.n_slots = n_slots
        self.tau = tau

        self.slot_queries = nn.Parameter(torch.randn(1, n_slots, d_model) * 0.02)
        self.init_attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=n_heads, batch_first=True)
        self.init_norm = nn.LayerNorm(d_model)
        self.read_attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=n_heads, batch_first=True)

        self.router = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, n_slots),
        )
        self.update_proj = nn.Linear(d_model * 2, d_model)
        self.norm = nn.LayerNorm(d_model)

    def init_slots(self, cond: torch.Tensor) -> torch.Tensor:
        B = cond.shape[0]
        queries = self.slot_queries.expand(B, -1, -1)
        slots_0, _ = self.init_attn(query=queries, key=cond, value=cond)
        return self.init_norm(slots_0)

    def forward(self, h_t: torch.Tensor, slots: torch.Tensor):
        if h_t.dim() == 2:
            h_t = h_t.unsqueeze(1)

        slot_ctx, _ = self.read_attn(query=h_t, key=slots, value=slots)
        h_cond = h_t + slot_ctx

        logits = self.router(h_cond.squeeze(1))
        alpha = torch.softmax(logits / self.tau, dim=-1).unsqueeze(-1)

        tiled_h = h_cond.expand(-1, self.n_slots, -1)
        update_val = self.update_proj(torch.cat([slots, tiled_h], dim=-1))

        new_slots = self.norm((1.0 - alpha) * slots + alpha * update_val)
        return h_cond.squeeze(1), new_slots


class ConceptAR(Generator):
    paradigm = "concept_ar"

    def __init__(
        self,
        d_concept: int,
        n_layers: int = 12,
        n_heads: int = 8,
        max_concepts: int = 64,
        head: str = "mar",
        head_inner_steps: int = 4,
        head_hidden: int = 4,
        head_depth: int = 3,
        two_pass: bool = False,
        model_dim: int = None,
        use_slot_buffer: bool = False,
        use_gru_buffer: bool = False,
        n_slots: int = 5,
        slot_tau: float = 0.1,
    ):
        super().__init__()
        self.d = d_concept
        w = model_dim or d_concept
        self.w = w
        self.head_inner_steps = head_inner_steps
        self.two_pass = two_pass
        self.use_slot_buffer = use_slot_buffer
        self.use_gru_buffer = use_gru_buffer

        if w != d_concept:
            self.in_proj = torch.nn.Linear(d_concept, w)
            self.head_in = torch.nn.Linear(w, d_concept)

        self.pos = LearnedPositionalEmbedding(max_concepts, w)
        self.bos = torch.nn.Parameter(torch.zeros(1, 1, d_concept))
        self.blocks = torch.nn.ModuleList(
            [TransformerBlock(w, n_heads, causal=True) for _ in range(n_layers)]
        )
        self.norm = torch.nn.LayerNorm(w)
        if head == "mar":
            self.head = HEADS[head](d_concept, hidden=head_hidden, depth=head_depth)
        else:
            self.head = HEADS[head](d_concept)

        if self.two_pass:
            self.two_pass_query = nn.Parameter(torch.randn(1, 1, w) * 0.02)
            self.two_pass_proj = nn.Linear(w, w)

        if self.use_slot_buffer:
            self.slot_buffer = EntitySlotBuffer(d_model=self.d, n_slots=n_slots, tau=slot_tau)
        elif self.use_gru_buffer:
            self.gru_buffer = GRUMemoryBuffer(d_model=self.d)

    def _hidden_raw(self, seq: torch.Tensor) -> torch.Tensor:
        x = self.in_proj(seq) if self.w != self.d else seq
        x = self.pos(x)
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)

    def _hidden(self, seq: torch.Tensor) -> torch.Tensor:
        x = self._hidden_raw(seq)
        return self.head_in(x) if self.w != self.d else x

    def _hidden_two_pass_train(self, seq: torch.Tensor, mc: int, mt: int) -> torch.Tensor:
        x_in = self.in_proj(seq) if self.w != self.d else seq
        x_clean = self.pos(x_in)
        h1_all = x_clean
        for blk in self.blocks:
            h1_all = blk(h1_all)
        h1 = self.norm(h1_all)[:, -mt:, :]

        q_tok = self.two_pass_proj(h1) + self.two_pass_query
        L_pos = self.pos.pos.shape[1]
        q_idx = torch.arange(mc + 1, mc + 1 + mt, device=seq.device).clamp(max=L_pos - 1)
        q_tok = q_tok + self.pos.pos[:, q_idx, :]

        x_2 = torch.cat([x_clean, q_tok], dim=1)
        L_clean = mc + mt
        L_tot = L_clean + mt
        idx = torch.arange(L_tot, device=seq.device)
        row, col = idx[:, None], idx[None, :]
        clean_ok = (row < L_clean) & (col <= row)
        q_k = row - L_clean
        query_ok = (row >= L_clean) & ((col <= mc + q_k) | (col == row))
        attn_mask = (clean_ok | query_ok).unsqueeze(0).unsqueeze(0)

        for blk in self.blocks:
            x_2 = x_2 + blk.attn(blk.n1(x_2), causal=False, attn_mask=attn_mask)
            x_2 = x_2 + blk.ff(blk.n2(x_2))
        h2 = self.norm(x_2)[:, -mt:, :]
        return self.head_in(h2) if self.w != self.d else h2

    def fit_step(self, target: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        B, mt, d = target.shape
        mc = cond.shape[1]
        bos = self.bos.expand(B, 1, d)
        seq = torch.cat([cond, bos, target[:, :-1]], dim=1)
        if self.two_pass:
            pred_h = self._hidden_two_pass_train(seq, mc=mc, mt=mt)
        else:
            h = self._hidden(seq)
            pred_h = h[:, -mt:, :]

        if self.use_slot_buffer:
            slots = self.slot_buffer.init_slots(cond)
            h_conditioned = []
            for t in range(mt):
                h_t, slots = self.slot_buffer(pred_h[:, t, :], slots)
                h_conditioned.append(h_t)
            pred_h = torch.stack(h_conditioned, dim=1)
        elif self.use_gru_buffer:
            state = self.gru_buffer.init_state(cond)
            h_conditioned = []
            for t in range(mt):
                h_t, state = self.gru_buffer(pred_h[:, t, :], state)
                h_conditioned.append(h_t)
            pred_h = torch.stack(h_conditioned, dim=1)

        pred_h_flat = pred_h.reshape(B * mt, d)
        return self.head.loss(pred_h_flat, target.reshape(B * mt, d))

    @torch.no_grad()
    def sample(self, cond: torch.Tensor, n_target: int, **_) -> torch.Tensor:
        B, mc, d = cond.shape
        seq = torch.cat([cond, self.bos.expand(B, 1, d)], dim=1)
        out = []

        if self.use_slot_buffer:
            slots = self.slot_buffer.init_slots(cond)
        elif self.use_gru_buffer:
            state = self.gru_buffer.init_state(cond)

        for k in range(n_target):
            if self.two_pass:
                x_in = self.in_proj(seq) if self.w != self.d else seq
                x_clean = self.pos(x_in)
                h1_all = x_clean
                for blk in self.blocks:
                    h1_all = blk(h1_all)
                h1 = self.norm(h1_all)[:, -1:, :]
                q_pos_idx = min(mc + 1 + k, self.pos.pos.shape[1] - 1)
                q_tok = self.two_pass_proj(h1) + self.two_pass_query + self.pos.pos[:, q_pos_idx : q_pos_idx + 1, :]
                x_2 = torch.cat([x_clean, q_tok], dim=1)
                for blk in self.blocks:
                    x_2 = blk(x_2)
                h_w = self.norm(x_2)[:, -1, :]
                h = self.head_in(h_w) if self.w != self.d else h_w
            else:
                h = self._hidden(seq)[:, -1, :]
            if self.use_slot_buffer:
                h, slots = self.slot_buffer(h, slots)
            elif self.use_gru_buffer:
                h, state = self.gru_buffer(h, state)

            nxt = self.head.sample(h, steps=self.head_inner_steps)
            out.append(nxt)
            seq = torch.cat([seq, nxt.unsqueeze(1)], dim=1)
        return torch.stack(out, dim=1)

    def serial_cost(self, n_target: int, **_) -> int:
        inner = self.head_inner_steps if hasattr(self.head, "sample") else 1
        return n_target * inner