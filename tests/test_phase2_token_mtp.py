"""Offline unit tests for Phase 2c Discrete Token-MTP."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from dlm.models.phase2_token_mtp import Phase2TokenMTP
from dlm.train.train_phase2_token_mtp import compute_kv_cache_kb, evaluate_phase2_token_mtp


class _WordLevelMockTokenizer:
    """Minimal HuggingFace-compatible tokenizer for unit testing without network."""

    def __init__(self):
        self.vocab = {"[PAD]": 0, "<eos>": 1, "###": 2, "<unk>": 3}
        self.pad_token = "[PAD]"
        self.pad_token_id = 0
        self.eos_token = "<eos>"
        self.eos_token_id = 1
        self.unk_token_id = 3

    def _id(self, tok: str) -> int:
        if tok not in self.vocab:
            self.vocab[tok] = len(self.vocab)
        return self.vocab[tok]

    def encode(self, text: str, add_special_tokens: bool = False):
        tokens = []
        for part in text.replace("\n", " \n ").split(" "):
            if not part:
                continue
            if part in ("###", "\n"):
                tokens.append(self._id(part))
            else:
                for i in range(0, len(part), 2):
                    tokens.append(self._id(part[i : i + 2]))
        return tokens

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self.vocab.get(tok, self.unk_token_id)

    def batch_decode(self, token_ids, skip_special_tokens=True):
        inv = {v: k for k, v in self.vocab.items()}
        out = []
        for row in token_ids.tolist():
            pieces = []
            for tid in row:
                if skip_special_tokens and tid in (0, 1):
                    continue
                pieces.append(inv.get(tid, "?"))
            out.append("".join(pieces))
        return out


class _MockMTPBackbone(nn.Module):
    """Minimal HF-compatible causal LM with past_key_values & position_ids support."""

    def __init__(self, vocab_size: int = 256, hidden_size: int = 32):
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=hidden_size,
            num_hidden_layers=4,
            num_key_value_heads=2,
            num_attention_heads=4,
            head_dim=8,
            use_cache=False,
        )
        self.last_seen_position_ids = None
        self.seen_position_ids = []
        self.emb = nn.Embedding(vocab_size, hidden_size)
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.out_proj = nn.Linear(hidden_size, hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def get_input_embeddings(self):
        return self.emb

    def get_output_embeddings(self):
        return self.lm_head

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor = None,
        position_ids: torch.Tensor = None,
        past_key_values=None,
        use_cache: bool = False,
        output_hidden_states: bool = False,
    ):
        self.last_seen_position_ids = position_ids.detach().clone() if position_ids is not None else None
        self.seen_position_ids.append(None if position_ids is None else position_ids.detach().clone())
        x_new = self.emb(input_ids)
        if past_key_values is not None:
            x_full = torch.cat([past_key_values[0], x_new], dim=1)
        else:
            x_full = x_new
        B, L_tot, H = x_full.shape
        L_new = x_new.shape[1]

        q = self.q_proj(x_full)[:, -L_new:, :]
        k = self.k_proj(x_full)
        v = self.v_proj(x_full)
        scores = torch.matmul(q, k.transpose(-1, -2)) / (H ** 0.5)

        # Enforce strict causal mask for the L_new query rows against L_tot keys.
        q_idx = torch.arange(L_tot - L_new, L_tot, device=x_full.device)[:, None]
        k_idx = torch.arange(L_tot, device=x_full.device)[None, :]
        causal = (k_idx > q_idx).unsqueeze(0).expand(B, L_new, L_tot)
        scores = scores.masked_fill(causal, -1e4)

        if attention_mask is not None:
            # Handle left/middle zero masks on keys while preserving self-diagonal.
            k_invalid = (attention_mask[:, -L_tot:] == 0).unsqueeze(1).expand(B, L_new, L_tot)
            diag = (k_idx == q_idx).unsqueeze(0)
            scores = scores.masked_fill(k_invalid & ~diag, -1e4)

        attn = torch.softmax(scores, dim=-1)
        h_new = torch.tanh(self.out_proj(torch.matmul(attn, v)) + x_new)
        logits = self.lm_head(h_new)
        new_cache = (x_full,) if use_cache else None
        return SimpleNamespace(
            logits=logits,
            hidden_states=(x_new, h_new) if output_hidden_states else None,
            past_key_values=new_cache,
        )

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, attention_mask: torch.Tensor = None, max_new_tokens: int = 8, **kwargs):
        cur_ids = input_ids
        cur_mask = attention_mask
        for _ in range(max_new_tokens):
            out = self.forward(cur_ids, attention_mask=cur_mask)
            nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            cur_ids = torch.cat([cur_ids, nxt], dim=1)
            if cur_mask is not None:
                cur_mask = torch.cat([cur_mask, torch.ones_like(nxt)], dim=1)
        return cur_ids


def _build_mock_model(c: int = 3):
    tok = _WordLevelMockTokenizer()
    for text in [
        "Question: What is 2+3? Let's think step by step:(Thinking speed: 3)",
        "Question: Compute 4+5? Let's think step by step:(Thinking speed: 3)",
        "<<2+3=5>>",
        "<<4+5=9>>",
        "<<1+1=2>>",
        "Answer:5",
        "Answer:9",
    ]:
        tok.encode(text)
    tok.vocab["Answer:"] = len(tok.vocab)
    tok.vocab["5"] = len(tok.vocab)
    llm = _MockMTPBackbone(vocab_size=256, hidden_size=32)
    return Phase2TokenMTP(llm=llm, tokenizer=tok, c=c, mtp_hidden=32), tok


@pytest.mark.parametrize("c", [2, 3, 5])
def test_token_mtp_forward_backward_all_slots(c: int):
    torch.manual_seed(0)
    model, _ = _build_mock_model(c=c)
    qs = ["What is 2+3?", "Compute 4+5?"]
    steps = ["<<2+3=5>>\n<<1+1=2>>", "<<4+5=9>>"]
    ans = ["5", "9"]

    out = model(qs, steps, ans)
    assert torch.isfinite(out["total_loss"])
    assert torch.isfinite(out["mtp_loss"])
    assert torch.isfinite(out["ce_loss"])

    model.zero_grad()
    out["total_loss"].backward()

    for k, proj in enumerate(model.slot_projs):
        assert proj.weight.grad is not None and torch.isfinite(proj.weight.grad).all(), f"missing grad on slot {k}"
        assert proj.weight.grad.abs().sum() > 0


def test_token_mtp_batched_vs_unbatched_early_stop_parity():
    torch.manual_seed(1)
    model, _ = _build_mock_model(c=3)
    model.eval()
    qs = ["What is 2+3?", "Compute 4+5?"]

    pred_b, fwd_b, kv_b = model.mtp_generate(qs, max_n_mtp_forward=4, max_new_tokens=6)
    assert pred_b.shape == (2, 6)
    assert fwd_b.shape == (2, 1)
    assert kv_b.shape == (2,)

    for i, q in enumerate(qs):
        pred_1, fwd_1, kv_1 = model.mtp_generate([q], max_n_mtp_forward=4, max_new_tokens=6)
        assert int(fwd_b[i, 0]) == int(fwd_1[0, 0])
        assert int(kv_b[i]) == int(kv_1[0])
        assert torch.equal(pred_b[i], pred_1[0])


def test_token_mtp_overfit_and_eval_metrics():
    torch.manual_seed(2)
    model, _ = _build_mock_model(c=2)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    qs = ["What is 2+3?", "Compute 4+5?"]
    steps = ["<<2+3=5>>", "<<4+5=9>>"]
    ans = ["5", "9"]

    loss_init = float(model(qs, steps, ans)["total_loss"].detach())
    for _ in range(40):
        opt.zero_grad()
        loss = model(qs, steps, ans)["total_loss"]
        loss.backward()
        opt.step()
    loss_final = float(model(qs, steps, ans)["total_loss"].detach())
    assert loss_final < loss_init * 0.25

    exs = [
        SimpleNamespace(question=qs[0], steps=[steps[0]], answer=ans[0]),
        SimpleNamespace(question=qs[1], steps=[steps[1]], answer=ans[1]),
    ]
    res = evaluate_phase2_token_mtp(model, exs, batch_size=2, max_n_mtp_forward=8, max_new_tokens=6)
    assert "answer_accuracy" in res
    assert res["mean_kv_tokens"] > 0
    assert res["mean_kv_kb"] == pytest.approx(compute_kv_cache_kb(model.llm, res["mean_kv_tokens"]))


def test_token_mtp_prefill_passes_aligned_position_ids_when_left_padded():
    torch.manual_seed(3)
    model, _ = _build_mock_model(c=2)
    model.eval()
    qs = ["2+3?", "What is 10 + 20 + 30 + 40?"]
    assert len(model._encode_prompt_ids(qs[0])) != len(model._encode_prompt_ids(qs[1]))

    model.llm.seen_position_ids.clear()
    model.mtp_generate(qs, max_n_mtp_forward=3, max_new_tokens=2)

    prefill_pos = model.llm.seen_position_ids[0]
    assert prefill_pos is not None, "prefill forward must receive explicit position_ids on left-padded batch"
    _, q_mask = model._left_pad_ids([model._encode_prompt_ids(q) for q in qs], device=torch.device("cpu"))
    pad_0 = int((q_mask[0] == 0).sum().item())
    valid_0 = int(q_mask[0].sum().item())
    assert prefill_pos[0, pad_0:].tolist() == list(range(valid_0))
    if len(model.llm.seen_position_ids) > 1 and model.llm.seen_position_ids[1] is not None:
        step1_pos = model.llm.seen_position_ids[1]
        assert step1_pos[0, 0].item() == valid_0
