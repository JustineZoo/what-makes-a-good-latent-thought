"""Offline tests for M3 CODI self-distillation reproduction."""
from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from dlm.models.codi import CODI
from dlm.train.train_codi import _compute_lr


class _Tok:
    def __init__(self):
        self.vocab = {"[PAD]": 0, "<eos>": 1}
        self.pad_token = "[PAD]"
        self.pad_token_id = 0
        self.eos_token = "<eos>"
        self.eos_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = False):
        out = []
        for ch in text.split(" "):
            if not ch:
                continue
            for piece in [ch[i : i + 2] for i in range(0, len(ch), 2)]:
                if piece not in self.vocab:
                    self.vocab[piece] = len(self.vocab)
                out.append(self.vocab[piece])
        return out

    def decode(self, ids, skip_special_tokens=True):
        inv = {v: k for k, v in self.vocab.items()}
        return "".join(inv.get(int(t), "?") for t in ids if not (skip_special_tokens and int(t) in (0, 1)))

    def batch_decode(self, ids, skip_special_tokens=True):
        return [self.decode(r, skip_special_tokens=skip_special_tokens) for r in ids]


class _MiniLlama(nn.Module):
    def __init__(self, vocab_size: int = 256, hidden_size: int = 32):
        super().__init__()
        self.config = SimpleNamespace(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=2,
            num_key_value_heads=2,
            num_attention_heads=4,
            head_dim=8,
            use_cache=False,
        )
        self.is_gradient_checkpointing = False
        self.emb = nn.Embedding(vocab_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.mlp = nn.Sequential(nn.Linear(hidden_size, hidden_size), nn.GELU(), nn.Linear(hidden_size, hidden_size))
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def get_input_embeddings(self):
        return self.emb

    def forward(
        self,
        input_ids=None,
        inputs_embeds=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        labels=None,
        use_cache: bool = False,
        output_hidden_states: bool = False,
    ):
        x0 = inputs_embeds if inputs_embeds is not None else self.emb(input_ids)
        if past_key_values is not None:
            hist = torch.cat([past_key_values, x0], dim=1)
        else:
            hist = x0
        B, L_q, H = x0.shape
        L_k = hist.shape[1]
        q = self.q_proj(x0)
        k = self.k_proj(hist)
        v = self.v_proj(hist)
        scores = torch.matmul(q, k.transpose(-1, -2)) / (H ** 0.5)
        offset = L_k - L_q
        q_pos = torch.arange(offset, offset + L_q, device=x0.device)[:, None]
        k_pos = torch.arange(L_k, device=x0.device)[None, :]
        causal = k_pos > q_pos
        scores = scores.masked_fill(causal.unsqueeze(0), -1e4)
        if attention_mask is not None:
            key_pad = (attention_mask[:, -L_k:] == 0).unsqueeze(1).expand(B, L_q, L_k)
            key_pad = key_pad & ~causal.unsqueeze(0)
            scores = scores.masked_fill(key_pad, -1e4)
        h1 = x0 + torch.matmul(torch.softmax(scores, dim=-1), v)
        h2 = h1 + self.mlp(h1)
        logits = self.lm_head(h2)
        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), ignore_index=-100)
        return SimpleNamespace(
            loss=loss,
            logits=logits,
            hidden_states=(x0, h1, h2) if output_hidden_states else None,
            past_key_values=hist if use_cache else None,
        )


def test_codi_forward_backward_cache_equivalence_and_generate():
    torch.manual_seed(0)
    tok = _Tok()
    llm = _MiniLlama(vocab_size=256, hidden_size=32)
    model = CODI(llm=llm, tokenizer=tok, n_latents=6, kd_weight=20.0)

    questions = ["A short question here?", "A much longer second math question with extra words?"]
    steps = ["<<2+3=5>>", "<<4*5=20>>\n<<20+1=21>>"]
    answers = ["5", "21"]

    # 1. Teacher input must have zero middle PAD tokens before prefix/answer
    q_ids_list = [tok.encode(model.question_template.format(q)) for q in questions]
    t_ids, t_mask, _, t_lbl, t_idx = model._build_teacher_inputs(q_ids_list, steps, answers, device=torch.device("cpu"))
    for b in range(len(questions)):
        valid = t_mask[b].sum().item()
        assert (t_mask[b, :valid] == 1).all() and (t_mask[b, valid:] == 0).all()
        assert t_ids[b, t_idx[b]].item() == model.prefix_ids[-1]
        assert (t_lbl[b, valid:] == -100).all()

    # 2. Cached vs uncached (gradient-checkpointing fallback) student losses match closely
    model.eval()
    with torch.no_grad():
        llm.is_gradient_checkpointing = False
        out_cached = model(questions, steps, answers)
        llm.is_gradient_checkpointing = True
        out_nocache = model(questions, steps, answers)
    assert torch.allclose(out_cached["total_loss"], out_nocache["total_loss"], atol=1e-4)

    # 3. Full backward populates LoRA/LLM, projector, and <bot>/<eot> gradients
    llm.is_gradient_checkpointing = False
    model.train()
    loss_dict = model(questions, steps, answers)
    assert torch.isfinite(loss_dict["total_loss"])
    loss_dict["total_loss"].backward()
    assert model.bot_embed.grad.abs().sum().item() > 0.0
    assert model.eot_embed.grad.abs().sum().item() > 0.0
    assert sum(p.grad.abs().sum().item() for p in model.prj.parameters() if p.grad is not None) > 0.0
    assert sum(p.grad.abs().sum().item() for p in model.llm.parameters() if p.grad is not None) > 0.0

    # 4. Rollout emits fixed n_latents=6 and pre-answer KV length (independent of max_new_tokens)
    pred_ids, n_lat, kv_len = model.eval().codi_generate(questions, max_new_tokens=6)
    _, _, kv_len_short = model.eval().codi_generate(questions, max_new_tokens=2)
    assert pred_ids.shape == (2, 6)
    assert (n_lat == 6).all()
    assert (kv_len > 6).all()
    assert torch.equal(kv_len, kv_len_short)

    # 5. Cosine + warmup LR schedule endpoints
    assert _compute_lr(0, 100, 8e-4, 0.03, True) < 8e-4
    assert abs(_compute_lr(2, 100, 8e-4, 0.03, True) - 8e-4) < 1e-8
    assert _compute_lr(100, 100, 8e-4, 0.03, True) < 1e-8


def test_codi_extract_latents_and_unified_probe(tmp_path):
    from dlm.data.gsm8k_aug import GSM8KExample
    from dlm.eval.eval_codi_probe import evaluate_codi_probe, train_codi_probe

    torch.manual_seed(0)
    tok = _Tok()
    exs = [
        GSM8KExample(question="What is 2+3?", steps=["<<2+3=5>>"], answer="5", prompt="Q1", target="T1"),
        GSM8KExample(question="What is 4+5?", steps=["<<4+5=9>>"], answer="9", prompt="Q2", target="T2"),
    ]
    for ex in exs:
        tok.encode(f"Question: {ex.question} Solution: The answer is: {ex.answer}")
        for s in ex.steps:
            tok.encode(s)

    model = CODI(llm=_MiniLlama(vocab_size=256, hidden_size=32), tokenizer=tok, n_latents=6, kd_weight=20.0).eval()
    latents = model.extract_student_latents([ex.question for ex in exs])
    assert latents.shape == (2, 6, 32)

    probe_path = tmp_path / "codi_probe_4l.pt"
    probe = train_codi_probe(model, exs, probe_path, probe_steps=2, batch_size=2, max_cot_len=32)
    assert probe_path.exists()
    res = evaluate_codi_probe(model, probe, exs, batch_size=2, max_cot_len=32)
    assert res["n_latents"] == 6
    assert "free_running" in res and "free_running_decodability" in res
    assert "problem_full_step_decodability" in res["free_running_decodability"]
    assert "full_step_decodability" in res["free_running_decodability"]
    assert "valid_step_rate" in res["free_running_decodability"]
