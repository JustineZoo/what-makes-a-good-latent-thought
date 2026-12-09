"""Offline tests for chunk-local LLMLatentCodec and CoLaR-recipe CodecTargetCoLaR generator."""
from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from dlm.models.codec_colar_gen import CodecTargetCoLaR
from dlm.models.llm_codec import LLMCodecConfig, LLMLatentCodec


class _TinyCausalLM(nn.Module):
    """Minimal causal LM supporting both input_ids and inputs_embeds with KV caching."""

    def __init__(self, vocab_size: int = 128, hidden_size: int = 32):
        super().__init__()
        self.config = SimpleNamespace(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            pad_token_id=0,
            eos_token_id=2,
            use_cache=False,
        )
        self.emb = nn.Embedding(vocab_size, hidden_size)
        self.q = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v = nn.Linear(hidden_size, hidden_size, bias=False)
        self.proj = nn.Linear(hidden_size, hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.seen_generate_masks = []

    def get_input_embeddings(self):
        return self.emb

    def get_output_embeddings(self):
        return self.lm_head

    def forward(
        self,
        input_ids=None,
        inputs_embeds=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        use_cache=False,
        output_hidden_states=False,
        labels=None,
    ):
        x = inputs_embeds if inputs_embeds is not None else self.emb(input_ids)
        B, L, H = x.shape
        if past_key_values is not None:
            k_full = torch.cat([past_key_values[0], self.k(x)], dim=1)
            v_full = torch.cat([past_key_values[1], self.v(x)], dim=1)
        else:
            k_full = self.k(x)
            v_full = self.v(x)
        q = self.q(x)
        Lk = k_full.shape[1]
        scores = torch.matmul(q, k_full.transpose(-1, -2)) / (H ** 0.5)
        if L > 1:
            causal = torch.tril(torch.ones((L, Lk), device=x.device, dtype=torch.bool), diagonal=Lk - L)
            scores = scores.masked_fill(~causal.unsqueeze(0), -1e9)
        if attention_mask is not None and attention_mask.shape[1] == Lk:
            scores = scores.masked_fill(~attention_mask.bool().unsqueeze(1), -1e9)
        h = torch.tanh(self.proj(torch.matmul(torch.softmax(scores, dim=-1), v_full) + x))
        logits = self.lm_head(h)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1), ignore_index=-100)
        return SimpleNamespace(
            loss=loss,
            logits=logits,
            hidden_states=(x, h) if output_hidden_states else None,
            past_key_values=(k_full, v_full) if use_cache else None,
        )

    @torch.no_grad()
    def generate(self, inputs_embeds, attention_mask=None, max_new_tokens=4, **kwargs):
        if attention_mask is not None:
            self.seen_generate_masks.append(attention_mask.detach().cpu().clone())
        cur = inputs_embeds
        cur_mask = attention_mask
        out = []
        for _ in range(max_new_tokens):
            nxt = self.forward(inputs_embeds=cur, attention_mask=cur_mask).logits[:, -1, :].argmax(-1, keepdim=True)
            out.append(nxt)
            cur = torch.cat([cur, self.emb(nxt)], dim=1)
            if cur_mask is not None:
                cur_mask = torch.cat([cur_mask, torch.ones((cur_mask.shape[0], 1), dtype=cur_mask.dtype, device=cur_mask.device)], dim=1)
        return torch.cat(out, dim=1)


class _DummyTok:
    def __init__(self, has_pad: bool = True):
        self.vocab = {"<eos>": 2, "###": 3, "Q": 4, "A": 5, "1": 6, "2": 7, "\n": 8}
        if has_pad:
            self.vocab["[PAD]"] = 0
            self.pad_token = "[PAD]"
            self.pad_token_id = 0
        else:
            self.pad_token = "<eos>"
            self.pad_token_id = 2
        self.eos_token = "<eos>"
        self.eos_token_id = 2
        self.unk_token_id = 99

    def encode(self, text: str, add_special_tokens: bool = False):
        out = []
        for ch in text:
            if ch not in self.vocab:
                self.vocab[ch] = 10 + len(self.vocab)
            out.append(self.vocab[ch])
        return out

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self.vocab.get(tok, self.unk_token_id)

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        inv = {v: k for k, v in self.vocab.items()}
        skip = {self.pad_token_id, self.eos_token_id} if skip_special_tokens else set()
        return "".join(inv.get(int(i), "") for i in ids if int(i) not in skip)

    def __call__(self, texts, return_tensors="pt", add_special_tokens=False, padding=True):
        side = getattr(self, "padding_side", "left")
        encs = [self.encode(t) for t in texts]
        mx = max(1, max(len(e) for e in encs))
        ids, mask = [], []
        for e in encs:
            p = mx - len(e)
            if side == "left":
                ids.append([self.pad_token_id] * p + e)
                mask.append([0] * p + [1] * len(e))
            else:
                ids.append(e + [self.pad_token_id] * p)
                mask.append([1] * len(e) + [0] * p)
        return {"input_ids": torch.tensor(ids, dtype=torch.long), "attention_mask": torch.tensor(mask, dtype=torch.long)}


def test_chunk_local_r1_and_r4_isolation():
    torch.manual_seed(0)
    for R in (1, 4):
        cot_a = torch.randint(3, 100, (1, 2 * R))
        cot_b = cot_a.clone()
        cot_b[:, :R] = (cot_b[:, :R] + 7) % 90 + 3
        mask = torch.ones_like(cot_a)

        local_codec = LLMLatentCodec(
            _TinyCausalLM(), _TinyCausalLM(), LLMCodecConfig(model_name="tiny", R=R, d_z=16, max_cot_len=16, chunk_local=True)
        ).eval()
        mu_a, _ = local_codec.encode_posterior(cot_a, mask)
        mu_b, _ = local_codec.encode_posterior(cot_b, mask)
        assert torch.allclose(mu_a[:, 1:], mu_b[:, 1:], atol=1e-6), f"chunk 1 leaked chunk 0 under R={R}"
        assert not torch.allclose(mu_a[:, :1], mu_b[:, :1], atol=1e-4)

        # Repeated tokens/chunks match single-chunk isolated encoding identically.
        rep = cot_a[:, :R].repeat(1, 3)
        mu_rep, _ = local_codec.encode_posterior(rep, torch.ones_like(rep))
        assert torch.allclose(mu_rep[:, 0], mu_rep[:, 1], atol=1e-6)
        assert torch.allclose(mu_rep[:, 0], mu_a[:, 0], atol=1e-6)

        causal_codec = LLMLatentCodec(
            _TinyCausalLM(), _TinyCausalLM(), LLMCodecConfig(model_name="tiny", R=R, d_z=16, max_cot_len=16, chunk_local=False)
        ).eval()
        ca_a, _ = causal_codec.encode_posterior(cot_a, mask)
        ca_b, _ = causal_codec.encode_posterior(cot_b, mask)
        assert not torch.allclose(ca_a[:, 1:], ca_b[:, 1:], atol=1e-4)


def test_codec_target_colar_end_to_end():
    torch.manual_seed(0)
    local_codec = LLMLatentCodec(
        _TinyCausalLM(), _TinyCausalLM(), LLMCodecConfig(model_name="tiny", R=1, d_z=16, max_cot_len=16, chunk_local=True)
    )
    q_ids = torch.randint(3, 120, (2, 6))
    q_mask = torch.ones_like(q_ids)
    cot_ids = torch.randint(3, 120, (2, 4))
    cot_mask = torch.ones_like(cot_ids)
    total_loss, rec_loss, kl_loss = local_codec.compute_loss(q_ids, q_mask, cot_ids, cot_mask, cot_ids.clone())
    assert torch.isfinite(total_loss) and rec_loss > 0 and kl_loss > 0
    total_loss.backward()

    local_codec.zero_grad(set_to_none=True)
    for p in local_codec.parameters():
        p.requires_grad_(False)
    local_codec.eval()

    tok_codec = _DummyTok(has_pad=False)
    tok_gen = _DummyTok(has_pad=True)
    llm = _TinyCausalLM()
    model = CodecTargetCoLaR(llm=llm, tokenizer=tok_gen, codec=local_codec, codec_tokenizer=tok_codec, max_cot_len=16)
    model.train()
    assert model.training and not model.codec.training
    assert not model.codec.encoder.training and not model.codec.decoder.training

    out = model(["1+1?", "2+2?"], ["12", "1"], ["2", "4"])
    assert out["total_loss"].requires_grad and torch.isfinite(out["total_loss"])
    assert out["ce_loss"] > 0 and out["embed_modeling_loss"] > 0
    out["total_loss"].backward()

    assert model.codec_in_proj.weight.grad is not None
    assert model.latent_policy.mean.weight.grad is not None
    assert all(p.grad is None for p in local_codec.parameters())

    model.eval()
    gz, tfz, m_z = model.teacher_forced_latents(["1+1?", "2+2?"], ["12", "1"], ["2", "4"])
    assert gz.shape == tfz.shape and gz.shape[2] == 16 and m_z.sum() == 3

    preds, n_lat, z_seq, kv_len = model.latent_generate(
        ["1+1?", "2+2?"], max_n_latent_forward=3, max_new_tokens=4, return_latent_info=True
    )
    assert preds.shape == (2, 4)
    assert z_seq.shape[0] == 2 and z_seq.shape[2] == 16
    assert (n_lat >= 1).all() and (kv_len > 0).all()


def test_causal_with_question_non_leaking_and_end_to_end():
    torch.manual_seed(0)
    for R in (1, 4):
        q_a = torch.randint(3, 100, (1, 5))
        q_b = q_a.clone()
        q_b[:, 0] = (q_b[:, 0] + 11) % 90 + 3
        q_mask = torch.ones_like(q_a)

        cot_a = torch.randint(3, 100, (1, 2 * R))
        cot_b = cot_a.clone()
        cot_b[:, R:] = (cot_b[:, R:] + 13) % 90 + 3
        cot_mask = torch.ones_like(cot_a)

        codec = LLMLatentCodec(
            _TinyCausalLM(),
            _TinyCausalLM(),
            LLMCodecConfig(model_name="tiny", R=R, d_z=16, max_cot_len=16, causal_with_question=True),
        ).eval()

        # Future CoT tokens must never leak into earlier chunk latents
        mu_a, _ = codec.encode_posterior(cot_a, cot_mask, q_ids=q_a, q_mask=q_mask)
        mu_fut, _ = codec.encode_posterior(cot_b, cot_mask, q_ids=q_a, q_mask=q_mask)
        assert torch.allclose(mu_a[:, :1], mu_fut[:, :1], atol=1e-6), f"future tokens leaked under R={R}"
        assert not torch.allclose(mu_a[:, 1:], mu_fut[:, 1:], atol=1e-4)

        # Question conditioning must affect CoT latents
        mu_qb, _ = codec.encode_posterior(cot_a, cot_mask, q_ids=q_b, q_mask=q_mask)
        assert not torch.allclose(mu_a, mu_qb, atol=1e-4), "question had no effect under causal_with_question=True"

        # Right-padded vs left-padded question must match
        q_rpad = torch.cat([q_a, torch.zeros((1, 3), dtype=torch.long)], dim=1)
        m_rpad = torch.cat([q_mask, torch.zeros((1, 3), dtype=torch.long)], dim=1)
        mu_rpad, _ = codec.encode_posterior(cot_a, cot_mask, q_ids=q_rpad, q_mask=m_rpad)
        assert torch.allclose(mu_a, mu_rpad, atol=1e-6)

    # End-to-end CodecTargetCoLaR with causal_with_question=True
    codec = LLMLatentCodec(
        _TinyCausalLM(),
        _TinyCausalLM(),
        LLMCodecConfig(model_name="tiny", R=1, d_z=16, max_cot_len=16, causal_with_question=True),
    )
    loss, _, _ = codec.compute_loss(q_a[:, :5], q_mask, cot_a[:, :2], cot_mask[:, :2], cot_a[:, :2].clone())
    assert torch.isfinite(loss)
    loss.backward()
    codec.zero_grad(set_to_none=True)
    for p in codec.parameters():
        p.requires_grad_(False)
    codec.eval()

    model = CodecTargetCoLaR(
        llm=_TinyCausalLM(), tokenizer=_DummyTok(has_pad=True), codec=codec, codec_tokenizer=_DummyTok(has_pad=False), max_cot_len=16
    )
    out = model(["1+1?", "2+2?"], ["12", "1"], ["2", "4"], prompts=["Q1", "Q2"])
    assert out["total_loss"].requires_grad and torch.isfinite(out["total_loss"])
    out["total_loss"].backward()
    gz, tfz, m_z = model.eval().teacher_forced_latents(["1+1?", "2+2?"], ["12", "1"], ["2", "4"], prompts=["Q1", "Q2"])
    assert gz.shape == tfz.shape and m_z.sum() == 3


def test_route_a_residual_colar_and_lambda_inf_equivalence():
    from dlm.models.phase2_colar import sqrt_mean_pool_chunk

    torch.manual_seed(0)
    tok = _DummyTok(has_pad=False)
    enc = _TinyCausalLM(vocab_size=128, hidden_size=32)
    dec = _TinyCausalLM(vocab_size=128, hidden_size=32)
    cfg = LLMCodecConfig(
        model_name="tiny",
        R=5,
        d_z=32,
        max_cot_len=32,
        chunk_local=True,
        residual_colar=True,
        lambda_res=0.1,
        chunk_local_decode=True,
    )
    codec = LLMLatentCodec(enc, dec, cfg)
    assert isinstance(codec.latent_in, nn.Identity) and codec.cfg.d_z == 32

    chunks = [tok.encode("12+34"), tok.encode("=46")]
    z, _, stats = codec.encode_chunk_list(chunks)
    assert z.shape == (2, 32)
    assert float(stats["res_ratio"]) < 0.05  # near-zero init starts at sqrt_mean_pool

    # Isolation check: modifying chunk 0 does not alter chunk 1 latent
    z_alt, _, _ = codec.encode_chunk_list([tok.encode("99+88"), chunks[1]])
    assert torch.allclose(z[1], z_alt[1], atol=1e-6)

    # Loss + backward through chunk-local decoder
    loss, rec_l, _ = codec.compute_chunk_local_loss(chunks, eos_id=tok.eos_token_id)
    assert torch.isfinite(loss) and rec_l > 0
    loss.backward()
    assert codec.to_residual.weight.grad is not None and codec.offset_pos.weight.grad is not None

    # Exact lambda=inf check: zeroing residual makes Stage-2 inputs equal CoLaR's sqrt_mean_pool_chunk
    codec.zero_grad(set_to_none=True)
    with torch.no_grad():
        codec.to_residual.weight.zero_()
        codec.to_residual.bias.zero_()
    for p in codec.parameters():
        p.requires_grad_(False)
    codec.eval()

    llm_gen = _TinyCausalLM(vocab_size=128, hidden_size=32)
    # Match embedding weights so CoLaR sep / chunk pools match directly
    llm_gen.emb.weight.data.copy_(codec.encoder.emb.weight.data)
    gen = CodecTargetCoLaR(llm=llm_gen, tokenizer=_DummyTok(has_pad=True), codec=codec, codec_tokenizer=tok, max_cot_len=32)
    assert isinstance(gen.codec_in_proj, nn.Identity)

    sep_emb = torch.zeros((1, 1, 32))
    steps_embeds, steps_mask, _, z_targets = gen._encode_steps_with_frozen_codec(
        ["12+34=46"], sep_embed=sep_emb, step_lists=[["12+34=46"]]
    )
    t_ids = tok.encode("12+34=46")
    c0 = torch.tensor(t_ids[:5], dtype=torch.long)
    c1 = torch.tensor(t_ids[5:], dtype=torch.long)
    assert torch.allclose(steps_embeds[0, 1], sqrt_mean_pool_chunk(codec.encoder.emb(c0)), atol=1e-6)
    assert torch.allclose(steps_embeds[0, 2], sqrt_mean_pool_chunk(codec.encoder.emb(c1)), atol=1e-6)
    assert torch.allclose(z_targets[0, 0] * gen.embeds_std, steps_embeds[0, 1], atol=1e-6)

    out = gen(["Q?"], ["12+34=46"], ["46"], step_lists=[["12+34=46"]])
    assert torch.isfinite(out["total_loss"])
    out["total_loss"].backward()
    preds, n_lat, z_seq, _ = gen.eval().latent_generate(["Q?"], max_n_latent_forward=3, max_new_tokens=4, return_latent_info=True)
    assert preds.shape == (1, 4) and z_seq.shape[2] == 32
    _, dec_text = codec.decode_chunk_ids_and_text(codec.unstandardize(z_seq[0, : int(n_lat[0])]), tok)
    assert isinstance(dec_text, str)


def test_route_b_compute_aware_chunking_and_decodability():
    from dlm.data.chunking import build_codec_chunks
    from dlm.eval.gsm8k_metrics import compute_step_decodability, summarize_decodability

    tok = _DummyTok(has_pad=False)
    steps = ["<<16-3-4=9>>", "<<9*2=18>>"]
    chunks = build_codec_chunks(steps, tok, strategy="compute_aware", R=5, c_expr=12, c_res=4, max_cot_len=160)
    # 2 steps -> expr + res per step = 4 chunks
    assert len(chunks) == 4
    flat = [tid for c in chunks for tid in c]
    assert flat == tok.encode("<<16-3-4=9>> <<9*2=18>>")
    assert tok.decode(chunks[0]) == "<<16-3-4=" and tok.decode(chunks[1]) == "9>>"

    codec = LLMLatentCodec(
        _TinyCausalLM(vocab_size=128, hidden_size=32),
        _TinyCausalLM(vocab_size=128, hidden_size=32),
        LLMCodecConfig(
            model_name="tiny",
            R=5,
            d_z=16,
            max_cot_len=64,
            chunk_local=True,
            chunk_strategy="compute_aware",
            c_expr=12,
            c_res=4,
            chunk_local_decode=True,
        ),
    )
    loss, rec_l, _ = codec.compute_chunk_local_loss(chunks, eos_id=tok.eos_token_id)
    assert torch.isfinite(loss) and rec_l > 0
    loss.backward()
    codec.zero_grad(set_to_none=True)
    for p in codec.parameters():
        p.requires_grad_(False)
    codec.eval()

    gen = CodecTargetCoLaR(
        llm=_TinyCausalLM(vocab_size=128, hidden_size=32),
        tokenizer=_DummyTok(has_pad=True),
        codec=codec,
        codec_tokenizer=tok,
        max_cot_len=64,
    )
    out = gen(["Q?"], [" ".join(steps)], ["18"], step_lists=[steps])
    assert torch.isfinite(out["total_loss"])
    out["total_loss"].backward()

    # Check decodability helper distinguishes swapped operand order vs exact match + per-problem match
    d_exact = compute_step_decodability("<<16-3-4=9>> <<9*2=18>>", steps)
    d_swap = compute_step_decodability("<<16-3-4=9>> <<2*9=18>>", steps)
    d_extra = compute_step_decodability("<<16-3-4=9>> <<9*2=18>> <<1+1=2>>", steps)
    assert d_exact["value_matches"] == 2 and d_exact["full_step_matches"] == 2 and d_exact["all_steps_full_match"] is True
    assert d_swap["value_matches"] == 2 and d_swap["full_step_matches"] == 1 and d_swap["all_steps_value_match"] is True and d_swap["all_steps_full_match"] is False
    assert d_extra["all_steps_full_match"] is False
    agg = summarize_decodability([d_exact, d_swap])
    assert agg["step_value_decodability"] == 1.0 and agg["full_step_decodability"] == 0.75
    assert agg["problem_value_decodability"] == 1.0 and agg["problem_full_step_decodability"] == 0.5 and agg["n_problems"] == 2


def test_epoch_resume_roundtrip_and_skip(tmp_path):
    import random
    import time
    from dlm.train.resume_utils import (
        load_epoch_resume,
        save_epoch_resume,
        should_skip_completed,
        time_budget_exceeded,
    )

    assert not should_skip_completed(tmp_path)
    (tmp_path / "summary.txt").write_text("done")
    assert should_skip_completed(tmp_path)
    assert time_budget_exceeded(time.time() - 120.0, 1.0)
    assert not time_budget_exceeded(time.time(), 0.0)

    torch.manual_seed(7)
    random.seed(7)
    model_a = nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 2))
    trainable_names = {n for n, _ in model_a.named_parameters()}
    opt_a = torch.optim.AdamW(model_a.parameters(), lr=1e-2)
    x = torch.randn(3, 4)
    loss = model_a(x).sum()
    loss.backward()
    opt_a.step()

    ckpt_path = tmp_path / "resume_latest.pt"
    save_epoch_resume(
        ckpt_path,
        model_a,
        trainable_names,
        opt_a,
        scaler=None,
        epoch=4,
        update_step=123,
        tokens_seen=999,
        extra={"epoch_history": [{"epoch": 4, "val": 0.5}]},
    )

    # Mutate RNG & build fresh model/optimizer before loading checkpoint
    torch.manual_seed(999)
    random.seed(999)
    model_b = nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 2))
    opt_b = torch.optim.AdamW(model_b.parameters(), lr=1e-2)
    start_epoch, step, tokens, extra = load_epoch_resume(ckpt_path, model_b, opt_b, scaler=None)

    assert start_epoch == 5
    assert step == 123
    assert tokens == 999
    assert extra == {"epoch_history": [{"epoch": 4, "val": 0.5}]}
    for (na, pa), (nb, pb) in zip(model_a.named_parameters(), model_b.named_parameters()):
        assert na == nb and torch.allclose(pa, pb)
    assert opt_b.state_dict()["state"].keys() == opt_a.state_dict()["state"].keys()


def test_compute_aware_fallback_preserves_nl_sentences():
    tok = _DummyTok(has_pad=False)
    for s in ["Question:", "Let's think step by step:", "(Thinking speed: 5)", "###", "Answer:", "Stella is a jompus.", "Every jompus is a yumpus.", "True"]:
        tok.encode(s)
    codec = LLMLatentCodec(
        _TinyCausalLM(vocab_size=256, hidden_size=32),
        _TinyCausalLM(vocab_size=256, hidden_size=32),
        LLMCodecConfig(
            model_name="tiny",
            R=5,
            d_z=16,
            max_cot_len=64,
            chunk_local=True,
            chunk_strategy="compute_aware",
            c_expr=24,
            c_res=8,
            chunk_local_decode=True,
        ),
    ).eval()
    gen = CodecTargetCoLaR(
        llm=_TinyCausalLM(vocab_size=256, hidden_size=32),
        tokenizer=_DummyTok(has_pad=True),
        codec=codec,
        codec_tokenizer=tok,
        max_cot_len=64,
    )
    steps = ["Stella is a jompus.", "Every jompus is a yumpus."]
    out_with_list = gen(["Is Stella a yumpus?"], [" ".join(steps)], ["True"], step_lists=[steps])
    out_fallback = gen(["Is Stella a yumpus?"], [" ".join(steps)], ["True"])
    assert torch.isfinite(out_with_list["total_loss"]) and torch.isfinite(out_fallback["total_loss"])

    # Verify fallback splits sentences identically to explicit step_lists
    _, _, _, tgt_with = gen._encode_steps_with_frozen_codec(
        [" ".join(steps)], sep_embed=torch.zeros((1, 1, 32)), step_lists=[steps]
    )
    _, _, _, tgt_fall = gen._encode_steps_with_frozen_codec(
        [" ".join(steps)], sep_embed=torch.zeros((1, 1, 32))
    )
    assert tgt_with.shape == tgt_fall.shape and torch.allclose(tgt_with, tgt_fall)


def test_refresh_codi_signature_matches_build_codi_model():
    import inspect
    import pytest

    pytest.importorskip("peft")
    from dlm.train.train_codi import build_codi_model

    sig = inspect.signature(build_codi_model)
    assert "tokenizer" not in sig.parameters


def test_causal_with_question_respects_configurable_max_q_len():
    tok = _DummyTok(has_pad=True)
    for ch in "Q? ### <<1+1=2>> 2 abcdefghij":
        tok.encode(ch)
    codec = LLMLatentCodec(
        _TinyCausalLM(vocab_size=256, hidden_size=32),
        _TinyCausalLM(vocab_size=256, hidden_size=32),
        LLMCodecConfig(model_name="tiny", R=2, d_z=16, max_cot_len=16, chunk_local=False, causal_with_question=True),
    ).eval()
    seen_q_lens = []
    orig_encode = codec.encode_standardized

    def _spy_encode(cot_ids, cot_mask, q_ids=None, q_mask=None):
        if q_ids is not None:
            seen_q_lens.append(q_ids.shape[1])
        return orig_encode(cot_ids, cot_mask, q_ids=q_ids, q_mask=q_mask)

    codec.encode_standardized = _spy_encode
    gen = CodecTargetCoLaR(
        llm=_TinyCausalLM(vocab_size=256, hidden_size=32),
        tokenizer=tok,
        codec=codec,
        codec_tokenizer=tok,
        max_cot_len=16,
        max_q_len=256,
    )
    long_q = " ".join(["abc"] * 45) + "?"
    out = gen([long_q], ["<<1+1=2>>"], ["2"])
    assert torch.isfinite(out["total_loss"])
    assert seen_q_lens and seen_q_lens[0] > 128


def test_codec_colar_gen_contiguous_mask_decode_eos_and_gate(tmp_path):
    import pytest
    from dlm.train.train_colar_codec_gen import _decode_until_eos

    tok = _DummyTok(has_pad=True)
    for ch in "Short? Longer query abcdefg":
        tok.encode(ch)
    # 1. EOS slicing stops decoding before trailing tokens
    assert _decode_until_eos([tok.encode("1")[0], tok.encode("2")[0], tok.eos_token_id, tok.encode("Q")[0]], tok) == "12"

    # 2. Compact mask & B>1 vs bs=1 equivalence even when sample 0 stops earlier than sample 1
    llm = _TinyCausalLM(vocab_size=256, hidden_size=32)
    codec = LLMLatentCodec(
        _TinyCausalLM(vocab_size=256, hidden_size=32),
        _TinyCausalLM(vocab_size=256, hidden_size=32),
        LLMCodecConfig(model_name="tiny", R=2, d_z=16, max_cot_len=16, chunk_local=True),
    ).eval()
    gen = CodecTargetCoLaR(llm=llm, tokenizer=tok, codec=codec, codec_tokenizer=tok, max_cot_len=16, deterministic=True).eval()
    qs = ["Short?", "Longer query abcdefg?"]
    pred_b, nlat_b, z_b, kv_b = gen.latent_generate(qs, max_n_latent_forward=3, max_new_tokens=3, return_latent_info=True)
    gen_mask = llm.seen_generate_masks[-1]
    for row in gen_mask.tolist():
        seen_one = False
        for v in row:
            if v == 1:
                seen_one = True
            else:
                assert not seen_one
    p0, n0, z0, kv0 = gen.latent_generate([qs[0]], max_n_latent_forward=3, max_new_tokens=3, return_latent_info=True)
    p1, n1, z1, kv1 = gen.latent_generate([qs[1]], max_n_latent_forward=3, max_new_tokens=3, return_latent_info=True)
    assert torch.equal(pred_b[0:1], p0) and torch.equal(pred_b[1:2], p1)
    assert torch.equal(nlat_b[0:1], n0) and torch.equal(nlat_b[1:2], n1)
    assert torch.equal(kv_b[0:1], kv0) and torch.equal(kv_b[1:2], kv1)
    assert torch.allclose(z_b[0, : int(n0.item())], z0[0, : int(n0.item())], atol=1e-5)

    # 3. Gate enforcement in load_frozen_codec (checked before loading HF/PEFT backbone)
    import importlib.util
    from pathlib import Path
    from dlm.train.train_llm_generator import load_frozen_codec

    mod_path = Path(__file__).resolve().parents[1] / "scripts" / "refresh_affected_evals.py"
    if mod_path.exists():
        spec = importlib.util.spec_from_file_location("refresh_affected_evals", mod_path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert mod._detect_dataset("local_colar_gen_r1_s0", {}) == "gsm8k"
        assert mod._detect_dataset("m3_prosqa_rb_gen_15ep_s0", {}) == "prosqa"

    bad_ckpt = tmp_path / "failed_codec.pt"
    torch.save({"cfg": {"model_name": "tiny", "R": 2, "d_z": 16}, "state_dict": {}, "gate_passed": False}, bad_ckpt)
    with pytest.raises(RuntimeError, match="gate_passed=False"):
        load_frozen_codec(str(bad_ckpt), torch.device("cpu"), torch.float32)


