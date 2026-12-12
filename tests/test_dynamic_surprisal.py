"""Unit tests for causal surprisal chunking and variable-length <EOC> + K-query codec."""
from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from dlm.data.gsm8k_aug import GSM8KExample
from dlm.data.surprisal_chunking import (
    SurprisalChunkStore,
    compute_causal_token_nlls,
    parse_reasoning_steps,
    segment_by_causal_surprisal,
    tokenize_steps_with_boundaries,
)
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


class _CharOffsetTokenizer:
    """Deterministic character tokenizer with `return_offsets_mapping=True` support."""

    def __init__(self):
        self.vocab = {"[PAD]": 0, "<bos>": 1, "<eos>": 2, "###": 3}
        self.pad_token = "[PAD]"
        self.pad_token_id = 0
        self.bos_token = "<bos>"
        self.bos_token_id = 1
        self.eos_token = "<eos>"
        self.eos_token_id = 2
        self.unk_token_id = 99
        self.padding_side = "left"

    def encode(self, text: str, add_special_tokens: bool = False):
        out = [self.bos_token_id] if add_special_tokens else []
        for ch in text:
            if ch not in self.vocab:
                self.vocab[ch] = 10 + len(self.vocab)
            out.append(self.vocab[ch])
        return out

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self.vocab.get(tok, self.unk_token_id)

    def __call__(self, text, return_tensors=None, add_special_tokens=False, padding=False, return_offsets_mapping=False):
        if isinstance(text, str):
            ids = self.encode(text, add_special_tokens=add_special_tokens)
            out = {"input_ids": ids}
            if return_offsets_mapping:
                out["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
            return out
        encs = [self.encode(t, add_special_tokens=add_special_tokens) for t in text]
        mx = max(1, max(len(e) for e in encs))
        ids, mask = [], []
        for e in encs:
            p = mx - len(e)
            if self.padding_side == "left":
                ids.append([self.pad_token_id] * p + e)
                mask.append([0] * p + [1] * len(e))
            else:
                ids.append(e + [self.pad_token_id] * p)
                mask.append([1] * len(e) + [0] * p)
        return {"input_ids": torch.tensor(ids, dtype=torch.long), "attention_mask": torch.tensor(mask, dtype=torch.long)}

    def decode(self, token_ids, skip_special_tokens=True):
        inv = {v: k for k, v in self.vocab.items()}
        skip = {self.pad_token_id, self.eos_token_id, self.bos_token_id} if skip_special_tokens else set()
        return "".join(inv.get(int(t), "") for t in token_ids if int(t) not in skip)


def test_causal_boundary_invariance():
    """(a) Mutating future tokens x_{>t} must never alter NLLs or cut points <= t."""
    torch.manual_seed(0)
    tok = _CharOffsetTokenizer()
    base_lm = _TinyCausalLM(vocab_size=256, hidden_size=32).eval()

    ex_a = GSM8KExample(
        question="2+3?",
        steps=["<<2+3=5>>", "<<5*4=20>>", "<<20+1=21>>"],
        answer="21",
        prompt="Q: 2+3?\n",
        target="",
    )
    ex_b = GSM8KExample(
        question="2+3?",
        steps=["<<2+3=5>>", "<<5*4=20>>", "<<99-88=11>>"],
        answer="11",
        prompt="Q: 2+3?\n",
        target="",
    )

    rec_a = compute_causal_token_nlls(base_lm, tok, [ex_a], device=torch.device("cpu"), batch_size=2, is_nl=False)[0]
    rec_b = compute_causal_token_nlls(base_lm, tok, [ex_b], device=torch.device("cpu"), batch_size=2, is_nl=False)[0]

    prefix_len = len("<<2+3=5>> <<5*4=20>>")
    assert rec_a["c_ids"][:prefix_len] == rec_b["c_ids"][:prefix_len]
    assert torch.allclose(
        torch.tensor(rec_a["nlls"][:prefix_len]),
        torch.tensor(rec_b["nlls"][:prefix_len]),
        atol=1e-6,
    )

    for aligned in (False, True):
        cuts_a_set = set(rec_a["step_cuts"]) if aligned else None
        cuts_b_set = set(rec_b["step_cuts"]) if aligned else None
        spans_a = segment_by_causal_surprisal(rec_a["nlls"], tau=3.0, r_min=2, r_max=6, step_end_cuts=cuts_a_set)
        spans_b = segment_by_causal_surprisal(rec_b["nlls"], tau=3.0, r_min=2, r_max=6, step_end_cuts=cuts_b_set)
        # All cuts strictly inside the unmutated prefix (<= prefix_len) must be identical.
        prefix_cuts_a = [b for (_, b) in spans_a if b <= prefix_len]
        prefix_cuts_b = [b for (_, b) in spans_b if b <= prefix_len]
        assert prefix_cuts_a == prefix_cuts_b


def test_zero_cross_step_boundary_crossings_aug_and_nl():
    """(b) step_aligned_surprisal never crosses step boundaries on GSM8K-Aug or GSM8K-Aug-NL."""
    tok = _CharOffsetTokenizer()

    # Templated GSM8K-Aug
    aug_steps = ["<<600*30/100=180>>", "<<600*10/100=60>>", "<<180+60=240>>", "<<600-240=360>>"]
    c_ids_aug, step_cuts_aug, _, _ = tokenize_steps_with_boundaries(aug_steps, tok, max_cot_len=256, is_nl=False)
    # Low-surprisal uniform NLLs that would force cross-step straddling without step constraints
    nlls_aug = [0.5] * len(c_ids_aug)
    spans_aligned = segment_by_causal_surprisal(nlls_aug, tau=2.5, r_min=2, r_max=8, step_end_cuts=step_cuts_aug)
    spans_unaligned = segment_by_causal_surprisal(nlls_aug, tau=2.5, r_min=2, r_max=8, step_end_cuts=None)

    assert len(step_cuts_aug) == 3
    assert all(not any(a < c < b for c in step_cuts_aug) for (a, b) in spans_aligned)
    assert any(any(a < c < b for c in step_cuts_aug) for (a, b) in spans_unaligned)

    # Untemplated GSM8K-Aug-NL (single-string cot from gsm8k-nl.py with decimals + multiple sentences)
    nl_raw = ["First, 1.5 x 2 = 3.0 cups. Next, 3.0 + 2.5 = 5.5 cups. Total is 10 cups."]
    parsed_nl = parse_reasoning_steps(nl_raw, is_nl=True)
    assert len(parsed_nl) == 3  # did not split inside 1.5, 3.0, or 2.5
    c_ids_nl, step_cuts_nl, _, _ = tokenize_steps_with_boundaries(nl_raw, tok, max_cot_len=256, is_nl=True)
    nlls_nl = [0.4] * len(c_ids_nl)
    spans_nl_aligned = segment_by_causal_surprisal(nlls_nl, tau=2.0, r_min=2, r_max=8, step_end_cuts=step_cuts_nl)
    assert len(step_cuts_nl) == 2
    assert all(not any(a < c < b for c in step_cuts_nl) for (a, b) in spans_nl_aligned)


def test_zero_cross_chunk_encoder_leakage_with_k_query_pooling():
    """(c) Mutating other chunks in the batch never changes z_j or pooled states of chunk j."""
    torch.manual_seed(0)
    cfg = LLMCodecConfig(
        model_name="tiny",
        R=5,
        d_z=16,
        max_cot_len=64,
        use_eoc_codec=True,
        k_pool_queries=4,
        r_min=2,
        r_max=8,
        chunk_strategy="step_aligned_surprisal",
    )
    codec = LLMLatentCodec(_TinyCausalLM(128, 32), _TinyCausalLM(128, 32), cfg).eval()

    chunks_a = [[10, 11], [20, 21, 22, 23, 24], [30, 31, 32]]
    chunks_b = [[99, 98, 97, 96, 95, 94], [20, 21, 22, 23, 24], [88, 87]]

    _, mu_a, _ = codec.encode_chunk_list(chunks_a, pad_id=0)
    _, mu_b, _ = codec.encode_chunk_list(chunks_b, pad_id=0)
    assert torch.allclose(mu_a[1], mu_b[1], atol=1e-6)
    assert not torch.allclose(mu_a[0], mu_b[0], atol=1e-4)

    # Also verify causal within-chunk isolation on encoder hidden states (mutating future tokens inside chunk j).
    c_ids_1 = torch.tensor([[20, 21, 22, 23, 24]])
    c_ids_2 = torch.tensor([[20, 21, 77, 78, 79]])
    mask = torch.ones_like(c_ids_1)
    h1 = codec.encoder(input_ids=c_ids_1, attention_mask=mask, output_hidden_states=True).hidden_states[-1]
    h2 = codec.encoder(input_ids=c_ids_2, attention_mask=mask, output_hidden_states=True).hidden_states[-1]
    assert torch.allclose(h1[:, :2, :], h2[:, :2, :], atol=1e-6)


def test_eoc_round_trip_mixed_lengths():
    """(d) Exact <EOC> supervision & round-trip concatenation across mixed chunk lengths L in [2, r_max]."""
    torch.manual_seed(0)
    tok = _CharOffsetTokenizer()
    r_max = 8
    cfg = LLMCodecConfig(
        model_name="tiny",
        R=5,
        d_z=32,
        max_cot_len=64,
        beta=0.01,
        use_eoc_codec=True,
        k_pool_queries=4,
        r_min=2,
        r_max=r_max,
        chunk_strategy="step_aligned_surprisal",
    )
    codec = LLMLatentCodec(_TinyCausalLM(128, 64), _TinyCausalLM(128, 64), cfg)
    assert codec.eoc_token_id == 128

    # Mixed chunk lengths L in {2, 3, 5, 8}
    chunks = [
        [10, 11],
        [12, 13, 14],
        [15, 16, 17, 18, 19],
        [20, 21, 22, 23, 24, 25, 26, 27],
    ]
    assert [len(c) for c in chunks] == [2, 3, 5, 8]
    opt = torch.optim.AdamW(codec.parameters(), lr=1e-3)
    codec.train()
    for _ in range(450):
        opt.zero_grad()
        loss, _, _ = codec.compute_chunk_local_loss(chunks, eos_id=tok.eos_token_id, pad_id=0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(codec.parameters(), 1.0)
        opt.step()

    codec.eval()
    _, mu, _ = codec.encode_chunk_list(chunks, pad_id=0)
    logits = codec.decode_chunk_logits(mu, out_len=r_max + 1)
    assert logits.shape == (4, r_max + 1, 129)

    pred_argmax = logits.argmax(dim=-1)
    for i, ch in enumerate(chunks):
        # Explicit <EOC> token must appear at exact boundary index len(ch)
        assert int(pred_argmax[i, len(ch)].item()) == codec.eoc_token_id

    decoded_chunks, _ = codec.decode_chunk_ids_and_text(mu, tok)
    assert decoded_chunks == chunks
    flat_gold = [tid for ch in chunks for tid in ch]
    flat_pred = [tid for ch in decoded_chunks for tid in ch]
    assert flat_pred == flat_gold


def test_surprisal_store_and_colar_stage2_integration(tmp_path):
    """Verify SurprisalChunkStore round-trip + CodecTargetCoLaR forward/backward + backward-compat config."""
    torch.manual_seed(0)
    tok_c = _CharOffsetTokenizer()
    tok_g = _CharOffsetTokenizer()
    base_lm = _TinyCausalLM(vocab_size=256, hidden_size=32).eval()
    exs = [
        GSM8KExample(question="1+1?", steps=["<<1+1=2>>", "<<2+3=5>>"], answer="5", prompt="Q:1+1?\n", target=""),
        GSM8KExample(question="2+2?", steps=["<<2+2=4>>"], answer="4", prompt="Q:2+2?\n", target=""),
    ]
    recs = compute_causal_token_nlls(base_lm, tok_c, exs, device=torch.device("cpu"), batch_size=2, is_nl=False)
    store = SurprisalChunkStore.from_records(recs)
    p = tmp_path / "cache.pt"
    store.save(p)
    reloaded = SurprisalChunkStore.load(p)
    assert len(reloaded) == 2

    cfg = LLMCodecConfig(
        model_name="tiny",
        R=5,
        d_z=16,
        max_cot_len=64,
        use_eoc_codec=True,
        k_pool_queries=2,
        r_min=2,
        r_max=8,
        surprisal_tau=3.0,
        chunk_strategy="step_aligned_surprisal",
    )
    codec = LLMLatentCodec(_TinyCausalLM(256, 32), _TinyCausalLM(256, 32), cfg).eval()
    gen_llm = _TinyCausalLM(vocab_size=256, hidden_size=32)
    gen = CodecTargetCoLaR(
        llm=gen_llm,
        tokenizer=tok_g,
        codec=codec,
        codec_tokenizer=tok_c,
        max_cot_len=64,
        surprisal_store=reloaded,
    )
    out = gen(
        [e.question for e in exs],
        [" ".join(e.steps) for e in exs],
        [e.answer for e in exs],
        prompts=[e.prompt for e in exs],
        step_lists=[e.steps for e in exs],
    )
    assert out["total_loss"].requires_grad and torch.isfinite(out["total_loss"])
    out["total_loss"].backward()
    assert all(p.grad is None for p in codec.parameters())

    # Backward compatibility: default LLMCodecConfig creates zero new EOC/pooling keys
    old_codec = LLMLatentCodec(_TinyCausalLM(128, 32), _TinyCausalLM(128, 32), LLMCodecConfig(model_name="tiny", R=5, d_z=16, chunk_strategy="compute_aware"))
    assert not hasattr(old_codec, "eoc_head")
    assert not hasattr(old_codec, "pool_queries")
    assert old_codec.offset_pos.num_embeddings == 14
