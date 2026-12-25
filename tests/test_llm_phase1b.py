from types import SimpleNamespace

import pytest
pytest.importorskip("transformers")
import torch
from transformers import LlamaConfig, LlamaForCausalLM
from dlm.models.codec_colar_gen import CodecTargetCoLaR
from dlm.models.llm_codec import LLMCodecConfig, LLMLatentCodec, LLMLatentGenerator


def _tiny_llama():
    cfg = LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    return LlamaForCausalLM(cfg)


def test_llm_codec_and_generator_shapes():
    torch.manual_seed(0)
    codec_cfg = LLMCodecConfig(model_name="tiny", R=4, d_z=16, max_cot_len=32)
    codec = LLMLatentCodec(_tiny_llama(), _tiny_llama(), codec_cfg)

    q_ids = torch.randint(3, 128, (2, 10))
    q_mask = torch.ones_like(q_ids)
    cot_ids = torch.randint(3, 128, (2, 16))
    cot_mask = torch.ones_like(cot_ids)
    labels = cot_ids.clone()

    total_loss, rec_loss, kl_loss = codec.compute_loss(q_ids, q_mask, cot_ids, cot_mask, labels)
    assert total_loss.ndim == 0 and rec_loss > 0 and kl_loss > 0
    total_loss.backward()

    codec.eval()
    z_gold = codec.encode_standardized(cot_ids, cot_mask)
    assert z_gold.shape == (2, 4, 16)

    gen = LLMLatentGenerator(_tiny_llama(), d_z=16, head_inner_steps=2)
    flow_loss = gen.fit_step(q_ids, q_mask, z_gold)
    assert flow_loss.ndim == 0
    flow_loss.backward()

    gen.eval()
    tf_z = gen.teacher_forced_sample(q_ids, q_mask, z_gold, steps=2)
    fr_z = gen.sample(q_ids, q_mask, n_latents=4, steps=2)
    assert tf_z.shape == (2, 4, 16)
    assert fr_z.shape == (2, 4, 16)

    decoded = codec.decode_logits(codec.unstandardize(fr_z), q_ids, q_mask, out_len=16)
    assert decoded.shape == (2, 16, 128)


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


def test_chunk_local_codec_isolation_and_colar_target_generator():
    torch.manual_seed(0)
    # 1. Verify chunk_local=True gives exact chunk isolation vs full-trace causal leakage.
    cot_a = torch.tensor([[10, 11, 12, 13]])
    cot_b = torch.tensor([[42, 43, 12, 13]])
    mask = torch.ones_like(cot_a)

    local_codec = LLMLatentCodec(_tiny_llama(), _tiny_llama(), LLMCodecConfig(model_name="tiny", R=1, d_z=16, max_cot_len=16, chunk_local=True)).eval()
    mu_a, _ = local_codec.encode_posterior(cot_a, mask)
    mu_b, _ = local_codec.encode_posterior(cot_b, mask)
    assert torch.allclose(mu_a[:, 2:], mu_b[:, 2:], atol=1e-6)
    assert not torch.allclose(mu_a[:, :2], mu_b[:, :2], atol=1e-4)

    causal_codec = LLMLatentCodec(_tiny_llama(), _tiny_llama(), LLMCodecConfig(model_name="tiny", R=1, d_z=16, max_cot_len=16, chunk_local=False)).eval()
    ca_a, _ = causal_codec.encode_posterior(cot_a, mask)
    ca_b, _ = causal_codec.encode_posterior(cot_b, mask)
    assert not torch.allclose(ca_a[:, 2:], ca_b[:, 2:], atol=1e-4)

    # 2. Verify CodecTargetCoLaR forward/backward (gradients to generator only, none to codec) + rollout.
    tok_codec = _DummyTok(has_pad=False)
    tok_gen = _DummyTok(has_pad=True)
    llm = _tiny_llama()
    llm.generate = lambda inputs_embeds, attention_mask=None, max_new_tokens=4, **kw: torch.full(
        (inputs_embeds.shape[0], max_new_tokens), 6, dtype=torch.long
    )

    model = CodecTargetCoLaR(llm=llm, tokenizer=tok_gen, codec=local_codec, codec_tokenizer=tok_codec, max_cot_len=16)
    out = model(["1+1?", "2+2?"], ["12", "1"], ["2", "4"])
    assert out["total_loss"].requires_grad and torch.isfinite(out["total_loss"])
    out["total_loss"].backward()

    assert model.codec_in_proj.weight.grad is not None
    assert model.latent_policy.mean.weight.grad is not None
    assert all(p.grad is None for p in local_codec.parameters())

    model.eval()
    preds, n_lat, z_seq, kv_len = model.latent_generate(
        ["1+1?", "2+2?"], max_n_latent_forward=3, max_new_tokens=4, return_latent_info=True
    )
    assert preds.shape == (2, 4)
    assert z_seq.shape[0] == 2 and z_seq.shape[2] == 16 and (n_lat >= 1).all()
    assert (kv_len > 0).all()

    # 3. Verify R>1 encode_posterior ignores padded token IDs where cot_mask == 0.
    codec_r4 = LLMLatentCodec(
        _tiny_llama(), _tiny_llama(), LLMCodecConfig(model_name="tiny", R=4, d_z=16, max_cot_len=16)
    ).eval()
    cot_pad_a = torch.tensor([[10, 11, 12, 13, 14, 0, 0, 0]])
    cot_pad_b = torch.tensor([[10, 11, 12, 13, 14, 99, 77, 55]])
    cot_mask = torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0]])
    mu_pa, _ = codec_r4.encode_posterior(cot_pad_a, cot_mask)
    mu_pb, _ = codec_r4.encode_posterior(cot_pad_b, cot_mask)
    assert torch.allclose(mu_pa, mu_pb, atol=1e-6)


def test_vae_empty_chunk_masked():
    torch.manual_seed(0)
    codec = LLMLatentCodec(
        _tiny_llama(),
        _tiny_llama(),
        LLMCodecConfig(model_name="tiny", R=4, d_z=16, max_cot_len=16, chunk_local=True, chunk_local_decode=True),
    ).eval()
    z_clean, mu_clean, stats_clean = codec.encode_chunk_list([[10, 11], [12, 13]])
    z_empty, mu_empty, stats_empty = codec.encode_chunk_list([[10, 11], [], [12, 13]])
    assert torch.allclose(z_empty[1], torch.zeros_like(z_empty[1]), atol=1e-6)
    assert torch.allclose(mu_empty[1], torch.zeros_like(mu_empty[1]), atol=1e-6)
    assert torch.allclose(mu_empty[[0, 2]], mu_clean, atol=1e-6)
    assert torch.allclose(stats_empty["kl_loss"], stats_clean["kl_loss"], atol=1e-6)


def test_load_frozen_codec_rejects_missing_or_failed_gate(tmp_path):
    import pytest

    from dlm.models.entropy_hybrid import load_frozen_entropy_hybrid_codec
    from dlm.train.train_llm_generator import load_frozen_codec

    bad_payloads = [
        ("false.pt", {"cfg": {}, "gate_passed": False}),
        ("none.pt", {"cfg": {}, "gate_passed": None}),
        ("missing.pt", {"cfg": {}}),
    ]
    for fname, payload in bad_payloads:
        p = tmp_path / fname
        torch.save(payload, p)
        with pytest.raises(RuntimeError, match="did not pass reconstruction gate"):
            load_frozen_codec(str(p), torch.device("cpu"), torch.float32)
        with pytest.raises(RuntimeError, match="did not pass reconstruction gate"):
            load_frozen_entropy_hybrid_codec(str(p), torch.device("cpu"), torch.float32)
