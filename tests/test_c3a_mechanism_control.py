"""Unit tests for Track A C3a mechanism controls in ConceptAR."""
from __future__ import annotations

import torch

from dlm.generators.ar import ConceptAR


def test_concept_ar_larger_head():
    gen = ConceptAR(d_concept=32, n_layers=2, n_heads=4, max_concepts=16, head_hidden=8, head_depth=5)
    cond = torch.randn(2, 4, 32)
    target = torch.randn(2, 3, 32)
    loss = gen.fit_step(target, cond)
    assert torch.isfinite(loss)
    loss.backward()
    out = gen.sample(cond, n_target=3)
    assert out.shape == (2, 3, 32)


def test_concept_ar_two_pass_non_leaking_and_aligned():
    torch.manual_seed(0)
    gen = ConceptAR(d_concept=32, n_layers=2, n_heads=4, max_concepts=16, two_pass=True).eval()
    cond = torch.randn(1, 4, 32)
    target_a = torch.randn(1, 3, 32)
    target_b = target_a.clone()
    target_b[:, 1:, :] = torch.randn_like(target_b[:, 1:, :]) * 5.0

    # Perturbing target[1:] must not affect hidden prediction at k=0 or k=1? Wait:
    # k=1 sees target[0] (identical in a & b), so k=0 and k=1 MUST be identical!
    seq_a = torch.cat([cond, gen.bos.expand(1, 1, 32), target_a[:, :-1]], dim=1)
    seq_b = torch.cat([cond, gen.bos.expand(1, 1, 32), target_b[:, :-1]], dim=1)
    h_a = gen._hidden_two_pass_train(seq_a, mc=4, mt=3)
    h_b = gen._hidden_two_pass_train(seq_b, mc=4, mt=3)
    assert torch.allclose(h_a[:, :2], h_b[:, :2], atol=1e-6), "two_pass leaked future target!"
    assert not torch.allclose(h_a[:, 2:], h_b[:, 2:], atol=1e-4)

    # Train/eval alignment: sample loop's per-step hidden state for k=0,1 matches _hidden_two_pass_train
    with torch.no_grad():
        seq_k1 = torch.cat([cond, gen.bos.expand(1, 1, 32), target_a[:, :1]], dim=1)
        x_clean = gen.pos(seq_k1)
        h1_all = x_clean
        for blk in gen.blocks:
            h1_all = blk(h1_all)
        h1 = gen.norm(h1_all)[:, -1:, :]
        q_tok = gen.two_pass_proj(h1) + gen.two_pass_query + gen.pos.pos[:, 4 + 1 + 1 : 4 + 2 + 1, :]
        x_2 = torch.cat([x_clean, q_tok], dim=1)
        for blk in gen.blocks:
            x_2 = blk(x_2)
        h_eval_k1 = gen.norm(x_2)[:, -1, :]
    assert torch.allclose(h_a[:, 1], h_eval_k1, atol=1e-6), "train vs eval hidden mismatch!"

    gen.train()
    loss = gen.fit_step(target_a, cond)
    assert torch.isfinite(loss)
    loss.backward()
    out = gen.eval().sample(cond, n_target=3)
    assert out.shape == (1, 3, 32)


def test_tf_probe_supports_two_pass(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import dlm.eval.tf_probe as tf_probe

    torch.manual_seed(0)
    gen = ConceptAR(d_concept=32, n_layers=2, n_heads=4, max_concepts=16, two_pass=True).eval()

    class _FakeAE:
        R = 1
        def encode(self, x, sample=False):
            return torch.randn(x.shape[0], x.shape[1], 32)
        def decode(self, z, out_len):
            return torch.randn(z.shape[0], out_len, 10)

    class _FakeTask:
        n = 1
        answer_len = 3
        def sample(self, n, depth, rng):
            import numpy as np
            return SimpleNamespace(
                prompt=np.zeros((n, 4), dtype=np.int64),
                answer=np.zeros((n, 3), dtype=np.int64),
            )

    monkeypatch.setattr(tf_probe, "load_generator", lambda path, device: (gen, _FakeAE(), _FakeAE(), {}))
    monkeypatch.setattr(tf_probe, "_task_from_meta", lambda ckpt: _FakeTask())
    res = tf_probe.probe("dummy.pt", depth=2, n=2, device=torch.device("cpu"))
    assert res["m_answer"] == 3 and len(res["per_span"]) == 3
