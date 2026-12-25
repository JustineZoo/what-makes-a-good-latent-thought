"""CPU unit tests for Step 2 Multi-Slot Redundancy & Static-Bias Audit."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

from scripts.analyze_codi_redundancy import (
    benjamini_hochberg_fdr,
    compute_retention_metrics,
    exact_mcnemar_test,
    paired_bootstrap_ci,
)
from scripts.codi_redundancy_audit import (
    assert_split_disjointness,
    build_m_of_t_specs,
    build_variance_component_trajectory,
    classify_chunk_role,
    compute_anova_decomposition,
    compute_centered_pca_metrics,
    compute_pairwise_offdiag_cosine,
    compute_reference_stats,
    compute_role_parity_agreement,
    resolve_safe_mu_t,
    FallbackTracker,
)


# ---------------------------------------------------------------------------
# 1. ANOVA Decomposition Exactness + 4 Edge Cases
# ---------------------------------------------------------------------------


def test_anova_balanced_orthogonality_and_edge_cases():
    rng = np.random.RandomState(7)
    N, T, D = 20, 6, 16

    # Generic random tensor
    arr = rng.randn(N, T, D)
    res = compute_anova_decomposition([arr[i] for i in range(N)], assert_balanced_orth=True, tol=1e-5)
    assert res["is_balanced"] is True
    assert abs(res["var_total"] - (res["var_time"] + res["var_inst"] + res["var_resid"])) < 1e-5

    # (a) Pure constant c -> all variances 0
    const = np.full((N, T, D), 3.14)
    rc = compute_anova_decomposition([const[i] for i in range(N)], assert_balanced_orth=True, tol=1e-5)
    assert rc["var_total"] == pytest.approx(0.0, abs=1e-12)
    assert rc["var_time"] == pytest.approx(0.0, abs=1e-12)
    assert rc["var_inst"] == pytest.approx(0.0, abs=1e-12)
    assert rc["var_resid"] == pytest.approx(0.0, abs=1e-12)

    # (b) Pure mu_t -> Var_time / Var_total == 1
    mu_t = rng.randn(1, T, D)
    pure_t = np.broadcast_to(mu_t, (N, T, D)).copy()
    rt = compute_anova_decomposition([pure_t[i] for i in range(N)], assert_balanced_orth=True, tol=1e-5)
    assert rt["share_time"] == pytest.approx(1.0, abs=1e-10)
    assert rt["share_inst"] == pytest.approx(0.0, abs=1e-10)
    assert rt["share_resid"] == pytest.approx(0.0, abs=1e-10)

    # (c) Pure mu_i -> Var_inst / Var_total == 1
    mu_i = rng.randn(N, 1, D)
    pure_i = np.broadcast_to(mu_i, (N, T, D)).copy()
    ri = compute_anova_decomposition([pure_i[i] for i in range(N)], assert_balanced_orth=True, tol=1e-5)
    assert ri["share_inst"] == pytest.approx(1.0, abs=1e-10)
    assert ri["share_time"] == pytest.approx(0.0, abs=1e-10)
    assert ri["share_resid"] == pytest.approx(0.0, abs=1e-10)

    # (d) Pure residual (row- and col-centered) -> Var_resid / Var_total == 1
    raw = rng.randn(N, T, D)
    raw = raw - raw.mean(axis=0, keepdims=True)
    raw = raw - raw.mean(axis=1, keepdims=True)
    rr = compute_anova_decomposition([raw[i] for i in range(N)], assert_balanced_orth=True, tol=1e-5)
    assert rr["share_resid"] == pytest.approx(1.0, abs=1e-10)
    assert rr["share_time"] == pytest.approx(0.0, abs=1e-10)
    assert rr["share_inst"] == pytest.approx(0.0, abs=1e-10)


def test_anova_unbalanced_reports_cross_term():
    rng = np.random.RandomState(11)
    trajs = [rng.randn(L, 8) for L in (3, 5, 6, 8, 4, 7)]
    res = compute_anova_decomposition(trajs, assert_balanced_orth=False)
    assert res["is_balanced"] is False
    assert math.isfinite(res["cross_term"])
    assert res["var_total"] == pytest.approx(
        res["var_time"] + res["var_inst"] + res["var_resid"] + res["cross_term"], rel=1e-10, abs=1e-10
    )


# ---------------------------------------------------------------------------
# 2. Pairwise Off-Diagonal Cosine & Effective Rank
# ---------------------------------------------------------------------------


def test_pairwise_cosine_and_effective_rank():
    # Collapsed constant matrix -> pairwise cos == 1.0, eff rank == 1.0
    v = np.linspace(0.5, 2.0, 16)
    const_mat = np.tile(v, (24, 1))
    pw_c = compute_pairwise_offdiag_cosine(const_mat, max_n=256)
    pca_c = compute_centered_pca_metrics(const_mat)
    assert pw_c["mean"] == pytest.approx(1.0, abs=1e-12)
    assert pca_c["entropy_eff_rank"] == pytest.approx(1.0, abs=1e-12)
    assert pca_c["participation_ratio"] == pytest.approx(1.0, abs=1e-12)

    # High-dim isotropic random vectors -> off-diag cosine near 0.0, high eff rank
    rng = np.random.RandomState(42)
    iso = rng.randn(128, 512)
    pw_i = compute_pairwise_offdiag_cosine(iso, max_n=256, seed=42)
    pca_i = compute_centered_pca_metrics(iso)
    assert abs(pw_i["mean"]) < 0.05
    assert pca_i["entropy_eff_rank"] > 50.0


# ---------------------------------------------------------------------------
# 3. Cache Safety & cur_pos[:, -1:] + 1 Regression + closed_loop vs cached_override
# ---------------------------------------------------------------------------


class _DummyStatefulKV(nn.Module):
    """3-step stateful causal model where slot 2 depends on slot 1 and RoPE checks position shape (1,1)."""

    def __init__(self, d: int = 8, vocab: int = 12):
        super().__init__()
        self.proj_z = nn.Linear(d, d, bias=False)
        self.head = nn.Linear(d, vocab, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.q_proj = nn.Linear(d, d, bias=False)

    def _step(self, x: torch.Tensor, kv: list | None, pos_ids: torch.Tensor):
        assert pos_ids.shape == (1, x.shape[1]), f"Bad position_ids shape {tuple(pos_ids.shape)}"
        k = self.k_proj(x)
        v = self.v_proj(x)
        if kv is None:
            K, V = k, v
        else:
            # Return fresh tensors (never mutate caller's list/cache in place).
            K = torch.cat([kv[0], k], dim=1)
            V = torch.cat([kv[1], v], dim=1)
        q = self.q_proj(x)
        scale = math.sqrt(q.shape[-1])
        # Causal mask for prefill length > 1
        Lq, Lk = q.shape[1], K.shape[1]
        scores = (q @ K.transpose(-1, -2)) / scale
        if Lq > 1:
            mask = torch.triu(torch.ones(Lq, Lk, dtype=torch.bool), diagonal=Lk - Lq + 1)
            scores = scores.masked_fill(mask, float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        h = attn @ V
        return h, (K, V), self.head(h[:, -1, :])

    def rollout_closed_loop(self, prefix: torch.Tensor, T: int, replace_map: dict[int, torch.Tensor]):
        pos = torch.arange(prefix.shape[1]).unsqueeze(0)
        h, kv, _ = self._step(prefix, None, pos)
        z_out = []
        cur_pos = pos
        for t in range(1, T + 1):
            z = torch.tanh(self.proj_z(h[:, -1:, :]))
            if t in replace_map:
                z = replace_map[t].view(1, 1, -1).clone()
            z_out.append(z[0, 0].clone())
            cur_pos = cur_pos[:, -1:] + 1
            assert cur_pos.shape == (1, 1)
            h, kv, logits = self._step(z, kv, cur_pos)
        return torch.stack(z_out, dim=0), logits

    def rollout_cached_override(self, prefix: torch.Tensor, z_seq: torch.Tensor):
        full = torch.cat([prefix, z_seq.unsqueeze(0)], dim=1)
        pos = torch.arange(full.shape[1]).unsqueeze(0)
        _, _, logits = self._step(full, None, pos)
        return z_seq.clone(), logits


def test_cache_safety_cur_pos_and_dual_semantics():
    torch.manual_seed(0)
    mod = _DummyStatefulKV(d=8, vocab=12).eval()
    prefix = torch.randn(1, 4, 8)
    z_base, logits_base = mod.rollout_closed_loop(prefix, T=3, replace_map={})

    # No-op exact invariance (max_diff == 0.0)
    z_noop, logits_noop = mod.rollout_closed_loop(
        prefix, T=3, replace_map={2: z_base[1]}
    )
    assert float((logits_noop - logits_base).abs().max().item()) == 0.0
    assert torch.equal(z_noop, z_base)

    # Cached override at m=0 equals closed_loop baseline closely
    _, logits_co0 = mod.rollout_cached_override(prefix, z_base)
    assert float((logits_co0 - logits_base).abs().max().item()) < 1e-5

    # Replacing slot 1 with a perturbed vector:
    #   closed_loop changes slot 2;
    #   cached_override keeps slot 2 equal to baseline while updating readout logits.
    repl1 = torch.ones(8) * 3.0
    z_cl, logits_cl = mod.rollout_closed_loop(prefix, T=3, replace_map={1: repl1})
    assert not torch.allclose(z_cl[1], z_base[1], atol=1e-4)

    z_ov = z_base.clone()
    z_ov[0] = repl1
    z_co, logits_co = mod.rollout_cached_override(prefix, z_ov)
    assert torch.equal(z_co[1], z_base[1])
    assert not torch.allclose(logits_co, logits_base, atol=1e-4)
    assert not torch.allclose(logits_co, logits_cl, atol=1e-4)

    # Subsequent baseline call must remain uncorrupted
    z_after, logits_after = mod.rollout_closed_loop(prefix, T=3, replace_map={})
    assert torch.equal(z_after, z_base)
    assert torch.equal(logits_after, logits_base)


# ---------------------------------------------------------------------------
# 4. Safe Fallback, Anti-Leakage, m=0/m=T/isolate_time & k0_strip Assertions
# ---------------------------------------------------------------------------


def test_safe_mu_t_fallback_and_anti_leakage():
    torch.manual_seed(0)
    # 25 trajectories of length 2, and 3 trajectories of length 3 -> t=3 < min_count=20
    trajs = [torch.randn(2, 4) for _ in range(25)] + [torch.randn(3, 4) for _ in range(3)]
    st = compute_reference_stats(trajs, min_count=20)
    fb = FallbackTracker()
    v2, used2, k2 = resolve_safe_mu_t(st, 2, min_count=20, tracker=fb)
    assert not used2 and k2 == "2" and torch.equal(v2, st["mu_t"][2])

    v3, used3, k3 = resolve_safe_mu_t(st, 3, min_count=20, tracker=fb)
    assert used3 and k3 == "prev:2" and torch.equal(v3, st["mu_t"][2])
    assert fb.total_fallbacks == 1

    # No previous eligible t -> global fallback
    st_tiny = compute_reference_stats([torch.randn(2, 4) for _ in range(5)], min_count=20)
    fb2 = FallbackTracker()
    vg, usedg, kg = resolve_safe_mu_t(st_tiny, 1, min_count=20, tracker=fb2)
    assert usedg and kg == "global" and torch.equal(vg, st_tiny["mu_global"])

    # Anti-leakage assertion
    e1 = SimpleNamespace(question="What is 2 + 2?")
    e2 = SimpleNamespace(question="What is 3 + 3?")
    e3 = SimpleNamespace(question="What is 4 + 4?")
    info = assert_split_disjointness([e1], [e2], [e3])
    assert info["disjoint_verified"] is True
    with pytest.raises(AssertionError, match="LEAKAGE"):
        assert_split_disjointness([e1], [e1], [e3])
    with pytest.raises(AssertionError, match="LEAKAGE"):
        assert_split_disjointness([e1], [e2], [e1])


def test_variance_component_identities_and_k0_strip_zero_thoughts():
    torch.manual_seed(1)
    ref_trajs = [torch.randn(6, 8) for _ in range(30)]
    st = compute_reference_stats(ref_trajs, min_count=20)
    z_base = torch.randn(6, 8)

    # isolate_time == safe_mu_t stack
    z_iso_t = build_variance_component_trajectory("vc_isolate_time", z_base, st, example_idx=0, min_count=20)
    expected_mu_t = torch.stack([st["mu_t"][t] for t in range(1, 7)], dim=0)
    assert torch.allclose(z_iso_t, expected_mu_t, atol=1e-6)

    # Algebraic identity: (z - mu_t + mu) + (mu_t - mu) == z
    z_ab_t = build_variance_component_trajectory("vc_ablate_time", z_base, st, example_idx=0, min_count=20)
    assert torch.allclose(z_ab_t + (expected_mu_t - st["mu_global"]), z_base, atol=1e-6)

    # Matched-norm random control preserves exact perturbation norm ||mu_t - mu||_2 and is reproducible
    z_r1 = build_variance_component_trajectory("vc_matched_norm_rand", z_base, st, example_idx=5, min_count=20)
    z_r2 = build_variance_component_trajectory("vc_matched_norm_rand", z_base, st, example_idx=5, min_count=20)
    assert torch.equal(z_r1, z_r2)
    for t0 in range(6):
        got_norm = float((z_r1[t0] - z_base[t0]).double().norm().item())
        exp_norm = float((expected_mu_t[t0] - st["mu_global"]).double().norm().item())
        assert got_norm == pytest.approx(exp_norm, rel=1e-5, abs=1e-5)

    # Subset nesting + leave_one_in + role specs
    specs = build_m_of_t_specs(6, example_idx=3, model_name="route_b", dataset="gsm8k",
                               role_tags=["R12_expr", "R4_res", "R12_expr", "R4_res", "R12_expr", "R4_res"],
                               n_random_perms=3)
    by_p0 = {sp["m"]: set(sp["slots"]) for sp in specs if sp["subset_type"] == "random" and sp["perm_id"] == 0}
    for m in range(1, 5):
        assert by_p0[m] < by_p0[m + 1]
    assert len([sp for sp in specs if sp["subset_type"] == "leave_one_in"]) == 6
    assert any(sp["subset_type"] == "role_replace_r4_keep_r12" and sp["slots"] == [2, 4, 6] for sp in specs)
    assert any(sp["subset_type"] == "role_replace_r12_keep_r4" and sp["slots"] == [1, 3, 5] for sp in specs)

    # Verify k0_strip logic executes 0 latent forwards and inserts 0 latent tokens (using minimal stub).
    from scripts.codi_redundancy_audit import CODIStandaloneAdapter

    stub = object.__new__(CODIStandaloneAdapter)
    stub.dataset = "gsm8k"
    stub.device = torch.device("cpu")
    stub.dtype = torch.float32
    stub.max_new_tokens = 2
    stub.eos_id = 9
    stub.pref_ids = [5, 6]
    stub.pref_t = torch.tensor([[5, 6]], dtype=torch.long)
    calls = {"prj": 0}

    class _StubLLM:
        class _Cfg:
            use_cache = False
        config = _Cfg()
        def __call__(self, inputs_embeds, attention_mask, position_ids, use_cache=True, past_key_values=None):
            # Must receive [Q(3), bot(1), eot(1), Answer:(2)] = 7 tokens (0 thought vectors!)
            if past_key_values is None:
                assert inputs_embeds.shape[1] == 7
            logits = torch.zeros(1, inputs_embeds.shape[1], 16)
            logits[0, -1, 9] = 5.0  # EOS
            return SimpleNamespace(logits=logits, past_key_values="kv")

    class _StubTok:
        def encode(self, text, add_special_tokens=False):
            return [1, 2, 3]
        def decode(self, ids, skip_special_tokens=False):
            return "tok"

    class _StubModel:
        llm = _StubLLM()
        question_template = "Question: {}"
        bot_embed = torch.zeros(1, 1, 4)
        eot_embed = torch.zeros(1, 1, 4)
        def prj(self, x):
            calls["prj"] += 1
            return x

    stub.model = _StubModel()
    stub.tok = _StubTok()
    stub.emb_layer = lambda ids: torch.zeros(1, ids.shape[1], 4)
    ro_k0, meta_k0 = stub.rollout_k0_strip(SimpleNamespace(question="q", steps=[], answer="1"))
    assert calls["prj"] == 0
    assert ro_k0.n_latent == 0
    assert meta_k0["n_latent_tokens"] == 0 and meta_k0["n_latent_forwards"] == 0


def test_role_classifiers_and_parity():
    g_tags = [classify_chunk_role(c, "gsm8k") for c in ["<<3+4=", "7>>", " <<16-7=", "9>>"]]
    assert g_tags == ["R12_expr", "R4_res", "R12_expr", "R4_res"]
    assert compute_role_parity_agreement(g_tags, "gsm8k")["agreement_binary"] == pytest.approx(1.0)

    p_tags = [classify_chunk_role(c, "prosqa") for c in ["Sally is a ", "scrompus.", " Every scrompus is a ", "sterpus."]]
    assert p_tags == ["premise", "commit", "premise", "commit"]
    assert compute_role_parity_agreement(p_tags, "prosqa")["agreement_binary"] == pytest.approx(1.0)


def test_verify_loaded_state_dict_guards():
    from scripts.codi_redundancy_audit import verify_loaded_state_dict

    # Frozen base weights and ignored codec.* pass
    rep = verify_loaded_state_dict(
        "gsm8k:route_b:s0",
        missing_keys=["llm.base.weight", "codec.encoder.lora_A.weight"],
        unexpected_keys=[],
        ignore_missing_prefixes=("codec.",),
    )
    assert rep["n_missing_keys"] == 2 and rep["n_ignored_frozen_submodule_missing"] == 1 and rep["n_unexpected_keys"] == 0

    # Missing generator lora_ or unexpected key fails loudly
    with pytest.raises(RuntimeError, match="Missing required trainable"):
        verify_loaded_state_dict("gsm8k:route_b:s0", ["llm.layer0.lora_A.weight"], [], ignore_missing_prefixes=("codec.",))
    with pytest.raises(RuntimeError, match="Unexpected checkpoint"):
        verify_loaded_state_dict("gsm8k:codi:s0", [], ["bogus.key"])


# ---------------------------------------------------------------------------
# 5. Exact Statistics: McNemar, BH FDR, Bootstrap CI, m_50 & Retention AUC
# ---------------------------------------------------------------------------


def test_exact_mcnemar_bh_fdr_bootstrap_and_retention():
    # (b=0, c=0) -> p = 1.0
    m0 = exact_mcnemar_test([True, False], [True, False])
    assert m0["b_r2w"] == 0 and m0["c_w2r"] == 0 and m0["p_exact"] == pytest.approx(1.0)

    # Small-sample hand-verified exact two-sided McNemar: b=8, c=1 (n=9)
    # P(X <= 1) = (1 + 9) / 2^9 = 10/512; two-sided = 20/512 = 0.0390625
    base = [True] * 8 + [False] * 1 + [True] * 5
    cf = [False] * 8 + [True] * 1 + [True] * 5
    ms = exact_mcnemar_test(base, cf)
    assert ms["b_r2w"] == 8 and ms["c_w2r"] == 1
    assert ms["p_exact"] == pytest.approx(20.0 / 512.0, rel=1e-12)

    # BH FDR monotonicity & clipping to 1.0
    ps = [0.001, 0.04, 0.02, 0.50, 0.99]
    qs = benjamini_hochberg_fdr(ps)
    # Hand-computed sorted ps: [0.001, 0.02, 0.04, 0.50, 0.99]
    # raw: [0.005, 0.05, 0.0666667, 0.625, 0.99] -> already monotone
    assert qs[0] == pytest.approx(0.005, rel=1e-12)
    assert qs[2] == pytest.approx(0.05, rel=1e-12)
    assert qs[1] == pytest.approx(0.04 * 5 / 3, rel=1e-12)
    assert qs[3] == pytest.approx(0.625, rel=1e-12)
    assert qs[4] == pytest.approx(0.99, rel=1e-12)
    assert all(0.0 <= q <= 1.0 for q in qs)
    # Test clipping & backward cummin
    qs2 = benjamini_hochberg_fdr([0.4, 0.41, 0.9])
    assert qs2[0] <= qs2[1] <= qs2[2] <= 1.0

    # Paired bootstrap CI reproducibility
    rng = np.random.RandomState(0)
    yb = (rng.rand(100) < 0.42).tolist()
    yc = (rng.rand(100) < 0.30).tolist()
    b1 = paired_bootstrap_ci(yb, yc, n_resamples=1000, seed=12345)
    b2 = paired_bootstrap_ci(yb, yc, n_resamples=1000, seed=12345)
    assert b1 == b2
    assert b1["delta_ci95"][0] <= b1["delta"] <= b1["delta_ci95"][1]

    # Retention linear m_50 & AUC
    ret = compute_retention_metrics(
        m_vals=[0, 2, 4, 6],
        acc_vals=[0.50, 0.42, 0.34, 0.26],
        acc_base=0.50,
        acc_all_mean=0.26,
        T=6,
    )
    assert ret["retention_well_defined"] is True
    assert ret["m_50"] == pytest.approx(3.0, abs=1e-12)
    assert ret["retention_auc"] == pytest.approx(0.5, abs=1e-12)

    # Flat curve -> retention_well_defined is False, m_50 None
    ret_flat = compute_retention_metrics([0, 3, 6], [0.40, 0.40, 0.399], 0.40, 0.399, T=6)
    assert ret_flat["retention_well_defined"] is False
    assert ret_flat["m_50"] is None
    assert ret_flat["retention_auc"] is None


def test_codi_batched_subsets_match_bs1():
    """Verify zero-padding same-length batched subset execution matches bs=1 exactly."""
    from scripts.codi_redundancy_audit import CODIStandaloneAdapter

    torch.manual_seed(0)
    d, v = 8, 16
    eos_id = 9

    class _TinyLlama(nn.Module):
        def __init__(self):
            super().__init__()
            self.q = nn.Linear(d, d, bias=False)
            self.k = nn.Linear(d, d, bias=False)
            self.v = nn.Linear(d, d, bias=False)
            self.lm = nn.Linear(d, v, bias=False)
            self.config = SimpleNamespace(use_cache=True)

        def forward(self, inputs_embeds, attention_mask, position_ids, past_key_values=None, use_cache=True, output_hidden_states=False):
            k = self.k(inputs_embeds)
            vv = self.v(inputs_embeds)
            if past_key_values is None:
                K, V = k, vv
            else:
                K = torch.cat([past_key_values[0], k], dim=1)
                V = torch.cat([past_key_values[1], vv], dim=1)
            q = self.q(inputs_embeds)
            Lq, Lk = q.shape[1], K.shape[1]
            scores = (q @ K.transpose(-1, -2)) / math.sqrt(d)
            if Lq > 1:
                cmask = torch.triu(torch.ones(Lq, Lk, dtype=torch.bool), diagonal=Lk - Lq + 1)
                scores = scores.masked_fill(cmask, float("-inf"))
            h = torch.softmax(scores, dim=-1) @ V
            return SimpleNamespace(logits=self.lm(h), past_key_values=(K, V), hidden_states=(h,) if output_hidden_states else None)

    class _TinyTok:
        pad_token_id = 0
        def encode(self, text, add_special_tokens=False):
            return [1, 2, 3]
        def decode(self, ids, skip_special_tokens=True):
            return " ".join(str(x) for x in ids if not (skip_special_tokens and x in (0, eos_id)))

    emb = nn.Embedding(v, d)
    tiny_model = SimpleNamespace(
        llm=_TinyLlama().eval(),
        question_template="Q:{}",
        bot_embed=torch.randn(1, 1, d) * 0.1,
        eot_embed=torch.randn(1, 1, d) * 0.1,
        prj=nn.Linear(d, d, bias=False).eval(),
    )
    ad = object.__new__(CODIStandaloneAdapter)
    ad.dataset = "gsm8k"
    ad.device = torch.device("cpu")
    ad.dtype = torch.float32
    ad.max_new_tokens = 4
    ad.n_latents = 4
    ad.eos_id = eos_id
    ad.pref_ids = [4, 5]
    ad.pref_t = torch.tensor([[4, 5]], dtype=torch.long)
    ad.model = tiny_model
    ad.tok = _TinyTok()
    ad.emb_layer = emb

    ex = SimpleNamespace(question="x", steps=[], answer="1")
    mu_by_t = {t: torch.randn(d) for t in range(1, 5)}
    slot_sets = [frozenset(), frozenset({1}), frozenset({2, 4}), frozenset({1, 2, 3, 4})]

    base = ad.rollout_closed_loop(ex, force_stop_k=4, generate_answer=True, save_latents=True)
    z_base = torch.stack(base.z_list, dim=0)
    cl_ref = [ad.rollout_closed_loop(ex, replace_map={t: mu_by_t[t] for t in ss}, force_stop_k=4, return_first_logits=True) for ss in slot_sets]
    cl_bat = ad.rollout_closed_loop_batch(ex, slot_sets, mu_by_t, 4, return_first_logits=True)

    z_ovs = []
    co_ref = []
    for ss in slot_sets:
        zv = z_base.clone()
        for t in ss:
            zv[t - 1] = mu_by_t[t]
        z_ovs.append(zv)
        co_ref.append(ad.rollout_cached_override(ex, zv, return_first_logits=True))
    co_bat = ad.rollout_cached_override_batch(ex, torch.stack(z_ovs, dim=0), return_first_logits=True)

    for b in range(len(slot_sets)):
        assert float((cl_ref[b].first_answer_logits - cl_bat[b].first_answer_logits).abs().max().item()) < 1e-5
        assert float((co_ref[b].first_answer_logits - co_bat[b].first_answer_logits).abs().max().item()) < 1e-5
        assert cl_ref[b].pred_raw == cl_bat[b].pred_raw
        assert co_ref[b].pred_raw == co_bat[b].pred_raw


def test_codi_cached_override_matches_closed_loop_incremental_steps():
    """Verify CODI cached_override steps z_1..z_T one token at a time (matching closed_loop kernels)."""
    from scripts.codi_redundancy_audit import CODIStandaloneAdapter

    torch.manual_seed(1)
    d, v = 8, 16
    eos_id = 9

    class _KernelSensitiveTinyLlama(nn.Module):
        def __init__(self):
            super().__init__()
            self.q = nn.Linear(d, d, bias=False)
            self.k = nn.Linear(d, d, bias=False)
            self.v = nn.Linear(d, d, bias=False)
            self.lm = nn.Linear(d, v, bias=False)
            self.config = SimpleNamespace(use_cache=True)
            self.call_shapes = []

        def forward(self, inputs_embeds, attention_mask, position_ids, past_key_values=None, use_cache=True, output_hidden_states=False):
            self.call_shapes.append((inputs_embeds.shape[1], past_key_values is not None, position_ids.tolist()))
            k = self.k(inputs_embeds)
            vv = self.v(inputs_embeds)
            if past_key_values is None:
                K, V = k, vv
                # Simulate BF16 prefill-vs-decode kernel divergence if caller prefills prefix + latents together.
                if inputs_embeds.shape[1] > 4:
                    K = K + 0.25
            else:
                K = torch.cat([past_key_values[0], k], dim=1)
                V = torch.cat([past_key_values[1], vv], dim=1)
            q = self.q(inputs_embeds)
            Lq, Lk = q.shape[1], K.shape[1]
            scores = (q @ K.transpose(-1, -2)) / math.sqrt(d)
            if Lq > 1:
                cmask = torch.triu(torch.ones(Lq, Lk, dtype=torch.bool), diagonal=Lk - Lq + 1)
                scores = scores.masked_fill(cmask, float("-inf"))
            h = torch.softmax(scores, dim=-1) @ V
            return SimpleNamespace(logits=self.lm(h), past_key_values=(K, V), hidden_states=(h,) if output_hidden_states else None)

    class _TinyTok:
        pad_token_id = 0
        def encode(self, text, add_special_tokens=False):
            return [1, 2, 3]
        def decode(self, ids, skip_special_tokens=True):
            return " ".join(str(x) for x in ids if not (skip_special_tokens and x in (0, eos_id)))

    llm = _KernelSensitiveTinyLlama().eval()
    emb = nn.Embedding(v, d)
    tiny_model = SimpleNamespace(
        llm=llm,
        question_template="Q:{}",
        bot_embed=torch.randn(1, 1, d) * 0.1,
        eot_embed=torch.randn(1, 1, d) * 0.1,
        prj=nn.Linear(d, d, bias=False).eval(),
    )
    ad = object.__new__(CODIStandaloneAdapter)
    ad.dataset = "gsm8k"
    ad.device = torch.device("cpu")
    ad.dtype = torch.float32
    ad.max_new_tokens = 4
    ad.n_latents = 4
    ad.eos_id = eos_id
    ad.pref_ids = [4, 5]
    ad.pref_t = torch.tensor([[4, 5]], dtype=torch.long)
    ad.model = tiny_model
    ad.tok = _TinyTok()
    ad.emb_layer = emb

    ex = SimpleNamespace(question="x", steps=[], answer="1")

    # T = 4: m=0 exact kernel parity (prefix L_p=4 [3 q + bot], then 4 single-token KV steps)
    llm.call_shapes.clear()
    cl_m0 = ad.rollout_closed_loop(ex, force_stop_k=4, generate_answer=True, save_latents=True, return_first_logits=True)
    cl_shapes = list(llm.call_shapes)
    z_base = torch.stack(cl_m0.z_list, dim=0)

    llm.call_shapes.clear()
    co_m0 = ad.rollout_cached_override(ex, z_base, return_first_logits=True)
    co_shapes = list(llm.call_shapes)
    assert co_shapes == cl_shapes
    assert co_shapes[:5] == [(4, False, [[0, 1, 2, 3]]), (1, True, [[4]]), (1, True, [[5]]), (1, True, [[6]]), (1, True, [[7]])]
    assert float((cl_m0.first_answer_logits - co_m0.first_answer_logits).abs().max().item()) == 0.0
    assert cl_m0.pred_raw == co_m0.pred_raw

    # Non-zero override matches closed_loop replace_map bit-for-bit
    mu_map = {t: torch.randn(d) for t in range(1, 5)}
    cl_mT = ad.rollout_closed_loop(ex, replace_map=mu_map, force_stop_k=4, return_first_logits=True)
    co_mT = ad.rollout_cached_override(ex, torch.stack([mu_map[t] for t in range(1, 5)], dim=0), return_first_logits=True)
    assert float((cl_mT.first_answer_logits - co_mT.first_answer_logits).abs().max().item()) == 0.0
    assert cl_mT.pred_raw == co_mT.pred_raw

    # T = 0 edge case
    cl_0 = ad.rollout_closed_loop(ex, force_stop_k=0, return_first_logits=True)
    co_0 = ad.rollout_cached_override(ex, torch.zeros((0, d), dtype=torch.float32), return_first_logits=True)
    assert float((cl_0.first_answer_logits - co_0.first_answer_logits).abs().max().item()) == 0.0
    assert cl_0.pred_raw == co_0.pred_raw


def test_faithful_and_legacy_codi_downstream_callers():
    from types import SimpleNamespace
    import torch
    import torch.nn as nn

    from scripts import causal_latent_eval as cle
    from scripts import codi_redundancy_audit as cra
    from scripts import eval_gsm8k_rq3_3seed as rq3

    class _SpaceTok:
        eos_token_id = 9
        pad_token_id = 0

        def __init__(self):
            self.vocab = {
                "The": 1,
                " answer": 2,
                " is": 3,
                ":": 4,
                "Answer:": 5,
                " ": 6,
                "42": 7,
                " -": 8,
                "12": 10,
                " True": 11,
                " Tom": 12,
                "42_ns": 13,
                "True_ns": 14,
                "q": 15,
            }
            self.inv = {v: k for k, v in self.vocab.items()}

        def encode(self, text, add_special_tokens=False):
            if text == "The answer is:":
                return [1, 2, 3, 4]
            if text == "Answer:":
                return [5]
            if text == " 42":
                return [6, 7]
            if text == " -12":
                return [8, 10]
            if text == " True":
                return [11]
            if text == " Tom":
                return [12]
            if text == "42":
                return [13]
            if text == "True":
                return [14]
            if text == "0":
                return [13]
            if text == " 0":
                return [6, 13]
            return [15]

        def decode(self, ids, skip_special_tokens=False):
            return "".join(self.inv.get(int(i), f"<{i}>") for i in ids)

    class _FakeLLM(nn.Module):
        def __init__(self, vocab_size=20, d=4):
            super().__init__()
            self.config = SimpleNamespace(use_cache=False)
            self.emb = nn.Embedding(vocab_size, d)
            self.vocab_size = vocab_size

        def forward(self, inputs_embeds, attention_mask=None, position_ids=None, past_key_values=None, use_cache=True, output_hidden_states=False):
            B, L, _ = inputs_embeds.shape
            logits = torch.zeros((B, L, self.vocab_size))
            # Put highest raw logit on reserved token >= orig_vocab_size (16) to verify logit_limit slicing.
            logits[:, :, 18] = 100.0
            logits[:, :, 9] = 10.0  # EOS token inside orig vocab
            out = SimpleNamespace(logits=logits, past_key_values=("kv",))
            if output_hidden_states:
                out.hidden_states = (inputs_embeds,)
            return out

    def _make_codi_model(faithful: bool):
        tok = _SpaceTok()
        llm = _FakeLLM(vocab_size=20, d=4)

        def _enc_ans_off(ans):
            s = str(ans).strip()
            ids = tok.encode(f" {s}" if faithful else s, add_special_tokens=False)
            off = 1 if (faithful and len(ids) >= 2 and tok.decode([ids[0]]).strip() == "") else 0
            return ids, off

        return SimpleNamespace(
            llm=llm,
            tokenizer=tok,
            recipe="faithful" if faithful else "legacy",
            answer_prefix="The answer is:" if faithful else "Answer:",
            prefix_ids=[1, 2, 3, 4] if faithful else [5],
            generate_from_eot=faithful,
            leading_space_answer=faithful,
            orig_vocab_size=16,
            n_latents=6,
            use_bos=faithful,
            question_template="{}" if faithful else "Question: {} Let's think step by step:",
            bot_embed=torch.zeros(1, 1, 4),
            eot_embed=torch.ones(1, 1, 4),
            prj=lambda x: x,
            _encode_question=lambda q: [15],
            _encode_answer_with_distill_offset=_enc_ans_off,
        )

    # 1. String extractors handle both faithful and legacy prefixes
    assert cra.canonical_pred_str("The answer is: Tom", "prosqa") == ("Tom", None, False)
    assert cra.canonical_pred_str("Answer:Tom", "prosqa") == ("Tom", None, False)
    assert cra.canonical_pred_str("The answer is: 42", "gsm8k") == ("42", 42.0, False)
    assert cle.canonical_pred_str("The answer is: Tom", "prosqa") == ("Tom", None)
    assert cle.canonical_pred_str("Answer:Tom", "prosqa") == ("Tom", None)

    # 2. codi_redundancy_audit adapter: faithful vs legacy tail + logit_limit + k0_strip meta
    ex = SimpleNamespace(question="q", steps=[], answer="42", candidates=["tom", "sam"])
    for faithful in (True, False):
        m = _make_codi_model(faithful)
        ad = object.__new__(cra.CODIStandaloneAdapter)
        ad.model = m
        ad.tok = m.tokenizer
        ad.emb_layer = m.llm.emb
        ad.device = torch.device("cpu")
        ad.dtype = torch.float32
        ad.dataset = "gsm8k"
        ad.eos_id = 9
        ad.max_new_tokens = 4
        ad.n_latents = 6
        ad.pref_ids = list(m.prefix_ids)
        ad.pref_t = torch.tensor(ad.pref_ids, dtype=torch.long).unsqueeze(0)
        ad.generate_from_eot = m.generate_from_eot
        ad.logit_limit = m.orig_vocab_size if m.generate_from_eot else None

        tail = ad._tail_embeds()
        assert tail.shape[1] == (1 if faithful else 2)
        _, meta = ad.rollout_k0_strip(ex)
        if faithful:
            assert meta["prompt_token_ids"] == [15, -1, -2]
            assert "The answer is:" not in meta["prompt_decoded"]
            assert ad._pick_next_logits(torch.zeros(20)).shape[-1] == 16
        else:
            assert meta["prompt_token_ids"] == [15, -1, -2, 5]
            assert ad._pick_next_logits(torch.zeros(20)).shape[-1] == 20

    # 3. causal_latent_eval adapter + helper: faithful vs legacy
    base_ad = object.__new__(cle.BaseCausalAdapter)
    tok = _SpaceTok()
    assert base_ad._split_answer_tail_and_target(tok, "42", False) == ([5], [13, 9])
    assert base_ad._split_answer_tail_and_target(tok, "42", False, answer_prefix="The answer is:", leading_space_answer=True) == ([1, 2, 3, 4], [6, 7, 9])
    for faithful in (True, False):
        m = _make_codi_model(faithful)
        cad = object.__new__(cle.CODIAdapter)
        cad.model = m
        cad.tok = m.tokenizer
        cad.emb_layer = m.llm.emb
        cad.device = torch.device("cpu")
        cad.dtype = torch.float32
        cad.dataset = "gsm8k"
        cad.max_new_tokens = 4
        cad.n_latents = 6
        cad.pref_t = torch.tensor(m.prefix_ids, dtype=torch.long).unsqueeze(0)
        cad.generate_from_eot = m.generate_from_eot
        cad.logit_limit = m.orig_vocab_size if m.generate_from_eot else None

        assert cad._tail_embeds().shape[1] == (1 if faithful else 2)
        assert cad._tf_tail_embeds().shape[1] == (5 if faithful else 2)
        tgt_42 = cad._encode_codi_target_ids("42")
        assert tgt_42 == ([6, 7, 9] if faithful else [13, 9])
        # logit_limit slices reserved token 18 out during faithful rollout -> stops cleanly on EOS 9
        ro, _ = cad._rollout_internal("q", force_stop_k=0, generate_answer=True, save_latents=False)
        assert cad.logit_limit == (16 if faithful else None)
        assert ro.n_latent == 0

    # 4. eval_gsm8k_rq3_3seed helper: faithful leading-space vs legacy stripped
    mf = _make_codi_model(True)
    ml = _make_codi_model(False)
    tail_f_gen, _ = rq3.codi_tail_embeds_and_target_ids(mf, mf.llm.emb, "42", torch.float32, torch.device("cpu"), for_generation=True)
    tail_f_tf, tgt_f_42 = rq3.codi_tail_embeds_and_target_ids(mf, mf.llm.emb, "42", torch.float32, torch.device("cpu"), for_generation=False)
    _, tgt_f_neg = rq3.codi_tail_embeds_and_target_ids(mf, mf.llm.emb, "-12", torch.float32, torch.device("cpu"), for_generation=False)
    _, tgt_f_true = rq3.codi_tail_embeds_and_target_ids(mf, mf.llm.emb, "True", torch.float32, torch.device("cpu"), for_generation=False)
    _, tgt_f_tom = rq3.codi_tail_embeds_and_target_ids(mf, mf.llm.emb, "Tom", torch.float32, torch.device("cpu"), for_generation=False)
    assert tail_f_gen.shape[1] == 1 and tail_f_tf.shape[1] == 5
    assert tgt_f_42 == [6, 7, 9] and tgt_f_neg == [8, 10, 9] and tgt_f_true == [11, 9] and tgt_f_tom == [12, 9]

    tail_l_gen, tgt_l_42 = rq3.codi_tail_embeds_and_target_ids(ml, ml.llm.emb, "42", torch.float32, torch.device("cpu"), for_generation=True)
    tail_l_tf, tgt_l_true = rq3.codi_tail_embeds_and_target_ids(ml, ml.llm.emb, "True", torch.float32, torch.device("cpu"), for_generation=False)
    assert tail_l_gen.shape[1] == 2 and tail_l_tf.shape[1] == 2
    assert tgt_l_42 == [13, 9] and tgt_l_true == [14, 9]
