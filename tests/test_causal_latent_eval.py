"""CPU unit tests for scripts/causal_latent_eval.py (Step 2 mandatory checks)."""
from __future__ import annotations

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn

from dlm.eval.gsm8k_metrics import extract_steps
from scripts.causal_latent_eval import (
    classify_chunk_role,
    classify_semantic_outcome,
    compute_ast_counterfactual,
    compute_early_stop_curves,
    compute_flip_stats,
    compute_role_parity_agreement,
    compute_rq2_structure_metrics,
    fit_l2_logreg_balanced,
    forward_kl_from_logits_fp32,
    locate_chunk_steps_and_semantic_candidate,
    predict_proba_logreg,
    superposition_strength,
)


class _DummyTokenizer:
    """Minimal whitespace/char tokenizer for CPU semantic parser unit tests."""

    def encode(self, text: str, add_special_tokens: bool = False):
        # Approximate Llama-3.2 digit-chunk budgeting (<= 4 tokens for short numeric results).
        return [ord(ch) for ch in text.strip()[:4]] if len(text.strip()) <= 8 else [ord(ch) for ch in text.strip()]


class _DummyCachedCausal(nn.Module):
    """Tiny causal cached module simulating KV-cached autoregressive latent stepping."""

    def __init__(self, d: int = 8, v: int = 16):
        super().__init__()
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.lm = nn.Linear(d, v, bias=False)

    def rollout(self, prefix_z: torch.Tensor, steps: int, intervene_t: int | None = None, repl: torch.Tensor | None = None):
        """Returns `(emitted_z, final_logits)` using an isolated local KV list (never mutates inputs)."""
        kv_k = [self.k(prefix_z)]
        kv_v = [self.v(prefix_z)]
        h_last = prefix_z[:, -1:, :]
        emitted = []
        for t in range(1, steps + 1):
            z = torch.tanh(h_last)
            if intervene_t is not None and t == intervene_t:
                assert repl is not None
                z = repl.clone()
            emitted.append(z)
            kv_k.append(self.k(z))
            kv_v.append(self.v(z))
            K = torch.cat(kv_k, dim=1)
            V = torch.cat(kv_v, dim=1)
            Q = self.q(z)
            attn = torch.softmax((Q @ K.transpose(-1, -2)) / math.sqrt(Q.shape[-1]), dim=-1)
            h_last = attn @ V
        return torch.cat(emitted, dim=1), self.lm(h_last)


def test_noop_invariance_and_cache_isolation():
    torch.manual_seed(0)
    mod = _DummyCachedCausal(d=8, v=16).eval()
    prefix = torch.randn(1, 3, 8)
    z_base, logits_base = mod.rollout(prefix, steps=6)

    # No-op intervention at step 3 with baseline z_3 must match identically.
    z_noop, logits_noop = mod.rollout(prefix, steps=6, intervene_t=3, repl=z_base[:, 2:3, :])
    assert torch.allclose(z_noop, z_base, atol=1e-6)
    assert torch.allclose(logits_noop, logits_base, atol=1e-6)

    # Perturbed intervention must change downstream z_{t'>3} and must NOT corrupt a subsequent baseline call.
    z_pert, logits_pert = mod.rollout(prefix, steps=6, intervene_t=3, repl=torch.zeros(1, 1, 8))
    assert not torch.allclose(z_pert[:, 3:, :], z_base[:, 3:, :], atol=1e-4)
    assert not torch.allclose(logits_pert, logits_base, atol=1e-4)

    z_after, logits_after = mod.rollout(prefix, steps=6)
    assert torch.equal(z_after, z_base)
    assert torch.equal(logits_after, logits_base)


def test_kl_direction_and_zero_when_equal():
    base_logits = torch.tensor([2.5, 0.3, -1.2], dtype=torch.float32)
    do_logits = torch.tensor([0.1, 1.9, -0.5], dtype=torch.float32)

    assert float(forward_kl_from_logits_fp32(base_logits, base_logits).item()) == pytest.approx(0.0, abs=1e-7)

    # Explicit numpy forward KL(p_base || p_do)
    def _softmax(x):
        e = np.exp(x - x.max())
        return e / e.sum()

    p_b = _softmax(base_logits.numpy())
    p_d = _softmax(do_logits.numpy())
    expected_fwd = float(np.sum(p_b * (np.log(p_b) - np.log(p_d))))
    expected_rev = float(np.sum(p_d * (np.log(p_d) - np.log(p_b))))

    got = float(forward_kl_from_logits_fp32(base_logits, do_logits).item())
    assert got == pytest.approx(expected_fwd, rel=1e-5, abs=1e-6)
    # Catch reversed-KL bug explicitly.
    assert abs(expected_fwd - expected_rev) > 1e-2
    assert abs(got - expected_rev) > 1e-2


def test_rq2_structure_metrics_chain_vs_skip():
    # Pure chain: only s - t == 1 edges have weight 1.0
    w_chain = np.zeros((6, 6), dtype=np.float64)
    for t in range(5):
        w_chain[t, t + 1] = 1.0
    mc = compute_rq2_structure_metrics(w_chain, k_local=1, early_m=2, late_m=5, alpha_frac=0.1)
    assert mc["locality_k1"] == pytest.approx(1.0)
    assert mc["span"] == pytest.approx(1.0)
    assert mc["early_out_m2"] == pytest.approx(2.0 / 5.0)
    assert mc["late_in_m5"] == pytest.approx(2.0 / 5.0)
    assert len(mc["principal_edges"]) == 5

    # Pure skip: only 1 -> 6 edge (0-indexed (0, 5))
    w_skip = np.zeros((6, 6), dtype=np.float64)
    w_skip[0, 5] = 1.0
    ms = compute_rq2_structure_metrics(w_skip, k_local=1, early_m=2, late_m=5, alpha_frac=0.1)
    assert ms["locality_k1"] == pytest.approx(0.0)
    assert ms["span"] == pytest.approx(5.0)
    assert ms["early_out_m2"] == pytest.approx(1.0)
    assert ms["late_in_m5"] == pytest.approx(1.0)
    assert ms["principal_edges"] == [{"t": 1, "s": 6, "weight": 1.0}]


def test_flip_early_stop_and_superposition_math():
    recs = [
        {"gold_correct": True, "cf_correct": False},   # r_to_w
        {"gold_correct": False, "cf_correct": True},   # w_to_r
        {"gold_correct": True, "cf_correct": True},    # r_to_r
        {"gold_correct": False, "cf_correct": False},  # w_to_w
    ]
    fs = compute_flip_stats(recs)
    assert fs["r_to_w"] == pytest.approx(0.25)
    assert fs["w_to_r"] == pytest.approx(0.25)
    assert fs["flip"] == pytest.approx(fs["r_to_w"] + fs["w_to_r"])

    # Non-monotonic Acc(k) vs strictly non-decreasing cumulative S(k)
    corr = np.array([
        [True, False, False, True],
        [False, True, False, False],
        [False, False, False, True],
        [False, False, False, False],
    ], dtype=bool)
    es = compute_early_stop_curves(corr, max_k=4)
    assert es["acc_k"] == pytest.approx([0.25, 0.25, 0.0, 0.50])
    assert es["s_k"] == pytest.approx([0.25, 0.50, 0.50, 0.75])
    assert all(es["s_k"][i] <= es["s_k"][i + 1] for i in range(3))

    # SS(t) in [0, 0.5]
    assert superposition_strength(0.5, 0.5) == pytest.approx(0.5)
    assert superposition_strength(0.9, 0.1) == pytest.approx(0.1)
    assert superposition_strength(1.0, 0.0) == pytest.approx(0.0)


def test_semantic_edit_parser_and_ast_counterfactual():
    tok = _DummyTokenizer()

    # Case 1: Prompt's chained dependency <<600*30/100=180>> <<600-180=420>> -> 180->190 => y_cf=410
    chunks1 = ["<<600*30/100=", "180>>", " <<600-180=", "420>>"]
    assert classify_chunk_role(chunks1[0]) == "R12_expr"
    assert classify_chunk_role(chunks1[1]) == "R4_res"
    assert compute_role_parity_agreement([classify_chunk_role(c) for c in chunks1])["agreement_binary"] == pytest.approx(1.0)

    cand1, reason1 = locate_chunk_steps_and_semantic_candidate(
        chunks1, tok, "A dress costs 600 with 30% discount.", y_base=420.0, max_r4_tokens=4
    )
    assert reason1 == "ok" and cand1 is not None
    assert cand1["chunk_j"] == 1
    assert cand1["v_orig"] == pytest.approx(180.0)
    assert cand1["v_cf"] == pytest.approx(190.0)
    assert cand1["cf_chunk_txt"] == "190>>"
    assert cand1["ast_cf"]["has_unique_y_cf"] is True
    assert cand1["ast_cf"]["y_cf"] == pytest.approx(410.0)

    # Outcome classification checks on Case 1
    assert classify_semantic_outcome(410.0, 420.0, 410.0, True, 190.0, "<<600*30/100=190>> <<600-190=410>>", 1, 2)["outcome_class"] == "faithful_e2e"
    assert classify_semantic_outcome(415.0, 420.0, 410.0, True, 190.0, "<<600*30/100=190>> <<600-190=415>>", 1, 2)["outcome_class"] == "operand_copied_error"
    assert classify_semantic_outcome(420.0, 420.0, 410.0, True, 190.0, "<<600*30/100=190>> <<600-180=420>>", 1, 2)["outcome_class"] == "bypass"
    assert classify_semantic_outcome(999.0, 420.0, 410.0, True, 190.0, "<<600*30/100=190>> <<600-180=999>>", 1, 2)["outcome_class"] == "collapse"
    assert classify_semantic_outcome(None, 420.0, 410.0, True, 190.0, "", 1, 0)["outcome_class"] == "collapse"

    # Case 2: 3-step chain <<16-3=13>> <<13-4=9>> <<9*2=18>> -> 13->23 => 19 -> 38
    chunks2 = ["<<16-3=", "13>>", " <<13-4=", "9>>", " <<9*2=", "18>>"]
    cand2, reason2 = locate_chunk_steps_and_semantic_candidate(
        chunks2, tok, "16 eggs, eat 3, bake 4, sell for 2 each.", y_base=18.0, max_r4_tokens=4
    )
    assert reason2 == "ok" and cand2 is not None
    assert cand2["v_orig"] == pytest.approx(13.0)
    assert cand2["v_cf"] == pytest.approx(23.0)
    assert cand2["ast_cf"]["has_unique_y_cf"] is True
    assert cand2["ast_cf"]["y_cf"] == pytest.approx(38.0)

    # Case 3: Non-propagated / unused step result gracefully returns no unique y_cf
    steps3 = extract_steps("<<5+5=10>> <<3*4=12>>")
    res3 = compute_ast_counterfactual(steps3, src_step_idx=0, new_val=20.0, y_base=12.0)
    assert res3["has_unique_y_cf"] is False
    assert res3["reason"] == "no_propagation"


def test_pure_pytorch_logreg_balanced():
    rng = np.random.RandomState(42)
    X0 = rng.randn(40, 6) - 2.0
    X1 = rng.randn(40, 6) + 2.0
    X = np.vstack([X0, X1])
    y = np.array([0] * 40 + [1] * 40)
    W, b, present = fit_l2_logreg_balanced(X, y, n_classes=3, C=1.0, device="cpu")
    probs = predict_proba_logreg(X, W, b)
    assert probs.shape == (80, 3)
    assert np.allclose(probs[:, 2], 0.0, atol=1e-9)
    assert (probs.argmax(axis=1) == y).mean() > 0.95


def test_auroc_ties_and_calibration_stats():
    from scripts.analyze_causal_audit import compute_auroc_exact, compute_calibration_stats

    # Perfect separation -> AUROC = 1.0
    assert compute_auroc_exact([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    # Inverted -> AUROC = 0.0
    assert compute_auroc_exact([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == pytest.approx(0.0)
    # All tied -> AUROC = 0.5
    assert compute_auroc_exact([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.5)
    # Partial tie: y=[0, 1, 0, 1], s=[0.2, 0.5, 0.5, 0.8] -> ranks=[1, 2.5, 2.5, 4] -> U_pos = 6.5 - 3 = 3.5 -> 3.5/4 = 0.875
    assert compute_auroc_exact([0, 1, 0, 1], [0.2, 0.5, 0.5, 0.8]) == pytest.approx(0.875)

    cal = compute_calibration_stats([0, 1, 1, 0], [0.1, 0.9, 0.6, 0.8])
    assert cal["pair_acc"] == pytest.approx(0.75)
    assert cal["mean_max_prob"] == pytest.approx((0.9 + 0.9 + 0.6 + 0.8) / 4.0)
    assert cal["brier"] == pytest.approx((0.01 + 0.01 + 0.16 + 0.64) / 4.0)
    assert cal["overconfidence_gap"] == pytest.approx(cal["mean_max_prob"] - cal["pair_acc"])


def test_gsm8k_rq3_3seed_helpers(tmp_path):
    import json
    from scripts.eval_gsm8k_rq3_3seed import _safe_mass, extract_two_way_disagreements, softmax_pair_fp64

    payload = {
        "per_example": {
            "route_b": {
                "s0": [
                    {"question": "q0", "gold": "18", "pred": "18"},
                    {"question": "q1", "gold": "10", "pred": "12"},
                    {"question": "q2", "gold": "5", "pred": "5"},
                    {"question": "q3", "gold": "9", "pred": "1"},
                ],
                "s1": [
                    {"question": "q0", "gold": "18", "pred": "20"},
                    {"question": "q1", "gold": "10", "pred": "12"},
                    {"question": "q2", "gold": "5", "pred": "5"},
                    {"question": "q3", "gold": "9", "pred": "2"},
                ],
                "s2": [
                    {"question": "q0", "gold": "18", "pred": "20"},
                    {"question": "q1", "gold": "10", "pred": "14"},
                    {"question": "q2", "gold": "5", "pred": "5"},
                    {"question": "q3", "gold": "9", "pred": "3"},
                ],
            }
        }
    }
    p = tmp_path / "split.json"
    p.write_text(json.dumps(payload))
    items = extract_two_way_disagreements(p)
    assert [it["idx"] for it in items] == [0, 1]
    assert items[0]["has_gold"] is True and items[0]["s0_is_gold"] is True and items[0]["s0_is_majority"] is False
    assert items[1]["has_gold"] is False and items[1]["s0_is_majority"] is True
    pa, pb = softmax_pair_fp64(-2.0, -2.0)
    assert pa == pytest.approx(0.5) and pb == pytest.approx(0.5)
    assert _safe_mass(math.log(0.3), math.log(0.2)) == pytest.approx(0.5)


def test_phase2_colar_rollout_accepts_save_lm_logits():
    from types import SimpleNamespace
    from scripts.causal_latent_eval import Phase2CoLaRAdapter

    class _FakeLLM(nn.Module):
        def __init__(self, d: int = 8, v: int = 16, sep_id: int = 3):
            super().__init__()
            self.config = SimpleNamespace(use_cache=False)
            self.sep_id = sep_id
            self.d = d
            self.v = v
            self.calls = 0

        def forward(self, inputs_embeds, attention_mask, position_ids, past_key_values=None, use_cache=False, output_hidden_states=False):
            assert position_ids.shape == (inputs_embeds.shape[0], inputs_embeds.shape[1])
            self.calls += 1
            logits = torch.zeros((1, inputs_embeds.shape[1], self.v), dtype=torch.float32)
            # Emit sep_id on the 2nd latent forward call (3rd total call).
            if self.calls >= 3:
                logits[0, -1, self.sep_id] = 10.0
            else:
                logits[0, -1, 1] = 5.0
            h = torch.ones((1, inputs_embeds.shape[1], self.d), dtype=torch.float32)
            return SimpleNamespace(logits=logits, hidden_states=(h,), past_key_values=("kv", self.calls))

    class _FakePolicy:
        def __call__(self, h_last, temperature=1.0):
            return SimpleNamespace(mean=h_last, rsample=lambda: h_last)

    adapter = Phase2CoLaRAdapter.__new__(Phase2CoLaRAdapter)
    adapter.device = torch.device("cpu")
    adapter.dtype = torch.float32
    adapter.max_n_latent_forward = 4
    adapter.sep_id = 3
    adapter.embeds_std = 1.0
    adapter.dataset = "gsm8k"
    adapter.tok = SimpleNamespace(pad_token_id=0, eos_token_id=2, decode=lambda ids, skip_special_tokens=True: "")
    adapter._question_embeds = lambda q: torch.randn((1, 5, 8), dtype=torch.float32)
    adapter.model = SimpleNamespace(llm=_FakeLLM(), latent_policy=_FakePolicy(), use_c2=False)

    ro_false, _ = adapter._rollout_internal("q", generate_answer=False, save_latents=False, save_lm_logits=False)
    assert ro_false.n_latent == 2
    assert ro_false.lm_logits_by_step == {}

    adapter.model.llm.calls = 0
    ro_true, _ = adapter._rollout_internal("q", generate_answer=False, save_latents=False, save_lm_logits=True)
    assert ro_true.n_latent == 2
    assert sorted(ro_true.lm_logits_by_step.keys()) == [1, 2]
    assert ro_true.lm_logits_by_step[1].shape == (16,)
    assert ro_true.lm_logits_by_step[1].dtype == torch.float32


def test_evaluate_route_b_3seed_position_ids_shape(monkeypatch):
    from types import SimpleNamespace
    import scripts.eval_gsm8k_rq3_3seed as rq3_mod
    import scripts.eval_verifier_risk_coverage as vrc_mod

    seen_pos = []

    class _FakeTok:
        eos_token_id = 2

        def __call__(self, text, return_tensors="pt", add_special_tokens=False):
            return {"input_ids": torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)}

        def encode(self, text, add_special_tokens=False):
            if text == "Answer:":
                return [6, 7]
            return [6, 7, 8]

    class _FakeLLM(nn.Module):
        def __init__(self, d: int = 8, v: int = 16, sep_id: int = 3):
            super().__init__()
            self.config = SimpleNamespace(use_cache=False)
            self.emb = nn.Embedding(v, d)
            self.sep_id = sep_id
            self.d = d
            self.v = v
            self.step = 0

        def get_input_embeddings(self):
            return self.emb

        def forward(self, inputs_embeds, attention_mask, position_ids, past_key_values=None, use_cache=False, output_hidden_states=False):
            assert position_ids.shape == (inputs_embeds.shape[0], inputs_embeds.shape[1]), (
                f"pos shape {tuple(position_ids.shape)} != emb shape {tuple(inputs_embeds.shape[:2])}"
            )
            if use_cache:
                seen_pos.append(position_ids.tolist())
                self.step += 1
                logits = torch.zeros((1, inputs_embeds.shape[1], self.v), dtype=torch.float32)
                if self.step >= 3:
                    logits[0, -1, self.sep_id] = 10.0
                else:
                    logits[0, -1, 1] = 5.0
                h = torch.ones((1, inputs_embeds.shape[1], self.d), dtype=torch.float32)
                return SimpleNamespace(logits=logits, hidden_states=(h,), past_key_values=("kv", self.step))
            logits = torch.zeros((1, inputs_embeds.shape[1], self.v), dtype=torch.float32)
            return SimpleNamespace(logits=logits)

    class _FakePolicy:
        def __call__(self, h_last, temperature=1.0):
            return SimpleNamespace(mean=h_last)

    fake_model = SimpleNamespace(
        llm=_FakeLLM(),
        tokenizer=_FakeTok(),
        thinking_separator_id=3,
        thinking_separator="###",
        speed_template="R={}",
        R=4,
        question_template="Q: {}",
        latent_policy=_FakePolicy(),
        residual_colar=True,
        embeds_std=1.0,
    )
    monkeypatch.setattr(vrc_mod, "load_route_b_model", lambda *a, **kw: (fake_model, {"max_n_latent_forward": 8}))

    items = [{
        "idx": 0,
        "question": "2+2?",
        "gold": "4",
        "cand_A": "4",
        "cand_B": "5",
        "preds_by_seed": {"s0": "4", "s1": "5", "s2": "5"},
        "n_nonempty": 3,
        "has_gold": True,
        "gold_choice": "A",
        "s0_choice": "A",
        "s0_is_majority": False,
        "s0_is_gold": True,
    }]
    exs = [SimpleNamespace(question="2+2?")]
    recs = rq3_mod.evaluate_route_b_3seed(items, exs, "dummy", torch.device("cpu"), torch.float32)
    assert len(recs) == 1 and recs[0]["n_latent_pred"] == 2
    assert seen_pos == [[[0, 1, 2, 3, 4]], [[5]], [[6]]]


def test_empty_semantic_arm_is_not_a_rate(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    from scripts import causal_latent_eval as audit

    adapter = SimpleNamespace(family="colar", dataset="gsm8k", model_key="demo", tok=None)
    (tmp_path / "demo_cache_test.jsonl").write_text("")
    audit.torch.save({"z_lists": []}, tmp_path / "demo_baseline_latents_test.pt")
    audit.torch.save({"mu_by_step": {}, "mu_global": None}, tmp_path / "demo_val_means.pt")
    monkeypatch.setattr(audit, "load_dataset_splits", lambda _: {"test": []})
    audit.run_semantic_mode(adapter, tmp_path)
    data = json.loads((tmp_path / "demo_semantic_summary.json").read_text())
    assert data["empty_reason"] and data["pos_control_match_rate"] is None
    assert all(rate is None for rate in data["local_operand_uptake_all_eligible"].values())
