"""Unit tests for scripts/eval_verifier_risk_coverage.py."""
from __future__ import annotations

import pytest
import torch

from dlm.models.codec_colar_gen import CodecTargetCoLaR
from dlm.models.llm_codec import LLMCodecConfig, LLMLatentCodec
from scripts.eval_verifier_bon import score_rollout_trace
from scripts.eval_verifier_risk_coverage import (
    aggregate_three_seed_risk_coverage,
    compute_risk_coverage_and_cascade,
    format_report,
    latent_generate_with_answer_temp,
    summarize_rollout_diversity,
)
from tests.test_dynamic_surprisal import _TinyCausalLM
from tests.test_icml_wave12 import _TinyGenCausalLM, _make_tok


class _SpyGenCausalLM(_TinyGenCausalLM):
    """Captures generate kwargs to verify answer_temperature forwarding."""

    def __init__(self, vocab_size: int, hidden_size: int = 32):
        super().__init__(vocab_size, hidden_size=hidden_size)
        self.last_gen_kwargs = None

    @torch.no_grad()
    def generate(self, inputs_embeds, attention_mask, max_new_tokens=4, **kwargs):
        self.last_gen_kwargs = dict(kwargs)
        return super().generate(inputs_embeds, attention_mask, max_new_tokens=max_new_tokens, **kwargs)


def test_risk_coverage_and_cascade_math():
    gold_steps = ["<<2+3=5>>", "<<5*4=20>>"]
    # 1) 100% valid (2/2), correct
    r0 = score_rollout_trace("Answer:20", "<<2+3=5>> <<5*4=20>>", gold_steps, "20", n_latents=4)
    # 2) 75% valid (3/4), correct
    r1 = score_rollout_trace("Answer:20", "<<1+1=2>> <<2+2=4>> <<3+3=6>> <<4+4=9>>", gold_steps, "20", n_latents=4)
    # 3) 50% valid (1/2), wrong
    r2 = score_rollout_trace("Answer:99", "<<2+3=5>> <<5*4=99>>", gold_steps, "20", n_latents=4)
    # 4) 0 steps (malformed / empty), wrong -> must NOT be accepted at any >= 0.50 threshold
    r3 = score_rollout_trace("Answer:0", "gibberish", gold_steps, "20", n_latents=4)

    rep = compute_risk_coverage_and_cascade([r0, r1, r2, r3])
    assert rep["overall"]["answer_accuracy"] == pytest.approx(0.50)
    assert rep["overall"]["all_valid_trace_rate"] == pytest.approx(0.25)

    t100 = rep["thresholds"]["valid_frac_eq_1.00"]
    assert t100["n_accepted"] == 1
    assert t100["coverage"] == pytest.approx(0.25)
    assert t100["escalation_rate"] == pytest.approx(0.75)
    assert t100["selective_accuracy"] == pytest.approx(1.00)
    assert t100["rejected_route_b_accuracy"] == pytest.approx(1.0 / 3.0)
    assert t100["hybrid_expected_accuracy"] == pytest.approx(0.25 * 1.0 + 0.75 * 0.5679)
    assert t100["hybrid_cascade_latency_ms"] == pytest.approx(267.4 + 0.75 * 695.8)
    assert t100["hybrid_expected_kv_kb"] == pytest.approx(0.25 * 2626.7 + 0.75 * 2987.5)

    t75 = rep["thresholds"]["valid_frac_ge_0.75"]
    assert t75["n_accepted"] == 2
    assert t75["coverage"] == pytest.approx(0.50)
    assert t75["selective_accuracy"] == pytest.approx(1.00)

    t50 = rep["thresholds"]["valid_frac_ge_0.50"]
    assert t50["n_accepted"] == 3
    assert t50["coverage"] == pytest.approx(0.75)
    assert t50["selective_accuracy"] == pytest.approx(2.0 / 3.0)

    # Empty accepted slice edge case (zero division guard)
    rep_empty = compute_risk_coverage_and_cascade([r3])
    assert rep_empty["thresholds"]["valid_frac_eq_1.00"]["coverage"] == 0.0
    assert rep_empty["thresholds"]["valid_frac_eq_1.00"]["selective_accuracy"] == 0.0


def test_three_seed_aggregation_and_diversity():
    gold_steps = ["<<2+3=5>>"]
    r_ok = score_rollout_trace("Answer:5", "<<2+3=5>>", gold_steps, "5", n_latents=2)
    r_bad = score_rollout_trace("Answer:7", "<<2+3=7>>", gold_steps, "5", n_latents=2)

    s0 = compute_risk_coverage_and_cascade([r_ok, r_ok])
    s1 = compute_risk_coverage_and_cascade([r_ok, r_bad])
    s2 = compute_risk_coverage_and_cascade([r_bad, r_bad])
    agg = aggregate_three_seed_risk_coverage([s0, s1, s2])
    assert agg["n_seeds"] == 3
    assert agg["overall"]["answer_accuracy"]["mean"] == pytest.approx(0.5)
    assert agg["overall"]["answer_accuracy"]["std"] == pytest.approx(0.5)  # ddof=1 on [1.0, 0.5, 0.0]

    div = summarize_rollout_diversity([[r_ok, r_ok, r_bad, r_ok], [r_bad, r_bad, r_bad, r_bad]])
    assert div["mean_unique_answers"] == pytest.approx(1.5)
    assert div["mean_unique_valid_answers"] == pytest.approx(0.5)
    assert div["frac_examples_gt1_unique_ans"] == pytest.approx(0.5)
    assert div["mean_rollout_e2e_acc"] == pytest.approx(3.0 / 8.0)


def test_latent_generate_with_answer_temp_parity_and_sampling():
    tok = _make_tok()
    ctok = _make_tok()
    vsize = len(tok.vocab) + 128
    cfg = LLMCodecConfig(
        R=5,
        d_z=16,
        max_cot_len=64,
        chunk_strategy="compute_aware",
        c_expr=12,
        c_res=4,
        chunk_local=True,
        chunk_local_decode=True,
    )
    codec = LLMLatentCodec(_TinyCausalLM(vsize, hidden_size=32), _TinyCausalLM(vsize, hidden_size=32), cfg).eval()
    llm = _SpyGenCausalLM(vsize, hidden_size=32)
    model = CodecTargetCoLaR(llm=llm, tokenizer=tok, codec=codec, codec_tokenizer=ctok, max_cot_len=64, max_q_len=64).eval()

    qs = ["What is 2+3?", "What is 10+20?"]
    ref = model.latent_generate(
        questions=qs, max_n_latent_forward=4, max_new_tokens=6, latent_temperature=0.0, do_sample_answer=False, return_latent_info=True
    )
    ext = latent_generate_with_answer_temp(
        model, questions=qs, max_n_latent_forward=4, max_new_tokens=6, latent_temperature=0.0, do_sample_answer=False
    )
    for t_ref, t_ext in zip(ref, ext):
        assert torch.equal(t_ref, t_ext)

    pred_ids, n_lat, z_seq, kv_cot = latent_generate_with_answer_temp(
        model,
        questions=qs,
        max_n_latent_forward=4,
        max_new_tokens=6,
        latent_temperature=5.0,
        do_sample_answer=True,
        answer_temperature=0.7,
    )
    assert pred_ids.shape == (2, 6)
    assert n_lat.shape == (2, 1)
    assert z_seq.shape[0] == 2
    assert kv_cot.shape == (2,)
    assert llm.last_gen_kwargs is not None
    assert llm.last_gen_kwargs["do_sample"] is True
    assert llm.last_gen_kwargs["temperature"] == pytest.approx(0.7)
    assert llm.last_gen_kwargs["top_p"] == pytest.approx(0.9)


def test_format_report_renders():
    gold_steps = ["<<2+3=5>>"]
    r_ok = score_rollout_trace("Answer:5", "<<2+3=5>>", gold_steps, "5", n_latents=2)
    r_bad = score_rollout_trace("Answer:7", "<<2+3=7>>", gold_steps, "5", n_latents=2)
    s0 = compute_risk_coverage_and_cascade([r_ok, r_bad])
    from scripts.eval_verifier_bon import aggregate_bon_metrics

    bon = aggregate_bon_metrics([r_ok, r_bad], [[r_ok] * 8, [r_bad] * 8], n_values=(1, 4, 8), has_gold_steps=True)
    div = summarize_rollout_diversity([[r_ok] * 8, [r_bad] * 8])
    rep = {
        "part1_risk_coverage": {
            "per_seed": {"s0": s0, "s1": s0, "s2": s0},
            "three_seed_summary": aggregate_three_seed_risk_coverage([s0, s0, s0]),
        },
        "part2_high_temp_bon": {
            "answer_temperature": 0.7,
            "eval_seed": 1000,
            "by_latent_temp": {"3.0": {"metrics": bon, "diversity": div}},
        },
    }
    txt = format_report(rep)
    assert "valid_frac_eq_1.00" in txt
    assert "3.0" in txt
    assert "Pass@8" in txt


def test_cli_defaults_avoid_stale_risk_coverage_path():
    import ast
    import subprocess
    import sys
    from pathlib import Path

    # eval_verifier_risk_coverage must require --out-json and --out-txt explicitly
    r = subprocess.run(
        [sys.executable, "-m", "scripts.eval_verifier_risk_coverage"],
        capture_output=True,
        text=True,
    )
    assert r.returncode != 0
    assert "--out-json" in r.stderr and "--out-txt" in r.stderr

    # eval_cot_verified_flagged_split --rb-risk-cov-json must default to None (not stale path)
    src = Path("scripts/eval_cot_verified_flagged_split.py").read_text()
    tree = ast.parse(src)
    found_default = False
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == "--rb-risk-cov-json"
        ):
            for kw in node.keywords:
                if kw.arg == "default":
                    assert isinstance(kw.value, ast.Constant) and kw.value.value is None
                    found_default = True
    assert found_default
