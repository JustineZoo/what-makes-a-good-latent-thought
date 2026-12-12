"""Offline unit tests for scripts/diag_pre_architecture_suite.py."""
from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dlm.models.codec_colar_gen import CodecTargetCoLaR
from dlm.models.llm_codec import LLMCodecConfig, LLMLatentCodec
from scripts.analyze_route_b_proballsteps import score_example_record
from scripts.diag_pre_architecture_suite import (
    calibrate_threshold_for_target_chunks,
    classify_r12_expr_mismatch,
    compute_three_seed_overlap,
    compute_trajectory_drift_summary,
    evaluate_boundary_splitter,
    extract_base_lm_signals,
    format_pre_arch_report,
    run_diag1_from_records,
    segment_by_hnet_cosine,
    segment_by_surprisal_budget,
    snap_to_text_latent_generate,
    stratify_by_max_expr_len,
    summarize_chunk_level_breakdown,
)
from tests.test_codec_colar_gen import _DummyTok, _TinyCausalLM


def test_classify_r12_expr_mismatch_taxonomy():
    # (a) commutative equivalent
    cat, sub = classify_r12_expr_mismatch("<<4*20=", "<<20*4=")
    assert cat == "a_benign_commutative_or_valid_alt"
    assert sub == "commutative_or_equiv"

    # (a) valid alternative step advancing trace
    cat, sub = classify_r12_expr_mismatch(
        "<<10+5=",
        "<<30*2=",
        paired_pred_res_text="60>>",
        other_gold_step_vals=[60.0],
        gold_answer_val=75.0,
    )
    assert cat == "a_benign_commutative_or_valid_alt"
    assert sub == "valid_alt_step"

    # (c) wrong operator (same operands, different op)
    cat, _ = classify_r12_expr_mismatch("<<45-40=", "<<45+40=")
    assert cat == "c_wrong_operator"

    # (b) wrong operand (same op, different operand)
    cat, _ = classify_r12_expr_mismatch("<<45-40=", "<<45-10=")
    assert cat == "b_wrong_operand"

    # (b) reversed subtraction (same sorted operands, non-commutative wrong value)
    cat, sub = classify_r12_expr_mismatch("<<45-40=", "<<40-45=")
    assert cat == "b_wrong_operand"
    assert sub == "operand_order_swap"

    # (d) malformed / extra delimiter / interstitial text
    assert classify_r12_expr_mismatch("<<45-40=", "45-40=")[0] == "d_malformed_or_truncated_or_interstitial"
    assert classify_r12_expr_mismatch("<<45-40=", "<<45-40>>")[0] == "d_malformed_or_truncated_or_interstitial"
    assert classify_r12_expr_mismatch("<<45-40=", "<<hello=")[0] == "d_malformed_or_truncated_or_interstitial"
    assert (
        classify_r12_expr_mismatch("+20=", "<<10+20=", sub_chunk_idx=1, n_sub_chunks=2)[0]
        == "d_malformed_or_truncated_or_interstitial"
    )


def test_stratify_by_max_expr_len():
    recs = [
        score_example_record(0, "Answer:10", "<<2+3=5>> <<5*2=10>>", ["<<2+3=5>>", "<<5*2=10>>"], "10", tf_trace_str="<<2+3=5>> <<5*2=10>>", n_latent_forward=4),
        score_example_record(1, "Answer:99", "<<2+3=5>> <<5*2=99>>", ["<<2+3=5>>", "<<5*2=10>>"], "10", tf_trace_str="<<2+3=5>> <<5*2=10>>", n_latent_forward=6),
        score_example_record(2, "Answer:99", "<<2+3=9>> <<5*2=99>>", ["<<2+3=5>>", "<<5*2=10>>"], "10", tf_trace_str="<<2+3=5>> <<5*2=99>>", n_latent_forward=8),
    ]
    out = stratify_by_max_expr_len(recs, [5, 7, 9])
    assert out["all"]["n"] == 3
    assert out["L_le_5"]["e2e_answer_accuracy"] == pytest.approx(1.0)
    assert out["L_6_to_7"]["fr_step_exact_accuracy"] == pytest.approx(0.5)
    assert out["L_ge_8"]["e2e_answer_accuracy"] == pytest.approx(0.0)


def test_boundary_splitters_calibration_and_signals():
    nlls = [0.2, 0.3, 4.5, 0.1, 0.1, 0.2, 5.0, 0.2, 0.2, 0.2]
    spans_s = segment_by_surprisal_budget(nlls, tau=3.0, r_min=2, r_max=6)
    assert sum(b - a for a, b in spans_s) == len(nlls)
    assert spans_s[0] == (0, 3)  # cum at t=2 is 5.0 >= 3.0 and len=3 >= 2
    for a, b in spans_s[:-1]:
        assert 2 <= (b - a) <= 6

    p_scores = [0.05, 0.1, 0.8, 0.1, 0.1, 0.9, 0.1, 0.1]
    spans_after = segment_by_hnet_cosine(p_scores, tau_p=0.5, r_min=2, r_max=6, cut_before_t=False)
    assert spans_after[0] == (0, 3)
    spans_before = segment_by_hnet_cosine(p_scores, tau_p=0.5, r_min=2, r_max=6, cut_before_t=True)
    assert spans_before[0] == (0, 2)

    tau, mean_l = calibrate_threshold_for_target_chunks(
        [nlls, nlls],
        lambda seq, th: segment_by_surprisal_budget(seq, th, r_min=2, r_max=6),
        target_mean_chunks=3.0,
        lo=0.1,
        hi=20.0,
    )
    assert mean_l == pytest.approx(3.0, abs=0.5)
    assert 0.1 <= tau <= 20.0

    # End-to-end signal extraction + evaluation on tiny causal LM
    torch.manual_seed(0)
    tok = _DummyTok(has_pad=False)
    lm = _TinyCausalLM(vocab_size=128, hidden_size=32).eval()
    exs = [
        SimpleNamespace(prompt="Q1?\n", steps=["<<10+20=30>>", "<<30*2=60>>"]),
        SimpleNamespace(prompt="Q2?\n", steps=["He has 10 + 20 = 30 apples.", "Then 30 * 2 = 60."]),
    ]
    recs = extract_base_lm_signals(lm, tok, exs, device=torch.device("cpu"), batch_size=2, max_cot_len=64, is_templated=False)
    assert len(recs) == 2
    assert len(recs[0]["nlls"]) == len(recs[0]["hnet_p"]) == len(recs[0]["c_ids"])
    ev = evaluate_boundary_splitter(recs, [segment_by_surprisal_budget(r["nlls"], 5.0, 2, 8) for r in recs])
    assert ev["n_examples"] == 2
    assert ev["surprisal_variance"] >= 0.0


def test_prosqa_chunk_breakdown_and_diag1():
    chunks = [
        {"ex_idx": 0, "chunk_idx": 0, "step_idx": 0, "chunk_type": "expr", "token_len": 3,
         "sub_chunk_idx": 1, "n_sub_chunks": 2, "start_tok_pos": 0, "end_tok_pos": 3,
         "gold_text": "+5=", "ceil_text": "+5=", "tf_text": "+9=", "fr_text": "+9=",
         "fr_pred_type": "expr", "ceil_tok_exact": True, "ceil_text_exact": True,
         "tf_tok_exact": False, "tf_text_exact": False, "tf_val_exact": False,
         "fr_present": True, "fr_prefix_clean": True, "fr_tok_exact": False, "fr_text_exact": False, "fr_val_exact": False,
         "tf_tax_cat": "b_wrong_operand", "tf_tax_sub": "tail_wrong_operand",
         "fr_tax_cat": "b_wrong_operand", "fr_tax_sub": "tail_wrong_operand",
         "l2_fr_vs_gold": 1.5, "cos_fr_vs_gold": 0.8, "l2_tf_vs_gold": 1.2, "cos_tf_vs_gold": 0.85,
         "l2_fr_vs_tf": 0.5, "cos_fr_vs_tf": 0.95, "cum_surprisal": 6.0},
        {"ex_idx": 0, "chunk_idx": 1, "step_idx": 0, "chunk_type": "res", "token_len": 2,
         "sub_chunk_idx": 0, "n_sub_chunks": 1, "start_tok_pos": 3, "end_tok_pos": 5,
         "gold_text": "sterpus.", "ceil_text": "sterpus.", "tf_text": "sterpus.", "fr_text": "sterpus.",
         "fr_pred_type": "res", "ceil_tok_exact": True, "ceil_text_exact": True,
         "tf_tok_exact": True, "tf_text_exact": True, "tf_val_exact": True,
         "fr_present": True, "fr_prefix_clean": False, "fr_tok_exact": True, "fr_text_exact": True, "fr_val_exact": True,
         "tf_tax_cat": "", "tf_tax_sub": "", "fr_tax_cat": "", "fr_tax_sub": "",
         "l2_fr_vs_gold": 0.5, "cos_fr_vs_gold": 0.95, "l2_tf_vs_gold": 0.4, "cos_tf_vs_gold": 0.96,
         "l2_fr_vs_tf": 0.1, "cos_fr_vs_tf": 0.99, "cum_surprisal": 1.0},
    ]
    probs = [
        {"idx": 0, "e2e_answer_correct": True, "fr_step_exact_acc": 0.5, "tf_step_exact_acc": 0.5,
         "n_latent_forward": 2, "n_gold_latents": 2,
         "fr_step_val_ok": [False], "fr_step_full_ok": [False], "fr_step_present": [True],
         "tf_step_val_ok": [False], "tf_step_full_ok": [False]},
    ]
    d1 = run_diag1_from_records(
        {"chunk_records": chunks, "problem_records": probs},
        [SimpleNamespace(question="Q", steps=["<<10+5=15>>"])],
    )
    assert d1["l1_4_anomaly_audit"]["n"] == 1
    assert d1["l1_4_anomaly_audit"]["sub_chunk_gt0_count"] == 1

    pq = summarize_chunk_level_breakdown(chunks, probs)
    assert pq["by_chunk_type"]["res"]["overall"]["tf_tok_acc"] == pytest.approx(1.0)
    drift = compute_trajectory_drift_summary(probs, chunks, max_step_idx=2, max_chunk_idx=4)
    assert drift["by_step_index"][0]["l2_fr_vs_gold"] == pytest.approx(1.0)


def test_snap_to_text_rollout_parity_and_three_seed_overlap():
    torch.manual_seed(0)
    tok = _DummyTok(has_pad=True)
    ctok = _DummyTok(has_pad=False)
    codec_cfg = LLMCodecConfig(
        model_name="tiny", R=5, d_z=16, max_cot_len=64,
        chunk_strategy="compute_aware", c_expr=12, c_res=4,
        chunk_local=True, chunk_local_decode=True,
    )
    codec = LLMLatentCodec(_TinyCausalLM(128, 32), _TinyCausalLM(128, 32), codec_cfg).eval()
    gen = CodecTargetCoLaR(
        llm=_TinyCausalLM(128, 32), tokenizer=tok, codec=codec, codec_tokenizer=ctok,
        max_cot_len=64, lp_intermediate_size=32,
    ).eval()

    qs = ["Q1", "Q2 longer"]
    ref_ids, ref_n, ref_z, _ = gen.latent_generate(
        qs, max_n_latent_forward=4, max_new_tokens=4, latent_temperature=0.0,
        do_sample_answer=False, greedy_eol=True, return_latent_info=True,
    )
    nosnap_ids, nosnap_n, nosnap_z, _ = snap_to_text_latent_generate(
        gen, qs, max_n_latent_forward=4, max_new_tokens=4, snap=False,
    )
    assert torch.equal(ref_ids, nosnap_ids)
    assert torch.equal(ref_n, nosnap_n)
    assert torch.allclose(ref_z, nosnap_z, atol=1e-6)

    snap_ids, snap_n, snap_z, snap_texts = snap_to_text_latent_generate(
        gen, qs, max_n_latent_forward=4, max_new_tokens=4, snap=True,
    )
    assert snap_ids.shape[0] == 2
    assert len(snap_texts) == 2

    # Three-seed error overlap
    seed_recs = {
        "s0": [{"e2e_answer_correct": True}, {"e2e_answer_correct": False}, {"e2e_answer_correct": False}],
        "s1": [{"e2e_answer_correct": True}, {"e2e_answer_correct": True}, {"e2e_answer_correct": False}],
        "s2": [{"e2e_answer_correct": False}, {"e2e_answer_correct": True}, {"e2e_answer_correct": False}],
    }
    ov = compute_three_seed_overlap(seed_recs, [5, 7, 9])
    assert ov["three_way_correct_counts"] == {"3": 0, "2": 2, "1": 0, "0": 1}
    assert ov["oracle_union_e2e_acc"] == pytest.approx(2 / 3)
    assert ov["majority_vote_e2e_acc"] == pytest.approx(2 / 3)

    txt = format_pre_arch_report({"diag6_three_seed_error_overlap": ov})
    assert "DIAG 6" in txt
