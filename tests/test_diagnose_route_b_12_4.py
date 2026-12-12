"""Offline unit tests for scripts/diagnose_route_b_12_4.py."""
from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dlm.data.chunking import build_codec_chunks
from dlm.models.codec_colar_gen import CodecTargetCoLaR
from dlm.models.llm_codec import LLMCodecConfig, LLMLatentCodec
from scripts.diagnose_route_b_12_4 import (
    build_compute_aware_chunks_with_meta,
    compute_gold_token_surprisal,
    format_human_report,
    forward_tf_latents_and_stop_logits,
    summarize_diagnostic,
)
from tests.test_codec_colar_gen import _DummyTok, _TinyCausalLM


def test_build_compute_aware_chunks_with_meta_matches_build_codec_chunks():
    tok = _DummyTok(has_pad=False)
    steps = [
        "<<12+34=46>>",
        "<<46*100+250=4850>>",
        "<<4850/2=2425>>",
        "plain fallback step",
    ]
    for max_cot_len in (160, 28):
        metas = build_compute_aware_chunks_with_meta(
            steps, tok, c_expr=12, c_res=4, max_cot_len=max_cot_len
        )
        ref = build_codec_chunks(
            steps, tok, strategy="compute_aware", R=5, c_expr=12, c_res=4, max_cot_len=max_cot_len
        )
        assert [m["token_ids"] for m in metas] == ref
        # Verify contiguous start/end offsets and types
        cursor = 0
        for idx, m in enumerate(metas):
            assert m["chunk_idx"] == idx
            assert m["start_tok_pos"] == cursor
            assert m["end_tok_pos"] == cursor + m["token_len"]
            cursor = m["end_tok_pos"]
            assert m["chunk_type"] in ("expr", "res", "fallback")
            if m["chunk_type"] == "expr":
                assert 1 <= m["token_len"] <= 12
            elif m["chunk_type"] == "res":
                assert 1 <= m["token_len"] <= 4
        assert cursor <= max_cot_len

    # Specifically verify step 1 expression (>12 chars) split into 2 expr sub-chunks
    metas_full = build_compute_aware_chunks_with_meta(steps, tok, c_expr=12, c_res=4, max_cot_len=160)
    step1_expr = [m for m in metas_full if m["step_idx"] == 1 and m["chunk_type"] == "expr"]
    assert len(step1_expr) == 2
    assert [m["sub_chunk_idx"] for m in step1_expr] == [0, 1]
    assert step1_expr[0]["token_len"] == 12
    assert step1_expr[1]["n_sub_chunks"] == 2
    assert any(m["chunk_type"] == "fallback" for m in metas_full)


def test_compute_gold_token_surprisal_batch_parity():
    torch.manual_seed(0)
    tok = _DummyTok(has_pad=False)
    lm = _TinyCausalLM(vocab_size=128, hidden_size=32).eval()

    ex0 = SimpleNamespace(prompt="Question: short?\nSolution:\n")
    ex1 = SimpleNamespace(prompt="Question: a much longer question prompt here?\nSolution:\n")
    ch0 = [tok.encode("<<1+2="), tok.encode("3>>")]
    ch1 = [tok.encode("<<10*5="), tok.encode("50>>"), tok.encode(" <<50+1="), tok.encode("51>>")]

    nll_bs1 = compute_gold_token_surprisal(lm, tok, [ex0, ex1], [ch0, ch1], device=torch.device("cpu"), batch_size=1)
    nll_bs2 = compute_gold_token_surprisal(lm, tok, [ex0, ex1], [ch0, ch1], device=torch.device("cpu"), batch_size=2)

    assert len(nll_bs1) == 2 and len(nll_bs2) == 2
    assert len(nll_bs1[0]) == sum(len(c) for c in ch0)
    assert len(nll_bs1[1]) == sum(len(c) for c in ch1)
    for a, b in zip(nll_bs1, nll_bs2):
        assert torch.allclose(torch.tensor(a), torch.tensor(b), atol=1e-5)

    # Exact manual verification on ex0
    p_ids = tok.encode(ex0.prompt, add_special_tokens=True)
    c_ids = [tid for c in ch0 for tid in c]
    full = torch.tensor([p_ids + c_ids], dtype=torch.long)
    with torch.no_grad():
        logits = lm(input_ids=full).logits[0]
        for t, tid in enumerate(c_ids):
            expected = float(-F.log_softmax(logits[len(p_ids) - 1 + t], dim=-1)[tid])
            assert nll_bs1[0][t] == pytest.approx(expected, abs=1e-5)


def test_forward_tf_latents_and_stop_logits_matches_model():
    torch.manual_seed(0)
    tok = _DummyTok(has_pad=True)
    ctok = _DummyTok(has_pad=False)
    codec_cfg = LLMCodecConfig(
        model_name="tiny",
        R=5,
        d_z=16,
        max_cot_len=64,
        chunk_strategy="compute_aware",
        c_expr=12,
        c_res=4,
        chunk_local=True,
        chunk_local_decode=True,
    )
    codec = LLMLatentCodec(_TinyCausalLM(128, 32), _TinyCausalLM(128, 32), codec_cfg).eval()
    gen = CodecTargetCoLaR(
        llm=_TinyCausalLM(128, 32),
        tokenizer=tok,
        codec=codec,
        codec_tokenizer=ctok,
        max_cot_len=64,
        lp_intermediate_size=32,
    ).eval()

    qs = ["Q1", "Q2 longer"]
    steps_lists = [["<<1+1=2>>"], ["<<2+3=5>>", "<<5*2=10>>"]]
    steps_strs = [" ".join(s) for s in steps_lists]
    ans = ["2", "10"]

    ref_g, ref_t, ref_m = gen.teacher_forced_latents(qs, steps_strs, ans, step_lists=steps_lists)
    g, t, m, stop_preds = forward_tf_latents_and_stop_logits(gen, qs, steps_strs, ans, step_lists=steps_lists)

    assert torch.allclose(g, ref_g, atol=1e-6)
    assert torch.allclose(t, ref_t, atol=1e-6)
    assert torch.equal(m, ref_m)
    assert [len(s) for s in stop_preds] == [2, 4]


def test_summarize_diagnostic_metrics():
    # 2 problems, 4 chunks total (2 expr at L=8, L=4; 2 res at L=3, L=4)
    chunks = [
        {
            "ex_idx": 0, "chunk_idx": 0, "step_idx": 0, "chunk_type": "expr", "token_len": 8,
            "sub_chunk_idx": 0, "n_sub_chunks": 1, "start_tok_pos": 0, "end_tok_pos": 8,
            "gold_text": "<<10+20=", "ceil_text": "<<10+20=", "tf_text": "<<10+20=", "fr_text": "<<10+20=",
            "fr_pred_type": "expr",
            "ceil_tok_exact": True, "ceil_text_exact": True,
            "tf_tok_exact": True, "tf_text_exact": True, "tf_val_exact": True,
            "fr_present": True, "fr_prefix_clean": True,
            "fr_tok_exact": True, "fr_text_exact": True, "fr_val_exact": True,
            "cum_surprisal": 4.0, "mean_surprisal": 0.5, "max_surprisal": 1.0,
        },
        {
            "ex_idx": 0, "chunk_idx": 1, "step_idx": 0, "chunk_type": "res", "token_len": 3,
            "sub_chunk_idx": 0, "n_sub_chunks": 1, "start_tok_pos": 8, "end_tok_pos": 11,
            "gold_text": "30>>", "ceil_text": "30>>", "tf_text": "31>>", "fr_text": "31>>",
            "fr_pred_type": "res",
            "ceil_tok_exact": True, "ceil_text_exact": True,
            "tf_tok_exact": False, "tf_text_exact": False, "tf_val_exact": False,
            "fr_present": True, "fr_prefix_clean": True,
            "fr_tok_exact": False, "fr_text_exact": False, "fr_val_exact": False,
            "cum_surprisal": 9.0, "mean_surprisal": 3.0, "max_surprisal": 5.0,
        },
        {
            "ex_idx": 1, "chunk_idx": 0, "step_idx": 0, "chunk_type": "expr", "token_len": 4,
            "sub_chunk_idx": 0, "n_sub_chunks": 1, "start_tok_pos": 0, "end_tok_pos": 4,
            "gold_text": "<<2=", "ceil_text": "<<2=", "tf_text": "<<2=", "fr_text": "<<2=",
            "fr_pred_type": "expr",
            "ceil_tok_exact": True, "ceil_text_exact": True,
            "tf_tok_exact": True, "tf_text_exact": True, "tf_val_exact": True,
            "fr_present": True, "fr_prefix_clean": True,
            "fr_tok_exact": True, "fr_text_exact": True, "fr_val_exact": True,
            "cum_surprisal": 2.0, "mean_surprisal": 0.5, "max_surprisal": 0.8,
        },
        {
            "ex_idx": 1, "chunk_idx": 1, "step_idx": 0, "chunk_type": "res", "token_len": 4,
            "sub_chunk_idx": 0, "n_sub_chunks": 1, "start_tok_pos": 4, "end_tok_pos": 8,
            "gold_text": "20>>", "ceil_text": "20>>", "tf_text": "20>>", "fr_text": "",
            "fr_pred_type": "missing",
            "ceil_tok_exact": True, "ceil_text_exact": True,
            "tf_tok_exact": True, "tf_text_exact": True, "tf_val_exact": True,
            "fr_present": False, "fr_prefix_clean": True,
            "fr_tok_exact": False, "fr_text_exact": False, "fr_val_exact": False,
            "cum_surprisal": 3.0, "mean_surprisal": 0.75, "max_surprisal": 1.2,
        },
    ]
    problems = [
        {
            "ex_idx": 0, "n_gold_latents": 2, "n_pred_latents": 2, "hit_max_cap": False,
            "e2e_correct": False, "fr_trace_answer_correct": False,
            "tf_step_exact_acc": 0.0, "fr_step_exact_acc": 0.0,
            "overlap_all_tok_exact": False, "overlap_steps_val_ok": False,
            "tf_premature_stop": False, "tf_exact_end_stop": True, "tf_missed_end_stop": False,
        },
        {
            "ex_idx": 1, "n_gold_latents": 2, "n_pred_latents": 1, "hit_max_cap": False,
            "e2e_correct": True, "fr_trace_answer_correct": False,
            "tf_step_exact_acc": 1.0, "fr_step_exact_acc": 0.0,
            "overlap_all_tok_exact": True, "overlap_steps_val_ok": True,
            "tf_premature_stop": True, "tf_exact_end_stop": False, "tf_missed_end_stop": False,
        },
    ]

    rep = summarize_diagnostic(chunks, problems)
    assert rep["part1_chunk_tf_vs_fr"]["expr"]["overall"]["tf_tok_acc"] == pytest.approx(1.0)
    assert rep["part1_chunk_tf_vs_fr"]["expr"]["by_length"]["8"]["tf_tok_acc"] == pytest.approx(1.0)
    assert rep["part1_chunk_tf_vs_fr"]["res"]["overall"]["tf_tok_acc"] == pytest.approx(0.5)
    assert rep["part1_chunk_tf_vs_fr"]["res"]["overall"]["fr_all_tok_acc"] == pytest.approx(0.0)
    assert rep["part1_chunk_tf_vs_fr"]["res"]["overall"]["fr_present_n"] == 1

    # Highest cum_surprisal (9.0) is the only TF failure -> AUROC == 1.0
    st = rep["part2_causal_surprisal"]["cum_surprisal_vs_tf_tok_fail"]["all"]
    assert st["auroc"] == pytest.approx(1.0)
    assert st["pearson_r"] > 0.5

    p3 = rep["part3_stop_horizon"]
    assert p3["exact"]["count"] == 1
    assert p3["too_early"]["count"] == 1
    assert p3["too_late"]["count"] == 0
    assert p3["mean_delta"] == pytest.approx(-0.5)
    assert p3["teacher_forced_stop"]["premature_stop_count"] == 1
    assert p3["teacher_forced_stop"]["exact_end_stop_count"] == 1
    assert not math.isnan(p3["std_delta"])

    txt = format_human_report(rep)
    assert "PART 1" in txt and "PART 2" in txt and "PART 3" in txt
