"""Unit tests for Track A (Clause-Delimited R={6,20}, K=6 PeakDual) and Track B (Gentle Scheduled Sampling)."""
from __future__ import annotations

import ast
import inspect
import os
from pathlib import Path

import pytest
import torch

import dlm.data.peak_dual as pd_mod
from dlm.data.gsm8k_aug import GSM8KExample
from dlm.data.peak_dual import (
    MODE_COMMIT,
    MODE_SETUP,
    PeakDualChunkStore,
    calibrate_peak_dual_taus,
    segment_by_peak_dual,
)
from dlm.data.surprisal_chunking import (
    SurprisalChunkStore,
    compute_atomic_cut_mask,
    make_example_cache_key,
    tokenize_steps_with_boundaries,
)
from dlm.models.codec_colar_gen import CodecTargetCoLaR
from dlm.models.llm_codec import LLMCodecConfig, LLMLatentCodec
from dlm.models.peak_dual_codec import (
    PeakDualCodecConfig,
    PeakDualCodecTargetCoLaR,
    PeakDualLatentCodec,
)
from dlm.train.resume_utils import load_epoch_resume, save_epoch_resume, should_skip_completed
from dlm.train.train_sched_stop import compute_sched_stop_loss, linear_ss_prob, validate_distinct_out_dir
from tests.test_icml_wave12 import _TinyGenCausalLM
from tests.test_tail_surprisal import _SubwordTokenizer


def _make_nl_tok() -> _SubwordTokenizer:
    return _SubwordTokenizer(
        [
            "Question:",
            "Let's",
            "think",
            "step",
            "by",
            "Answer:",
            "###",
            "[PAD]",
            "<<",
            ">>",
            "spoons",
            "costs",
            "each",
            "separately",
            "1,200",
            "200",
            "1.5",
            "5.5",
            " cups",
            " food",
            " dog",
        ]
    )


def test_clause_delimited_peak_dual_r6_r20_k6_and_zero_step_crossing():
    # 1. Zero << or >> tags; '=' is restricted solely to the disclosed _CLAUSE_EQ equation-delimiter heuristic.
    src = inspect.getsource(pd_mod)
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if "<<" in node.value or ">>" in node.value:
                raise AssertionError(f"Template literal {node.value!r} forbidden in peak_dual.py")
        if isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if isinstance(node.value, ast.Constant) and node.value.value == "=":
                assert targets == ["_CLAUSE_EQ"], f"Unexpected '=' literal assignment to {targets}"

    tok = _make_nl_tok()
    ex = GSM8KExample(
        question="How much do spoons and dog food cost?",
        steps=[
            "A set of 7 spoons costs $21, so one spoon from the set costs 21 / 7 = $3.",
            "Then 1,200 + 1.5 = 1201.5 cups of dog food.",
        ],
        answer="1201.5",
        prompt="Q: spoons\n",
        target="",
    )
    c_ids, step_cuts, _, _ = tokenize_steps_with_boundaries(ex.steps, tok, max_cot_len=256, is_nl=True)
    pieces = [tok.decode([t]) for t in c_ids]
    nlls = [0.2 if any(ch.isdigit() for ch in p) else 0.1 for p in pieces]
    vc = compute_atomic_cut_mask(c_ids, token_pieces=pieces)

    spans, modes = segment_by_peak_dual(
        nlls,
        pieces,
        tau_tail=0.05,
        tau_setup=25.0,
        r_min=2,
        r_commit_max=6,
        r_setup_max=20,
        step_end_cuts=step_cuts,
        valid_cuts=vc,
        clause_delimited=True,
        clause_min_comma=6,
    )
    assert len(spans) >= 2
    assert [tid for s, e in spans for tid in c_ids[s:e]] == c_ids

    # step_crossing_rate == 0.0, atomic numbers preserved, max len <= 20, modes match {6, 20}
    for s, e in spans:
        assert not any(s < sc < e for sc in step_cuts), f"Span {(s, e)} crossed step boundary {step_cuts}"
        if s > 0:
            assert s in vc or s in step_cuts, f"Mid-atom split at {s} ({pieces[s - 1]}|{pieces[s]})"
        assert 1 <= (e - s) <= 20
    for (s, e), m in zip(spans, modes):
        if m == MODE_COMMIT:
            assert (e - s) <= 6
        else:
            assert m == MODE_SETUP and (e - s) <= 20

    # Atomic decimals/commas must never be split across adjacent spans
    chunk_texts = [tok.decode(c_ids[s:e]) for s, e in spans]
    joined_back = "".join(chunk_texts)
    assert "1,200" in joined_back and "1.5" in joined_back and "1201.5" in joined_back
    assert any("1,200" in ct for ct in chunk_texts)
    assert any("1.5" in ct for ct in chunk_texts)
    assert any("1201.5" in ct for ct in chunk_texts)

    # PeakDualLatentCodec with R={6, 20}, K=6 forward, backward, decode, and Stage-2 PeakDualCodecTargetCoLaR
    vsize = len(tok.vocab) + 128
    cfg = PeakDualCodecConfig(
        d_z=16,
        max_cot_len=128,
        k_pool_queries=6,
        r_min=2,
        r_commit_max=6,
        r_setup_max=20,
        r_max=20,
        surprisal_tau=0.05,
        surprisal_tau_setup=25.0,
        surprisal_is_nl=True,
        clause_delimited=True,
        clause_min_comma=6,
    )
    codec = PeakDualLatentCodec(_TinyGenCausalLM(vsize, hidden_size=32), _TinyGenCausalLM(vsize, hidden_size=32), cfg)
    assert codec.pool_queries.shape == (1, 6, 32)
    chunks = [c_ids[s:e] for s, e in spans]
    loss, rec, stats = codec.compute_peak_dual_loss(chunks, modes, pad_id=tok.pad_token_id)
    assert loss.requires_grad and rec >= 0.0 and 0.0 <= float(stats["mode_acc"]) <= 1.0
    loss.backward()

    z_std = codec.encode_chunk_list_standardized(chunks, pad_id=tok.pad_token_id)
    dec_chunks, _ = codec.decode_chunk_ids_and_text(codec.unstandardize(z_std), tok)
    assert len(dec_chunks) == len(chunks)
    for ch, mp in zip(dec_chunks, codec.predict_modes(codec.unstandardize(z_std)).tolist()):
        assert len(ch) <= (6 if mp == MODE_COMMIT else 20)

    # Backward-compatible config loading when legacy checkpoint dict omits clause_delimited
    legacy_cfg = PeakDualCodecConfig(
        **{k: v for k, v in vars(cfg).items() if k not in ("clause_delimited", "clause_min_comma")}
    )
    assert legacy_cfg.clause_delimited is False
    assert legacy_cfg.clause_min_comma == 12

    key = make_example_cache_key(ex.prompt, ex.steps, is_nl=True)
    base_st = SurprisalChunkStore.from_records([{"key": key, "c_ids": c_ids, "nlls": nlls, "step_cuts": sorted(step_cuts)}])
    pd_store = PeakDualChunkStore(base_st)
    pd_gen = PeakDualCodecTargetCoLaR(
        llm=_TinyGenCausalLM(vsize, hidden_size=32),
        tokenizer=tok,
        codec=codec,
        codec_tokenizer=tok,
        max_cot_len=128,
        peak_dual_store=pd_store,
    )
    pd_loss = pd_gen(
        questions=[ex.question],
        steps_list=[" ".join(ex.steps)],
        answers=[ex.answer],
        prompts=[ex.prompt],
        step_lists=[ex.steps],
    )
    pd_loss["total_loss"].backward()


def test_default_peak_dual_behavior_unchanged():
    tok = _make_nl_tok()
    ex = GSM8KExample(
        question="Q?",
        steps=["She has 50-30 = 20 more spoons.", "Then 20*2 = 40 total."],
        answer="40",
        prompt="Q: Q?\n",
        target="",
    )
    c_ids, step_cuts, _, _ = tokenize_steps_with_boundaries(ex.steps, tok, max_cot_len=160, is_nl=True)
    pieces = [tok.decode([t]) for t in c_ids]
    nlls = [1.5 if any(ch.isdigit() for ch in p) else 0.1 for p in pieces]
    vc = compute_atomic_cut_mask(c_ids, token_pieces=pieces)

    sp_def, md_def = segment_by_peak_dual(
        nlls, pieces, tau_tail=0.05, tau_setup=25.0, r_min=2, r_commit_max=4, r_setup_max=12, step_end_cuts=step_cuts, valid_cuts=vc
    )
    sp_opt, md_opt = segment_by_peak_dual(
        nlls,
        pieces,
        tau_tail=0.05,
        tau_setup=25.0,
        r_min=2,
        r_commit_max=4,
        r_setup_max=12,
        step_end_cuts=step_cuts,
        valid_cuts=vc,
        clause_delimited=False,
    )
    assert sp_def == sp_opt and md_def == md_opt

    tt0, ts0, l0 = calibrate_peak_dual_taus([(c_ids, nlls, step_cuts)], tok, target_mean_chunks=4.0, r_min=2, r_commit_max=4, r_setup_max=12)
    tt1, ts1, l1 = calibrate_peak_dual_taus(
        [(c_ids, nlls, step_cuts)], tok, target_mean_chunks=4.0, r_min=2, r_commit_max=4, r_setup_max=12, clause_delimited=False
    )
    assert (tt0, ts0, l0) == (tt1, ts1, l1)


def test_gentle_sched_guard_schedule_and_stop_weights(tmp_path: Path):
    init_dir = tmp_path / "m3_route_b_10ep_s0"
    init_dir.mkdir()
    sym_dir = tmp_path / "m3_symlink"
    os.symlink(init_dir, sym_dir)
    fresh_sw10 = tmp_path / "sched_ss035_sw10_rb_s0"
    fresh_sw13 = tmp_path / "sched_ss035_sw13_rb_s0"

    with pytest.raises(AssertionError):
        validate_distinct_out_dir(init_dir, init_dir)
    with pytest.raises(AssertionError):
        validate_distinct_out_dir(init_dir, sym_dir)
    with pytest.raises(AssertionError):
        validate_distinct_out_dir(init_dir, init_dir / "sub")
    validate_distinct_out_dir(init_dir, fresh_sw10)
    validate_distinct_out_dir(init_dir, fresh_sw13)

    # Linear ramp p_ss: 0.0 -> 0.35 over 1,507 updates
    assert linear_ss_prob(0, 1507, 0.0, 0.35) == pytest.approx(0.0)
    assert linear_ss_prob(753, 1506, 0.0, 0.35) == pytest.approx(0.175)
    assert linear_ss_prob(1507, 1507, 0.0, 0.35) == pytest.approx(0.35)

    tok = _make_nl_tok()
    vsize = len(tok.vocab) + 128
    cfg = LLMCodecConfig(
        R=5, d_z=16, max_cot_len=64, chunk_strategy="compute_aware", c_expr=12, c_res=4, chunk_local=True, chunk_local_decode=True
    )
    codec = LLMLatentCodec(_TinyGenCausalLM(vsize, hidden_size=32), _TinyGenCausalLM(vsize, hidden_size=32), cfg).eval()
    gen = CodecTargetCoLaR(llm=_TinyGenCausalLM(vsize, hidden_size=32), tokenizer=tok, codec=codec, codec_tokenizer=tok, max_cot_len=64, max_q_len=64)

    with torch.no_grad():
        torch.manual_seed(7)
        out_sw10 = compute_sched_stop_loss(
            gen, questions=["What is 2+3?"], steps_list=["<<2+3=5>>"], answers=["5"], p_ss=0.35, stop_weight=1.0
        )
        torch.manual_seed(7)
        out_sw13 = compute_sched_stop_loss(
            gen, questions=["What is 2+3?"], steps_list=["<<2+3=5>>"], answers=["5"], p_ss=0.35, stop_weight=1.3
        )
        assert float(out_sw10["ce_loss"]) != float(out_sw13["ce_loss"])

    torch.manual_seed(11)
    out_grad = compute_sched_stop_loss(
        gen, questions=["What is 2+3?"], steps_list=["<<2+3=5>>"], answers=["5"], p_ss=0.35, stop_weight=1.3
    )
    assert out_grad["total_loss"].requires_grad
    out_grad["total_loss"].backward()


def test_stage1_peak_dual_resume_roundtrip(tmp_path: Path):
    tok = _make_nl_tok()
    vsize = len(tok.vocab) + 128
    cfg = PeakDualCodecConfig(d_z=16, max_cot_len=64, k_pool_queries=6, r_min=2, r_commit_max=6, r_setup_max=20, r_max=20)
    codec = PeakDualLatentCodec(_TinyGenCausalLM(vsize, hidden_size=32), _TinyGenCausalLM(vsize, hidden_size=32), cfg)
    trainable = {n for n, p in codec.named_parameters() if p.requires_grad}
    opt = torch.optim.AdamW(codec.parameters(), lr=1e-4)
    res_path = tmp_path / "resume_latest.pt"
    assert not should_skip_completed(tmp_path, ("codec_final.pt", "codec_metrics.json", "summary.txt"))
    save_epoch_resume(res_path, codec, trainable, opt, None, epoch=1, update_step=1507, tokens_seen=12345)

    codec2 = PeakDualLatentCodec(_TinyGenCausalLM(vsize, hidden_size=32), _TinyGenCausalLM(vsize, hidden_size=32), cfg)
    opt2 = torch.optim.AdamW(codec2.parameters(), lr=1e-4)
    start_ep, upd, toks, _ = load_epoch_resume(res_path, codec2, opt2, None)
    assert (start_ep, upd, toks) == (2, 1507, 12345)
    for name in trainable:
        assert torch.equal(codec.state_dict()[name], codec2.state_dict()[name])
