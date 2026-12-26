"""Unit tests for ICML 2027 Wave 1 & Wave 2 implementations (Tracks 1, 2, 3, and 4)."""
from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pytest
import torch

from dlm.data.gsm8k_aug import GSM8KExample
from dlm.data.peak_dual import (
    MODE_COMMIT,
    MODE_SETUP,
    PeakDualChunkStore,
    calibrate_peak_dual_taus,
    segment_by_peak_dual,
    segment_step_peak_dual,
)
from dlm.data.surprisal_chunking import SurprisalChunkStore, compute_atomic_cut_mask, tokenize_steps_with_boundaries
from dlm.models.codec_colar_gen import CodecTargetCoLaR
from dlm.models.entropy_hybrid import (
    EntropyHybridCodec,
    EntropyHybridCodecConfig,
    EntropyHybridGenerator,
    EntropyHybridStore,
    calibrate_entropy_threshold,
    compute_causal_token_entropies,
    decode_hybrid_traces,
    segment_entropy_hybrid,
)
from dlm.models.llm_codec import LLMCodecConfig, LLMLatentCodec
from dlm.models.peak_dual_codec import (
    PeakDualCodecConfig,
    PeakDualCodecTargetCoLaR,
    PeakDualLatentCodec,
)
from dlm.train.train_sched_stop import compute_sched_stop_loss, linear_ss_prob, validate_distinct_out_dir
from scripts.eval_verifier_bon import (
    aggregate_bon_metrics,
    score_rollout_trace,
    select_unweighted_majority,
    select_verifier_filtered_majority,
)
from tests.test_dynamic_surprisal import _TinyCausalLM
from tests.test_tail_surprisal import _SubwordTokenizer


class _TinyGenCausalLM(_TinyCausalLM):
    """Add minimal greedy .generate(inputs_embeds=..., attention_mask=...) for end-to-end rollout tests."""

    @torch.no_grad()
    def generate(self, inputs_embeds, attention_mask, max_new_tokens=4, **kwargs):
        cur_emb = inputs_embeds
        cur_mask = attention_mask
        out_ids = []
        for _ in range(max_new_tokens):
            out = self.forward(inputs_embeds=cur_emb, attention_mask=cur_mask, use_cache=False)
            nxt = out.logits[:, -1, :].argmax(dim=-1)
            out_ids.append(nxt)
            cur_emb = torch.cat([cur_emb, self.emb(nxt).unsqueeze(1)], dim=1)
            cur_mask = torch.cat([cur_mask, torch.ones((cur_mask.shape[0], 1), dtype=cur_mask.dtype)], dim=1)
        return torch.stack(out_ids, dim=1)


def _make_tok() -> _SubwordTokenizer:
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
            "30",
            "100",
            "200",
            "600",
            "140",
            "20",
            "more",
            "goldfish",
            "each",
            "day",
            "1,200",
        ]
    )


# ---------------------------------------------------------------------------
# (a) Track 1: Verifier-Guided Best-of-N Filtering Logic
# ---------------------------------------------------------------------------
def test_verifier_bon_filtering_and_fallback():
    gold_steps = ["<<2+3=5>>", "<<5*4=20>>"]
    gold_ans = "20"

    # Candidate 0 & 1: wrong answer '18', invalid arithmetic (2+3=4) -> filtered out!
    # Candidate 2: right answer '20', 100% ValidStep -> survives verifier filter!
    # Candidate 3: wrong answer '18', invalid arithmetic -> filtered out!
    r0 = score_rollout_trace("Answer:18", "<<2+3=4>> <<4*4=18>>", gold_steps, gold_ans, n_latents=4)
    r1 = score_rollout_trace("Answer:18", "<<2+3=4>> <<4*4=18>>", gold_steps, gold_ans, n_latents=4)
    r2 = score_rollout_trace("Answer:20", "<<2+3=5>> <<5*4=20>>", gold_steps, gold_ans, n_latents=4)
    r3 = score_rollout_trace("Answer:18", "<<2+3=4>> <<4*4=16>>", gold_steps, gold_ans, n_latents=4)

    unw = select_unweighted_majority([r0, r1, r2, r3])
    assert unw["chosen_ans_key"] == "18"
    assert unw["answer_correct"] is False

    ver = select_verifier_filtered_majority([r0, r1, r2, r3])
    assert ver["chosen_ans_key"] == "20"
    assert ver["answer_correct"] is True
    assert ver["used_fallback"] is False
    assert ver["n_all_valid"] == 1
    assert ver["n_pool"] == 1

    # Fallback case: none are 100% valid -> falls back to highest valid_step_frac pool
    f0 = score_rollout_trace("Answer:99", "<<2+3=9>> <<9*4=99>>", gold_steps, gold_ans, n_latents=4)  # 0/2 valid
    f1 = score_rollout_trace("Answer:21", "<<2+3=5>> <<5*4=21>>", gold_steps, gold_ans, n_latents=4)  # 1/2 valid
    ver_fb = select_verifier_filtered_majority([f0, f1])
    assert ver_fb["used_fallback"] is True
    assert ver_fb["n_all_valid"] == 0
    assert ver_fb["chosen_ans_key"] == "21"
    assert ver_fb["n_pool"] == 1

    agg = aggregate_bon_metrics([r0], [[r0, r1, r2, r3]], n_values=(1, 4), has_gold_steps=True)
    assert agg["by_n"]["4"]["unweighted_maj"]["answer_accuracy"] == 0.0
    assert agg["by_n"]["4"]["verifier_filtered_maj"]["answer_accuracy"] == 1.0
    assert agg["by_n"]["4"]["pass_at_n"] == 1.0


# ---------------------------------------------------------------------------
# (b) Track 2: sched_stop Safety Guard, SS Mixing & 2.5x Stop Weight
# ---------------------------------------------------------------------------
def test_sched_stop_safety_guard_and_prefix_mixing(tmp_path: Path):
    locked = tmp_path / "m3_route_b_10ep_s0"
    locked.mkdir()
    fresh = tmp_path / "sched_stop_rb_s0"

    with pytest.raises(AssertionError):
        validate_distinct_out_dir(locked, locked)
    with pytest.raises(AssertionError):
        validate_distinct_out_dir(locked, locked / "nested")
    validate_distinct_out_dir(locked, fresh)

    assert linear_ss_prob(0, 100, 0.0, 0.5) == pytest.approx(0.0)
    assert linear_ss_prob(50, 100, 0.0, 0.5) == pytest.approx(0.25)
    assert linear_ss_prob(100, 100, 0.0, 0.5) == pytest.approx(0.5)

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
    llm = _TinyCausalLM(vsize, hidden_size=32)
    gen = CodecTargetCoLaR(llm=llm, tokenizer=tok, codec=codec, codec_tokenizer=ctok, max_cot_len=64, max_q_len=64)

    torch.manual_seed(0)
    out0 = compute_sched_stop_loss(
        gen,
        questions=["What is 2+3?"],
        steps_list=["<<2+3=5>>"],
        answers=["5"],
        p_ss=0.0,
        stop_weight=2.5,
    )
    assert int(out0["n_replaced"].item()) == 0
    assert out0["total_loss"].requires_grad

    torch.manual_seed(0)
    out1 = compute_sched_stop_loss(
        gen,
        questions=["What is 2+3?"],
        steps_list=["<<2+3=5>>"],
        answers=["5"],
        p_ss=1.0,
        stop_weight=2.5,
    )
    assert int(out1["n_latent_slots"].item()) >= 2
    assert int(out1["n_replaced"].item()) == int(out1["n_latent_slots"].item())
    out1["total_loss"].backward()

    # Verify stop_weight=2.5 alters CE relative to stop_weight=1.0 when term_ce differs from mean CE
    with torch.no_grad():
        torch.manual_seed(1)
        out_w1 = compute_sched_stop_loss(
            gen, questions=["What is 2+3?"], steps_list=["<<2+3=5>>"], answers=["5"], p_ss=0.0, stop_weight=1.0
        )
        torch.manual_seed(1)
        out_w25 = compute_sched_stop_loss(
            gen, questions=["What is 2+3?"], steps_list=["<<2+3=5>>"], answers=["5"], p_ss=0.0, stop_weight=2.5
        )
        assert float(out_w25["ce_loss"]) != float(out_w1["ce_loss"])


# ---------------------------------------------------------------------------
# (c) Track 3: peak_dual Template-Free Router + Quantized {4, 12} Codec
# ---------------------------------------------------------------------------
def test_peak_dual_atom_isolation_and_modes():
    # Zero << or >> calculator tags in dlm.data.peak_dual; '=' is restricted to the disclosed _CLAUSE_EQ heuristic.
    import dlm.data.peak_dual as pd_mod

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

    tok = _make_tok()
    # Check both Aug and NL with multi-token numbers & trailing stopwords
    nl_ex = GSM8KExample(
        question="Maggie had 50 goldfish and gave 30 away.",
        steps=["She has 50-30 = 20 more goldfish left each day.", "Then 20*2 = 40 total."],
        answer="40",
        prompt="Q: Maggie\n",
        target="",
    )
    c_ids, step_cuts, _, _ = tokenize_steps_with_boundaries(nl_ex.steps, tok, max_cot_len=160, is_nl=True)
    pieces = [tok.decode([t]) for t in c_ids]
    ents_or_nlls = [0.2 if any(ch.isdigit() for ch in p) else 0.1 for p in pieces]
    ents_or_nlls[pieces.index("20")] = 1.5

    vc = compute_atomic_cut_mask(c_ids, token_pieces=pieces)
    spans, modes = segment_by_peak_dual(
        ents_or_nlls,
        pieces,
        tau_tail=0.05,
        tau_setup=25.0,
        r_min=2,
        r_commit_max=4,
        r_setup_max=12,
        step_end_cuts=step_cuts,
        valid_cuts=vc,
    )
    # 1. Step crossing == 0.0
    for a, b in spans:
        assert not any(a < c < b for c in step_cuts), f"Span {(a, b)} crossed step boundary {step_cuts}"
        if a > 0:
            assert a in vc or a in step_cuts, f"Mid-atom cut at {a} ({pieces[a-1]}|{pieces[a]})"
    # 2. Mode assignment matches quantized {4, 12} capacities
    for (a, b), m in zip(spans, modes):
        if m == MODE_COMMIT:
            assert (b - a) <= 4
        else:
            assert m == MODE_SETUP
            assert (b - a) <= 12

    # Verify quantized {4, 12} codec forward, backward, and mode_head routing
    vsize = len(tok.vocab) + 128
    cfg = PeakDualCodecConfig(d_z=16, max_cot_len=64, r_min=2, r_commit_max=4, r_setup_max=12, r_max=12)
    codec = PeakDualLatentCodec(_TinyCausalLM(vsize, hidden_size=32), _TinyCausalLM(vsize, hidden_size=32), cfg)
    chunks = [c_ids[a:b] for a, b in spans]
    loss, rec, stats = codec.compute_peak_dual_loss(chunks, modes, pad_id=tok.pad_token_id)
    assert loss.requires_grad and rec >= 0.0 and 0.0 <= float(stats["mode_acc"]) <= 1.0
    loss.backward()

    z_std = codec.encode_chunk_list_standardized(chunks, pad_id=tok.pad_token_id)
    dec_chunks, _ = codec.decode_chunk_ids_and_text(codec.unstandardize(z_std), tok)
    assert len(dec_chunks) == len(chunks)
    for ch, m_pred in zip(dec_chunks, codec.predict_modes(codec.unstandardize(z_std)).tolist()):
        assert len(ch) <= (4 if m_pred == MODE_COMMIT else 12)

    # Also test PeakDualCodecTargetCoLaR forward + backward
    rec_nl = {
        "key": SurprisalChunkStore.from_records(
            [{"key": b"0" * 16, "c_ids": c_ids, "nlls": ents_or_nlls, "step_cuts": sorted(step_cuts)}]
        ),
    }
    from dlm.data.surprisal_chunking import make_example_cache_key

    real_key = make_example_cache_key(nl_ex.prompt, nl_ex.steps, is_nl=True)
    base_st = SurprisalChunkStore.from_records(
        [{"key": real_key, "c_ids": c_ids, "nlls": ents_or_nlls, "step_cuts": sorted(step_cuts)}]
    )
    pd_store = PeakDualChunkStore(base_st)
    pd_gen = PeakDualCodecTargetCoLaR(
        llm=_TinyGenCausalLM(vsize, hidden_size=32),
        tokenizer=tok,
        codec=codec,
        codec_tokenizer=tok,
        max_cot_len=64,
        peak_dual_store=pd_store,
    )
    # Force cfg fields for nl_ex test
    codec.cfg.surprisal_tau = 0.05
    codec.cfg.surprisal_tau_setup = 25.0
    codec.cfg.surprisal_is_nl = True
    pd_loss = pd_gen(
        questions=[nl_ex.question],
        steps_list=[" ".join(nl_ex.steps)],
        answers=[nl_ex.answer],
        prompts=[nl_ex.prompt],
        step_lists=[nl_ex.steps],
    )
    pd_loss["total_loss"].backward()


# ---------------------------------------------------------------------------
# (d) Track 4: entropy_hybrid Discrete Fallback, Mask Alignment & Gen Parity
# ---------------------------------------------------------------------------
def test_entropy_hybrid_fallback_mask_and_generation_parity():
    tok = _make_tok()
    ctok = _make_tok()
    vsize = len(tok.vocab) + 128

    # Atomic word/number snapping: multi-token number '200'+'0' must promote whole atomic number if one piece > theta_H
    tok_split = _SubwordTokenizer(["200", "gold", "fish"])
    num_ids = tok_split.encode("2000 goldfish")
    num_pieces = [tok_split.decode([t]) for t in num_ids]
    assert "200" in num_pieces and "0" in num_pieces and "gold" in num_pieces and "fish" in num_pieces
    vc_num = compute_atomic_cut_mask(num_ids, token_pieces=num_pieces)
    ents_num = [0.1] * len(num_ids)
    ents_num[num_pieces.index("200")] = 2.5
    items_num = segment_entropy_hybrid(ents_num, num_ids, theta_h=1.0, r_max=12, step_end_cuts=set(), valid_cuts=vc_num)
    assert [tid for _, toks in items_num for tid in toks] == num_ids
    # Both '200' and '0' must be discrete (never split '2000' into discrete + latent)
    assert items_num[0] == ("discrete", [num_ids[0]])
    assert items_num[1] == ("discrete", [num_ids[1]])
    assert items_num[2] == ("latent", [num_ids[2], num_ids[3], num_ids[4]])

    # Test compute_causal_token_entropies + calibrate_entropy_threshold
    exs = [
        GSM8KExample(question="Q1?", steps=["<<2+3=5>>", "<<5*4=20>>"], answer="20", prompt="Question: Q1?\nSolution:\n", target=""),
        GSM8KExample(question="Q2?", steps=["<<10-4=6>>"], answer="6", prompt="Question: Q2?\nSolution:\n", target=""),
    ]
    base_lm = _TinyCausalLM(vsize, hidden_size=32)
    recs = compute_causal_token_entropies(base_lm, ctok, exs, device=torch.device("cpu"), batch_size=2, max_cot_len=64)
    st = SurprisalChunkStore.from_records(recs)
    entries = [st.get_entry_by_index(i) for i in range(len(st))]
    th, ach_l, _, _ = calibrate_entropy_threshold(entries, ctok, target_mean_latents=2.0, r_max=12)
    assert th >= 0.0 and ach_l >= 0.0

    # Test Stage-1 codec + Stage-2 EntropyHybridGenerator forward, backward, and B>1 vs bs=1 parity
    hyb_store = EntropyHybridStore(st)
    c_cfg = EntropyHybridCodecConfig(d_z=16, max_cot_len=64, r_max=12, theta_h=th)
    codec = EntropyHybridCodec(_TinyCausalLM(vsize, hidden_size=32), _TinyCausalLM(vsize, hidden_size=32), c_cfg)
    lat_chunks = [toks for ex in exs for k, toks in hyb_store.get_hybrid_items(ex.prompt, ex.steps, ctok, th, 12) if k == "latent"]
    if lat_chunks:
        c_loss, _, _ = codec.compute_chunk_local_loss(lat_chunks, pad_id=ctok.pad_token_id)
        c_loss.backward()

    gen = EntropyHybridGenerator(
        llm=_TinyGenCausalLM(vsize, hidden_size=32),
        tokenizer=tok,
        codec=codec,
        codec_tokenizer=ctok,
        hybrid_store=hyb_store,
        max_cot_len=64,
    )
    loss_dict = gen(
        questions=[e.question for e in exs],
        steps_list=[" ".join(e.steps) for e in exs],
        answers=[e.answer for e in exs],
        prompts=[e.prompt for e in exs],
        step_lists=[e.steps for e in exs],
    )
    loss_dict["total_loss"].backward()

    gen.eval()
    with torch.no_grad():
        p_b, nl_b, nd_b, tr_b, kv_b = gen.latent_generate(
            [e.question for e in exs], max_n_latent_forward=8, max_new_tokens=4, return_hybrid_trace=True
        )
        assert p_b.shape[0] == 2
        assert kv_b.shape == (2,)
        decoded_b = decode_hybrid_traces(tr_b, codec, ctok)
        assert len(decoded_b) == 2
        for i, ex in enumerate(exs):
            _, nl_1, nd_1, tr_1, kv_1 = gen.latent_generate(
                [ex.question], max_n_latent_forward=8, max_new_tokens=4, return_hybrid_trace=True
            )
            assert int(nl_b[i, 0]) == int(nl_1[0, 0])
            assert int(nd_b[i, 0]) == int(nd_1[0, 0])
            assert int(kv_b[i]) == int(kv_1[0])
            assert decode_hybrid_traces(tr_1, codec, ctok)[0] == decoded_b[i]


def test_load_frozen_peak_dual_codec_rejects_missing_or_none_gate(tmp_path):
    from dlm.models.peak_dual_codec import load_frozen_peak_dual_codec

    for payload in [{}, {"gate_passed": None}, {"gate_passed": False}]:
        p = tmp_path / "pd_bad.pt"
        torch.save(payload, p)
        with pytest.raises(RuntimeError, match="did not pass reconstruction gate"):
            load_frozen_peak_dual_codec(str(p), torch.device("cpu"), torch.float32)
