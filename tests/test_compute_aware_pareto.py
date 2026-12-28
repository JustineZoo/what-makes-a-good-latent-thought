"""Offline tests for Rank 4 compute_aware Pareto variants (8/8, 8/3, 16/5) and aggregator."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dlm.data.chunking import build_codec_chunks, compute_aware_chunk_tokens, split_step_expr_result
from dlm.models.codec_colar_gen import CodecTargetCoLaR
from dlm.models.llm_codec import LLMCodecConfig, LLMLatentCodec
from dlm.train.train_colar_codec_gen import evaluate_codec_colar_gen
from scripts.diagnose_route_b_12_4 import build_compute_aware_chunks_with_meta
from scripts.eval_compute_aware_pareto import extract_pareto_row, format_pareto_summary, main as pareto_main
from tests.test_codec_colar_gen import _DummyTok, _TinyCausalLM


class _EvalDummyTok(_DummyTok):
    def batch_decode(self, sequences, skip_special_tokens: bool = True):
        return [self.decode(seq.tolist() if hasattr(seq, "tolist") else seq, skip_special_tokens=skip_special_tokens) for seq in sequences]


def _token_spans_for_steps(steps, tok):
    spans = []
    cur = 0
    for idx, s in enumerate(steps):
        piece = (" " if idx > 0 else "") + s.strip()
        n = len(tok.encode(piece, add_special_tokens=False))
        spans.append((cur, cur + n))
        cur += n
    return spans


def _step_crossing_rate(chunk_spans, step_spans) -> float:
    if not chunk_spans:
        return 0.0
    crossings = 0
    for c_lo, c_hi in chunk_spans:
        owners = {
            s_idx
            for s_idx, (s_lo, s_hi) in enumerate(step_spans)
            if max(c_lo, s_lo) < min(c_hi, s_hi)
        }
        if len(owners) > 1:
            crossings += 1
    return crossings / len(chunk_spans)


def test_compute_aware_default_12_4_matches_locked_baseline():
    tok = _DummyTok(has_pad=False)
    steps = [
        "<<12+34=46>>",
        "<<46*100+250=4850>>",
        "<<4850/2=2425>>",
        "<<2425-15=2410>>",
    ]
    default_chunks = compute_aware_chunk_tokens(steps, tok)
    explicit_chunks = compute_aware_chunk_tokens(steps, tok, c_expr=12, c_res=4, max_cot_len=160)
    shared_chunks = build_codec_chunks(steps, tok, strategy="compute_aware", R=5, c_expr=12, c_res=4, max_cot_len=160)
    assert default_chunks == explicit_chunks == shared_chunks

    # Verify locked 12/4 boundaries: expression <= 12 tokens (including '='), result <= 4 tokens ('val>>').
    assert tok.decode(default_chunks[0]) == "<<12+34="
    assert tok.decode(default_chunks[1]) == "46>>"
    # Step 1 expression " <<46*100+250=" is 14 chars -> split into [12, 2] + result "4850>>" -> [4, 2]
    assert [len(c) for c in default_chunks[2:6]] == [12, 2, 4, 2]
    assert tok.decode(default_chunks[4]) == "4850"
    assert tok.decode(default_chunks[5]) == ">>"


@pytest.mark.parametrize("c_expr,c_res", [(8, 8), (8, 3), (16, 5), (12, 4)])
def test_compute_aware_pareto_variants_zero_crossing_and_result_isolation(c_expr, c_res):
    tok = _DummyTok(has_pad=False)
    steps = [
        "<<12+34=46>>",
        "<<46*100+250=4850>>",
        "<<4850/2=2425>>",
        "<<2425-1000=1425>>",
        "<<1425+5=1430>>",
    ]
    chunks = compute_aware_chunk_tokens(steps, tok, c_expr=c_expr, c_res=c_res, max_cot_len=160)
    metas = build_compute_aware_chunks_with_meta(steps, tok, c_expr=c_expr, c_res=c_res, max_cot_len=160)
    assert [m["token_ids"] for m in metas] == chunks

    # Exact token preservation (no dropped or mutated tokens relative to space-joined steps).
    flat = [tid for ch in chunks for tid in ch]
    assert flat == tok.encode(" ".join(steps), add_special_tokens=False)

    # Zero step-boundary crossing across all variants.
    step_spans = _token_spans_for_steps(steps, tok)
    chunk_spans = [(int(m["start_tok_pos"]), int(m["end_tok_pos"])) for m in metas]
    assert _step_crossing_rate(chunk_spans, step_spans) == 0.0

    # Verify each <<expr=val>> step isolates its result token span ('val>>') into dedicated result chunks <= c_res.
    for step_idx, step in enumerate(steps):
        parts = split_step_expr_result(step)
        assert parts is not None
        expr_part, res_part = parts
        expr_metas = [m for m in metas if m["step_idx"] == step_idx and m["chunk_type"] == "expr"]
        res_metas = [m for m in metas if m["step_idx"] == step_idx and m["chunk_type"] == "res"]
        assert expr_metas and res_metas

        for em in expr_metas:
            assert 1 <= int(em["token_len"]) <= c_expr
        for rm in res_metas:
            assert 1 <= int(rm["token_len"]) <= c_res

        expected_expr_ids = tok.encode((" " if step_idx > 0 else "") + expr_part, add_special_tokens=False)
        expected_res_ids = tok.encode(res_part, add_special_tokens=False)
        assert [tid for m in expr_metas for tid in m["token_ids"]] == expected_expr_ids
        assert [tid for m in res_metas for tid in m["token_ids"]] == expected_res_ids
        assert tok.decode([tid for m in res_metas for tid in m["token_ids"]]).strip() == res_part


@pytest.mark.parametrize("c_expr,c_res", [(8, 8), (8, 3), (16, 5)])
def test_compute_aware_pareto_codec_and_generator_end_to_end(c_expr, c_res):
    torch.manual_seed(0)
    ctok = _EvalDummyTok(has_pad=False)
    tok = _EvalDummyTok(has_pad=True)
    for s in ["Question:", "Let's think step by step:", "(Thinking speed: 5)", "###", "Answer:", "\nSolution:\n"]:
        ctok.encode(s)
        tok.encode(s)

    steps = ["<<12+34=46>>", "<<46*100+250=4850>>"]
    chunks = build_codec_chunks(steps, ctok, strategy="compute_aware", R=5, c_expr=c_expr, c_res=c_res, max_cot_len=64)

    codec = LLMLatentCodec(
        _TinyCausalLM(vocab_size=256, hidden_size=32),
        _TinyCausalLM(vocab_size=256, hidden_size=32),
        LLMCodecConfig(
            model_name="tiny",
            R=5,
            d_z=16,
            max_cot_len=64,
            chunk_local=True,
            chunk_strategy="compute_aware",
            c_expr=c_expr,
            c_res=c_res,
            chunk_local_decode=True,
        ),
    )
    loss, rec_l, _ = codec.compute_chunk_local_loss(chunks, eos_id=ctok.eos_token_id, pad_id=ctok.pad_token_id)
    assert torch.isfinite(loss) and rec_l > 0
    loss.backward()
    codec.zero_grad(set_to_none=True)
    for p in codec.parameters():
        p.requires_grad_(False)
    codec.eval()

    # Check decoding supports up to max(c_expr, c_res) tokens (notably c_expr=16 > 12).
    z_flat, _, _ = codec.encode_chunk_list(chunks, pad_id=ctok.pad_token_id)
    dec_ids, dec_txt = codec.decode_chunk_ids_and_text(z_flat, ctok)
    assert len(dec_ids) == len(chunks)
    assert isinstance(dec_txt, str)

    gen = CodecTargetCoLaR(
        llm=_TinyCausalLM(vocab_size=256, hidden_size=32),
        tokenizer=tok,
        codec=codec,
        codec_tokenizer=ctok,
        max_cot_len=64,
    )
    out = gen(["Compute?"], [" ".join(steps)], ["4850"], step_lists=[steps])
    assert torch.isfinite(out["total_loss"])
    out["total_loss"].backward()

    # Smoke test evaluation path with eval_teacher_forced=True
    from types import SimpleNamespace

    ex = SimpleNamespace(question="Compute?", steps=steps, answer="4850", prompt="Question: Compute?\nSolution:\n")
    summary = evaluate_codec_colar_gen(gen, [ex], batch_size=1, max_n_latent_forward=4, max_new_tokens=4, eval_teacher_forced=True)
    assert summary["n_evaluated"] == 1
    assert "teacher_forced_trace" in summary


def test_pareto_aggregator_extract_and_format(tmp_path):
    codec_dir = tmp_path / "ca_codec_b8_8_s0"
    gen_dir = tmp_path / "ca_gen_b8_8_s0"
    codec_dir.mkdir()
    gen_dir.mkdir()

    (codec_dir / "codec_metrics.json").write_text(
        json.dumps(
            {
                "dev_ceiling": {"step_exact_accuracy": 1.0},
                "test_ceiling": {"step_exact_accuracy": 0.9985, "mean_gold_latents": 6.45},
            }
        )
    )
    (gen_dir / "metrics_gsm8k.json").write_text(
        json.dumps(
            {
                "answer_accuracy": 0.375,
                "mean_n_latent_forward": 6.52,
                "mean_kv_tokens": 82.1,
                "mean_kv_kb": 2627.2,
                "teacher_forced_trace": {"step_exact_accuracy": 0.88},
                "codec_decoded_trace": {"step_exact_accuracy": 0.45},
                "decodability": {
                    "full_step_decodability": 0.29,
                    "problem_full_step_decodability": 0.15,
                    "valid_step_rate": 0.60,
                },
            }
        )
    )
    (gen_dir / "metrics_ood.json").write_text(
        json.dumps(
            {
                "svamp": {"answer_accuracy": 0.55},
                "gsm_hard": {"answer_accuracy": 0.085},
                "multiarith": {"answer_accuracy": 0.93},
            }
        )
    )
    (gen_dir / "efficiency_bs1.json").write_text(
        json.dumps({"ms_per_sample": 310.5, "mean_kv_kb": 2620.0, "mean_kv_tokens": 81.875, "mean_steps": 6.4})
    )
    (gen_dir / "chunk_role_stop_diag.json").write_text(
        json.dumps(
            {
                "part1_chunk_tf_vs_fr": {
                    "expr": {"overall": {"n": 4200, "tf_tok_acc": 0.52, "fr_prefix_clean_tok_acc": 0.55}},
                    "res": {"overall": {"n": 4200, "tf_tok_acc": 0.94, "fr_prefix_clean_tok_acc": 0.96}},
                },
                "part3_stop_horizon": {
                    "n_problems": 1319,
                    "mean_n_gold_latents": 6.50,
                    "mean_n_pred_latents": 6.52,
                    "exact": {"count": 750, "fraction": 0.5686, "e2e_answer_acc": 0.59},
                    "too_early": {"count": 280, "fraction": 0.2123, "e2e_answer_acc": 0.12},
                    "too_late": {"count": 289, "fraction": 0.2191, "e2e_answer_acc": 0.30},
                    "hit_max_cap_count": 0,
                },
            }
        )
    )

    row = extract_pareto_row("CA 8/8 (s0, sym)", gen_dir, codec_dir)
    assert row["e2e_ans"] == pytest.approx(0.375)
    assert row["recon_ceiling"] == pytest.approx(0.9985)
    assert row["tf_step"] == pytest.approx(0.88)
    assert row["fr_step"] == pytest.approx(0.45)
    assert row["bs1_ms_per_sample"] == pytest.approx(310.5)
    assert row["chunk_roles"]["expr"]["tf_tok_acc"] == pytest.approx(0.52)
    assert row["stop_horizon"]["exact_rate"] == pytest.approx(0.5686)

    txt = format_pareto_summary([row])
    assert "CA 8/8 (s0, sym)" in txt
    assert "37.50%" in txt
    assert "99.85%" in txt
    assert "56.86%" in txt

    out_json = tmp_path / "compute_aware_pareto_s0.json"
    out_txt = tmp_path / "compute_aware_pareto_s0.txt"
    pareto_main(["--outputs-root", str(tmp_path), "--out-json", str(out_json), "--out-txt", str(out_txt)])
    assert out_json.exists() and out_txt.exists()
    payload = json.loads(out_json.read_text())
    assert len(payload["rows"]) == 6  # Quarantined CODI excluded
    assert payload["rows"][0]["e2e_ans"] == pytest.approx(0.375)
    assert "CA 8/8 (s0, sym)" in out_txt.read_text()
