"""Targeted CPU unit tests for standalone V100 audit helpers."""
from __future__ import annotations

import json
import math
from pathlib import Path

from scripts import run_semantic_edit_v100 as rse
from scripts import eval_gsm_symbolic_v100 as egs
from scripts import inspect_prontoqa_v2_traces as ipq
from scripts import eval_colar_parity_v100 as ecp
from dlm.data.gsm8k_aug import format_prompt


def test_audit_semantic_records_counts_and_nan_detection():
    rows = [
        {
            "idx": 1,
            "t": 2,
            "chunk_j": 1,
            "has_unique_y_cf": True,
            "v_orig": 10.0,
            "v_cf": 20.0,
            "y_base": 5.0,
            "y_cf": 15.0,
            "orig_chunk_txt": "10>>",
            "cf_chunk_txt": "20>>",
            "roundtrip_orig_ok": True,
            "roundtrip_cf_ok": True,
            "roundtrip_cf_decoded": "20>>",
            "pos_control": {"pred": "5", "pred_num": 5.0, "outcome_class": "bypass", "local_operand_uptake": False, "cf_downstream_valid_steps": 1},
            "semantic_edit": {"pred": "15", "pred_num": 15.0, "outcome_class": "faithful_e2e", "local_operand_uptake": True, "cf_downstream_valid_steps": 1, "n_latent": 4, "decoded_trace": "<<5+5=20>> <<20-5=15>>"},
            "zero": {"pred": "0", "pred_num": 0.0, "outcome_class": "collapse", "local_operand_uptake": False, "cf_downstream_valid_steps": 0},
            "mean_step": {"pred": "1", "pred_num": 1.0, "outcome_class": "other_drift", "local_operand_uptake": False, "cf_downstream_valid_steps": 1},
        },
        {
            "idx": 2,
            "t": 2,
            "chunk_j": 1,
            "has_unique_y_cf": True,
            "v_orig": 9.0,
            "v_cf": 10.0,
            "y_base": 2.0,
            "y_cf": 1.0,
            "orig_chunk_txt": "9>>",
            "cf_chunk_txt": "10>>",
            "roundtrip_orig_ok": True,
            "roundtrip_cf_ok": True,
            "roundtrip_cf_decoded": " 10>>",
            "pos_control": {"pred": "2", "pred_num": 2.0, "outcome_class": "bypass", "local_operand_uptake": False, "cf_downstream_valid_steps": 1},
            "semantic_edit": {"pred": "2", "pred_num": 2.0, "outcome_class": "operand_copied_error", "local_operand_uptake": True, "cf_downstream_valid_steps": 1, "n_latent": 4, "decoded_trace": "<<4+5=10>> <<10-8=2>>"},
            "zero": {"pred": None, "pred_num": None, "outcome_class": "collapse", "local_operand_uptake": False, "cf_downstream_valid_steps": 0},
            "mean_step": {"pred": "nan", "pred_num": float("nan"), "outcome_class": "other_drift", "local_operand_uptake": False, "cf_downstream_valid_steps": 0},
        },
        {
            "idx": 3,
            "t": 2,
            "chunk_j": 1,
            "has_unique_y_cf": False,
            "v_orig": 3.0,
            "v_cf": 4.0,
            "y_base": 7.0,
            "y_cf": None,
            "orig_chunk_txt": "3>>",
            "cf_chunk_txt": "4>>",
            "roundtrip_orig_ok": True,
            "roundtrip_cf_ok": True,
            "roundtrip_cf_decoded": "4>>",
            "pos_control": {"pred": "7", "pred_num": 7.0, "outcome_class": "no_unique_y_cf_noncollapse", "local_operand_uptake": False, "cf_downstream_valid_steps": 1},
            "semantic_edit": {"pred": "8", "pred_num": 8.0, "outcome_class": "no_unique_y_cf_noncollapse", "local_operand_uptake": True, "cf_downstream_valid_steps": 1, "n_latent": 4, "decoded_trace": ""},
            "zero": {"pred": None, "pred_num": None, "outcome_class": "no_unique_y_cf_collapse", "local_operand_uptake": False, "cf_downstream_valid_steps": 0},
            "mean_step": {"pred": None, "pred_num": None, "outcome_class": "no_unique_y_cf_collapse", "local_operand_uptake": False, "cf_downstream_valid_steps": 0},
        },
    ]
    res = rse.audit_semantic_records(rows)
    assert res["n_eligible_all"] == 3
    assert res["n_unique_y_cf"] == 2
    assert res["roundtrip_cf_num_ok"] == 3
    assert res["roundtrip_cf_exact_str_ok"] == 2
    assert res["roundtrip_cf_strip_str_ok"] == 3
    assert res["semantic_oce_count"] == 1
    assert res["semantic_oce_pred_eq_ybase_count"] == 1
    assert res["semantic_oce_pred_eq_ybase_idxs"] == [2]
    assert math.isclose(res["semantic_faithful_rate"], 0.5)
    assert math.isclose(res["local_operand_uptake_all_eligible"]["semantic_edit"], 1.0)
    assert len(res["nonfinite_hits"]) == 1
    assert res["nonfinite_hits"][0]["field"] == "mean_step.pred_num"


def test_mean_std_ddof1():
    out = rse._mean_std([0.70, 0.72, 0.74])
    assert out["n"] == 3
    assert math.isclose(out["mean"], 0.72, abs_tol=1e-12)
    assert math.isclose(out["std_ddof1"], 0.02, abs_tol=1e-12)


def test_gsm_symbolic_prompt_and_extractor_parity(tmp_path: Path):
    sample = {
        "id": 0,
        "instance": 0,
        "original_id": 473,
        "question": "  Rania bought 3 apples for $2.50 each. How much did she pay?  ",
        "answer": "Step 1: <<3*2.5=7.5>>\n#### $7.50",
        "canary": "test-canary",
    }
    p = tmp_path / "test.jsonl"
    p.write_text(json.dumps(sample) + "\n")
    exs, meta = egs.load_gsm_symbolic_examples(p)
    assert len(exs) == 1
    assert exs[0].prompt == format_prompt(sample["question"])
    assert exs[0].prompt == "Question: Rania bought 3 apples for $2.50 each. How much did she pay?\nSolution:\n"
    assert "<<" not in exs[0].prompt and "####" not in exs[0].prompt
    assert exs[0].answer == "7.5"
    assert meta[0]["original_id"] == 473
    assert egs.decimal_exact_match("7.50", "7.5") is True
    assert egs.decimal_exact_match("$1,234.00", "1234") is True
    assert egs.decimal_exact_match("12345678901234567891", "12345678901234567890") is False


def test_gsm_symbolic_extract_last_hash_and_subset_stratified():
    assert egs.extract_gsm_symbolic_gold("Draft #### 99\nFinal #### $1,234.50") == "1234.5"
    meta = [
        {"orig_idx": tid * 5 + inst, "original_id": tid, "instance": inst}
        for tid in range(10)
        for inst in range(5)
    ]
    idx1 = egs.select_stratified_subset(meta, subset_n=20, seed=0)
    idx2 = egs.select_stratified_subset(meta, subset_n=20, seed=0)
    assert idx1 == idx2
    assert len(idx1) == 20
    assert idx1 == sorted(idx1)
    by_t = {}
    for i in idx1:
        tid = meta[i]["original_id"]
        by_t[tid] = by_t.get(tid, 0) + 1
    assert all(v == 2 for v in by_t.values())


def test_route_b_decoded_trace_scoring():
    ok = egs.score_decoded_route_b_trace("<<2+3=5>> <<5*4=20>>")
    assert ok["n_pred_steps"] == 2
    assert ok["n_valid_steps"] == 2
    assert ok["is_all_valid"] is True
    assert ok["malformed_step"] is False
    bad = egs.score_decoded_route_b_trace("nonsense without brackets")
    assert bad["n_pred_steps"] == 0
    assert bad["malformed_step"] is True
    assert bad["is_all_valid"] is False


def test_prontoqa_v2_provenance_and_slot_classifier(tmp_path: Path):
    f = tmp_path / "pq.json"
    f.write_text("[]")
    try:
        ipq.verify_clean_v2_provenance(f, {"prontoqa_test": "data/prontoqa/prontoqa_test.json"})
    except RuntimeError as exc:
        assert "SHA-256 mismatch" in str(exc)
    else:
        raise AssertionError("Expected SHA-256 mismatch")
    assert ipq.classify_logic_chunk_slot("Sam is a shumpus. Every shumpus is a ", 11) == "R12_fact_rule"
    assert ipq.classify_logic_chunk_slot("brimpus.", 2) == "R4_concl"


def test_mcnemar_and_binary_comparison():
    assert math.isclose(ecp.exact_mcnemar_two_sided(0, 0), 1.0)
    assert math.isclose(ecp.exact_mcnemar_two_sided(5, 5), 1.0)
    # P(X=0 or X=6) for Bin(6, 0.5) = 2 / 64 = 0.03125
    assert math.isclose(ecp.exact_mcnemar_two_sided(0, 6), 2.0 / 64.0, abs_tol=1e-12)
    a = [
        {"idx": 0, "correct": True, "raw_pred": "Answer:1", "extracted": "1"},
        {"idx": 1, "correct": False, "raw_pred": "Answer:2", "extracted": "2"},
        {"idx": 2, "correct": True, "raw_pred": "Answer:3", "extracted": "3"},
    ]
    b = [
        {"idx": 0, "correct": True, "raw_pred": "Answer:1", "extracted": "1"},
        {"idx": 1, "correct": True, "raw_pred": "Answer:9", "extracted": "9"},
        {"idx": 2, "correct": True, "raw_pred": "Answer:3", "extracted": "3"},
    ]
    cmp_res = ecp.compare_binary_predictions(a, b)
    assert cmp_res["discordant_a_only_b"] == 0
    assert cmp_res["discordant_b_only_c"] == 1
    assert math.isclose(cmp_res["agreement_pct"], 200.0 / 3.0)
    assert math.isclose(cmp_res["mcnemar_exact_p"], 1.0)


def test_format_verbatim_traces_operand_copied_error_no_nameerror():
    rows = [
        {
            "idx": 2,
            "t": 2,
            "chunk_j": 1,
            "has_unique_y_cf": True,
            "ambiguous_with_q_const": False,
            "v_orig": 9.0,
            "v_cf": 10.0,
            "y_base": 2.0,
            "y_cf": 1.0,
            "orig_chunk_txt": "9>>",
            "cf_chunk_txt": "10>>",
            "roundtrip_orig_ok": True,
            "roundtrip_cf_ok": True,
            "roundtrip_cf_decoded": "10>>",
            "pos_control": {
                "pred": "2",
                "pred_num": 2.0,
                "outcome_class": "bypass",
                "local_operand_uptake": False,
                "cf_downstream_valid_steps": 1,
            },
            "semantic_edit": {
                "pred": "2",
                "pred_num": 2.0,
                "outcome_class": "operand_copied_error",
                "local_operand_uptake": True,
                "cf_downstream_valid_steps": 1,
                "n_latent": 4,
                "decoded_trace": "<<4+5=10>> <<10-8=2>>",
            },
        },
        {
            "idx": 4,
            "t": 2,
            "chunk_j": 1,
            "has_unique_y_cf": True,
            "ambiguous_with_q_const": False,
            "v_orig": 5.0,
            "v_cf": 8.0,
            "y_base": 10.0,
            "y_cf": 16.0,
            "orig_chunk_txt": "5>>",
            "cf_chunk_txt": "8>>",
            "roundtrip_orig_ok": True,
            "roundtrip_cf_ok": True,
            "roundtrip_cf_decoded": "8>>",
            "pos_control": {
                "pred": "10",
                "pred_num": 10.0,
                "outcome_class": "bypass",
                "local_operand_uptake": False,
                "cf_downstream_valid_steps": 1,
            },
            "semantic_edit": {
                "pred": "12",
                "pred_num": 12.0,
                "outcome_class": "operand_copied_error",
                "local_operand_uptake": True,
                "cf_downstream_valid_steps": 1,
                "n_latent": 4,
                "decoded_trace": "<<2*4=8>> <<8+4=12>>",
            },
        },
    ]
    cache_by_idx = {
        2: {"question": "Q2?", "decoded_chunks": ["<<4+5=", "9>>"], "decoded_trace": "<<4+5=9>>"},
        4: {"question": "Q4?", "decoded_chunks": ["<<2*2.5=", "5>>"], "decoded_trace": "<<2*2.5=5>>"},
    }
    txt = rse.format_verbatim_traces("s0", rows, cache_by_idx)
    assert "[operand_copied_error(pred==y_base)] idx=2" in txt
    assert "[operand_copied_error] idx=4" in txt


def test_ensure_batch_encode_plus_shim_for_transformers_v5():
    class _V5Tok:
        def __call__(self, texts, **kwargs):
            return {"texts": texts, "kwargs": kwargs}

    class _V4Tok:
        def batch_encode_plus(self, texts, **kwargs):
            return {"legacy": True}

    v5 = _V5Tok()
    assert ecp.ensure_batch_encode_plus(v5) is True
    assert v5.batch_encode_plus(["hi"], padding_side="left") == {"texts": ["hi"], "kwargs": {"padding_side": "left"}}
    assert ecp.ensure_batch_encode_plus(v5) is False

    v4 = _V4Tok()
    assert ecp.ensure_batch_encode_plus(v4) is False
    assert v4.batch_encode_plus(["hi"]) == {"legacy": True}


