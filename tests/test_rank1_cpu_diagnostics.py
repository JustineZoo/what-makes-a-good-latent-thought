"""Unit tests for scripts/rank1_cpu_diagnostics.py."""
from __future__ import annotations

from scripts.rank1_cpu_diagnostics import (
    classify_oce_row,
    compute_first_and_stable_match,
)


def test_first_and_stable_match_exact() -> None:
    # idx=0, L=4: pred sequence ["2", "4", "3", "4"] vs full="4" -> first=2 (50%), stable=4 (100%)
    rows = [
        {"idx": 0, "k": 1, "pred": "2", "n_latent_pred": 4, "correct": False, "gold_correct": True},
        {"idx": 0, "k": 2, "pred": "4", "n_latent_pred": 4, "correct": True, "gold_correct": True},
        {"idx": 0, "k": 3, "pred": "3", "n_latent_pred": 4, "correct": False, "gold_correct": True},
        {"idx": 0, "k": 4, "pred": "4", "n_latent_pred": 4, "correct": True, "gold_correct": True},
        # idx=1, L=14 truncated at 12 -> must be excluded cleanly
        {"idx": 1, "k": 12, "pred": "9", "n_latent_pred": 14, "correct": False, "gold_correct": False},
    ]
    res = compute_first_and_stable_match(rows, is_math=True)
    assert res["n_total_examples"] == 2
    assert res["n_included"] == 1
    assert res["n_excluded_missing_k_eq_L"] == 1
    all_inc = res["all_included"]
    assert all_inc["first_match_k"]["mean"] == 2.0
    assert all_inc["first_match_pct_of_L"]["mean"] == 50.0
    assert all_inc["stable_match_k"]["mean"] == 4.0
    assert all_inc["stable_match_pct_of_L"]["mean"] == 100.0
    assert all_inc["unstable_after_first_rate"] == 1.0


def test_first_and_stable_match_logic_normalization() -> None:
    rows = [
        {"idx": 0, "k": 1, "pred": "Tom is a kerpus.", "n_latent_pred": 3, "correct": False, "gold_correct": True},
        {"idx": 0, "k": 2, "pred": "  tom is a zhorpus ", "n_latent_pred": 3, "correct": True, "gold_correct": True},
        {"idx": 0, "k": 3, "pred": "Tom is a zhorpus.", "n_latent_pred": 3, "correct": True, "gold_correct": True},
    ]
    res = compute_first_and_stable_match(rows, is_math=False)
    assert res["all_included"]["first_match_k"]["mean"] == 2.0
    assert res["all_included"]["stable_match_k"]["mean"] == 2.0


def test_classify_oce_row_reverted_ybase_and_arith_err() -> None:
    row_yb = {
        "idx": 7,
        "t": 2,
        "chunk_j": 1,
        "v_orig": 8.0,
        "v_cf": 9.0,
        "orig_chunk_txt": "8>>",
        "cf_chunk_txt": "9>>",
        "y_base": 16.0,
        "y_cf": 18.0,
        "ambiguous_with_q_const": False,
        "pos_control": {"n_latent": 4},
        "semantic_edit": {
            "pred": "16",
            "pred_num": 16.0,
            "n_latent": 4,
            "decoded_trace": "<<4+4=9>> <<9*2=16>>",
            "cf_valid_frac": 0.0,
            "cf_downstream_valid_steps": 0,
        },
    }
    d = classify_oce_row(row_yb, cache_row={"decoded_trace": "<<4+4=8>> <<8*2=16>>"})
    assert d["pred_eq_ybase"] is True
    assert d["used_v_cf_in_downstream"] is True
    assert d["n_downstream_invalid_expr"] == 1
    assert d["primary_mechanism"] == "reverted_ybase_arith_cancellation_or_err"
