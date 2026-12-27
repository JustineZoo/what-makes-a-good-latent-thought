"""CPU unit tests for scripts/diag_v100_unverified_checks.py."""
from __future__ import annotations

import math

from scripts.diag_v100_unverified_checks import (
    DEFAULT_OUT_DIR,
    bucket_bool_pred,
    parse_args,
    summarize_bool_preds,
)


def test_bucket_bool_pred_and_summary():
    assert bucket_bool_pred("The answer is: True") == "True"
    assert bucket_bool_pred("The answer is: False.") == "False"
    assert bucket_bool_pred("Answer: true") == "True"
    assert bucket_bool_pred("#### false") == "False"
    assert bucket_bool_pred("The answer is: maybe").startswith("other:")

    s = summarize_bool_preds(
        ["The answer is: True", "The answer is: False", "The answer is: maybe"],
        ["True", "True", "False"],
    )
    assert s["n"] == 3
    assert s["correct"] == 1
    assert math.isclose(s["accuracy"], 1.0 / 3.0, rel_tol=1e-12)
    assert s["pred_counts"] == {"True": 1, "False": 1, "other": 1}


def test_parse_args_and_out_dir():
    assert DEFAULT_OUT_DIR == "outputs/v100_diag_verify_20261227"
    args = parse_args(["--only", "pq2_teacher", "--batch-size", "8"])
    assert args.only == "pq2_teacher"
    assert args.batch_size == 8
