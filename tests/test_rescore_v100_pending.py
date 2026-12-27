"""CPU unit tests for scripts/rescore_v100_pending.py."""
from __future__ import annotations

import math

from scripts.rescore_v100_pending import (
    DEFAULT_OUT_DIR,
    NOCOT_SPECS,
    SCHED_SPECS,
    parse_args,
    summarize_seed_values,
)


def test_summarize_seed_values_ddof0_and_ddof1():
    res = summarize_seed_values([0.4, 0.5, 0.6])
    assert res["n"] == 3
    assert math.isclose(res["mean"], 0.5, rel_tol=1e-12)
    assert math.isclose(res["std_ddof0"], math.sqrt(0.02 / 3.0), rel_tol=1e-12)
    assert math.isclose(res["std_ddof1"], math.sqrt(0.02 / 2.0), rel_tol=1e-12)
    assert res["values"] == [0.4, 0.5, 0.6]

    empty = summarize_seed_values([])
    assert empty["n"] == 0 and empty["mean"] is None

    single = summarize_seed_values([0.25])
    assert single["n"] == 1 and single["std_ddof0"] == 0.0 and single["std_ddof1"] == 0.0


def test_specs_and_output_isolation():
    assert [s.name for s in NOCOT_SPECS] == ["m3_nocot_10ep_s0", "m3_nocot_10ep_s1", "m3_nocot_10ep_s2"]
    assert [s.name for s in SCHED_SPECS] == [
        "sched_stop_rb_s0",
        "sched_ss035_sw10_rb_s0",
        "sched_ss035_sw13_rb_s0",
    ]
    assert all("POST-PLAN EXTENSION" in s.note for s in SCHED_SPECS)
    assert DEFAULT_OUT_DIR == "outputs/audit_rescores_v100_20261227"
    args = parse_args(["--batch-size", "16", "--only", "nocot_ood"])
    assert args.batch_size == 16
    assert args.only == "nocot_ood"
    assert args.no_skip_existing is False
