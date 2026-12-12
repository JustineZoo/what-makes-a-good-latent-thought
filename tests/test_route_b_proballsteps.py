import json
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scripts.analyze_route_b_proballsteps import (
    aggregate_records,
    merge_seed_jsons,
    score_example_record,
    summarize_across_seeds,
)


def test_conditional_proballsteps_and_step_index_accuracy(tmp_path: Path):
    # Ex 0: 3 gold steps, ProbAllSteps == True, E2E == True
    r0 = score_example_record(
        idx=0,
        pred_answer_str="Answer:60",
        decoded_trace_str="<<10+20=30>> <<30*2=60>> <<60+0=60>>",
        gold_steps=["<<10+20=30>>", "<<30*2=60>>", "<<60+0=60>>"],
        gold_answer="60",
        tf_trace_str="<<10+20=30>> <<30*2=60>> <<60+0=60>>",
        n_latent_forward=6,
    )
    assert r0["prob_all_steps"] is True
    assert r0["prob_val"] is True
    assert r0["e2e_answer_correct"] is True
    assert r0["fr_step_val_ok"] == [True, True, True]
    assert r0["fr_step_full_ok"] == [True, True, True]

    # Ex 1: 3 gold steps, values match but expr differs -> ProbAllSteps == False, ProbVal == True, E2E == False
    r1 = score_example_record(
        idx=1,
        pred_answer_str="Answer:99",
        decoded_trace_str="<<10+20=30>> <<2*30=60>> <<60+0=60>>",
        gold_steps=["<<10+20=30>>", "<<30*2=60>>", "<<60+0=60>>"],
        gold_answer="60",
        tf_trace_str="<<10+20=30>> <<30*2=60>> <<60+0=60>>",
        n_latent_forward=6,
    )
    assert r1["prob_all_steps"] is False
    assert r1["prob_val"] is True
    assert r1["e2e_answer_correct"] is False
    assert r1["fr_step_val_ok"] == [True, True, True]
    assert r1["fr_step_full_ok"] == [True, False, True]

    # Ex 2: 8 gold steps, step 1 ok, step 2 wrong, steps 3..8 missing -> ProbAllSteps == False, E2E == True
    gold_8 = [f"<<{k}+1={k+1}>>" for k in range(1, 9)]
    r2 = score_example_record(
        idx=2,
        pred_answer_str="Answer:9",
        decoded_trace_str="<<1+1=2>> <<2+2=4>>",
        gold_steps=gold_8,
        gold_answer="9",
        tf_trace_str=" ".join(gold_8),
        n_latent_forward=10,
    )
    assert r2["prob_all_steps"] is False
    assert r2["e2e_answer_correct"] is True
    assert r2["fr_step_val_ok"] == [True, False, False, False, False, False, False, False]
    assert r2["fr_step_present"] == [True, True, False, False, False, False, False, False]

    # Ex 3: 0 gold steps -> ProbAllSteps == False, excluded from j=1..8 denominators
    r3 = score_example_record(
        idx=3,
        pred_answer_str="Answer:5",
        decoded_trace_str="",
        gold_steps=[""],
        gold_answer="5",
        tf_trace_str="",
        n_latent_forward=2,
    )
    assert r3["n_gold_steps"] == 0
    assert r3["prob_all_steps"] is False

    agg = aggregate_records([r0, r1, r2, r3], max_step_idx=8)
    cond = agg["conditioned_on_prob_all_steps"]
    assert cond["true"]["count"] == 1
    assert cond["true"]["e2e_answer_accuracy"] == 1.0
    assert cond["false"]["count"] == 3
    assert cond["false"]["e2e_answer_accuracy"] == 2.0 / 3.0

    by_j = agg["by_step_index"]
    assert len(by_j) == 8
    # j=1: r0, r1, r2 all have step 1 and match -> 3/3 = 1.0
    assert by_j[0]["n_examples_with_step"] == 3
    assert by_j[0]["fr_step_exact_accuracy"] == 1.0
    # j=2: r0, r1 match value; r2 fails value -> 2/3
    assert by_j[1]["n_examples_with_step"] == 3
    assert by_j[1]["fr_step_exact_accuracy"] == 2.0 / 3.0
    assert by_j[1]["fr_step_full_accuracy"] == 1.0 / 3.0
    # j=4..8: only r2 has >= 4 steps -> n=1, 0/1 = 0.0
    for j_idx in range(3, 8):
        assert by_j[j_idx]["n_examples_with_step"] == 1
        assert by_j[j_idx]["fr_step_exact_accuracy"] == 0.0
        assert by_j[j_idx]["tf_step_exact_accuracy"] == 1.0

    # Test merge_seed_jsons + plot generation
    p0 = tmp_path / "s0.json"
    p1 = tmp_path / "s1.json"
    p0.write_text(json.dumps({"run_dirs": ["d0"], "per_seed": {"s0": {"summary": agg, "records": [r0, r1, r2, r3]}}}))
    p1.write_text(json.dumps({"run_dirs": ["d1"], "per_seed": {"s1": {"summary": agg, "records": [r0, r1, r2, r3]}}}))
    out_json = tmp_path / "merged.json"
    out_plot = tmp_path / "plot.png"
    merged = merge_seed_jsons([p0, p1], out_json, out_plot)
    assert out_json.exists()
    assert out_plot.exists() and out_plot.stat().st_size > 1000
    assert merged["cross_seed"]["n_seeds"] == 2
    assert merged["pooled"]["overall"]["n"] == 8
