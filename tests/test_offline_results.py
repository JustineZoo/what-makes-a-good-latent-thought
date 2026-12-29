"""Offline checks verify the scope of saved evidence without contacting a scheduler."""
from collections import Counter
from pathlib import Path

import pytest

from scripts import check_offline_results as offline, check_probe_padding as probe, results_book as book


def test_no_scheduler_or_execution_promotion(monkeypatch):
    from scripts import verify_results_log
    monkeypatch.setattr(verify_results_log, "query_sacct_states", lambda *_: pytest.fail("unexpected Slurm call"))
    lines = book.offline_ledger()
    assert any("padding sensitivity" in s for s in lines)
    assert not any("[VERIFIED — CURRENT]" in s for s in lines)
    text = Path("results_log.md").read_text()
    with pytest.raises(ValueError):
        book.check_document(text.replace("padding sensitivity", "no padding effect"))
    monkeypatch.setattr(offline, "source", lambda: "f"*64)
    with pytest.raises(ValueError, match="stale offline"):
        book.offline_ledger()


def test_trace_denominators_and_empty_predictions():
    d = dict(n_gold_steps=5, n_pred_steps=0, n_problems=3, valid_step_rate=0, full_step_decodability=.2,
             step_value_decodability=.4, problem_full_step_decodability=0, problem_value_decodability=1/3)
    offline.check_rates(d, 3, 5)
    for bad in (dict(n_gold_steps=6), dict(n_problems=4), dict(valid_step_rate=.2),
                dict(problem_value_decodability=.1), dict(full_step_decodability=.3)):
        with pytest.raises(ValueError):
            offline.check_rates(dict(d, **bad), 3, 5)


def test_samples_check_strict_hard_decimal_and_codi_logic():
    row = dict(raw_pred="Answer:1.0000001", extracted="1.0000001", correct=False, gold="1")
    counts = Counter()
    offline.check_samples(dict(sample_predictions=[row]*5), "gsm_hard", counts)
    with pytest.raises(ValueError, match="correctness"):
        offline.check_samples(dict(sample_predictions=[dict(row, correct=True)]*5), "gsm_hard", counts)
    logic = dict(raw_pred="The answer is: True", extracted="True", correct=True, gold="True")
    offline.check_samples(dict(sample_predictions=[logic]*5), "prontoqa", counts, codi=True)
    with pytest.raises(ValueError, match="extraction"):
        offline.check_samples(dict(sample_predictions=[logic]*5), "prontoqa", counts)
    assert counts == {"CODI samples": 5, "non-CODI samples": 5}


def test_summary_must_have_integral_counts_and_all_errors():
    record = dict(n=4, step_exact_accuracy=.3, answer_accuracy=.5,
                  mean_n_latent_forward=1.25, error_type_counts={"none": 4})
    offline.check_score(record, 4, Counter())
    for bad in (dict(mean_n_latent_forward=1.1), dict(error_type_counts={"none": 3}),
                dict(answer_accuracy=.3), dict(n=8)):
        with pytest.raises(ValueError):
            offline.check_score(dict(record, **bad), 4, Counter())


def test_probe_width_and_order():
    row = dict(length=4, width=4, changed_prefix_tokens=0, solo=.5, padded=.5,
               padded_trimmed=.5, padded_matches_batch=True)
    rows = [dict(row, index=i) for i in range(8)]
    rows[1].update(length=2, padded=1., padded_trimmed=1., changed_prefix_tokens=1)
    trial = dict(rows=rows, checkpoint="a"*64)
    assert probe.summarize(trial)["score_changes"] == [1]
    with pytest.raises(ValueError):
        probe.summarize(dict(trial, rows=rows[::-1]))
    rows[1]["width"] = 2
    with pytest.raises(ValueError):
        probe.summarize(trial)
