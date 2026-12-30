from pathlib import Path

import pytest

from scripts import check_score_recovery as recovery, results_book


def test_only_one_observation_is_replaced():
    rows = [{"solo": 1, "batch": 0}, {"solo": 2/3, "batch": 2/3}]
    assert recovery.recovered_mean(rows, "solo", 1, 1) == 1
    assert recovery.recovered_mean(rows, "batch", 1, 1) == .5
    assert rows[1]["solo"] == 2/3
    with pytest.raises(ValueError):
        recovery.recovered_mean(rows, "batch", -1, 1)


@pytest.mark.parametrize("field,value", [("step", 1), ("is_stop_sep", True), ("eol_tok_id", 3)])
def test_proof_requires_first_separator_at_final_latent(field, value):
    events = [{"step": i, "eol_tok_id": t, "is_stop_sep": i == 1} for i, t in enumerate((4, 3))]
    fr = dict(step_events=events, n_latents=2, fr_chunk_texts=["first", "second"],
              stopped_on_sep=True, stop_step=1, sep_token="###", sep_token_id=3)
    assert recovery.stop_events(fr) == 2
    events[0][field] = value
    with pytest.raises(ValueError):
        recovery.stop_events(fr)


def test_sensitivity_cannot_overwrite_original_scores_or_bypass_review(tmp_path, monkeypatch):
    text = Path("results_log.md").read_text()
    assert "\n".join(results_book.recovery_ledger()) in text
    assert "\n".join(results_book.probe_ledger()) in text
    assert "[BLOCKED] **GSM8K step scoring." in text
    changed = tmp_path / "other.json"
    changed.write_text(recovery.RECORD.read_text().replace('"middle": "4"', '"middle": "3/4"'))
    monkeypatch.setattr(recovery, "RECORD", changed)
    with pytest.raises(ValueError, match="changed score recovery"):
        results_book.recovery_ledger()
