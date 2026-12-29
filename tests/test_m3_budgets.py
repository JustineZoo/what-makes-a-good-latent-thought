"""Training counters are distinct from completed optimizer steps and score provenance."""
from pathlib import Path

import pytest
import torch

from scripts import check_m3_budgets as audit


def test_scalars_in_resume_are_independent_of_logged_counter(tmp_path):
    path = tmp_path / "fixture.zip"
    state = {i: {"step": torch.tensor(7.), "exp_avg": torch.zeros(3)} for i in range(2)}
    torch.save(dict(epoch=2, update_step=8, tokens_seen=4096, state_dict={"foo": torch.ones(3)},
                    optimizer={"state": state, "param_groups": []}), path)
    assert audit.inspect_resume(path, None, 2, 8) == dict(adam=7, counters=2, raw_progress=4096)
    with pytest.raises(ValueError, match="short training"):
        audit.inspect_resume(path, None, 2, 9)


@pytest.mark.parametrize("bad", [7.5, 9., 6., float("nan")])
def test_counter_must_be_integral_bounded_and_agree(tmp_path, bad):
    path = tmp_path / "fixture.zip"
    state = {i: {"step": torch.tensor(x), "exp_avg": torch.zeros(3)} for i, x in enumerate([7., bad])}
    torch.save(dict(epoch=2, update_step=8, tokens_seen=9, state_dict={"w": torch.ones(3)},
                    optimizer={"state": state, "param_groups": []}), path)
    with pytest.raises(ValueError, match="Adam step|divergent"):
        audit.inspect_resume(path, None, 2, 8)


def test_partial_progress_needs_explicit_restore():
    d = Path("outputs/x")
    out = "(seed=1) Out: outputs/x | MicroBS=4 Updates=15070 Micro=4 | Eff=256 |\n"
    segment = out + "update 1/15070\n" + "".join(f"update {i}/15070\n" for i in range(50, 1601, 50))
    err = "CANCELLED AT 00:00 DUE TO TIME LIMIT"
    assert audit.check_progress(segment, err, d, 1, 4, 0, 15070) == (1507, 1600)
    resumed = out + "[resume] Restored outputs/x/resume_latest.pt -> continuing at epoch 2 (update_step=1507)\n"
    resumed += "".join(f"update {i}/15070\n" for i in range(1550, 3015, 50))
    resumed += "reached after epoch 2; exiting 0"
    assert audit.check_progress(resumed, "", d, 1, 4, 1507, 15070) == (3014, None)
    for bad in ("update_step=1507", "update 1750", "Eff=256", "(seed=1)"):
        with pytest.raises(ValueError):
            audit.check_progress(resumed.replace(bad, "bad"), "", d, 1, 4, 1507, 15070)


def test_refresh_requires_all_splits_for_the_same_model():
    text = "GSM8K Test Ans Acc : 20.00%\nSVAMP : 11.00%\nGSM-Hard : 1.00%\nMultiArith : 50.00%"
    row = "[colar example] GSM8K=20.00% | OOD=(11.00/1.00/50.00)"
    assert audit.refresh(text, "example", lambda _: (row, "")) == "1109079"
    for bad in (row.replace("11.00", "10.00"), row.replace("example", "other"), row+"\n"+row):
        with pytest.raises(ValueError):
            audit.refresh(text, "example", lambda _: (bad, ""))
    with pytest.raises(ValueError):
        audit.refresh(text.replace("SVAMP", "GSM-Hard"), "example", lambda _: (row, ""))


def test_log_separates_budget_evidence_from_execution_status(monkeypatch):
    from scripts import results_book as book

    section = "\n".join(book.budget_ledger())
    assert "17 of 21" in section and "6 of 21" in section
    assert "[VERIFIED — METADATA ONLY]" in section and "[VERIFIED — CURRENT]" not in section
    text = Path("results_log.md").read_text()
    assert section in text
    with pytest.raises(ValueError, match="unbound claim"):
        book.check_document(text.replace("17 of 21 runs, Adam", "0 of 21 runs, Adam"))
    monkeypatch.setattr(audit, "source", lambda: "changed")
    with pytest.raises(ValueError, match="stale M3 budget"):
        book.budget_ledger()


def test_changed_counter_requires_new_review(tmp_path, monkeypatch):
    from scripts import results_book as book

    record = tmp_path / "changed.json"
    record.write_text(audit.RECORD.read_text().replace('"adam": 15068', '"adam": 15070'))
    monkeypatch.setattr(audit, "RECORD", record)
    with pytest.raises(ValueError, match="needs review"):
        book.budget_ledger()
