"""A scheduled evaluation, successful exit and approved scientific claim are distinct."""
from pathlib import Path

import pytest

from scripts import result_status as status, results_book as book, verify_results_log as gate


def document():
    return Path("results_log.md").read_text()


def test_status_coverage_and_unchanged_snapshot():
    text = document()
    book.check_document(text)
    block = text.split("### Unified probe replay", 1)[1].split("## Active replacements", 1)[0]
    header = True
    for line in block.splitlines():
        if not line.startswith("| "):
            header = True
        elif header:
            assert line.split("|")[2].strip() == status.COLUMN
            header = False
        elif not line.startswith("| ---"):
            assert any(tag in line.split("|")[2] for tag in (
                status.UNSCHEDULED, status.QUEUED, status.RUNNING, status.BLOCKED,
                status.metrics.CURRENT, status.metrics.LINK, status.metrics.DUE))
    assert book.evidence.snapshot(status.raw_document(text))
    assert "seed 0 traces" in block and "GSM-Symbolic" in block


@pytest.mark.parametrize("replace", ["", "[VERIFIED — CURRENT]", "[REPLACEMENT QUEUED] 1234567"])
def test_status_alone_cannot_be_forged(replace):
    text = document()
    for old in (status.UNSCHEDULED, status.BLOCKED, status.QUEUED):
        assert old in text
        with pytest.raises(ValueError):
            book.check_document(text.replace(old, replace))


def test_pending_running_and_completed_are_scoped():
    tasks = ["t0", "t1", "t2"]
    states = {"t0": ("PENDING", "1210001"), "t1": ("RUNNING", "1210002"), "t2": ("COMPLETED", "1210003")}
    value = status.work(states, tasks, "test")
    assert status.QUEUED + " 1210001" in value
    assert status.RUNNING + " 1210002" in value
    assert "completed input 1210003" in value and status.metrics.DUE not in value
    assert status.metrics.DUE in status.work(states, ["t2"], "test")
    assert status.UNSCHEDULED in status.work(states, ["unmapped"], "unknown")
    with pytest.raises(ValueError):
        status.work({"t0": ("FAILED", "1210001")}, ["t0"], "test")


def test_only_replacement_ids_excluded_from_historical_lookup():
    rows = ("| Name | Review status and scope | Producer |\n| --- | --- | --- |\n"
            "| x [ARTIFACT] | [REPLACEMENT QUEUED] 1210001, 1210002<br>[VERIFICATION IN PROGRESS] 1210003 | 1210004 |\n"
            "\n[CERTIFIED] 1210005\n")
    assert {j for _, j in gate._extract_certified_jids(rows)} == {"1210004", "1210005"}
    assert set(gate.expand_jobids(gate._historical_rows(rows, pending_only=True))) == {
        "1210003", "1210004", "1210005"}
    assert set(gate.expand_jobids(rows)) == {str(1210000+i) for i in range(1, 6)}


def test_probe_scores_and_receipt_must_agree(monkeypatch):
    text = document()
    record = status.run.read(status.PROBE_RECORD)
    jid = record["job"]
    with pytest.raises(ValueError):
        book.check_document(text.replace(f"COMPLETED — {jid}", f"RUNNING — {jid}"))
    metric = f"{record['replay']['5'][0]:.2%}"
    assert metric in text
    with pytest.raises(ValueError):
        book.check_document(text.replace(metric, "99.00%", 1))
    monkeypatch.setattr(status, "probe_record", lambda: dict(record, receipt_sha256="0"*64))
    with pytest.raises(ValueError, match="probe comparison"):
        status.check_probe()
