"""The historical record and approval of a new result have independent gates."""
import hashlib
from pathlib import Path

import pytest

from scripts import result_evidence as evidence, results_book as book
from scripts.verify_results_log import check_local_slurm_logs


def test_displayed_tables_are_bound_and_distinct_from_current_claims():
    text = Path("results_log.md").read_text()
    block = evidence.section(text)
    evidence.snapshot(book.review.raw_document(text))
    assert all(f"### {n}." in block for n in (*range(1, 9), *("8" + c for c in "abcdef")))
    assert "m3_route_b_10ep" in block and "m3_nocot_10ep" in block
    assert " [PARTIAL] · [replay]" in block
    assert "1154743 failed" in block and "1109114" in block
    for change in (block.replace("[ARTIFACT]", "[CERTIFIED]", 1),
                   block.replace(" [PARTIAL]", "", 1),
                   block.replace("FAIL · BLOCKED", "PASS", 1),
                   block.replace("85.00%", "100.00%", 1),
                   block.replace("±", "+", 1), block + block, ""):
        with pytest.raises(ValueError):
            book.check_document(text.replace(block, change))


def test_snapshot_cannot_substitute_for_disk(monkeypatch, tmp_path):
    block = evidence.snapshot(book.review.raw_document())
    text = block + evidence.END
    monkeypatch.setattr(evidence, "rebuild", lambda root, sources: block + "bad")
    with pytest.raises(ValueError, match="disagree"):
        evidence.check_disk(text, tmp_path)

    def rebuild(root, sources):
        sources.add("outputs/needed.json")
        return block

    monkeypatch.setattr(evidence, "rebuild", rebuild)
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/metric_sources.sha256").write_text("")
    with pytest.raises(ValueError, match="untracked"):
        evidence.check_disk(text, tmp_path)


def test_snapshot_hash_is_for_the_full_rendered_block():
    assert hashlib.sha256(evidence.snapshot(book.review.raw_document()).encode()).hexdigest() == evidence.DIGEST


@pytest.mark.parametrize("gate", [None, 1, "true", False])
def test_codec_requires_literal_boolean_and_consistent_dev_threshold(gate):
    ceiling = dict(n=5, answer_accuracy=.8, step_exact_accuracy=.95)
    codec = dict(dev_ceiling=ceiling, test_ceiling=ceiling, gate_passed=gate, gate_threshold=.95)
    with pytest.raises(ValueError):
        evidence.codec_values(codec, 5, 5)
    ceiling["step_exact_accuracy"] = .9
    codec["gate_passed"] = False
    assert evidence.codec_values(codec, 5, 5) == [.8, .8, .9, .9]


def test_incomplete_denominators_and_spreads():
    for row in (dict(n=9, answer_accuracy=1), dict(n=10, n_evaluated=9, answer_accuracy=1),
                dict(n=10, answer_accuracy=.85), dict(n=10, answer_accuracy=float("nan"))):
        with pytest.raises(ValueError):
            evidence.answer(row, 10)
    with pytest.raises(ValueError):
        evidence.summary([.25, .5])
    assert evidence.summary([0, .5, 1]) == "50.00 ± 50.00%"
    assert evidence.summary([0, .5, 1], population=True) == "50.00 ± 40.82%"


def test_traceback_in_later_array_element_is_detected(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    for task in (0, 1):
        (logs / f"job_1300000_{task}.out").write_text("run")
        (logs / f"job_1300000_{task}.err").write_text("Traceback (most recent call last):" if task else "")
    errors, checked, missing = check_local_slurm_logs("[ARTIFACT] 1300000", tmp_path)
    assert (checked, missing) == (1, 0)
    assert len(errors) == 1 and "_1.err" in errors[0]


def test_each_markdown_table_has_consistent_width():
    width = None
    for line in Path("results_log.md").read_text().splitlines():
        if not line.startswith("|"):
            width = None
            continue
        width = width or line.count("|")
        assert line.endswith("|") and line.count("|") == width, line
