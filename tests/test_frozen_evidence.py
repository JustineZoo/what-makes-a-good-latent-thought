import json
from pathlib import Path

import pytest

from scripts import frozen_eval as frozen, regrade_records as grade, results_book as book, verify_current as gate


def test_currentness_is_separate_from_arithmetic():
    text = Path("results_log.md").read_text()
    messages = gate.citation_blockers(text)
    assert any("execution evidence" in s for s in messages)
    assert any("unreviewed" in s for s in messages)
    assert not gate.check(text, source_only=True)


def test_regrade_raw_strings_and_require_saved_denominator(tmp_path):
    p = tmp_path / "scores.jsonl"
    r = dict(idx=0, question="x", gold="1850572", pred_text="Answer:185,057,2",
             exact_decimal_match=True, extracted_pred="1850572")
    p.write_text(json.dumps(r))
    record = grade.regrade(p, 1, 1, True, True, 1)
    assert record["flips"] == [0] and record["correct"] == record["parsed"] == 0
    for args in ((1, 1, 0), (1, 0, 1), (2, 1, 1)):
        with pytest.raises(ValueError):
            grade.regrade(p, *args[:2], True, True, args[2])
    for bad in (dict(r, idx=1), dict(r, exact_decimal_match=1), dict(r, gold="NaN")):
        p.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            grade.regrade(p, 1, 1, True, True, 1)


def test_disjoint_frozen_coverage():
    tasks = frozen.TASKS
    assert len({frozen.directory(t) for t in tasks}) == len(tasks)
    checkpoints = [frozen.paths(t, g)[0] for t in tasks for g in frozen.groups(t)]
    assert len(set(checkpoints)) == len(checkpoints) == 30
    for t in tasks:
        assert set(frozen.inputs(t))
        assert not any("codi" in p.lower() for p in frozen.inputs(t))
        for g in frozen.groups(t):
            for p in frozen.paths(t, g):
                assert str(p) in frozen.inputs(t)
            for split in frozen.SPLITS:
                assert f"{g}_{split}.jsonl" in gate.expected_artifacts(t)
    assert len(gate.expected_artifacts(frozen.PROBE)) == 4
    with pytest.raises(ValueError):
        frozen.paths("c1-0", "m2_colar_ca_b12_4")
    with pytest.raises(ValueError):
        frozen.check_order("validation", [("q", "0")])
    with pytest.raises(ValueError):
        frozen.validate_probe(dict(compression_factor=1), 5)


def test_raw_evidence_tamper(monkeypatch):
    rows = grade.reviewed()
    rows.pop(next(iter(rows)))
    monkeypatch.setattr(grade, "build", lambda: rows)
    with pytest.raises(ValueError, match="changed regrade"):
        grade.reviewed(disk=True)


def test_no_unregistered_frozen_job(monkeypatch):
    ids = {t: str(1400000+i) for i, t in enumerate(frozen.TASKS)}
    ids["unified"] = frozen.registration()["unified"]
    monkeypatch.setattr(frozen, "registration", lambda: ids)
    jobs = {t: ("PENDING", str(1300000+i)) for i, t in enumerate(book.CURRENT + book.panel.TASKS)}
    text = book.render(jobs, dict.fromkeys(book.DIAGNOSTICS, "RUNNING"))
    assert book.check_document(text)[0]["m1-0"] == ("PENDING", "1400001")
    with pytest.raises(ValueError):
        book.check_document(text.replace("1400001", "1400999"))
    with pytest.raises(ValueError):
        gate.verify_submission("c1-0", frozen.fingerprint(), "sbatch run_current.sbatch c1-0 bad",
                               Path(frozen.WRAPPER).read_text(), None)


def test_packed_synthetic_masks_and_padding():
    from scripts.check_synthetic import validate
    row = dict(prompts="1"*64, answers="2"*64, predictions="3"*64, n=1,
               correct=1, correct_mask="80", reconstructed=2000, reconstruction_n=2048)
    validate(row)
    for wrong in (dict(correct=0), dict(n=2048), dict(correct_mask="01"), dict(reconstructed=2049)):
        with pytest.raises(ValueError):
            validate(dict(row, **wrong))


def test_semantic_edit_denominators():
    from scripts.check_diagnostics import check_semantic
    rows = [dict(idx=i, t=1, has_unique_y_cf=i == 0,
                 semantic_edit=dict(outcome_class="faithful_e2e", local_operand_uptake=i == 0))
            for i in range(2)]
    report = dict(n_eligible=2, n_unique_y_cf=1, local_uptake_semantic=.5, faithful_e2e_rate=1., oce_rate=0.)
    check_semantic(rows, report)
    for wrong in (dict(n_unique_y_cf=2), dict(faithful_e2e_rate=.5), dict(local_uptake_semantic=1.)):
        with pytest.raises(ValueError):
            check_semantic(rows, dict(report, **wrong))
