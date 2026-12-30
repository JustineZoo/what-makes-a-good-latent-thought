from pathlib import Path

import pytest

from scripts import check_provenance as evidence, results_book, verify_current


def test_overlap_retains_original_index_and_detects_conflicting_labels():
    first = [(" x   y", "1,000"), ("A", "3")]
    second = [("a", "4.0"), ("X Y ", "1000.0")]
    assert evidence.compare(first, second) == {"shared": 2, "conflicts": [[1, "3", 0, "4.0"]]}
    assert evidence.inventory(first + second)["unique"] == 2
    with pytest.raises(ValueError, match="ambiguous"):
        evidence.compare(first + first, second)
    with pytest.raises(ValueError, match="invalid gold"):
        evidence.compare(first, [("a", "NaN")])


def test_training_validation_must_precede_the_only_test_summary():
    epochs = [f"[epoch {i}] Validation (n=500): Ans Acc=30.00%" for i in range(1, 11)]
    history = [dict(epoch=i, step=i*1507, val_answer_accuracy=.3) for i in range(1, 11)]
    test = "GSM8K Test Ans Acc  : 28.00%"
    def check(lines):
        return evidence.validation("\n".join(lines), history, logic=False, adapter=False)
    assert check(epochs+[test]) == [3000]*10
    for lines in ([test]+epochs, epochs[1:]+[test], epochs+[test,test], epochs+["selected best",test]):
        with pytest.raises(ValueError):
            check(lines)
    history[1]["val_answer_accuracy"] = .9
    with pytest.raises(ValueError, match="mismatch"):
        check(epochs+[test])


def test_adapter_must_be_saved_before_scoring():
    text = "saved final adapter\nValidation (n=200)\nOfficial Test (n=800)"
    assert evidence.validation(text, None, logic=True, adapter=True) == []
    with pytest.raises(ValueError):
        evidence.validation(text.replace("saved final adapter", "snapshot"), None, logic=True, adapter=True)


def test_validity_is_distinct_from_entailment_and_repetition():
    from dlm.eval.colar_probe import has_trailing_junk
    from dlm.eval.gsm8k_metrics import compute_step_decodability

    gold = ["Polly is not blue."]
    wrong = "Polly is blue."
    score = compute_step_decodability(wrong, gold)
    assert score["valid_pred_steps"] == 1 and score["full_step_matches"] == 0
    assert not has_trailing_junk(wrong, gold)
    assert has_trailing_junk(wrong + " " + wrong, gold)
    assert has_trailing_junk("<<1+2=3>> residue", ["<<1+2=3>>"])


def test_fraction_failure_requires_a_disclosure_until_the_grader_is_revised():
    from dlm.eval.gsm8k_metrics import score_prediction

    steps = ["<<1+3=4>>", "<<3/4=3/4>>", "<<60-45=15>>"]
    result = score_prediction(" ".join(steps) + "\n#### 15", steps, "15")
    assert result.answer_correct
    if result.step_exact_acc < 1:
        text = Path("results_log.md").read_text()
        assert "<<3/4=3/4>>" in text and "### Scoring exclusions" in text
        assert any("fractional" in msg for msg in verify_current.citation_blockers(text))


def test_offline_evidence_pins_and_status(monkeypatch, tmp_path):
    section = "\n".join(results_book.provenance_ledger())
    assert "[VERIFIED — CURRENT]" not in section
    assert "[BLOCKED]" in section
    path = tmp_path / "tampered.json"
    path.write_text(evidence.RECORD.read_text().replace('"2280"', '"2180"'))
    monkeypatch.setattr(evidence, "RECORD", path)
    with pytest.raises(ValueError, match="needs review"):
        results_book.provenance_ledger()
