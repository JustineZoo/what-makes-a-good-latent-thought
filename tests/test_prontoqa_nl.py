"""Offline tests for M3 natural-language ProntoQA loader and prompt-only shortcut audit."""
from __future__ import annotations

import json

from dlm.data.prontoqa_nl import audit_prontoqa_nl_shortcuts, load_prontoqa_nl_split, parse_prontoqa_nl_record
from dlm.eval.gsm8k_metrics import score_prediction


def test_prontoqa_nl_parse_load_audit_and_scoring(tmp_path):
    records = [
        {
            "question": "Every gerpus is a terpus. Max is a gerpus. True or false: Max is a terpus.",
            "steps": ["Max is a gerpus. Every gerpus is a terpus."],
            "answer": "True",
        },
        {
            "question": "Every zhorpus is a rempus. Rex is a zhorpus. True or false: Rex is not a rempus.",
            "steps": ["Rex is a zhorpus. Every zhorpus is a rempus."],
            "answer": "False",
        },
        {
            "question": "Every impus is a lorpus. Bob is a impus. True or false: Bob is not a lorpus.",
            "steps": ["Bob is a impus. Every impus is a lorpus."],
            "answer": "True",
        },
        {
            "question": "Every wumpus is a yumpus. Sam is a wumpus. True or false: Sam is a yumpus.",
            "steps": ["Sam is a wumpus. Every wumpus is a yumpus."],
            "answer": "False",
        },
    ]
    p = tmp_path / "prontoqa_test.json"
    p.write_text(json.dumps(records))

    loaded = load_prontoqa_nl_split("test", local_path=str(p))
    assert len(loaded) == 4
    assert loaded[0].answer == "True" and loaded[1].answer == "False"
    assert parse_prontoqa_nl_record({"test_example": {"question": "A is B.", "query": "True or false: A is B.", "chain_of_thought": ["s1", "s2"], "answer": "true"}}).answer == "True"

    audit = audit_prontoqa_nl_shortcuts(loaded)
    assert audit["random_chance_floor"] == 0.5
    assert audit["shortcut_free"] is True

    # Score prediction handles True/False answers and 2-sentence ProntoQA steps cleanly
    ex0_trace = " ".join(loaded[0].steps)
    res0 = score_prediction(f"{ex0_trace}\n#### True", loaded[0].steps, loaded[0].answer)
    assert res0.answer_correct is True and res0.step_exact_acc == 1.0
    assert score_prediction("#### False", loaded[0].steps, loaded[0].answer).answer_correct is False
    assert score_prediction("#### false", loaded[1].steps, loaded[1].answer).answer_correct is True

    # Negated predicate chunking isolates final predicate word cleanly
    from dlm.data.chunking import split_logic_step_conclusion
    assert split_logic_step_conclusion("Max is a numpus. Numpuses are not wooden.") == (
        "Max is a numpus. Numpuses are not ",
        "wooden.",
    )
    assert split_logic_step_conclusion("Max is not wooden.") == ("Max is not ", "wooden.")

    # Biased all-True set flags warning
    biased = [records[0]] * 6
    bp = tmp_path / "biased.json"
    bp.write_text(json.dumps(biased))
    assert audit_prontoqa_nl_shortcuts(load_prontoqa_nl_split("test", str(bp)))["shortcut_free"] is False

    # Predicate-mention shortcut must inspect the queried tail, including bare adjectives
    leaked = [
        parse_prontoqa_nl_record(
            {
                "question": "Every gerpus is wooden. Max is a gerpus. true or false: Max is wooden.",
                "steps": ["Max is a gerpus. Every gerpus is wooden."],
                "answer": "True",
            }
        ),
        parse_prontoqa_nl_record(
            {
                "question": "Every gerpus is a terpus. Max is a gerpus. true or false: Max is cold.",
                "steps": ["Max is a gerpus."],
                "answer": "False",
            }
        ),
    ]
    leaked_audit = audit_prontoqa_nl_shortcuts(leaked)
    assert leaked_audit["predicate_mention_acc"] == 1.0
    assert leaked_audit["shortcut_free"] is False


def test_prontoqa_nl_disjoint_and_tiling_guard(tmp_path):
    import pytest
    from dlm.data.prontoqa_nl import assert_disjoint_splits, check_split_disjointness

    def _rec(i: int, ans: str = "True"):
        return {
            "question": f"Every alpha{i} is a beta{i}. Entity{i} is a alpha{i}. True or false: Entity{i} is a beta{i}.",
            "steps": [f"Entity{i} is a alpha{i}. Every alpha{i} is a beta{i}."],
            "answer": ans,
        }

    clean = {
        "train": [parse_prontoqa_nl_record(_rec(i)) for i in range(20)],
        "valid": [parse_prontoqa_nl_record(_rec(i)) for i in range(20, 25)],
        "test": [parse_prontoqa_nl_record(_rec(i)) for i in range(25, 30)],
    }
    assert check_split_disjointness(clean)["disjoint_ok"] is True
    assert_disjoint_splits(clean)

    # Cross-split overlap must fail
    overlap = {
        "train": clean["train"],
        "valid": clean["valid"],
        "test": [clean["train"][0]] + clean["test"][1:],
    }
    with pytest.raises(ValueError, match="Split leakage"):
        assert_disjoint_splits(overlap)

    # Verbatim tiling of train must fail uniqueness check
    tiled = {
        "train": [clean["train"][i % 5] for i in range(20)],
        "valid": clean["valid"],
        "test": clean["test"],
    }
    with pytest.raises(ValueError, match="Suspicious duplicate rate"):
        assert_disjoint_splits(tiled)

    # CLI audit script must exit non-zero on overlapping splits and 0 on clean disjoint splits
    import subprocess, sys
    def _write_split_dir(d, sp_dict):
        d.mkdir(parents=True, exist_ok=True)
        for name, exs in sp_dict.items():
            (d / f"prontoqa_{name}.json").write_text(
                json.dumps([{"question": e.question, "steps": e.steps, "answer": e.answer} for e in exs])
            )

    clean_bal = {
        "train": [parse_prontoqa_nl_record(_rec(i, "True" if i % 2 == 0 else "False")) for i in range(20)],
        "valid": [parse_prontoqa_nl_record(_rec(i, "True" if i % 2 == 0 else "False")) for i in range(20, 24)],
        "test": [parse_prontoqa_nl_record(_rec(i, "True" if i % 2 == 0 else "False")) for i in range(24, 30)],
    }
    cdir = tmp_path / "clean_ds"
    _write_split_dir(cdir, clean_bal)
    r_ok = subprocess.run(
        [sys.executable, "-m", "scripts.audit_prontoqa_shortcut", "--split", "test", "--local-path", str(cdir / "prontoqa_test.json"), "--out", str(tmp_path / "ok.txt")],
        capture_output=True, text=True,
    )
    assert r_ok.returncode == 0, r_ok.stderr + r_ok.stdout

    ldir = tmp_path / "leak_ds"
    _write_split_dir(ldir, overlap)
    r_bad = subprocess.run(
        [sys.executable, "-m", "scripts.audit_prontoqa_shortcut", "--split", "test", "--local-path", str(ldir / "prontoqa_test.json"), "--out", str(tmp_path / "bad.txt")],
        capture_output=True, text=True,
    )
    assert r_bad.returncode != 0
    assert "FAIL" in r_bad.stdout

    # Disjoint but shortcut-biased (all-True) split must also exit non-zero
    sdir = tmp_path / "shortcut_ds"
    biased_disjoint = {
        "train": [parse_prontoqa_nl_record(_rec(i, "True")) for i in range(20)],
        "valid": [parse_prontoqa_nl_record(_rec(i, "True")) for i in range(20, 24)],
        "test": [parse_prontoqa_nl_record(_rec(i, "True")) for i in range(24, 30)],
    }
    _write_split_dir(sdir, biased_disjoint)
    r_sc = subprocess.run(
        [sys.executable, "-m", "scripts.audit_prontoqa_shortcut", "--split", "test", "--local-path", str(sdir / "prontoqa_test.json"), "--out", str(tmp_path / "sc.txt")],
        capture_output=True, text=True,
    )
    assert r_sc.returncode != 0
    assert "FAIL" in r_sc.stdout
