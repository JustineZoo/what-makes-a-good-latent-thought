"""Offline unit tests for Phase 2d OOD math loaders and ProsQA shortcut audit."""
import json
from pathlib import Path

from dlm.data.ood_math import load_ood_math_split
from dlm.data.prosqa import audit_prosqa_shortcuts, parse_prosqa_record
from dlm.eval.gsm8k_metrics import score_prediction


def test_ood_math_loaders_and_scoring(tmp_path: Path):
    svamp_f = tmp_path / "svamp.json"
    svamp_f.write_text(json.dumps([{"Body": "Tom has 5 apples.", "Question": "He buys 3 more. How many?", "Answer": 8}]))
    svamp = load_ood_math_split("svamp", local_path=str(svamp_f))
    assert len(svamp) == 1 and svamp[0].answer == "8"
    assert score_prediction("#### 8", svamp[0].steps, svamp[0].answer).answer_correct

    hard_f = tmp_path / "gsm_hard.jsonl"
    hard_f.write_text(
        json.dumps({"input": "Compute 1234 * 2.", "target": 2468.0}) + "\n"
        + json.dumps({"input": "Big float.", "target": 14053029.666666666}) + "\n"
    )
    hard = load_ood_math_split("gsm_hard", local_path=str(hard_f))
    assert len(hard) == 2 and hard[0].answer == "2468"
    assert score_prediction("#### 14053029.666666666", [], hard[1].answer).answer_correct

    ma_f = tmp_path / "multiarith.json"
    ma_f.write_text(json.dumps([{"question": "2 + 2?", "final_ans": "4"}]))
    ma = load_ood_math_split("multiarith", local_path=str(ma_f))
    assert len(ma) == 1 and ma[0].answer == "4"

    sym_f = tmp_path / "gsm_symbolic.jsonl"
    sym_f.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": 0,
                        "instance": 0,
                        "original_id": 473,
                        "question": "Rania bought 3 apples for $2.50 each. How much?",
                        "answer": "Step 1: <<3*2.5=7.5>>\nDraft #### 99\n#### $7.50",
                    }
                ),
                json.dumps({"id": 1, "instance": 0, "original_id": 103, "question": "", "answer": "#### 5"}),
                json.dumps({"id": 2, "instance": 1, "original_id": 103, "question": "Sci notation?", "answer": "#### 2.0107e-06"}),
                json.dumps({"id": 3, "instance": 1, "original_id": 473, "question": "Bare num?", "answer": "1,234.00"}),
            ]
        )
        + "\n"
    )
    sym = load_ood_math_split("GSM-Symbolic", local_path=str(sym_f))
    assert len(sym) == 3
    assert sym[0].answer == "7.5" and sym[0].target == "#### 7.5" and sym[0].steps == []
    assert "<<" not in sym[0].prompt and "####" not in sym[0].prompt
    assert sym[0].prompt == "Question: Rania bought 3 apples for $2.50 each. How much?\nSolution:\n"
    assert score_prediction("#### 7.50", sym[0].steps, sym[0].answer, answer_only=True).answer_correct
    assert sym[1].answer == "0.0000020107"
    assert sym[2].answer == "1234"


def test_prosqa_shortcut_audit():
    records = [
        {
            "question": "Every fumpus is a wumpus. Every wumpus is a numpus. Alex is a fumpus. Is Alex a numpus or a zumpus?",
            "steps": ["Alex is a fumpus.", "Alex is a wumpus.", "Alex is a numpus."],
            "answer": "numpus",
        },
        {
            "question": "Every lorpus is a gorpus. Every gorpus is a torpus. Sam is a lorpus. Is Sam a quxus or a torpus?",
            "steps": ["Sam is a lorpus.", "Sam is a gorpus.", "Sam is a torpus."],
            "answer": "torpus",
        },
    ]
    examples = [parse_prosqa_record(r) for r in records]
    assert all(ex is not None for ex in examples)
    res = audit_prosqa_shortcuts(examples)
    assert res["random_chance_floor"] == 0.5
    assert res["first_candidate_acc"] == 0.5
    assert res["second_candidate_acc"] == 0.5


def test_prosqa_full_sentence_audit_and_logic_chunking():
    from dlm.data.chunking import build_codec_chunks

    class _CharTok:
        def __init__(self):
            self.vocab = {}
        def encode(self, text: str, add_special_tokens: bool = False):
            return [self.vocab.setdefault(c, len(self.vocab) + 1) for c in text]
        def decode(self, ids, skip_special_tokens: bool = True) -> str:
            inv = {v: k for k, v in self.vocab.items()}
            return "".join(inv[i] for i in ids)

    records = [
        {
            "question": "Every gerpus is a terpus. Sally is a gerpus. Is Sally a hilpus or sterpus?",
            "steps": ["Sally is a gerpus.", "Every gerpus is a terpus.", "Every terpus is a sterpus."],
            "answer": "Sally is a sterpus.",
        },
        {
            "question": "Every fumpus is a wumpus. Alex is a fumpus. Is Alex a wumpus or zumpus?",
            "steps": ["Alex is a fumpus.", "Every fumpus is a wumpus."],
            "answer": "Alex is a wumpus.",
        },
    ]
    examples = [parse_prosqa_record(r) for r in records]
    assert all(ex is not None for ex in examples)
    assert examples[0].candidates == ["hilpus", "sterpus"]
    res = audit_prosqa_shortcuts(examples)
    assert res["random_chance_floor"] == 0.5
    assert res["first_candidate_acc"] == 0.5
    assert res["second_candidate_acc"] == 0.5

    tok = _CharTok()
    chunks = build_codec_chunks(examples[0].steps, tok, strategy="compute_aware", R=5, c_expr=12, c_res=4, max_cot_len=160)
    flat = [tid for ch in chunks for tid in ch]
    assert tok.decode(flat) == " ".join(examples[0].steps)
    decoded_chunks = [tok.decode(ch) for ch in chunks]
    assert "Sally is a " in decoded_chunks and "gerp" in decoded_chunks
    r_exact = score_prediction(" ".join(examples[0].steps), examples[0].steps, examples[0].answer)
    r_bad = score_prediction("Sally is a wrong.", examples[0].steps, examples[0].answer)
    assert r_exact.step_exact_acc == 1.0 and r_bad.step_exact_acc < 1.0


def test_prosqa_tie_breaking_and_disjoint_guard():
    import pytest
    from dlm.data.prosqa import assert_disjoint_splits

    recs = [
        {
            "question": "A is b. A is c. Is A a b or c?",
            "steps": ["A is b."],
            "answer": "b",
        },
        {
            "question": "X is y. X is z. Is X a y or z?",
            "steps": ["X is z."],
            "answer": "z",
        },
    ]
    exs = [parse_prosqa_record(r) for r in recs]
    assert audit_prosqa_shortcuts(exs)["premise_frequency_acc"] == 0.5
    assert_disjoint_splits({"train": [exs[0]], "test": [exs[1]]})
    with pytest.raises(ValueError, match="Split leakage"):
        assert_disjoint_splits({"train": [exs[0]], "test": [exs[0]]})


def test_clean_numeric_answer_exact_decimal():
    from dlm.data.ood_math import _clean_numeric_answer

    cases = [
        (0.0016791648, "0.0016791648"),
        (5.3333333333, "5.3333333333"),
        (388.8315555556, "388.8315555556"),
        (2.0107e-06, "0.0000020107"),
        (123456789012345678, "123456789012345678"),
        (-0.0016791648, "-0.0016791648"),
        ("$1,234.50", "1234.5"),
        ("$1,234.00", "1234"),
        (-0.0, "0"),
        ("-0.00", "0"),
        ("NaN", "NaN"),
        ("Infinity", "Infinity"),
        (True, "True"),
        ("2.0107e-06", "0.0000020107"),
    ]
    for raw, expected in cases:
        got = _clean_numeric_answer(raw)
        assert got == expected, f"{raw!r} -> {got!r} != {expected!r}"
        assert "e" not in got.lower() or expected.lower() in ("nan", "infinity", "true")


def test_prosqa_shortcut_cli_exits_nonzero_on_shortcut_fail(tmp_path: Path):
    import subprocess
    import sys

    # All examples have gold == first candidate -> disjoint_ok=True, shortcut_free=False
    def _rec(i: int):
        return {
            "question": f"Every a{i} is b{i}. Entity{i} is a{i}. Is Entity{i} a b{i} or c{i}?",
            "steps": [f"Entity{i} is a{i}.", f"Entity{i} is b{i}."],
            "answer": f"b{i}",
        }

    ds = tmp_path / "prosqa_biased"
    ds.mkdir()
    (ds / "prosqa_train.json").write_text(json.dumps([_rec(i) for i in range(10)]))
    (ds / "prosqa_test.json").write_text(json.dumps([_rec(i) for i in range(10, 20)]))
    r = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.audit_prosqa_shortcut",
            "--split",
            "test",
            "--local-path",
            str(ds / "prosqa_test.json"),
            "--out",
            str(tmp_path / "out.txt"),
        ],
        capture_output=True,
        text=True,
    )
    assert r.returncode != 0
    assert "FAIL" in r.stdout


def test_prosqa_inverted_frequency_and_graph_heuristics():
    # Distractor appears more often as object; gold appears fewer times as object and later / as subject.
    # Position bias is balanced (50% first, 50% second) so only inverted-frequency / graph cues trigger.
    recs = [
        {
            "question": "Every d0 is a x0. Every x0 is a d0. Every g0 is a y0. Alex is a d0. Is Alex a g0 or d0?",
            "steps": ["Alex is a g0."],
            "answer": "g0",
        },
        {
            "question": "Every d1 is a x1. Every x1 is a d1. Every g1 is a y1. Sam is a d1. Is Sam a d1 or g1?",
            "steps": ["Sam is a g1."],
            "answer": "g1",
        },
        # Tie case for min_freq_acc: both candidates absent (0, 0) -> 0.5 tie credit, NOT 0 or 1.
        {
            "question": "Every a2 is a b2. Pat is a a2. Is Pat a u2 or v2?",
            "steps": ["Pat is a u2."],
            "answer": "u2",
        },
        # 3-way tie check (0, 0, 1) -> min_freq picks {c0, c1} with 0.5 each (NOT 1 - freq_acc).
        {
            "question": "Every z3 is a t3. Bob is a t3. Is Bob a m3 or n3?",
            "steps": ["Bob is a m3."],
            "answer": "m3",
            "candidates": ["m3", "n3", "t3"],
        },
    ]
    exs = [parse_prosqa_record(r) for r in recs]
    res = audit_prosqa_shortcuts(exs[:2])
    assert res["first_candidate_acc"] == 0.5
    assert res["second_candidate_acc"] == 0.5
    assert res["premise_frequency_acc"] == 0.0
    assert res["premise_min_frequency_acc"] == 1.0
    assert res["diff_as_obj_min_acc"] == 1.0
    assert res["diff_out_minus_in_max_acc"] == 1.0
    assert res["diff_first_latest_acc"] == 1.0
    assert res["max_prompt_heuristic_acc"] == 1.0
    assert res["shortcut_free"] is False

    # Verify direct symmetric uniform tie-breaking on all-zero and 3-way ties
    res_ties = audit_prosqa_shortcuts(exs[2:])
    assert res_ties["premise_min_frequency_acc"] == 0.5
    assert res_ties["premise_frequency_acc"] == 0.25  # 0.5 on 2-way tie, 0.0 on 3-way where t3 wins


def test_hf_dataset_revision_pinning_defaults_and_override(monkeypatch):
    import sys
    import types

    from dlm.data.gsm8k_aug import _DEFAULT_HF_REVISIONS as GSM_REVS, load_gsm8k_aug_splits, load_gsm8k_nl_splits
    from dlm.data.ood_math import _DEFAULT_HF_REVISIONS as OOD_REVS, load_ood_math_split
    from dlm.data.prosqa import load_prosqa_split

    calls = []

    def _fake_load_dataset(path, *args, **kwargs):
        calls.append((path, kwargs))
        if "split" in kwargs:
            return []
        return {"train": [], "validation": [], "test": []}

    fake_datasets = types.SimpleNamespace(load_dataset=_fake_load_dataset)
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)

    load_gsm8k_aug_splits()
    load_gsm8k_nl_splits()
    load_gsm8k_aug_splits(revision="deadbeef")
    load_ood_math_split("svamp")
    load_ood_math_split("gsm_hard")
    load_ood_math_split("multiarith", revision="cafebabe")
    load_ood_math_split("gsm_symbolic")
    load_prosqa_split("test")
    load_prosqa_split("test", revision="12345678")

    assert calls == [
        ("whynlp/gsm8k-aug", {"revision": GSM_REVS["whynlp/gsm8k-aug"]}),
        ("whynlp/gsm8k-aug-nl", {"revision": GSM_REVS["whynlp/gsm8k-aug-nl"]}),
        ("whynlp/gsm8k-aug", {"revision": "deadbeef"}),
        ("ChilleD/SVAMP", {"split": "test", "revision": OOD_REVS["svamp"]}),
        ("reasoning-machines/gsm-hard", {"split": "train", "revision": OOD_REVS["gsm_hard"]}),
        ("ChilleD/MultiArith", {"split": "test", "revision": "cafebabe"}),
        ("apple/GSM-Symbolic", {"name": "main", "split": "test", "revision": OOD_REVS["gsm_symbolic"]}),
        ("whynlp/prosqa", {"split": "test"}),
        ("whynlp/prosqa", {"split": "test", "revision": "12345678"}),
    ]


def test_gsm_symbolic_malformed_meta_and_optional_loader(tmp_path: Path, monkeypatch):
    import pytest
    from dlm.data.ood_math import load_ood_math_split_with_meta, load_optional_gsm_symbolic

    bad_f = tmp_path / "bad.jsonl"
    bad_f.write_text(json.dumps({"question": "Q?", "answer": "prose without marker"}) + "\n")
    with pytest.raises(ValueError, match="Malformed GSM-Symbolic"):
        load_ood_math_split("gsm_symbolic", local_path=str(bad_f))

    good_f = tmp_path / "good.jsonl"
    good_f.write_text(
        json.dumps({"id": 0, "instance": 0, "original_id": 10, "question": "", "answer": "#### 1"}) + "\n"
        + json.dumps({"id": 1, "instance": 2, "original_id": 20, "question": "What is 1+1?", "answer": "1+1=2\n#### 2"}) + "\n"
    )
    exs, meta = load_ood_math_split_with_meta("gsm_symbolic", local_path=str(good_f))
    assert len(exs) == len(meta) == 1
    assert exs[0].answer == "2"
    assert meta[0]["orig_idx"] == 1 and meta[0]["original_id"] == 20 and meta[0]["instance"] == 2

    monkeypatch.chdir(tmp_path)
    default_dir = tmp_path / "data" / "gsm_symbolic" / "main"
    default_dir.mkdir(parents=True)
    (default_dir / "test.jsonl").write_text(json.dumps({"question": "2+3?", "answer": "#### 5"}) + "\n")
    auto_exs = load_optional_gsm_symbolic()
    assert len(auto_exs) == 1 and auto_exs[0].answer == "5"
    ov_exs = load_optional_gsm_symbolic(local_path=str(good_f))
    assert len(ov_exs) == 1 and ov_exs[0].answer == "2"

