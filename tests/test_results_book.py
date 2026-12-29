"""Failure cases for replacement mapping, generation bounds and post-run evidence."""
import json
from types import SimpleNamespace

import pytest

from scripts import current_runs as run, replay_panel as panel, results_book as book, verify_current as gate


def plan():
    return {t: ("PENDING", str(1300000+i)) for i,t in enumerate(book.CURRENT + panel.TASKS)}


def document(jobs):
    return book.render(jobs, dict.fromkeys(book.DIAGNOSTICS, "RUNNING"))


@pytest.mark.parametrize("label", ["PARTIAL", "ARTIFACT", "CERTIFIED", "VERIFIED — CURRENT",
                                   "PENDING — 1300001", "UNVERIFIED", "RUNNING — 1300000"])
def test_unreviewed_assertions_anywhere(label):
    text = document(plan())
    for extra in ("| example | 95% |", "<!-- arbitrary -->", "## Legacy CODI\nFalse claim"):
        assert gate.check(text + f"{extra} [{label}]\n", source_only=True)


def test_corruption_and_disappearing_tasks():
    jobs = plan()
    text = document(jobs)
    valid, _ = book.check_document(text)
    assert valid == {**jobs, **{t: ("COMPLETED" if t == "unified" else "PENDING", j)
                                for t, j in book.frozen.registration().items()}}
    for bad in (text.replace("1300000", "1300001", 1), text.replace("PENDING", "RUNNING", 1),
                text.replace("CoT SFT", "Alternate", 1), text.replace("panel/", "current/", 1),
                text.replace(panel.fingerprint(), "f" * 64), text.replace("CODI v2", "CODI v1", 1)):
        assert gate.check(bad, source_only=True)
    staged = document({k: v for k, v in jobs.items() if k in book.CURRENT})
    assert gate.check(staged, source_only=True)
    assert not gate.check(staged, source_only=True, preparing=True)


def test_no_automatic_promotion():
    jobs = {k: ("COMPLETED", j) for k, (_, j) in plan().items()}
    text = document(jobs)
    assert "[VERIFIED — CURRENT] gsm8k" not in text
    assert "No M3 answer" in text
    assert "[REVIEW DUE]" in text
    assert "[COMPLETED — 1300000]" in text
    assert "COMPLETED alone" in text
    assert book.evidence.snapshot(book.review.raw_document()) in book.review.raw_document(text)


def test_cap_and_input_coverage():
    assert panel.latent_limit({}) == panel.latent_limit({"max_n_latent_forward": None}) == 64
    assert panel.latent_limit({"max_n_latent_forward": 160}) == 160
    for bad in (0, -1, "64", True):
        with pytest.raises(ValueError):
            panel.latent_limit({"max_n_latent_forward": bad})
    hashes = panel.input_hashes()
    for t in panel.PANELS:
        assert len(panel.families(t)) == 7
        for f in panel.families(t):
            paths = panel.inputs(t, f)
            assert all(str(p) in hashes for p in paths)
            assert f"s{t[-1]}" in str(paths[0])
            if t.startswith("gsm8k"):
                existing = int(t.endswith("-0") and f in panel.REPLAY)
                assert existing + panel.splits(t, f).count("gsm8k") == 1
            assert all(f"{f}_{ds}.jsonl" in gate.expected_artifacts(t) for ds in panel.splits(t, f))
    assert len(set(map(panel.directory, panel.TASKS))) == len(panel.TASKS)
    with pytest.raises(ValueError):
        panel.inputs("prosqa-1", "cot")


def test_incomplete_panel_or_forged_counts(tmp_path):
    rows = [dict(idx=0, question="q", gold="1", answer_correct=True)]
    metrics = dict(n=1, answer_accuracy=1.0)
    panel.validate_predictions(rows, metrics, [SimpleNamespace(question="q", answer="1")])
    for row in [dict(rows[0], idx=2), dict(rows[0], gold="2"), dict(rows[0], answer_correct=1)]:
        with pytest.raises(ValueError):
            panel.validate_predictions([row], metrics, [SimpleNamespace(question="q", answer="1")])
    for bad in (metrics, dict(n=1319, answer_accuracy=float("nan")), dict(n=1319, answer_accuracy=.5)):
        with pytest.raises(ValueError):
            gate.validate_metric(bad, "gsm8k")
    p = tmp_path / "timing-prontoqa.json"
    sha = "e" * 64
    (tmp_path / "implementation.sha256").write_text(sha)
    p.write_text(json.dumps(dict(task=p.stem, job="1300000", implementation=sha, artifacts={})))
    with pytest.raises(ValueError, match="missing outputs"):
        gate.verify_files(tmp_path, p.stem, "1300000", sha, f"COMPLETE {p.stem} {sha}")


def test_corrupt_intermediate_resume(tmp_path):
    task = "epoch1-0"
    sha = "c" * 64
    (tmp_path / "implementation.sha256").write_text(sha)
    (tmp_path / "codi_protocol.txt").write_text("v2")
    (tmp_path / "epoch1-0.pt").write_bytes(b"wrong")
    (tmp_path / "epoch1-0.json").write_text(json.dumps(dict(
        task=task, implementation=sha, argv=["dlm.train.train_codi", *run.train_args(task)],
        checkpoint="0"*64, job="1300000", artifacts={})))
    with pytest.raises(ValueError, match="changed"):
        gate.verify_files(tmp_path, task, "1300000", sha,
                          f"COMPLETE {task} {sha} protocol=v2 recipe='faithful' dtype=torch.bfloat16")


def test_review_cannot_promote_pending_or_unmatched_seeds():
    jobs = plan()
    ds = "prontoqa"
    approval = {ds + "/cot": [
        dict(job=jobs[f"{ds}-{s}"][1], correct=400, parsed=800,
             implementation=panel.fingerprint(), receipt_sha256="a"*64) for s in range(3)]}
    with pytest.raises(ValueError, match="stale launch"):
        book.reviewed_answers(jobs, approval, disk=False)
    finished = {t: ("COMPLETED", j) for t, (_, j) in jobs.items()}
    assert "50.00 ± 0.00%" in book.reviewed_answers(finished, approval, disk=False)[0]
    approval[ds + "/cot"][0]["parsed"] = 399
    with pytest.raises(ValueError, match="counts"):
        book.reviewed_answers(finished, approval, disk=False)


def test_regrade_math_and_logic(tmp_path):
    path = tmp_path / "raw.jsonl"
    def check(ds, gold, pred, answer):
        path.write_text(json.dumps(dict(idx=0, question="q", gold=gold, raw_pred=pred, answer_correct=answer)))
        return book.rescore(path, ds, 1)
    assert check("prontoqa", "False", "Answer:False", True) == (1, 1)
    assert check("gsm8k", "100", "Answer:1e2", True) == (1, 1)
    with pytest.raises(ValueError, match="inconsistent prediction"):
        check("gsm8k", "100", "Answer:1e3", True)
