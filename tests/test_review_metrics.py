"""Review decisions bind a measure and cohort, never an entire table or a successful exit."""
import json
from pathlib import Path

import pytest

from scripts import review_metrics as m, results_book as book, result_status as status


def registered():
    return book.read_register(Path("results_log.md").read_text())


def test_coverage():
    scopes = list(m.catalog())
    jobs = registered()
    assert len({s.key for s in scopes}) == len(scopes)
    assert {s.kind for s in scopes} == {"answer", "frozen", "timing", "trace", "probe", "gate", "ceiling", "length", "codi"}
    for s in scopes:
        assert len(s.tasks) in (1, 3)
        assert set(s.tasks) <= jobs.keys()
        assert s.split != "prosqa"
        if s.kind == "answer":
            assert len(set(s.tasks)) == 3
        if s.kind == "trace":
            assert s.family != "route_b"
        if s.family == "codi_v2":
            assert s.split == "gsm8k"
    assert sum(s.kind == "answer" for s in scopes) == 35


def test_proposal_requires_all_seeds_and_never_edits(monkeypatch, capsys):
    jobs = registered()
    scope = next(s for s in m.catalog() if s.key == "answer/gsm8k/route_b")
    assert scope.tasks == ("replay", "gsm8k-1", "gsm8k-2")
    before = m.ANSWERS.read_bytes()
    monkeypatch.setattr(m, "candidate", lambda *_: ["example"])
    jobs["replay"] = ("PENDING", jobs["replay"][1])
    with pytest.raises(ValueError):
        m.report(jobs, scope.key)
    for t in scope.tasks:
        jobs[t] = ("COMPLETED", jobs[t][1])
    m.report(jobs, scope.key)
    assert "[proposal only]" in capsys.readouterr().out
    assert m.ANSWERS.read_bytes() == before


def test_status_does_not_transfer_across_metrics_or_tasks():
    jobs = {t: ("COMPLETED", j) for t, (_, j) in registered().items()}
    decisions = {"answers": {"gsm8k/cot": []}}
    status_for = lambda ds: status.row_status(jobs, "", ["Run prefix", "Test answer"],
                                             [f"`{ds}`", "0", "—"], decisions)
    text = status_for("m3_cot_10ep")
    assert m.LINK + " gsm8k answer" in text
    assert f"gsm_hard answer {m.DUE}" in text and f"timing and KV {m.DUE}" in text
    assert "prontoqa" not in text
    assert m.LINK not in status_for("m3_prontoqa_v2_cot_15ep")
    assert m.LINK not in status_for("m3_colar7_10ep")


def test_stale_review_and_single_seed(monkeypatch):
    jobs = registered()
    s = next(s for s in m.catalog() if s.kind == "frozen" and len(s.tasks) == 1)
    task, = s.tasks
    row = dict(job=jobs[task][1], implementation=s.source(0)[0].fingerprint(),
               receipt_sha256="a"*64, correct=10, parsed=11)
    jobs[task] = ("COMPLETED", row["job"])
    m.check_record(s, jobs, [row], False)
    lines = "\n".join(m.ledger({"cpu": {}, "metrics": {s.key: [row]}}))
    assert "PILOT" in lines and m.CURRENT not in lines
    for change in (dict(correct=True), dict(parsed=9), dict(job="1000000"),
                   dict(implementation="b"*64), dict(receipt_sha256=""), dict(parsed=s.n+1)):
        with pytest.raises(ValueError):
            m.check_record(s, jobs, [dict(row, **change)], False)
    monkeypatch.setattr(m, "candidate", lambda *_: [dict(row, correct=9)])
    with pytest.raises(ValueError, match="disk"):
        m.check_record(s, jobs, [row], True)
    jobs[task] = ("RUNNING", row["job"])
    with pytest.raises(ValueError):
        m.check_record(s, jobs, [row], False)


def test_exact_hard_decimal_and_order(tmp_path, monkeypatch):
    path = tmp_path / "preds.jsonl"
    def check(value, flag, q="Q"):
        row = dict(idx=0, question=q, gold="1", raw_pred=value, extracted=value, answer_correct=flag)
        path.write_text(json.dumps(row) + "\n")
        return m.checked_counts(path, "gsm_hard", 1)[:2]
    monkeypatch.setitem(m.grade.ORDER, "gsm_hard", m.grade.pair_digest([("Q", "1")]))
    assert check("1.0000001", False) == (0, 1)
    assert check("1e0", True) == (1, 1)
    with pytest.raises(ValueError, match="regrade"):
        check("1.0000001", True)
    with pytest.raises(ValueError, match="order"):
        check("1", True, "R")


def test_probe_and_trace_denominators():
    dec = dict(n_problems=2, n_gold_steps=4, n_pred_steps=3, full_step_decodability=.25,
               valid_step_rate=2/3, problem_full_step_decodability=.5)
    trace = dict(n=2, step_exact_accuracy=.25)
    panel = dict(decodability=dec, codec_decoded_trace=trace, teacher_forced_trace=trace, ceiling=trace)
    assert m.trace_values(panel, 2)["TF"] == .25
    probe = dict(free_running_decodability=dec, free_running=trace, eos_stop=True,
                 fixed_out_len=192, n_examples=2)
    assert "TF" not in m.trace_values(probe, 2, probe=True)
    with pytest.raises(ValueError):
        m.trace_values(dict(probe, eos_stop=False), 2, probe=True)
    with pytest.raises(ValueError):
        m.trace_values(dict(panel, ceiling=dict(trace, n=1)), 2)
    for edit in (dict(n_problems=1), dict(valid_step_rate=.5), dict(n_pred_steps=-1),
                 dict(full_step_decodability=float("nan"))):
        with pytest.raises(ValueError):
            m.trace_values(dict(panel, decodability=dict(dec, **edit)), 2)


def test_cpu_review_stale_or_unknown(tmp_path, monkeypatch):
    path = tmp_path / "review.json"
    monkeypatch.setattr(m, "REVIEWS", path)
    for record in ({"unknown": {}}, {"bbh": {"source": "0"*64}}, {"data": {"source": m.cpu_pin("data"),
                   "job": m.AUDIT_JOB, "counts": {}}}):
        path.write_text(json.dumps({"cpu": record, "metrics": {}}))
        with pytest.raises(ValueError):
            m.approvals({})


def test_timing_kv_and_duration():
    cfg = dict(num_hidden_layers=16, num_key_value_heads=8, head_dim=64)
    rec = dict(n_samples=200, wall_clock_sec=5., ms_per_sample=25., mean_kv_tokens=50.25, mean_kv_kb=1608.)
    assert m.timing_values(rec, cfg) == dict(ms=25., KV_KiB=1608.)
    for bad in (dict(n_samples=199), dict(wall_clock_sec=5.01), dict(mean_kv_kb=1607.99),
                dict(ms_per_sample=True), dict(mean_kv_tokens=50.251)):
        with pytest.raises(ValueError):
            m.timing_values(dict(rec, **bad), cfg)


def test_scope_is_exact_and_cannot_cite_a_pilot(monkeypatch):
    jobs = registered()
    single = next(s for s in m.catalog() if len(s.tasks) == 1)
    monkeypatch.setattr(m, "inventory", lambda _: [(single, "reviewed")])
    for key in ("cpu/recounts", "cpu", single.key, "answer/gsm8k/cot"):
        with pytest.raises(ValueError):
            m.require_scope(jobs, key)


def test_missing_log_for_cpu_audit(tmp_path):
    from scripts.verify_results_log import check_local_slurm_logs
    (tmp_path / "logs").mkdir()
    (tmp_path / "run_current.sbatch").touch()
    folder = tmp_path / m.AUDIT
    folder.mkdir(parents=True)
    (folder / "audit.out").write_text("audit")
    assert check_local_slurm_logs(m.AUDIT_JOB, tmp_path)[2] == 1
    (folder / "audit.err").write_text("Traceback (most recent call last):")
    assert check_local_slurm_logs(m.AUDIT_JOB, tmp_path)[0]


def test_stale_log_lists_newly_completed_inputs_without_a_proposal(capsys):
    jobs = registered()
    for task in ("replay", "gsm8k-1", "gsm8k-2"):
        jobs[task] = ("PENDING", jobs[task][1])
    states = {j: state for state, j in jobs.values()}
    states[jobs["replay"][1]] = states[jobs["gsm8k-1"][1]] = "COMPLETED"
    m.transitions(jobs, states)
    assert "answer/gsm8k/route_b" not in capsys.readouterr().out
    states[jobs["gsm8k-2"][1]] = "COMPLETED"
    m.transitions(jobs, states)
    out = capsys.readouterr().out
    assert "answer/gsm8k/route_b" in out and "proposal" not in out


def test_reject_source_only_review_and_require_scope(capsys):
    from scripts.verify_results_log import main
    for args in (["--review-queue"], ["--require-scope", "cpu/data"], ["--propose", "answer/gsm8k/cot"]):
        assert main(["--source-only", *args]) == 1
        assert "requires production disk" in capsys.readouterr().err


def test_repeat_is_bound_to_entire_panel(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="incomplete repeat"):
        m.bbh.compare_repeat(tmp_path, tmp_path)
    path = tmp_path / "review.json"
    monkeypatch.setattr(m, "REVIEWS", path)
    path.write_text(json.dumps(dict(cpu=dict(bbh=dict(source=m.cpu_pin("bbh"), repeat="e"*64)), metrics={})))
    with pytest.raises(ValueError, match="BBH repeat"):
        m.approvals({})


@pytest.mark.parametrize("steps,answer", [(["<<2+3=5>>"], "5"), (["A is B.", "B is C."], "True")])
def test_raw_trace_regrade(steps, answer):
    from types import SimpleNamespace
    from dlm.eval.gsm8k_metrics import (compute_step_decodability, score_prediction,
                                        summarize_decodability, summarize_results)
    target = SimpleNamespace(question="Q", answer=answer, steps=steps)
    text = "\n".join(steps) + "\n#### " + answer
    row = dict(idx=0, gold=answer, question="Q", decoded_trace=text)
    metrics = dict(codec_decoded_trace=summarize_results([score_prediction(text, steps, answer)]),
                   decodability=summarize_decodability([compute_step_decodability(text, steps)]))
    m.check_decoded([row], [target], metrics)
    with pytest.raises(ValueError, match="decoded trace"):
        m.check_decoded([dict(row, decoded_trace="")], [target], metrics)
    with pytest.raises(ValueError, match="target"):
        m.check_decoded([dict(row, question="different")], [target], metrics)
