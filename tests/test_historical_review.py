"""No rerun is needed to check arithmetic, but origin and scope still matter."""
import json
from pathlib import Path

import pytest

from scripts import historical_review as h, results_book as book, verify_current as gate


def register():
    return book.read_register(Path("results_log.md").read_text())


def test_saved_calculation_never_promotes_execution_or_a_pilot():
    jobs = register()
    cpu = h.m.approvals(jobs)["cpu"]
    records = h.grade.reviewed()
    groups = h.saved(cpu, records)
    assert sum(len(rows) for _, rows in groups.values()) == 57
    assert sum(len(rows) == 3 for _, rows in groups.values()) == 14
    assert all(not (key.startswith("saved/gsm_hard/m3_") or jid == "1154743")
               for key, (jid, _) in groups.items())
    h.m.require_scope(jobs, "saved/test/m3_cot_10ep")
    for key in ("saved/test/m3_nocot_10ep", "saved/gsm_hard/causal_q_colar_gen_r1",
                "saved/gsm_hard/m3_cot_10ep", "saved/test"):
        with pytest.raises(ValueError):
            h.m.require_scope(jobs, key)
    assert not any(h.m.CURRENT in line for line in h.ledger(groups))
    row = groups["saved/test/m3_cot_10ep"][1][0]
    row["examples"] = "f"*64
    with pytest.raises(ValueError, match="cohort"):
        h.saved(cpu, records)


def test_direct_log_required():
    r = dict(run="model_s0", split="gsm_hard", n=100, saved=10)
    line = "[gsm_hard model_s0] old=5.00% -> new=11.00% | dec=10.00%"
    h.check_line(line, "1156580", r)
    for bad in ("", "[resume-skip] " + line, line + "\n" + line, line.replace("10.00", "11.00")):
        with pytest.raises(ValueError, match="direct score"):
            h.check_line(bad, "1156580", r)


def test_saved_requires_success_and_matching_log_hash(monkeypatch):
    cpu = h.m.approvals(register())["cpu"]
    with pytest.raises(ValueError, match="unsuccessful"):
        h.saved(cpu, {}, states={"1149504": "BAD_EXIT"})
    pins = h.run.read(h.REVIEWS)["logs"]
    monkeypatch.setattr(h.m, "source_pin", lambda paths: "0"*64)
    monkeypatch.setattr(h.m, "cpu_pin", lambda key: cpu[key]["source"])
    with pytest.raises(ValueError, match="changed transcript"):
        h.saved(cpu, {}, states=dict.fromkeys(pins, "COMPLETED"))


def test_derived_controls_require_the_approved_parent_and_raw_counts():
    cpu = h.m.approvals(register())["cpu"]
    assert not h.controls({})
    with pytest.raises(ValueError, match="stale"):
        h.controls({"bbh": {"source": "f"*64}})
    text = Path("results_log.md").read_text()
    for line in h.controls(cpu) + h.ledger(h.saved(cpu, h.grade.reviewed())):
        if line.startswith(("- Depth 8", "| `m3_cot_10ep` | test")):
            with pytest.raises(ValueError):
                book.check_document(text.replace(line, line.replace(" ", "  ", 1)))


def test_old_panel_independent_of_replacement_ids_but_bound_to_launch(tmp_path, monkeypatch):
    jobs = register()
    sha = h.m.panel.fingerprint()
    seeds = [dict(job=str(1500000+i), implementation=sha, receipt_sha256=str(i)*64, correct=1, parsed=2)
             for i in range(3)]
    key = "gsm8k/cot"
    config = tmp_path / "historical.json"
    monkeypatch.setattr(h, "REVIEWS", config)
    def set_review(records):
        config.write_text(json.dumps(dict(logs={}, executions={key: records})))
    set_review(seeds)
    assert key in h.prior_answers(jobs, {})
    assert "outputs/review_archive/1500000/" in book.reviewed_answers(jobs, {}, disk=False)[0]
    assert dict((s.key, status) for s, status in h.m.inventory(jobs))["answer/" + key] == "reviewed"
    with pytest.raises(ValueError, match="duplicate"):
        h.prior_answers(jobs, {key: seeds})
    with pytest.raises(ValueError, match="stale"):
        h.prior_answers(jobs, {}, states={})
    with pytest.raises(FileNotFoundError):
        h.prior_answers(jobs, {}, states={r["job"]: "COMPLETED" for r in seeds})
    for bad in (seeds[:2], [seeds[0]]*3, [dict(seeds[0], implementation="f"*64), *seeds[1:]],
                [dict(seeds[0], job=jobs["gsm8k-0"][1]), *seeds[1:]]):
        set_review(bad)
        with pytest.raises(ValueError):
            h.prior_answers(jobs, {})


def test_archived_launch_cannot_borrow_flags_or_totals(tmp_path, monkeypatch):
    scope = next(s for s in h.m.catalog() if s.key == "answer/gsm8k/cot")
    task = scope.tasks[0]
    job = "1500000"
    sha = h.m.panel.fingerprint()
    monkeypatch.chdir(tmp_path)
    d = h.archive_dir(job)
    d.mkdir(parents=True)
    Path("logs").mkdir()
    receipt = d / f"{task}.json"
    receipt.write_text(json.dumps(dict(gpu="A100")))
    r = dict(job=job, implementation=sha, receipt_sha256=h.run.sha_file(receipt), correct=1, parsed=2)
    banner = f"IMPLEMENTATION {task} {sha} gpu=A100 dtype=BF16 job={job}"
    args = f"Namespace(task={task!r}, batch_size=1, model_name={h.run.MODEL!r})"
    path = Path(f"logs/test_{job}.out")
    path.with_suffix(".err").write_text("")
    path.write_text(banner + "\n" + args)
    submission = f"sbatch {h.m.panel.WRAPPER} {task} {sha}"
    monkeypatch.setattr(gate, "output", lambda *a: submission)
    checked = []
    monkeypatch.setattr(gate, "verify_files", lambda *a: checked.append(a[:4]))
    monkeypatch.setattr(h.m, "measure", lambda s, i, directory: dict(correct=1, parsed=2) if directory == d else {})
    h.check_execution(scope, 0, r)
    assert checked == [(d, task, job, sha)]
    with pytest.raises(ValueError, match="differ"):
        h.check_execution(scope, 0, dict(r, correct=0))
    submission = "sbatch another_script"
    with pytest.raises(ValueError, match="submission"):
        h.check_execution(scope, 0, r)
    path.write_text(banner + "\n" + args.replace("batch_size=1", "batch_size=32"))
    with pytest.raises(ValueError, match="launch"):
        h.check_execution(scope, 0, r)
    receipt.write_text("{}")
    with pytest.raises(ValueError, match="receipt"):
        h.check_execution(scope, 0, r)
