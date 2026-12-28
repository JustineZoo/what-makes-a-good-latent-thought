from types import SimpleNamespace
from pathlib import Path

import pytest

from scripts import current_runs as run, verify_current as check, replay_panel as panel, results_book as book
from scripts.replay_matched import paired
from dlm.train.train_codi import _resolve_train_defaults, build_argparser


def plan():
    jobs = {t: ("PENDING", str(1200000+i)) for i,t in enumerate(book.CURRENT + panel.TASKS)}
    return book.render(jobs, dict.fromkeys(book.DIAGNOSTICS, "RUNNING"))


def test_queue_identity_and_complete_cohort():
    s = plan()
    assert not check.check(s, source_only=True)
    for bad in [s.replace(run.fingerprint(), "0" * 64), s.replace("probe-2", "probe-1"),
                s.replace("1200001", "1200000"), s + "\n[PENDING]", s + "\n[CERTIFIED]"]:
        assert check.check(bad, source_only=True)


@pytest.mark.parametrize("seed", range(3))
def test_chain(seed):
    last = None
    for n in range(1, 11):
        t = f"epoch{n}-{seed}"
        assert run.predecessor(t) == last
        args = build_argparser().parse_args(run.train_args(t))
        run.validate_final(_resolve_train_defaults(args), seed)
        assert args.one_epoch_slice and args.resume and args.max_run_minutes < run.resources(t)[1] * 60
        assert args.no_grad_ckpt and args.out_dir.endswith(f"v2_s{seed}")
        last = t
    assert run.predecessor(f"probe-{seed}") == last


def test_stale_script_env_or_dependency():
    line = f"sbatch --dependency=afterok:1 {run.WRAPPER} epoch2-0 abc"
    body = Path(run.WRAPPER).read_text()
    check.verify_submission("epoch2-0", "abc", line, body, "1")
    for cmd, raw in [(line.replace("afterok", "afterany"), body), (line, body+"\nexit 1"),
                     (line.replace("abc", "stale"), body), (line.replace("epoch2", "epoch1"), body)]:
        with pytest.raises(ValueError):
            check.verify_submission("epoch2-0", "abc", cmd, raw, "1")


def test_historical_or_changed_resume_rejected(tmp_path):
    (tmp_path / "resume_latest.pt").touch()
    with pytest.raises(FileNotFoundError):
        run.check_dir(tmp_path, "a")
    (tmp_path / "implementation.sha256").write_text("a")
    (tmp_path / "codi_protocol.txt").write_text("v1")
    with pytest.raises(ValueError):
        run.check_dir(tmp_path, "a")
    (tmp_path / "codi_protocol.txt").write_text("v2")
    with pytest.raises(ValueError):
        run.check_dir(tmp_path, "b")


def test_paired_replay():
    x = [SimpleNamespace(question="q", answer="1")]
    a = dict(idx=0, question="q", gold="1", raw_pred="1", answer_correct=True)
    b = dict(a, raw_pred="2", answer_correct=False)
    assert paired(x, [[a], [b]]) == dict(n=1, correct=[1, 0], raw_flips=1, score_flips=1)
    with pytest.raises(ValueError):
        paired(x, [[a], [dict(b, gold="2")]])


def test_metric_tampering(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    p = Path("outputs/test.json")
    p.parent.mkdir()
    p.write_text("{}")
    m = Path("hashes")
    m.write_text(f"{run.sha_file(p)}  {p}\n")
    assert check.check_metric_sources(m, False) == []
    p.write_text("[]")
    assert check.check_metric_sources(m, False)
    p.unlink()
    assert check.check_metric_sources(m, False)


def test_historical_headlines_recompute_means_spreads_and_denominators(monkeypatch):
    import re

    def metrics(path):
        n = 800 if "prontoqa" in str(path) else 500 if "prosqa" in str(path) else 1319
        data = {"answer_accuracy": .5, "n": n}
        if "nocot_id" in str(path):
            return {"runs": [{"run_name": f"m3_nocot_10ep_s{s}", "test": {"metrics": data}} for s in range(3)]}
        if "fixed_regex" in str(path):
            return {"runs": {f"m3_cot_10ep_s{s}": {"test": data} for s in range(3)}}
        return {"test": data} if path.name == "metrics.json" else data

    monkeypatch.setattr(run, "read", metrics)
    s = book.history()
    s = re.sub(r"\d+\.\d+ ± \d+\.\d+%", "50.00 ± 0.00%", s)
    assert not check.check_headlines(s)
    for bad in ["50.01 ± 0.00%", "50.00 ± 0.01%"]:
        assert len(check.check_headlines(s.replace("50.00 ± 0.00%", bad))) == 21
    monkeypatch.setattr(run, "read", lambda p: dict(metrics(p), n=1))
    with pytest.raises(ValueError, match="denominator"):
        check.check_headlines(s)
