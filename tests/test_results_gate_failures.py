"""Negative CLI cases. Require the specific rejection, even if another check fails."""
import subprocess

import pytest

from scripts import verify_results_log as verifier


@pytest.mark.parametrize("line, options, reason", [
    pytest.param('1100001 seed=2', {}, 'ns-seed', id='explicit seed'),
    pytest.param('1100001 recipe=legacy', {}, 'ns-recipe', id='recipe'),
    pytest.param('1100001 lr=4', {}, 'ns-lr', id='lr'),
    pytest.param('1100001 micro_batch_size=32', {}, 'ns-micro_batch_size', id='micro'),
    pytest.param('1100001 dataset=gsm8k', {}, 'ns-dataset', id='dataset'),
    pytest.param('|1100001| seed=2 |', {}, 'ns-seed', id='cross-column'),
    pytest.param('1100001 pending', {}, 'sacct-stale', id='inline'),
    pytest.param('- 1100001 PENDING', {}, 'sacct-stale', id='nonbold'),
    pytest.param('[PENDING — 1100001–03]', {}, 'sacct-stale', id='range'),
    pytest.param('1100001–1100003 pending', {}, 'sacct-stale', id='range inline'),
    pytest.param('1100001 COMPLETED 0:0', {}, 'sacct-certified', id='failed run labeled completed'),
    pytest.param('[CERTIFIED] 1100001', {}, 'sacct-certified', id='certified failed'),
    pytest.param('[PENDING — 1200001]', {}, 'sacct-stale', id='future id'),
    pytest.param('[PENDING — 1100004]', {}, 'sacct-absent', id='missing accounting'),
    pytest.param('[PENDING — 1100005]', {}, 'sacct-stale', id='running marked pending'),
    pytest.param('1100006', {}, 'slurm-absent', id='absent'),
    pytest.param('1100006', {'strict': 1}, 'slurm-absent', id='absent strict'),
    pytest.param('### 1. Demo\n| Method | Metric |\n| --- | --- |\n| X | 99.3% |', {}, 'row-status', id='no metadata'),
    pytest.param('', {'missing': 1}, 'sha256', id='missing pt'),
    pytest.param('', {'tamper': 1}, 'sha256', id='tampered pt'),
    pytest.param('', {'job': '#SBATCH --dependency=afterany:1'}, 'sbatch-afterany', id='afterany'),
    pytest.param('', {'job': '#SBATCH --time=1-00:00:00'}, 'sbatch-max-run', id='day limit'),
    pytest.param('', {'job': '#SBATCH --gres gpu:1'}, 'sbatch-gres', id='space generic'),
    pytest.param('', {'job': '#SBATCH -A unrelated'}, 'sbatch-account', id='wrong account'),
    pytest.param('', {'job': '#SBATCH -p full\r\n'}, 'crlf', id='lf'),
    pytest.param('', {'absjob': 1}, 'sbatch-missing', id='nonexistent launcher'),
])
def test_invalid_evidence(tmp_path, monkeypatch, capsys, line, options, reason):
    monkeypatch.chdir(tmp_path)
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "a1100001.out").write_text(
        "Namespace(seed=1, recipe='faithful', lr=0.01, micro_batch_size=4, dataset='prosqa')"
    )
    (logs / "a1100001.err").touch()
    (tmp_path / "results_log.md").write_text("# Results Log 1319 300 180 800 500 2048\n" + line + "\n")

    def fake(command, **kwargs):
        assert command[0] == "sacct"
        rows = {"1100001": "FAILED", "1100002": "COMPLETED", "1100003": "PENDING",
                "1100005": "RUNNING", "1200001": "COMPLETED"}
        data = "\n".join(f"{key}|{rows[key]}|0:0" for key in command[2].split(",") if key in rows)
        return subprocess.CompletedProcess(command, 0, data, "")

    monkeypatch.setattr(verifier.subprocess, "run", fake)
    args = ["--check-sacct", "--pre-run"]
    if options.get("strict"):
        args.append("--require-local-logs")
    if options.get("missing") or options.get("tamper"):
        (tmp_path / "configs").mkdir()
        (tmp_path / "configs/verified_checkpoints.sha256").write_text("a" * 64 + "  w.pt\n")
        if options.get("tamper"):
            (tmp_path / "w.pt").write_bytes(b"wrong")
    if "job" in options:
        (tmp_path / "x.sbatch").write_text("#!/bin/bash\n" + options["job"] + "\n")
    if "job" in options or options.get("absjob"):
        args.extend(["--sbatch", "x.sbatch"])
    assert verifier.main(args) == 1
    assert f"[{reason}]" in capsys.readouterr().err


def test_running_registration_and_nonzero_completion(monkeypatch):
    def fake(command, **kwargs):
        return subprocess.CompletedProcess(command, 0, "1200001|COMPLETED|1:0", "")

    monkeypatch.setattr(verifier.subprocess, "run", fake)
    states = verifier.query_sacct_states(["1200001"])
    assert verifier.check_sacct_states("[RUNNING — 1200001]", states)
    assert verifier.check_sacct_states("[CERTIFIED] 1200001", states)
    assert not verifier.check_sacct_states("[RUNNING — 1200001]", {"1200001": "RUNNING"})


def test_jsonl_and_json_are_distinct_evidence(tmp_path):
    directory = tmp_path / "outputs"
    directory.mkdir()
    lines = directory / "preds.jsonl"
    lines.write_text("{}\n")
    ref = "Predictions in `outputs/preds.jsonl`."
    assert verifier.check_output_paths(ref, tmp_path, require_local=True) == ([], [])
    lines.rename(directory / "preds.json")
    errors, _ = verifier.check_output_paths(ref, tmp_path, require_local=True)
    assert len(errors) == 1 and "preds.jsonl" in errors[0]
