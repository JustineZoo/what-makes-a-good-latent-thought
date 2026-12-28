"""Exercise the actual V100 launcher without loading CUDA or starting training."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.fixture
def launch(tmp_path):
    script = Path(__file__).resolve().parents[1] / "run_rank2d_ablation_v100.sbatch"
    activate = tmp_path / ".venvs/dlm/bin/activate"
    activate.parent.mkdir(parents=True)
    activate.touch()
    root = tmp_path / "what-makes-a-good-latent-thought"
    outputs = root / "outputs"
    outputs.mkdir(parents=True)
    out = outputs / "rank2_prontoqa_codi_diag_20261227/retry"
    wrapper = """
    module() { :; }
    python3() {
        if [[ "$1" == "-m" ]]; then printf '%s\\n' "$@"
        else "$PYTHON" "$@"
        fi
    }
    source "$1"
    """

    def run(audit=True, **kwargs):
        (outputs / "prontoqa_shortcut_audit.json").write_text(json.dumps({
            "shortcut_free": audit, "split_disjointness": {"disjoint_ok": True},
        }))
        env = dict(HOME=str(tmp_path), PATH=os.environ["PATH"], PYTHON=sys.executable,
                   TAG="retry", KD_WEIGHT="0.0", LR="8e-4")
        env.update(kwargs)
        return subprocess.run(["bash", "-c", wrapper, "bash", str(script)], env=env,
                              text=True, capture_output=True)

    return run, out


def test_retry_budget_and_resume(launch):
    run, out = launch
    result = run()
    assert result.returncode == 0, result.stderr
    args = result.stdout.splitlines()
    assert "--resume" in args
    for name, value in {"max-run-minutes": "1740", "micro-batch-size": "2",
                        "batch-size": "128", "epochs": "5", "recipe": "faithful",
                        "dataset": "prontoqa", "kd-weight": "0.0", "lr": "8e-4"}.items():
        assert args[args.index("--" + name) + 1] == value
    out.mkdir()
    (out / "best_val.pt").touch()
    assert run().returncode != 0
    (out / "resume_latest.pt").touch()
    assert run(KD_WEIGHT="20.0", LR="1e-4").returncode == 0


def test_retry_fails_closed(launch):
    run, _ = launch
    for result in (run(audit=None), run(MAX_RUN_MIN="0"), run(SLURM_JOB_END_TIME="1")):
        assert result.returncode != 0
        assert "dlm.train.train_codi" not in result.stdout
