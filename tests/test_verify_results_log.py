"""Unit tests for scripts/verify_results_log.py hardening (Phase 5)."""
from __future__ import annotations

from pathlib import Path

from scripts import verify_results_log as vrl


def test_anon_re_catches_isjakewong_and_deferred_tokens() -> None:
    assert vrl.ANON_RE.search("Credit: isjakewong/what-makes-a-good-latent-thought")
    assert vrl.ANON_RE.search("repo isjakewong/foo")
    assert vrl.ANON_RE.search("job 1157555")
    assert not vrl.ANON_RE.search("clean prose with arXiv:2502.21074v3")


def test_known_traceback_whitelist_includes_1154745(tmp_path: Path) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    for jid in ("1154745", "1154743"):
        (logs / f"job_{jid}.out").write_text("ok\n", encoding="utf-8")
        (logs / f"job_{jid}.err").write_text(
            "Traceback (most recent call last):\nNameError: boom\n", encoding="utf-8"
        )
    (logs / "job_1199999.out").write_text("ok\n", encoding="utf-8")
    (logs / "job_1199999.err").write_text(
        "Traceback (most recent call last):\nRuntimeError: bad\n", encoding="utf-8"
    )
    errs, checked, missing = vrl.check_local_slurm_logs("1154745 1154743 1199999 1188888", tmp_path)
    assert checked == 3
    assert missing == 1
    assert len(errs) == 1
    assert "1199999" in errs[0]


def test_check_shell_lf_endings_flags_crlf(tmp_path: Path) -> None:
    (tmp_path / "good.sbatch").write_bytes(b"#!/bin/bash\necho hi\n")
    (tmp_path / "bad.sbatch").write_bytes(b"#!/bin/bash\r\necho hi\r\n")
    errs = vrl.check_shell_lf_endings(tmp_path)
    assert len(errs) == 1
    assert "bad.sbatch" in errs[0]


def test_check_sacct_states_flags_cancelled_pending_only() -> None:
    active = "\n".join(
        [
            "- **`1157534`** (`probe`, **`PENDING`**): queued",
            "- **`1157535`** (`probe`): **`CANCELLED (superseded)`** — see `1157557`",
            "| Foo | `[PENDING — 1157555 / 1157556]` | — |",
            "| Bar | `s0: 50.75%` (`1153424`); `s1/s2` `[PENDING — 1153444/1153445]` | — |",
            "| Baz | `[PENDING — 1157534]` | — |",
            "| Qux | `[PENDING — unscheduled; excluded from 1156580]` | — |",
            "| Quux | `[PENDING — faithful 1153444; legacy 1144344 quarantined below]` | — |",
        ]
    )
    states = {
        "1157534": "CANCELLED",
        "1157535": "CANCELLED",
        "1157555": "RUNNING",
        "1157556": "PENDING",
        "1153424": "COMPLETED",
        "1153444": "PENDING",
        "1153445": "PENDING",
        "1156580": "COMPLETED",
        "1144344": "COMPLETED",
    }
    errs = vrl.check_sacct_states(active, states)
    assert len(errs) == 2
    assert all("1157534" in e for e in errs)
    assert any("L1:" in e for e in errs)
    assert any("L5:" in e for e in errs)


def test_main_pre_run_warns_on_slurm_absent_and_checks_lf(tmp_path: Path, monkeypatch, capsys) -> None:
    log_p = tmp_path / "results_log.md"
    log_p.write_text(
        "# Results Log\n"
        "### 1. Dummy\n"
        "GSM8K-Aug 1,319 SVAMP 300 MultiArith 180 ProntoQA v2 800 ProsQA 500 Synthetic 2,048\n"
        "V100 FP16 job `1191234`.\n",
        encoding="utf-8",
    )
    (tmp_path / "bad.sbatch").write_bytes(b"#!/bin/bash\r\necho x\r\n")
    monkeypatch.chdir(tmp_path)
    rc = vrl.main(["--log", "results_log.md", "--pre-run"])
    out = capsys.readouterr()
    assert rc == 1
    assert "slurm_absent=1" in out.out
    assert "[slurm-absent]" in out.out
    assert "bad.sbatch" in out.err
