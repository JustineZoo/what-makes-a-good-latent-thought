"""Unit tests for scripts/verify_results_log.py hardening (Phase 5 & Phase 6)."""
from __future__ import annotations

import hashlib
from pathlib import Path

from scripts import verify_results_log as vrl


def test_anon_re_catches_isjakewong_and_general_email_tlds() -> None:
    assert vrl.ANON_RE.search("Credit: isjakewong/what-makes-a-good-latent-thought")
    assert vrl.ANON_RE.search("repo isjakewong/foo")
    assert vrl.ANON_RE.search("job 1157555")
    assert vrl.ANON_RE.search("contact user@university.org")
    assert vrl.ANON_RE.search("contact dev@lab.io")
    assert not vrl.ANON_RE.search("clean prose with arXiv:2502.21074v3")


def test_scan_public_repo_anon_scope_and_deferred_allowlist(tmp_path: Path) -> None:
    pub = tmp_path / "pub"
    for d in ("dlm", "reproduce", "configs"):
        (pub / d).mkdir(parents=True)
    (pub / "README.md").write_text(
        "\n".join(
            [
                "> **Credit boundary:** builds on the base repository `isjakewong/what-makes-a-good-latent-thought`.",
                "<!-- TODO(double-blind): Replace (`yingheng/...`) before submission. -->",
                "The [HF repo](https://huggingface.co/yingheng/what-makes-a-good-latent-thought-checkpoints) hosts weights.",
                "  --repo-id yingheng/what-makes-a-good-latent-thought-checkpoints --root checkpoints",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    # Default: flags the 4 deferred lines loudly
    hits_default = vrl.scan_public_repo_anon(pub, allow_deferred=False)
    assert len(hits_default) == 4
    # With --allow-deferred-anon: those 4 documented lines pass cleanly
    assert vrl.scan_public_repo_anon(pub, allow_deferred=True) == []
    # New leaks in reproduce/, configs/, pyproject.toml, and .org email MUST fail even with allow_deferred=True
    (pub / "reproduce/leak.py").write_text("# author: Justin\n", encoding="utf-8")
    (pub / "configs/leak.json").write_text('{"path": "/home/justin/foo"}\n', encoding="utf-8")
    (pub / "pyproject.toml").write_text('authors = [{name = "x@uni.org"}]\n', encoding="utf-8")
    hits_new = vrl.scan_public_repo_anon(pub, allow_deferred=True)
    assert len(hits_new) == 3
    assert any(h.startswith("reproduce/leak.py:") for h in hits_new)
    assert any(h.startswith("configs/leak.json:") for h in hits_new)
    assert any(h.startswith("pyproject.toml:") for h in hits_new)


def test_banned_strings_scan_html_comments_and_qualified_stale() -> None:
    text = "\n".join(
        [
            "<!-- 63.40% -->",
            "Old CoT got 56.31% without qualifier",
            "Archived pre-fix CoT got 56.31%",
            "Old slice 45.12% (n=82) vs full 46.85%",
            "Unqualified 1138514 and 1149538",
        ]
    )
    errs = vrl.check_banned_strings(text)
    assert any("L1:" in e and "63.40%" in e for e in errs)
    assert any("L2:" in e and "56.31%" in e for e in errs)
    assert not any("L3:" in e for e in errs)
    assert not any("L4:" in e for e in errs)
    assert any("L5:" in e and "1138514" in e for e in errs)
    assert any("L5:" in e and "1149538" in e for e in errs)


def test_expand_jobids_handles_full_and_short_ranges() -> None:
    expanded = vrl.expand_jobids("jobs 1153444–53 and 1154545-1154548")
    assert "1153444" in expanded and "1153453" in expanded
    assert "1154545" in expanded and "1154548" in expanded
    assert len(expanded) == 14


def test_check_sacct_states_flags_pending_ranges_nonbold_and_certified() -> None:
    active = "\n".join(
        [
            "- **`1157534`** (`probe`, **`PENDING`**): queued",
            "- `1153426` (`pq2`, `PENDING`): inline non-bold",
            "- **`1157535`** (`probe`): **`CANCELLED (superseded)`** — see `1157557`",
            "| Foo | `[PENDING — 1153444–1153446]` | — |",
            "| Bar | `1153425` pending without brackets | — |",
            "| Baz | `[CERTIFIED]` (`1154743`) | — |",
            "| Qux | `[PENDING — unscheduled; excluded from 1156580]` | — |",
            "| Quux | `[PENDING — faithful 1153444; legacy 1144344 quarantined below]` | — |",
        ]
    )
    states = {
        "1157534": "CANCELLED",
        "1153426": "FAILED",
        "1157535": "CANCELLED",
        "1157557": "RUNNING",
        "1153444": "PENDING",
        "1153445": "COMPLETED",
        "1153446": "PENDING",
        "1153425": "CANCELLED",
        "1154743": "FAILED",
        "1156580": "COMPLETED",
        "1144344": "COMPLETED",
    }
    errs = vrl.check_sacct_states(active, states)
    assert any("L1:" in e and "1157534" in e for e in errs)
    assert any("L2:" in e and "1153426" in e for e in errs)
    assert any("L4:" in e and "1153445" in e for e in errs)
    assert any("L5:" in e and "1153425" in e for e in errs)
    assert any("L6:" in e and "1154743" in e and "[sacct-certified]" in e for e in errs)
    assert not any("L3:" in e for e in errs)
    assert not any("L7:" in e for e in errs)
    assert not any("L8:" in e for e in errs)


def test_check_namespace_consistency_flags_seed_recipe_epochs(tmp_path: Path) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "job_1153425.out").write_text(
        "Namespace(seed=99, recipe='legacy', epochs=3)\n", encoding="utf-8"
    )
    (logs / "job_1153424.out").write_text(
        "M3 CODI (faithful): k=6 kd=20.0 (seed=0)\n", encoding="utf-8"
    )
    active = (
        "- `1153425` seed=0 recipe=faithful epochs=10\n"
        "- `1153424` seed=1 recipe=legacy\n"
    )
    errs = vrl.check_namespace_consistency(active, tmp_path)
    assert any("[ns-seed]" in e and "1153425" in e for e in errs)
    assert any("[ns-recipe]" in e and "1153425" in e for e in errs)
    assert any("[ns-epochs]" in e and "1153425" in e for e in errs)
    assert any("[ns-seed]" in e and "1153424" in e for e in errs)
    assert any("[ns-recipe]" in e and "1153424" in e for e in errs)


def test_check_pm_and_hw_metadata_enforces_status_caveats_queue_and_mixed_ddof() -> None:
    bad = "\n".join(
        [
            "## Current Queue Snapshot",
            "- `1153425` got 50.0 ± 1.0% without ddof",
            "### 1. Table One (A100 BF16)",
            "| Model | Acc |",
            "| --- | --- |",
            "| Foo | 50.0 ± 1.0% (ddof=1, training-seed) |",
            "| Bar | 60.0 ± 2.0% |",
        ]
    )
    errs = vrl.check_pm_and_hw_metadata(bad)
    assert any("[ddof-queue]" in e for e in errs)
    assert any("[ddof-row]" in e and "L+6" in e or "Bar" in e or "[ddof-row]" in e for e in errs)
    assert any("[measures]" in e for e in errs)
    assert any("[limits]" in e for e in errs)
    assert any("[row-status]" in e for e in errs)


def test_check_shell_lf_and_sbatch_safety_recursive(tmp_path: Path) -> None:
    (tmp_path / "good.sbatch").write_bytes(b"#!/bin/bash\n#SBATCH -p full\n#SBATCH --gres=gpu:v100:1\necho ok\n")
    (tmp_path / "bad_crlf.sbatch").write_bytes(b"#!/bin/bash\r\n#SBATCH -p regular\r\n#SBATCH --gres=gpu:1\r\nMAX_RUN_MIN=\"${MAX_RUN_MIN:-0}\"\r\n")
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts/sub.sh").write_bytes(b"#!/bin/sh\r\necho hi\r\n")
    long_sb = tmp_path / "long_no_mrm.sbatch"
    long_sb.write_bytes(b"#!/bin/bash\n#SBATCH -p full\n#SBATCH --gres=gpu:a100:1\n#SBATCH --time=14:00:00\n# afterany note\n")

    lf_errs = vrl.check_shell_lf_endings(tmp_path)
    assert any("bad_crlf.sbatch" in e for e in lf_errs)
    assert any("scripts/sub.sh" in e for e in lf_errs)

    sb_errs, sb_warns = vrl.check_sbatch_safety(tmp_path)
    assert any("[sbatch-partition]" in e for e in sb_errs)
    assert any("[sbatch-gres]" in e for e in sb_errs)
    assert any("[sbatch-max-run]" in e and "bad_crlf.sbatch" in e for e in sb_errs)
    assert any("[sbatch-afterany]" in w for w in sb_warns)
    assert any("[sbatch-max-run]" in w and "long_no_mrm.sbatch" in w for w in sb_warns)

    strict_errs, _ = vrl.check_sbatch_safety(tmp_path, strict_files=[long_sb])
    assert any("[sbatch-max-run]" in e and "long_no_mrm.sbatch" in e for e in strict_errs)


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


def test_main_require_local_logs_and_sha_drift(tmp_path: Path, monkeypatch, capsys) -> None:
    log_p = tmp_path / "results_log.md"
    log_p.write_text(
        "# Results Log\n"
        "### 1. Dummy (V100 FP16)\n"
        "| M | V |\n| --- | --- |\n"
        "| X `[CERTIFIED]` | GSM8K-Aug 1,319 SVAMP 300 MultiArith 180 ProntoQA v2 800 ProsQA 500 Synthetic 2,048 job `1191234` |\n"
        "*(Measures: x. Does NOT prove: y.)*\n",
        encoding="utf-8",
    )
    (tmp_path / "configs").mkdir()
    (tmp_path / "outputs/m").mkdir(parents=True)
    (tmp_path / "outputs/m/ckpt.pt").write_bytes(b"tampered")
    bad_sha = hashlib.sha256(b"orig").hexdigest()
    (tmp_path / "configs/verified_checkpoints.sha256").write_text(f"{bad_sha}  outputs/m/ckpt.pt\n")
    (tmp_path / "bad.sbatch").write_bytes(b"#!/bin/bash\r\necho x\r\n")
    monkeypatch.chdir(tmp_path)
    rc = vrl.main(["--log", "results_log.md", "--pre-run", "--require-local-logs"])
    out = capsys.readouterr()
    assert rc == 1
    assert "slurm_absent=1" in out.out
    assert "[slurm-absent]" in out.err
    assert "[sha256] mismatch" in out.err
    assert "bad.sbatch" in out.err
