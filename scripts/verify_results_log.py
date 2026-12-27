#!/usr/bin/env python3
"""Read-only automated gate verifying results_log.md integrity before commit/reporting.

Checks active content (everything above ``## Legacy CODI``) while leaving the quarantined
legacy comparison section intact. Exits non-zero on any blocking violation.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

BANNED_ABOVE_LEGACY: Tuple[Tuple[str, str], ...] = (
    ("INVALID_TILED", "Invalidated Dec 4 tiled marker must live only in results_log_archive.md"),
    ("63.40%", "Superseded proxy cascade metric (use 54.92% empirical or archive)"),
    ("1144343", "Pre-fix gsm8k_cot JobID (replaced by 1151223; keep in archive only)"),
    ("51,875", "Known typo (verified count is 51,879)"),
    ("25.73%", "Known typo (verified CoLaR c=5 3-seed mean is 25.57%)"),
    ("ep 7–8", "Stale in-flight CODI snapshot"),
    ("ep 7-8", "Stale in-flight CODI snapshot"),
)

INVALID_PATH_RE = re.compile(r"outputs/[A-Za-z0-9_./{}-]*_INVALID_[A-Za-z0-9_./{}-]*")
OUTPUT_PATH_RE = re.compile(r"outputs/[A-Za-z0-9_./-]+\.(?:json|txt|pt|jsonl|ckpt)")
JOBID_RE = re.compile(r"\b(1[01]\d{5})\b")
CANONICAL_SPLITS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("GSM8K-Aug", ("1,319", "1319")),
    ("SVAMP", ("300",)),
    ("MultiArith", ("180",)),
    ("ProntoQA v2", ("800",)),
    ("ProsQA", ("500",)),
    ("Synthetic", ("2,048", "2048")),
)
ANON_RE = re.compile(
    r"justin|/home/|/scratch/|/lustre/|/share/|aida|cac\.cornell|cornell|allaccess|sbatch|slurm|"
    r"c00[0-9]{2}|gpu-[0-9a-f-]+|results_log|what-makes-a-good-latent-thought|yingheng|isjakewong|"
    r"@[a-z0-9.-]+\.(?:edu|com)|\b1[0-9]{6}\b",
    re.IGNORECASE,
)
KNOWN_TRACEBACK_JOBS = frozenset({"1154743", "1154745", "1145621", "1145622"})
TERMINAL_NON_PENDING_STATES = (
    "CANCELLED",
    "FAILED",
    "TIMEOUT",
    "NODE_FAIL",
    "OUT_OF_MEMORY",
    "COMPLETED",
    "PREEMPTED",
    "BOOT_FAIL",
    "DEADLINE",
)
PENDING_BRACKET_RE = re.compile(r"\[PENDING[^\]]*\]", re.IGNORECASE)
BULLET_JOB_RE = re.compile(r"^\s*-\s+\*\*`(\d{7})`(?:\*\*|`)", re.MULTILINE)


def _strip_html_comments(text: str) -> str:
    return re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)


def _read_log_text(path: Path, staged: bool) -> str:
    if staged:
        res = subprocess.run(
            ["git", "show", f":{path.as_posix()}"],
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout
    return path.read_text(encoding="utf-8")


def _split_active_legacy(text: str) -> Tuple[str, str]:
    m = re.search(r"(?m)^## Legacy CODI\b", text)
    if not m:
        return text, ""
    return text[: m.start()], text[m.start() :]


def check_banned_strings(active_text: str) -> List[str]:
    errs: List[str] = []
    no_comments = _strip_html_comments(active_text)
    for lineno, line in enumerate(no_comments.splitlines(), 1):
        for pat, reason in BANNED_ABOVE_LEGACY:
            if pat in line:
                errs.append(f"[banned] L{lineno}: found {pat!r} above '## Legacy CODI' — {reason}")
        for m in INVALID_PATH_RE.finditer(line):
            errs.append(f"[invalid-path] L{lineno}: found {m.group(0)!r} above '## Legacy CODI'")
    return errs


def check_backticks(text: str) -> List[str]:
    errs: List[str] = []
    in_fence = False
    in_comment = False
    for lineno, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if "<!--" in line and "-->" not in line:
            in_comment = True
            continue
        if in_comment:
            if "-->" in line:
                in_comment = False
            continue
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        scrubbed = re.sub(r"<!--.*?-->", "", line)
        cnt = scrubbed.count("`")
        if cnt % 2 != 0:
            errs.append(f"[backtick] L{lineno}: odd number of backticks ({cnt}): {stripped[:120]}")
        if "``" in scrubbed and "```" not in scrubbed:
            errs.append(f"[backtick] L{lineno}: accidental double backtick: {stripped[:120]}")
    return errs


def check_output_paths(active_text: str, repo_root: Path, require_local: bool) -> Tuple[List[str], List[str]]:
    errs: List[str] = []
    warns: List[str] = []
    no_comments = _strip_html_comments(active_text)
    seen = set()
    for m in OUTPUT_PATH_RE.finditer(no_comments):
        rel = m.group(0)
        if rel in seen:
            continue
        seen.add(rel)
        if not (repo_root / rel).exists():
            msg = f"[missing-output] {rel} does not exist locally (may reside on cluster)"
            if require_local:
                errs.append(msg)
            else:
                warns.append(msg)
    return errs, warns


def check_pm_and_hw_metadata(active_text: str) -> List[str]:
    errs: List[str] = []
    no_comments = _strip_html_comments(active_text)
    # Inspect level-3 table sections (### 1. .. ### 8e.) and Claim Ledger
    sections = re.split(r"(?m)^(?=###? )", no_comments)
    for sec in sections:
        header = sec.splitlines()[0].strip() if sec.splitlines() else ""
        if header.startswith("## Implementation Details") or header.startswith("## Current Queue"):
            continue
        if header.startswith("## External Recipe") or header.startswith("## Recent Changelog"):
            continue
        if "±" in sec:
            has_ddof = ("ddof=0" in sec) or ("ddof=1" in sec)
            has_spread_type = any(
                k in sec.lower()
                for k in (
                    "training-seed",
                    "training seed",
                    "train-seed",
                    "train seed",
                    "eval-seed",
                    "eval seed",
                    "per-example",
                    "bootstrap",
                    "3-seed",
                    "seed `",
                    "seeds",
                )
            )
            if not has_ddof:
                errs.append(f"[ddof] Section {header!r} contains '±' without declaring ddof=0 or ddof=1")
            if not has_spread_type:
                errs.append(f"[spread-type] Section {header!r} contains '±' without declaring spread/seed type")
        # Require GPU/dtype/batch context on numbered result tables
        if re.match(r"^### [1-8][a-z]?\.", header):
            has_ctx = any(
                k in sec for k in ("BF16", "FP16", "FP32", "A100", "V100", "bs=", "batch", "PENDING", "CPU")
            )
            if not has_ctx:
                errs.append(f"[hw-dtype] Table section {header!r} lacks GPU/dtype/batch context")
    return errs


def check_canonical_splits(active_text: str) -> List[str]:
    errs: List[str] = []
    no_comments = _strip_html_comments(active_text)
    for name, tokens in CANONICAL_SPLITS:
        if not any(tok in no_comments for tok in tokens):
            errs.append(f"[split-n] Canonical split size {tokens} for {name} not found in active results_log.md")
    return errs


def check_local_slurm_logs(active_text: str, repo_root: Path) -> Tuple[List[str], int, int]:
    errs: List[str] = []
    logs_dir = repo_root / "logs"
    jids = sorted(set(JOBID_RE.findall(_strip_html_comments(active_text))))
    checked = 0
    missing = 0
    if not logs_dir.is_dir():
        return errs, 0, len(jids)
    for jid in jids:
        outs = sorted(logs_dir.glob(f"*{jid}*.out"))
        if not outs:
            missing += 1
            continue
        checked += 1
        out_txt = outs[0].read_text(encoding="utf-8", errors="replace")
        if not out_txt.strip():
            errs.append(f"[slurm-out] {outs[0].name} is empty")
        err_p = outs[0].with_suffix(".err")
        if err_p.exists():
            err_txt = err_p.read_text(encoding="utf-8", errors="replace")
            # Known failed/cancelled/superseded jobs explicitly documented in results_log.md (not active passes)
            if "Traceback (most recent call last):" in err_txt and jid not in KNOWN_TRACEBACK_JOBS:
                errs.append(f"[slurm-err] {err_p.name} contains uncaught Traceback")
    return errs, checked, missing


def check_shell_lf_endings(repo_root: Path) -> List[str]:
    errs: List[str] = []
    for pat in ("*.sbatch", "*.sh"):
        for p in sorted(repo_root.glob(pat)):
            if p.is_file() and b"\r\n" in p.read_bytes():
                errs.append(f"[crlf] {p.name} contains CRLF line endings (convert to Unix LF)")
    return errs


def _extract_pending_jids(active_text: str) -> List[Tuple[int, str]]:
    """Collect (lineno, jobid) pairs explicitly tagged PENDING in active results_log.md."""
    no_comments = _strip_html_comments(active_text)
    found: List[Tuple[int, str]] = []
    for lineno, line in enumerate(no_comments.splitlines(), 1):
        for bm in PENDING_BRACKET_RE.finditer(line):
            for clause in bm.group(0).split(";"):
                cl = clause.lower()
                if any(tok in cl for tok in ("excluded from", "legacy", "quarantined", "cancelled", "completed", "superseded")):
                    continue
                for jm in JOBID_RE.finditer(clause):
                    found.append((lineno, jm.group(1)))
        b = BULLET_JOB_RE.match(line)
        if b and re.search(r"(?:\*\*`?|`)\s*PENDING\b", line):
            low = line.lower()
            if not any(tok in low for tok in ("cancelled", "completed", "failed", "superseded")):
                found.append((lineno, b.group(1)))
    return found


def query_sacct_states(jids: List[str]) -> dict[str, str]:
    if not jids:
        return {}
    res = subprocess.run(
        ["sacct", "-j", ",".join(sorted(set(jids))), "-X", "-n", "-P", "--format=JobID,State"],
        capture_output=True,
        text=True,
        check=True,
    )
    states: dict[str, str] = {}
    for line in res.stdout.splitlines():
        if "|" not in line:
            continue
        jid_raw, st_raw = line.split("|", 1)
        base_jid = jid_raw.strip().split(".", 1)[0]
        if base_jid:
            states[base_jid] = st_raw.strip().split()[0].upper()
    return states


def check_sacct_states(active_text: str, states: dict[str, str]) -> List[str]:
    errs: List[str] = []
    seen = set()
    for lineno, jid in _extract_pending_jids(active_text):
        st = states.get(jid, "").upper()
        if not st or (lineno, jid) in seen:
            continue
        seen.add((lineno, jid))
        if any(st.startswith(term) for term in TERMINAL_NON_PENDING_STATES):
            errs.append(f"[sacct-stale] L{lineno}: JobID {jid} marked PENDING in results_log.md but sacct state is {st}")
    return errs


def check_checkpoint_sha256(repo_root: Path) -> Tuple[List[str], str]:
    manifest = repo_root / "configs" / "verified_checkpoints.sha256"
    if not manifest.exists():
        return [], "skipped (configs/verified_checkpoints.sha256 not present)"
    errs: List[str] = []
    verified = 0
    missing = 0
    for lineno, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split(None, 1)
        if len(parts) != 2:
            errs.append(f"[sha256] manifest L{lineno} malformed: {s}")
            continue
        expected, rel = parts[0].lower(), parts[1].strip().lstrip("*")
        fp = repo_root / rel
        if not fp.exists():
            missing += 1
            continue
        h = hashlib.sha256()
        with fp.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        actual = h.hexdigest().lower()
        if actual != expected:
            errs.append(f"[sha256] mismatch on {rel}: expected {expected}, got {actual}")
        else:
            verified += 1
    return errs, f"verified={verified}, absent_locally={missing}"


def scan_public_repo_anon(public_dir: Path) -> List[str]:
    hits: List[str] = []
    if not public_dir.is_dir():
        return hits
    targets = [public_dir / "README.md"]
    for sub in ("dlm", "scripts", "tests"):
        sd = public_dir / sub
        if sd.is_dir():
            targets.extend(sorted(p for p in sd.rglob("*") if p.is_file() and p.suffix in (".py", ".md", ".yaml", ".json", ".toml", ".sh")))
    for p in targets:
        if not p.is_file():
            continue
        for lineno, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if ANON_RE.search(line):
                hits.append(f"{p.relative_to(public_dir)}:{lineno}: {line.strip()[:140]}")
    return hits


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify results_log.md compliance (read-only).")
    ap.add_argument("--log", default="results_log.md", help="Path to results_log.md")
    ap.add_argument("--staged", action="store_true", help="Read staged git index copy of --log")
    ap.add_argument("--require-local-outputs", action="store_true", help="Fail if any outputs/* file is absent locally")
    ap.add_argument("--pre-run", action="store_true", help="Run pre-submission checks (incl. Unix LF on *.sbatch/*.sh)")
    ap.add_argument("--check-sacct", action="store_true", help="Query sacct and fail if cancelled/failed/completed jobs are marked PENDING")
    ap.add_argument("--check-public-repo", default=None, help="Run case-insensitive anonymization scan on public repo path")
    ap.add_argument("--strict-anon", action="store_true", help="Treat anonymization hits as errors")
    args = ap.parse_args(argv)

    repo_root = Path.cwd()
    log_path = Path(args.log)
    try:
        text = _read_log_text(log_path, staged=args.staged)
    except Exception as exc:
        print(f"[FAIL] Could not read {log_path} (staged={args.staged}): {exc}", file=sys.stderr)
        return 1

    active_text, legacy_text = _split_active_legacy(text)
    errors: List[str] = []
    warnings: List[str] = []

    errors.extend(check_banned_strings(active_text))
    errors.extend(check_backticks(text))
    out_errs, out_warns = check_output_paths(active_text, repo_root, require_local=args.require_local_outputs)
    errors.extend(out_errs)
    warnings.extend(out_warns)
    errors.extend(check_pm_and_hw_metadata(active_text))
    errors.extend(check_canonical_splits(active_text))

    slurm_errs, slurm_checked, slurm_missing = check_local_slurm_logs(active_text, repo_root)
    errors.extend(slurm_errs)
    if slurm_missing > 0:
        warnings.append(
            f"[slurm-absent] {slurm_missing}/{slurm_checked + slurm_missing} referenced JobIDs lack local logs/*<jid>*.out"
        )

    if args.pre_run:
        errors.extend(check_shell_lf_endings(repo_root))

    sacct_status = "skipped"
    if args.check_sacct:
        pending_jids = sorted({jid for _, jid in _extract_pending_jids(active_text)})
        try:
            states = query_sacct_states(pending_jids)
            sacct_errs = check_sacct_states(active_text, states)
            errors.extend(sacct_errs)
            sacct_status = f"checked={len(pending_jids)}, stale={len(sacct_errs)}"
        except Exception as exc:
            errors.append(f"[sacct] failed to query sacct: {exc}")
            sacct_status = "error"

    sha_errs, sha_status = check_checkpoint_sha256(repo_root)
    errors.extend(sha_errs)

    anon_hits: List[str] = []
    if args.check_public_repo:
        anon_hits = scan_public_repo_anon(Path(args.check_public_repo))
        if args.strict_anon and anon_hits:
            for h in anon_hits:
                errors.append(f"[anon] {h}")
        elif anon_hits:
            for h in anon_hits:
                warnings.append(f"[anon-warn] {h}")

    print(
        f"[verify_results_log] active_lines={len(active_text.splitlines())} "
        f"legacy_lines={len(legacy_text.splitlines())} "
        f"slurm_checked={slurm_checked} slurm_absent={slurm_missing} "
        f"sacct=({sacct_status}) "
        f"sha256={sha_status} warnings={len(warnings)} errors={len(errors)}"
    )
    for w in warnings[:25]:
        print(f"  WARN: {w}")
    if len(warnings) > 25:
        print(f"  WARN: ... ({len(warnings) - 25} more warnings)")
    for e in errors:
        print(f"  ERROR: {e}", file=sys.stderr)
    if errors:
        return 1
    print("[verify_results_log] PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
