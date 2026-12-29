#!/usr/bin/env python3
"""Read-only automated gate verifying results_log.md integrity before commit/reporting.

Checks the entire canonical register and active cells. Historical claims are isolated in the archive. Exits non-zero on any blocking violation.
"""
from __future__ import annotations

import argparse
import hashlib
from decimal import Decimal, InvalidOperation
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

BANNED_ABOVE_LEGACY: Tuple[Tuple[str, str], ...] = (
    ("INVALID_TILED", "Invalidated Dec 4 tiled marker must live only in results_log_archive.md"),
    ("63.40%", "Superseded proxy cascade metric (use 54.92% empirical or archive)"),
    ("1144343", "Pre-fix gsm8k_cot JobID (replaced by 1151223; keep in archive only)"),
    ("51,875", "Known typo (verified count is 51,879)"),
    ("25.73%", "Known typo (verified CoLaR c=5 3-seed mean is 25.57%)"),
    ("ep 7–8", "Stale in-flight CODI snapshot"),
    ("ep 7-8", "Stale in-flight CODI snapshot"),
)

# Stale tokens allowed above `## Legacy CODI` ONLY with an explicit inline qualifier on the same line.
QUALIFIED_STALE_ABOVE_LEGACY: Tuple[Tuple[str, str], ...] = (
    ("56.31%", "Pre-fix CoT SFT accuracy (use 56.79% or qualify inline as pre-fix/superseded/legacy/archive)"),
    ("54.64%", "Pre-fix empirical cascade accuracy (use 54.92% or qualify inline)"),
    ("45.12%", "n=82 CoLaR c=1 slice (use 46.85% on n=1,319 or qualify inline as n=82)"),
    ("1138514", "Pre-fix cot_rb_split JobID (replaced by 1149504; qualify inline)"),
    ("1149538", "Legacy/timeout pq2_codi JobID (qualify inline as legacy/quarantined/superseded)"),
)
STALE_QUALIFIER_RE = re.compile(
    r"\b(?:n=82|pre-fix|superseded|legacy|quarantined|archive(?:d)?)\b",
    re.IGNORECASE,
)

INVALID_PATH_RE = re.compile(r"outputs/[A-Za-z0-9_./{}-]*_INVALID_[A-Za-z0-9_./{}-]*")
OUTPUT_PATH_RE = re.compile(r"outputs/[A-Za-z0-9_./-]+\.(?:jsonl?|txt|pt|ckpt)\b")
JOBID_RE = re.compile(r"\b(1\d{6})\b")
JOBID_RANGE_RE = re.compile(r"\b(1\d{6})\s*[–—-]\s*(1\d{6}|\d{2,6})\b")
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
    r"[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}|\b1[0-9]{6}\b",
    re.IGNORECASE,
)
# Documented deferred double-blind handles in good-latent-thought/README.md (allowed ONLY with --allow-deferred-anon).
DEFERRED_ANON_LINE_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("README.md", re.compile(r"builds on the base repository `isjakewong/what-makes-a-good-latent-thought`")),
    ("README.md", re.compile(r"<!--\s*TODO\(double-blind\):.*yingheng/")),
    ("README.md", re.compile(r"https://huggingface\.co/yingheng/what-makes-a-good-latent-thought-checkpoints")),
    ("README.md", re.compile(r"--repo-id\s+yingheng/what-makes-a-good-latent-thought-checkpoints")),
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
BULLET_JOB_RE = re.compile(r"^\s*-\s+(?:\*\*)?`(\d{7})`(?:\*\*|`)?", re.MULTILINE)
ROW_STATUS_TAG_RE = re.compile(r"\[(?:CERTIFIED|ARTIFACT|PARTIAL|PENDING|UNVERIFIED|LEGACY)\b", re.IGNORECASE)
SKIP_WALK_DIRS = frozenset({".git", ".venv", "__pycache__", ".pytest_cache", "node_modules"})
NS_BLOCK_RE = re.compile(r"Namespace\(([^)]+)\)")
CODI_BANNER_RE = re.compile(r"M3 CODI \((faithful|legacy)\):[^\n]*\(seed=(\d+)\)")
LONG_SLICE_HOURS = 8.0
NON_PENDING_CLAUSE_WORDS = (
    "excluded from",
    "legacy",
    "quarantined",
    "cancelled",
    "completed",
    "failed",
    "superseded",
    "replaced",
    "pending review",
    "pending replacement",
    "awaiting review",
    "held pending",
)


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


def expand_jobids(text: str, max_span: int = 200) -> List[str]:
    """Return sorted unique 7-digit JobIDs, expanding explicit ranges like 1153425–1153453 or 1153444–53."""
    jids: Set[str] = set(JOBID_RE.findall(text))
    for m in JOBID_RANGE_RE.finditer(text):
        s_str, e_str = m.group(1), m.group(2)
        if len(e_str) < len(s_str):
            e_str = s_str[: len(s_str) - len(e_str)] + e_str
        s_val, e_val = int(s_str), int(e_str)
        if s_val <= e_val and (e_val - s_val) <= max_span:
            for v in range(s_val, e_val + 1):
                jids.add(str(v))
    return sorted(jids)


def check_banned_strings(active_text: str) -> List[str]:
    """Check banned strings (INCLUDING HTML comments) and unqualified stale tokens above '## Legacy CODI'."""
    errs: List[str] = []
    for lineno, line in enumerate(active_text.splitlines(), 1):
        for pat, reason in BANNED_ABOVE_LEGACY:
            if pat in line:
                errs.append(f"[banned] L{lineno}: found {pat!r} above '## Legacy CODI' — {reason}")
        for pat, reason in QUALIFIED_STALE_ABOVE_LEGACY:
            if pat in line and not STALE_QUALIFIER_RE.search(line):
                errs.append(f"[stale-unqualified] L{lineno}: found {pat!r} without qualifier — {reason}")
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


def _iter_table_data_rows(section_text: str) -> List[Tuple[int, str]]:
    """Yield (relative_lineno, line) for Markdown table data rows (skipping header and separator rows)."""
    lines = section_text.splitlines()
    out: List[Tuple[int, str]] = []
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if s.startswith("|") and s.endswith("|"):
            # Skip header + separator pair when present
            if i + 1 < len(lines) and re.match(r"^\|\s*:?-{2,}", lines[i + 1].strip()):
                i += 2
                while i < len(lines):
                    rs = lines[i].strip()
                    if rs.startswith("|") and rs.endswith("|"):
                        out.append((i + 1, lines[i]))
                        i += 1
                    else:
                        break
                continue
        i += 1
    return out


def check_pm_and_hw_metadata(active_text: str) -> List[str]:
    errs: List[str] = []
    no_comments = _strip_html_comments(active_text)
    sections = re.split(r"(?m)^(?=###? )", no_comments)
    for sec in sections:
        header = sec.splitlines()[0].strip() if sec.splitlines() else ""
        # Enforce ± ddof metadata inside Current Queue Snapshot line-by-line
        if header.startswith("## Current Queue"):
            for i, line in enumerate(sec.splitlines(), 1):
                if "±" in line and ("ddof=0" not in line and "ddof=1" not in line):
                    errs.append(f"[ddof-queue] {header!r} L+{i}: contains '±' without ddof=0 or ddof=1")
            continue
        if header.startswith("## Implementation Details"):
            continue
        if header.startswith("## External Recipe") or header.startswith("## Recent Changelog"):
            continue

        is_result_table = bool(re.match(r"^### [1-8][a-z]?\.", header))
        if "±" in sec:
            has_ddof0 = "ddof=0" in sec
            has_ddof1 = "ddof=1" in sec
            has_ddof = has_ddof0 or has_ddof1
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

            # Per-table ddof consistency: if a table mixes ddof=0/1 OR annotates some ± rows inline,
            # require every ± row to carry explicit ddof=0 or ddof=1; also flag row ddof contradicting header.
            data_rows = _iter_table_data_rows(sec)
            pm_rows = [(ln, r) for ln, r in data_rows if "±" in r]
            hdr_d0 = "ddof=0" in header
            hdr_d1 = "ddof=1" in header
            if hdr_d0 != hdr_d1:
                hdr_d = "ddof=0" if hdr_d0 else "ddof=1"
                opp_d = "ddof=1" if hdr_d0 else "ddof=0"
                for ln, r in pm_rows:
                    if opp_d in r:
                        errs.append(
                            f"[ddof-mixed] {header!r} L+{ln}: row declares {opp_d} contradicting header {hdr_d}"
                        )
            inline_ddof_rows = [ln for ln, r in pm_rows if ("ddof=0" in r or "ddof=1" in r)]
            mixed_ddof_in_rows = any("ddof=0" in r for _, r in pm_rows) and any("ddof=1" in r for _, r in pm_rows)
            if pm_rows and (mixed_ddof_in_rows or (inline_ddof_rows and len(inline_ddof_rows) < len(pm_rows))):
                for ln, r in pm_rows:
                    if ("ddof=0" not in r) and ("ddof=1" not in r):
                        errs.append(f"[ddof-row] {header!r} L+{ln}: '±' row missing inline ddof=0|1 in mixed/annotated table")

        if is_result_table:
            has_ctx = any(
                k in sec for k in ("BF16", "FP16", "FP32", "A100", "V100", "bs=", "batch", "PENDING", "CPU")
            )
            if not has_ctx:
                errs.append(f"[hw-dtype] Table section {header!r} lacks GPU/dtype/batch context")
            if "Measures:" not in sec and "**Measurement** · " not in sec:
                errs.append(f"[measures] Table section {header!r} missing 'Measures:' scope note")
            if "Does NOT prove:" not in sec and "**Limits** · " not in sec:
                errs.append(f"[limits] Table section {header!r} missing 'Does NOT prove:' caveat")
            for ln, r in _iter_table_data_rows(sec):
                if not ROW_STATUS_TAG_RE.search(r):
                    errs.append(
                        f"[row-status] {header!r} L+{ln}: data row missing inline status tag "
                        f"([CERTIFIED]/[PARTIAL]/[PENDING]/[UNVERIFIED])"
                    )
    return errs


def check_canonical_splits(active_text: str) -> List[str]:
    errs: List[str] = []
    no_comments = _strip_html_comments(active_text)
    for name, tokens in CANONICAL_SPLITS:
        if not any(tok in no_comments for tok in tokens):
            errs.append(f"[split-n] Canonical split size {tokens} for {name} not found in active results_log.md")
    return errs


def _parse_out_metadata(out_txt: str) -> Dict[str, str]:
    """Extract seed, recipe, and epochs from printed Namespace(...) or CODI banner when present."""
    meta: Dict[str, str] = {}
    ns_m = NS_BLOCK_RE.search(out_txt)
    if ns_m:
        body = ns_m.group(1)
        for key in ("seed", "epochs"):
            km = re.search(rf"\b{key}\s*=\s*(\d+)\b", body)
            if km:
                meta[key] = km.group(1)
        for key in ("lr", "micro_batch_size", "batch_size", "dataset"):
            match = re.search(rf"\b{key}\s*=\s*['\"]?([\w.+-]+)", body)
            if match:
                meta[key] = match[1].lower()
        rm = re.search(r"\brecipe\s*=\s*['\"]?([A-Za-z0-9_-]+)['\"]?", body)
        if rm:
            meta["recipe"] = rm.group(1).lower()
    cb_m = CODI_BANNER_RE.search(out_txt)
    if cb_m:
        meta.setdefault("recipe", cb_m.group(1).lower())
        meta.setdefault("seed", cb_m.group(2))
    return meta


def job_stdout(repo_root: Path, jid: str) -> List[Path]:
    """Use the saved srun transcript for the CPU audit in all three log checks."""
    if jid == "1164501" and (repo_root / "run_current.sbatch").exists():
        audit = repo_root / "outputs/verification_20261228_1919/track_a/audit.out"
        return [audit] if audit.is_file() and audit.with_suffix(".err").is_file() else []
    return sorted((repo_root / "logs").glob(f"*{jid}*.out"))


def check_namespace_consistency(active_text: str, repo_root: Path) -> List[str]:
    """Cross-check printed .out Namespace/banner (seed, recipe, epochs) against tight inline log assertions."""
    errs: List[str] = []
    logs_dir = repo_root / "logs"
    if not logs_dir.is_dir():
        return errs
    no_comments = _strip_html_comments(active_text)
    lines = no_comments.splitlines()
    jids = sorted(set(JOBID_RE.findall(no_comments)))
    meta_by_jid: Dict[str, Dict[str, str]] = {}
    for jid in jids:
        outs = job_stdout(repo_root, jid)
        if not outs:
            continue
        m = _parse_out_metadata(outs[0].read_text(encoding="utf-8", errors="replace"))
        if m:
            meta_by_jid[jid] = m
    if not meta_by_jid:
        return errs

    for lineno, line in enumerate(lines, 1):
        line_jids = set(JOBID_RE.findall(line))
        if not line_jids:
            continue
        # Only cross-check clauses that bind tightly to a single JobID to avoid multi-seed table row false positives.
        for clause in ([line] if len(expand_jobids(line)) == 1 else re.split(r"[;|]", line)):
            c_jids = list(dict.fromkeys(JOBID_RE.findall(clause)))
            if len(c_jids) != 1:
                continue
            jid = c_jids[0]
            meta = meta_by_jid.get(jid)
            if not meta:
                continue
            for key in ("lr", "micro_batch_size", "batch_size", "dataset"):
                claim = re.search(rf"\b{key}\s*=\s*['\"]?([\w.+-]+)", clause, re.I)
                if not claim or key not in meta:
                    continue
                value = claim[1].lower().rstrip(".")
                if key == "lr" and value != "none" and meta[key] != "none":
                    try:
                        match = Decimal(value) == Decimal(meta[key])
                    except InvalidOperation:
                        match = False
                else:
                    match = value == meta[key]
                if not match:
                    errs.append(f"[ns-{key}] L{lineno}: JobID {jid} claims {value}, printed {meta[key]}")
            if "seed" in meta:
                sm = re.search(r"\bseed\s*=\s*(\d+)\b", clause, re.IGNORECASE)
                if sm and sm.group(1) != meta["seed"]:
                    errs.append(
                        f"[ns-seed] L{lineno}: JobID {jid} claims seed={sm.group(1)} "
                        f"but .out reports seed={meta['seed']}"
                    )
            if "recipe" in meta:
                rm = re.search(r"\brecipe\s*=\s*['\"]?([A-Za-z0-9_-]+)['\"]?", clause, re.IGNORECASE)
                if rm and rm.group(1).lower() != meta["recipe"]:
                    errs.append(
                        f"[ns-recipe] L{lineno}: JobID {jid} claims recipe={rm.group(1)} "
                        f"but .out reports recipe={meta['recipe']}"
                    )
            if "epochs" in meta:
                em = re.search(r"\b(?:epochs\s*=\s*(\d+)|(\d+)\s*ep(?:ochs?)?)\b", clause, re.IGNORECASE)
                claimed_ep = (em.group(1) or em.group(2)) if em else None
                if claimed_ep and claimed_ep != meta["epochs"]:
                    errs.append(
                        f"[ns-epochs] L{lineno}: JobID {jid} claims epochs={claimed_ep} "
                        f"but .out reports epochs={meta['epochs']}"
                    )
    return errs


def check_local_slurm_logs(active_text: str, repo_root: Path) -> Tuple[List[str], int, int]:
    errs: List[str] = []
    logs_dir = repo_root / "logs"
    jids = expand_jobids(_strip_html_comments(active_text))
    # Only count explicitly mentioned 7-digit JobIDs for missing-log accounting (avoid counting gap IDs in ranges).
    explicit_jids = sorted(set(JOBID_RE.findall(_strip_html_comments(active_text))))
    checked = 0
    missing = 0
    if not logs_dir.is_dir():
        return errs, 0, len(explicit_jids)
    for jid in explicit_jids:
        outs = job_stdout(repo_root, jid)
        if not outs:
            missing += 1
            continue
        checked += 1
        for out in outs:
            out_txt = out.read_text(encoding="utf-8", errors="replace")
            if not out_txt.strip():
                errs.append(f"[slurm-out] {out.name} is empty")
            err_p = out.with_suffix(".err")
            if err_p.exists():
                err_txt = err_p.read_text(encoding="utf-8", errors="replace")
                if "Traceback (most recent call last):" in err_txt and jid not in KNOWN_TRACEBACK_JOBS:
                    errs.append(f"[slurm-err] {err_p.name} contains uncaught Traceback")
    _ = jids  # expanded range list used by sacct caller
    return errs, checked, missing


def check_shell_lf_endings(repo_root: Path) -> List[str]:
    errs: List[str] = []
    for pat in ("*.sbatch", "*.sh"):
        for p in sorted(repo_root.rglob(pat)):
            if any(part in SKIP_WALK_DIRS for part in p.parts):
                continue
            if p.is_file() and b"\r\n" in p.read_bytes():
                rel = p.relative_to(repo_root)
                errs.append(f"[crlf] {rel.as_posix()} contains CRLF line endings (convert to Unix LF)")
    return errs


def check_sbatch_safety(repo_root: Path, strict_files: Sequence[Path] | None = None) -> Tuple[List[str], List[str]]:
    """Audit .sbatch scripts for -p regular, generic gpu:1, missing/zero MAX_RUN_MIN, and afterany."""
    errs: List[str] = []
    warns: List[str] = []
    strict_resolved = {p.resolve() for p in (strict_files or ())}
    targets: List[Path] = []
    if strict_files:
        for path in strict_files:
            if not path.is_file():
                errs.append(f"[sbatch-missing] {path}")
            else:
                targets.append(path)
    else:
        for p in sorted(repo_root.rglob("*.sbatch")):
            if any(part in SKIP_WALK_DIRS for part in p.parts):
                continue
            if p.is_file():
                targets.append(p)
    for p in targets:
        try:
            rel = p.resolve().relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            rel = str(p)
        txt = p.read_text(encoding="utf-8", errors="replace")
        is_strict = p.resolve() in strict_resolved
        if re.search(r"(?m)^#SBATCH\s+(?:-p|--partition[=\s])\s*regular\b", txt):
            errs.append(f"[sbatch-partition] {rel}: uses '-p regular' (must use '-p full --qos=normal -A allaccess')")
        if re.search(r"(?m)^#SBATCH\s+--gres(?:=|\s+)gpu:\d+\b", txt):
            errs.append(f"[sbatch-gres] {rel}: uses generic '--gres=gpu:1' (specify gpu:a100:1, gpu:3g.40gb:1, or gpu:v100:1)")
        for key, flag, required in (("account", "-A|--account", "allaccess"),
                                    ("partition", "-p|--partition", "full"), ("qos", "--qos", "normal")):
            for value in re.findall(rf"(?m)^#SBATCH\s+(?:{flag})(?:=|\s+)(\S+)", txt):
                if value != required:
                    errs.append(f"[sbatch-{key}] {rel}: expected {required}, found {value}")
        if "afterany" in txt:
            (errs if is_strict else warns).append(f"[sbatch-afterany] {rel}: references 'afterany' — ensure MAX_RUN_MIN is set so timeouts save resume_latest.pt")
        # Check explicit MAX_RUN_MIN=0 / ${MAX_RUN_MIN:-0}
        if re.search(r'\bMAX_RUN_MIN\s*=\s*["\']?(?:0|\$\{MAX_RUN_MIN:-0\})["\']?', txt):
            errs.append(f"[sbatch-max-run] {rel}: defaults MAX_RUN_MIN to 0 (use a safe wall-time-derived margin)")
        # Long-slice check (--time >= 8h)
        tm = re.search(r"(?m)^#SBATCH\s+(?:--time|-t)(?:=|\s+)(?:(\d+)-)?(\d+):(\d+):(\d+)", txt)
        if tm:
            hrs = int(tm[1] or 0) * 24 + int(tm[2]) + int(tm[3]) / 60 + int(tm[4]) / 3600
            for minutes in re.findall(r"""(?m)^MAX_RUN_MIN=["']?(?:\$\{MAX_RUN_MIN:-)?(\d+)""", txt):
                if int(minutes) >= 60 * hrs:
                    (errs if is_strict else warns).append(f"[sbatch-max-run] {rel}: {minutes} min exceeds budget")
            has_mrm = bool(re.search(r"\bMAX_RUN_MIN\b|--max-run-minutes", txt))
            if hrs >= LONG_SLICE_HOURS and not has_mrm:
                msg = f"[sbatch-max-run] {rel}: walltime {tm[0]} (>=8h) lacks MAX_RUN_MIN"
                if is_strict:
                    errs.append(msg)
                else:
                    warns.append(msg)
    return errs, warns


def _extract_pending_jids(active_text: str) -> List[Tuple[int, str]]:
    """Collect (lineno, jobid) pairs explicitly tagged PENDING in active results_log.md (expanding ranges)."""
    no_comments = _strip_html_comments(active_text)
    found: List[Tuple[int, str]] = []
    for lineno, line in enumerate(no_comments.splitlines(), 1):
        # 1) Bracketed [PENDING ...] clauses
        for bm in PENDING_BRACKET_RE.finditer(line):
            for clause in bm.group(0).split(";"):
                cl = clause.lower()
                if any(tok in cl for tok in NON_PENDING_CLAUSE_WORDS):
                    continue
                for jid in expand_jobids(clause):
                    found.append((lineno, jid))
        # 2) Bullet lines (bold OR non-bold JobID) tagged PENDING
        b = BULLET_JOB_RE.match(line)
        if b and re.search(r"(?:\*\*|`|\(|,\s*|\s)PENDING\b", line):
            low = line.lower()
            if not any(tok in low for tok in ("cancelled", "completed", "failed", "superseded", "pending review", "held pending")):
                found.append((lineno, b.group(1)))
        # 3) Unbracketed inline `<jid> ... pending` in a clause (without terminal status keywords)
        stripped_brackets = PENDING_BRACKET_RE.sub("", line)
        for clause in re.split(r"[;|]|(?<!\d)\.\s+(?=[A-Z])", stripped_brackets):
            cl = clause.lower()
            if "pending" not in cl:
                continue
            if any(tok in cl for tok in NON_PENDING_CLAUSE_WORDS):
                continue
            for span in JOBID_RANGE_RE.finditer(clause):
                if re.search(r"(?i)\bpending\b", clause[max(0, span.start()-40):span.end()+40]):
                    found.extend((lineno, jid) for jid in expand_jobids(span[0]))
            for m in re.finditer(r"\b(1\d{6})\b[^,\n]{0,40}\bpending\b|\bpending\b[^,\n]{0,40}\b(1\d{6})\b", clause, re.IGNORECASE):
                jid = m.group(1) or m.group(2)
                if jid:
                    found.append((lineno, jid))
    # Deduplicate preserving order
    seen: Set[Tuple[int, str]] = set()
    uniq: List[Tuple[int, str]] = []
    for item in found:
        if item not in seen:
            seen.add(item)
            uniq.append(item)
    return uniq


def _historical_rows(text: str, *, pending_only: bool = False) -> str:
    """Exclude replacement IDs only from the historical artifact/log-pair lookup.

    The active register still checks every producing job. The generated document
    check rejects missing or substituted IDs, labels, assignments and metrics.
    """
    state = "REPLACEMENT QUEUED" if pending_only else "REPLACEMENT QUEUED|VERIFICATION IN PROGRESS"
    ids = re.compile(r"\[(?:" + state + r")\] 1\d{6}\b(?:, 1\d{6}\b)*")
    lines = []
    in_table = False
    for line in text.splitlines(keepends=True):
        if not line.startswith("| "):
            in_table = False
        elif " | Review status and scope | " in line:
            in_table = True
        elif in_table and line.count("|") >= 3:
            columns = line.split("|")
            columns[2] = ids.sub("", columns[2])
            line = "|".join(columns)
        lines.append(line)
    return "".join(lines)


def _extract_certified_jids(active_text: str) -> List[Tuple[int, str]]:
    """Collect (lineno, jobid) pairs on table rows/clauses explicitly tagged [CERTIFIED]."""
    no_comments = _strip_html_comments(active_text)
    found: List[Tuple[int, str]] = []
    seen: Set[Tuple[int, str]] = set()
    for lineno, line in enumerate(_historical_rows(no_comments).splitlines(), 1):
        for claim in re.finditer(r"\b(1\d{6})\b[`* ,():-]*COMPLETED\b", line, re.I):
            found.append((lineno, claim[1]))
        if "[CERTIFIED]" not in line and "[ARTIFACT]" not in line:
            continue
        for clause in re.split(r"[;|]", line):
            cl = clause.lower()
            if any(tok in cl for tok in ("cancelled", "failed", "superseded", "legacy", "quarantined", "timeout")):
                continue
            for jid in expand_jobids(clause):
                if (lineno, jid) not in seen:
                    seen.add((lineno, jid))
                    found.append((lineno, jid))
    return found


def query_sacct_states(jids: List[str]) -> Dict[str, str]:
    if not jids:
        return {}
    res = subprocess.run(
        ["sacct", "-j", ",".join(sorted(set(jids))), "-X", "-n", "-P", "--format=JobID,State,ExitCode"],
        capture_output=True,
        text=True,
        check=True,
    )
    states: Dict[str, str] = {}
    for line in res.stdout.splitlines():
        if "|" not in line:
            continue
        jid_raw, st_raw, *rest = line.split("|")
        base_jid = jid_raw.strip().split(".", 1)[0].split("_", 1)[0]
        state = st_raw.strip().split()[0].upper()
        if state == "COMPLETED" and (not rest or rest[0] != "0:0"):
            state = "BAD_EXIT"
        # Never let one successful array element conceal a failed sibling.
        if base_jid in states and states[base_jid] != state:
            state = "MIXED_ARRAY"
        states[base_jid] = state
    return states


def check_sacct_states(active_text: str, states: Dict[str, str]) -> List[str]:
    errs: List[str] = []
    seen: Set[Tuple[str, int, str]] = set()
    for lineno, line in enumerate(_strip_html_comments(active_text).splitlines(), 1):
        for claim in re.findall(r"\[RUNNING\b([^\]]*)\]", line, re.I):
            for jid in expand_jobids(claim):
                if states.get(jid) != "RUNNING":
                    errs.append(f"[sacct-running] L{lineno}: JobID {jid} is {states.get(jid)}")
    for lineno, jid in _extract_pending_jids(active_text):
        st = states.get(jid, "").upper()
        if ("pend", lineno, jid) in seen:
            continue
        seen.add(("pend", lineno, jid))
        if st != "PENDING":
            errs.append(f"[sacct-stale] L{lineno}: JobID {jid} marked PENDING in results_log.md but sacct state is {st}")
    for lineno, jid in _extract_certified_jids(active_text):
        st = states.get(jid, "").upper()
        if ("cert", lineno, jid) in seen:
            continue
        seen.add(("cert", lineno, jid))
        if not st.startswith("COMPLETED"):
            errs.append(f"[sacct-certified] L{lineno}: JobID {jid} marked [CERTIFIED] in results_log.md but sacct state is {st}")
    return errs


def check_checkpoint_sha256(repo_root: Path, *, source_only: bool = False) -> Tuple[List[str], str]:
    from concurrent.futures import ThreadPoolExecutor

    errs = []
    expected = {}
    manifests = ("verified_checkpoints.sha256", "replay_inputs.sha256")
    if (repo_root / "run_frozen_eval.sbatch").exists():
        manifests += ("frozen_inputs.sha256",)
    for name in manifests:
        manifest = repo_root / "configs" / name
        if not manifest.exists():
            if (repo_root / "run_current.sbatch").exists():
                errs.append(f"[sha256] missing manifest {name}")
            continue
        for lineno, line in enumerate(manifest.read_text().splitlines(), 1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            match = re.fullmatch(r"([0-9a-fA-F]{64})\s+\*?(.+)", line.strip())
            if not match or Path(match[2]).is_absolute() or ".." in Path(match[2]).parts:
                errs.append(f"[sha256] {name} L{lineno} malformed")
                continue
            if expected.setdefault(match[2], match[1].lower()) != match[1].lower():
                errs.append(f"[sha256] conflicting hashes for {match[2]}")

    def digest(rel):
        path = repo_root / rel
        if rel.startswith("colar/"):
            if __package__:
                from .current_runs import MODEL
            else:
                from current_runs import MODEL
            path = Path(MODEL).parents[2] / rel[6:]
        if not path.is_file():
            return None
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()

    verified = missing = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        for rel, actual in zip(expected, pool.map(digest, expected)):
            if actual is None:
                missing += 1
                if not source_only:
                    errs.append(f"[sha256] missing {rel}")
            elif actual != expected[rel]:
                errs.append(f"[sha256] mismatch on {rel}: expected {expected[rel]}, got {actual}")
            else:
                verified += 1
    return errs, f"verified={verified}, absent_locally={missing}"


def _is_deferred_anon_hit(rel_path: str, line: str) -> bool:
    for expected_rel, pat in DEFERRED_ANON_LINE_PATTERNS:
        if rel_path == expected_rel and pat.search(line):
            return True
    return False


def scan_public_repo_anon(public_dir: Path, allow_deferred: bool = False) -> List[str]:
    hits: List[str] = []
    if not public_dir.is_dir():
        return hits
    targets: List[Path] = []
    for root_file in ("README.md", "pyproject.toml"):
        rf = public_dir / root_file
        if rf.is_file():
            targets.append(rf)
    for sub in ("dlm", "scripts", "tests", "reproduce", "configs"):
        sd = public_dir / sub
        if sd.is_dir():
            targets.extend(
                sorted(
                    p
                    for p in sd.rglob("*")
                    if p.is_file()
                    and not any(part in SKIP_WALK_DIRS for part in p.parts)
                    and p.suffix in (".py", ".md", ".yaml", ".yml", ".json", ".toml", ".sh", ".txt")
                )
            )
    for p in targets:
        if not p.is_file():
            continue
        rel = p.relative_to(public_dir).as_posix()
        for lineno, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if ANON_RE.search(line):
                if allow_deferred and _is_deferred_anon_hit(rel, line):
                    continue
                hits.append(f"{rel}:{lineno}: {line.strip()[:140]}")
    return hits


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify results_log.md compliance (read-only).")
    ap.add_argument("--log", default="results_log.md", help="Path to results_log.md")
    ap.add_argument("--source-only", action="store_true", help="Advisory missing logs and weights on a source checkout")
    ap.add_argument("--staged", action="store_true", help="Read staged git index copy of --log")
    ap.add_argument("--require-local-outputs", action="store_true", help="Fail if any outputs/* file is absent locally")
    ap.add_argument("--require-local-logs", action="store_true", help="Fail if any referenced JobID lacks logs/*<jid>*.out")
    ap.add_argument("--review-queue", action="store_true", help="List completed measures awaiting review")
    ap.add_argument("--require-scope", action="append", help="Require one approved scope after full checks")
    ap.add_argument("--propose", metavar="KIND/SPLIT/FAMILY", help="Print one unapproved evidence record")
    ap.add_argument("--require-current", action="store_true", help="Fail on incomplete review or historical-only evidence")
    ap.add_argument("--prepare-panel", action="store_true", help="Preflight before panel IDs exist, never for certification")
    ap.add_argument("--pre-run", action="store_true", help="Run pre-submission checks (recursive LF, sbatch safety)")
    ap.add_argument("--sbatch", nargs="*", default=None, help="Specific .sbatch file(s) to check strictly (implies --pre-run sbatch checks)")
    ap.add_argument("--check-sacct", action="store_true", help="Query sacct and fail if PENDING/CERTIFIED jobs disagree")
    ap.add_argument("--check-public-repo", default=None, help="Run case-insensitive anonymization scan on public repo path (fails non-zero by default)")
    ap.add_argument("--allow-deferred-anon", action="store_true", help="Ignore the 4 documented deferred double-blind README lines")
    ap.add_argument("--strict-anon", action="store_true", help="Deprecated alias (anonymization hits now fail by default)")
    ap.add_argument("--warn-only-anon", action="store_true", help="Downgrade anonymization hits to warnings")
    args = ap.parse_args(argv)

    if args.prepare_panel and (not args.pre_run or args.staged):
        ap.error("--prepare-panel requires --pre-run and is prohibited for a commit")
    if args.source_only and args.check_sacct:
        ap.error("scheduler certification requires artifacts")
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
    errors.extend(check_namespace_consistency(active_text, repo_root))

    production = (repo_root / "run_current.sbatch").exists() or "Implementation SHA-256" in active_text
    log_text = active_text
    if production and args.check_sacct:
        # A pending allocation has no stdout yet. Verify its submitted script via Slurm.
        log_text = _historical_rows(active_text, pending_only=True)
        log_text = re.sub(r"\[PENDING — 1\d{6}\]", "", log_text)
        log_text = re.sub(r"\b1\d{6} was cancelled\b", "", log_text)
    slurm_errs, slurm_checked, slurm_missing = check_local_slurm_logs(log_text, repo_root)
    errors.extend(slurm_errs)
    if slurm_missing > 0:
        msg = f"[slurm-absent] {slurm_missing}/{slurm_checked + slurm_missing} referenced JobIDs lack local logs/*<jid>*.out"
        if args.require_local_logs or not (args.source_only or args.check_sacct):
            errors.append(msg)
        else:
            warnings.append(msg)

    if args.pre_run or args.sbatch is not None:
        errors.extend(check_shell_lf_endings(repo_root))
        strict_paths = [Path(s) for s in args.sbatch] if args.sbatch else None
        sb_errs, sb_warns = check_sbatch_safety(repo_root, strict_files=strict_paths)
        errors.extend(sb_errs)
        warnings.extend(sb_warns)

    # Sample the queue after potentially slow disk hashing.
    sha_errs, sha_status = check_checkpoint_sha256(repo_root, source_only=args.source_only)
    errors.extend(sha_errs)
    states = None
    sacct_status = "skipped"
    if args.check_sacct:
        pending_jids = {jid for _, jid in _extract_pending_jids(active_text)}
        cert_jids = {jid for _, jid in _extract_certified_jids(active_text)}
        all_query_jids = expand_jobids(_strip_html_comments(active_text))
        try:
            states = query_sacct_states(all_query_jids)
            sacct_errs = check_sacct_states(active_text, states)
            for jid in all_query_jids:
                state = states.get(jid)
                if not state:
                    errors.append(f"[sacct-absent] {jid}")
                if state in {"PENDING", "CANCELLED"} and jid not in cert_jids:
                    continue
                outs = job_stdout(repo_root, jid)
                if not outs or any(not out.with_suffix(".err").exists() for out in outs):
                    msg = f"[slurm-absent] missing .out/.err pair for {jid}"
                    retired = f"[UNVERIFIED — no retained logs {jid}]" in active_text
                    transcript = bool(outs) and f"[UNVERIFIED — no retained log pair {jid}]" in active_text
                    (warnings if (retired or transcript) and jid not in cert_jids else errors).append(msg)
            errors.extend(sacct_errs)
            sacct_status = f"checked={len(all_query_jids)}(pend={len(pending_jids)},cert={len(cert_jids)}), stale={len(sacct_errs)}"
        except Exception as exc:
            errors.append(f"[sacct] failed to query sacct: {exc}")
            sacct_status = "error"

    anon_hits: List[str] = []
    if args.require_current and (not production or args.source_only or not args.check_sacct or args.prepare_panel):
        errors.append("[citation] requires full production evidence and --check-sacct")
    if production:
        if not __package__:
            sys.path.insert(0, str(repo_root))
        if __package__:
            from . import verify_current
        else:
            import verify_current
        try:
            errors.extend(verify_current.check(text, states, args.source_only, args.staged, args.prepare_panel))
            blockers = verify_current.citation_blockers(text) if not args.prepare_panel else []
            if args.require_current:
                errors.extend(blockers)
            for blocker in blockers:
                print(blocker)
            print("[scope] Recorded tables are historical. PASS does not certify their training revisions.")
            print("[implementation] production sources and cohort checked" +
                  (" (source only, execution unverified)" if states is None else " against Slurm"))
        except Exception as exc:
            errors.append(f"[implementation] {exc!r}")

    if args.review_queue or args.propose or args.require_scope:
        if not production or not args.check_sacct or args.prepare_panel or args.source_only:
            errors.append("[review] requires production disk and --check-sacct")
        if args.review_queue and errors and states and production and not args.prepare_panel:
            try:
                from scripts import review_metrics, results_book
                review_metrics.transitions(results_book.read_register(text), states)
            except Exception as exc:
                errors.append(f"[review] cannot compare register: {exc!r}")
        if not errors:
            try:
                from scripts import review_metrics, results_book
                jobs = results_book.read_register(text)
                for key in args.require_scope or ():
                    review_metrics.require_scope(jobs, key)
                    print("[scope] reviewed", key)
                if args.review_queue or args.propose:
                    review_metrics.report(jobs, args.propose)
            except Exception as exc:
                errors.append(f"[review] {exc!r}")

    if args.check_public_repo:
        anon_hits = scan_public_repo_anon(Path(args.check_public_repo), allow_deferred=args.allow_deferred_anon)
        if anon_hits:
            if args.warn_only_anon and not args.strict_anon:
                for h in anon_hits:
                    warnings.append(f"[anon-warn] {h}")
            else:
                for h in anon_hits:
                    errors.append(f"[anon] {h}")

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
    if args.prepare_panel:
        print("[verify_results_log] PREFLIGHT ONLY — panel registration outstanding")
    elif args.source_only:
        print("[verify_results_log] SOURCE CHECK ONLY — no scheduler or disk certification")
    else:
        print("[verify_results_log] PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
