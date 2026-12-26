# Full 4-Pillar Results Audit Prompt (Milestone Reference)

Use **only** at pre-advisor / pre-submission milestones (not routine per-run tasks). Execute strictly against raw disk artifacts, live scheduler output, and verbatim canonical sources.

## Prompt Template

Run a full 4-pillar truth, parity, statistical, and reproducibility audit on `what-makes-a-good-latent-thought` (WSL + AIDA + read-only check of `good-latent-thought`):

1. **Pillar 1 — Raw-Artifact & Scheduler Truth:**
   - For every cited active JobID, inspect `sacct -j <id> --format=JobID,JobName,State,ExitCode,Elapsed,Timelimit,NodeList`, `.out` `Namespace(...)` header, `.err` for tracebacks/fallbacks/truncations, and raw `outputs/**/*.json` or `.txt`.
   - Recompute every headline mean, std, delta, ratio, and count directly from raw per-seed arrays. Flag any disagreement between raw artifacts, `.py` defaults, and `results_log.md` (raw artifacts win).
   - Mark any unconfirmed claim `UNVERIFIED` or `BLOCKED`; never carry numbers over from memory or summaries.

2. **Pillar 2 — Implementation, Official-Repo & Spec-Contract Parity:**
   - Read `docs/spec_contract.md` and verbatim NotebookLM **Research** sources (`next_phase_experiment_plan*.md`, emails, paper PDFs), and compare each paper baseline against the official Git repo (recording commit SHA and every paper-vs-repo / ours-vs-repo delta).
   - Verify active `--recipe` propagation across all trainers, evals, and callers; `payload.get("gate_passed") is not True`; zero sequence truncation against measured dataset lengths; `B>1` vs `bs=1` mask/RoPE/KV parity; no future leakage; exact numeric precision (e.g., `Decimal`); clean `LF` endings on `.sh`/`.sbatch`.

3. **Pillar 3 — Statistical & Claim-Integrity Audit:**
   - Confirm every table/entry declares exact metric definition (micro vs macro, exact vs regex, pre- vs post-projection, level), exact `n`/denominator, `ddof=0` vs `ddof=1`, spread type (training-seed vs eval-seed vs per-example vs bootstrap), individual per-seed values when `n_seeds <= 3` or clustered, hardware/dtype/`bs`, and explicit *"what it measures"* vs *"what it does NOT prove"* (collapse, shortcut, proxy, truncation, non-significance).
   - Confirm zero invalidated/superseded/legacy numbers survive above `## Legacy CODI`; all archived entries remain verbatim in `results_log_archive.md`.

4. **Pillar 4 — Reproducibility, Anonymization & Sync Gate:**
   - Run `python3 scripts/verify_results_log.py` (and `python3 -m pytest -q` locally and on AIDA).
   - Verify `configs/verified_checkpoints.sha256` (if present) and dataset SHA-256 manifests.
   - Verify `good-latent-thought/` contains only plan-verified items and run the case-insensitive `grep -rniE` anonymization scan (plus git author email / HF URL check) before any public release.
   - Confirm exact byte-for-byte `md5sum` parity across WSL ↔ AIDA for `results_log.md`, `results_log_archive.md`, `AGENTS.md`, and synced source files.
