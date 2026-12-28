---
name: results-truth-gate
description: Pre-run and pre-log truth-gate checklist wrapping AGENTS.md and scripts/verify_results_log.py for this repository.
---

# Results Truth Gate Skill

Follow [AGENTS.md](../../../AGENTS.md) as the authoritative policy. Use this concise checklist on **every** new run, eval, ablation, `.sbatch` submission, or `results_log.md` edit.

## Pre-Run Gate (before `sbatch` / `srun`)
1. Read [docs/spec_contract.md](../../../docs/spec_contract.md) and verify plan/recipe/paper/official-repo parity (NotebookLM `Research` notebook + official Git SHA).
2. Confirm explicit `--recipe` propagation (never silent `"legacy"`), `payload.get("gate_passed") is not True` (`>= 0.95`), `assert_disjoint_splits()` + logic shortcut audit, measured token-length headroom (zero unintended truncation), and `LF` line endings on `.sh`/`.sbatch`.
3. Tag non-plan explorations **`[POST-PLAN EXTENSION]`** (never sync to `/home/justin/good-latent-thought`).
4. Run locally (and on `aida` after syncing + verifying `md5sum`):
   - `python3 scripts/verify_results_log.py --source-only --pre-run` locally and `python3 scripts/verify_results_log.py --check-sacct --pre-run` on the artifact host
   - `pytest -q`
5. Register planned runs in `results_log.md` as `[PENDING — job_id]` before launching. Check `sinfo`/`scontrol`/`squeue` and pin exact `--gres` (`gpu:a100:1`, `gpu:3g.40gb:1`, or `gpu:v100:1`) on `-p full --qos=normal -A allaccess`.

## Post-Run / Pre-Log Gate (before editing `results_log.md`)
1. Inspect raw artifacts: `sacct -j <jobid> --format=JobID,JobName,State,ExitCode,Elapsed,NodeList` (`ExitCode 0:0`), Slurm `.out`/`.err` (`Namespace(...)` header, zero uncaught tracebacks), and raw `outputs/**/*.json|.txt` (recompute means, stds, deltas, ratios).
2. Require full metadata per `AGENTS.md` §4.2: exact metric definition, `n`/denominator (incl. unparseable/excluded counts), `ddof=0` vs. `ddof=1`, spread type, per-seed values when `n_seeds <= 3` or wide, recipe/rescore provenance, GPU/dtype/`bs`, *"what it measures"* vs. *"what it does NOT prove"*, and JobID + `outputs/...` path.
3. Archive superseded/invalidated rows verbatim in `results_log_archive.md`; quarantine non-faithful rows under `## Legacy <Method>`. Enforce `Evidence-or-UNVERIFIED`.
4. Run verification gates:
   - On `aida`: `python3 scripts/verify_results_log.py --check-sacct`
   - On a source-only checkout (artifact checks still required on AIDA): `python3 scripts/verify_results_log.py --source-only --check-public-repo /home/justin/good-latent-thought`
   - Case-insensitive `grep -rniE` anonymization check (`AGENTS.md` §4.6) on any staged public diff before committing/pushing `good-latent-thought`.
5. Mirror `results_log.md` (and `results_log_archive.md` / `AGENTS.md` when edited) and confirm exact WSL ↔ `aida` `md5sum` parity.
