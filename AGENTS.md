# AGENTS.md

Operational guide for agents working on this repository. Keep instructions durable: always discover current plans, checkpoints, and cluster state dynamically rather than assuming prior runs or hardware availability.

---

## 1. Source of Truth: NotebookLM (`notebooklm-mcp`)

The canonical research plan lives in the user's **Research** notebook accessed through `notebooklm-mcp`.

1. **Discover the notebook:** Call `notebook_list` and locate the `"Research"` notebook (do not hardcode stale source lists).
2. **Locate the active plan:** Call `notebook_get` on the Research notebook and `note(action="list")` to inspect available sources/notes. Look for the latest experiment plan markdown source (e.g., `*experiment_plan*.md`, `*plan*.md`, or the most recently modified roadmap document).
3. **Read verbatim:** Always fetch plan documents with `source_get_content(source_id=...)` so exact recipes, thresholds, gates, and paused items are preserved without AI paraphrasing.
4. **Auth recovery:** If `notebooklm-mcp` returns an auth error, follow its `instructions.md` (`nlm login` in terminal, or ask the user if interactive login is needed).

---

## 2. Plan Adherence & Verification Protocol

Every code change, job audit, or submission must be checked against the active markdown plan:

1. **Check track status before acting:**
   - Separate work into **Active**, **Parallel / Low-cost**, **Gated** (requires an upstream pass criterion), and **Paused**.
   - Never launch gated downstream sweeps before the upstream gate passes unless explicitly instructed.
   - When primary runs are executing or waiting on scarce GPUs, check whether non-conflicting parallel tracks (e.g., data audits, mechanism controls, probe fixes, or smaller-GPU runs) can run simultaneously on idle resources.
2. **Audit recipe & implementation compliance line-by-line:**
   - **Data & tokenization:** Verify dataset splits, prompt/target formatting, step delimiters, and whether variants unintentionally alter token content or sequence length.
   - **Model & architecture:** Verify conditioning scope (e.g., chunk-local vs. causal vs. full-trace), LoRA `target_modules` / rank / alpha, latent projections, and head architecture.
   - **Training & budget:** Verify base model, epochs/steps, effective vs. micro batch size, learning rate, precision, and seeds (`>= 3` training seeds for cited tables; label training-seed vs. eval-seed spread).
   - **Gates & outputs:** Verify reconstruction gates are actually checked (some training scripts save checkpoints and exit `0` even on gate failure), and ensure output/summary paths do not overwrite earlier experiments.
   - **Evaluation protocol:** Verify required metrics (ceiling, TF, FR, E2E, error breakdowns, `#L`, KV cache, latency) and splits (dev vs. official test vs. OOD).
3. **Testing & Logging:**
   - Maintain backward compatibility with saved checkpoints when extending model/training flags.
   - Run targeted `pytest` tests locally (and on `aida` when touching remote code) before submitting GPU jobs.
   - Record completed results and updated conclusions in `results_log.md` (changelog, tables, and claim ledger), and keep results synced between `aida` and the local workspace.

---

## 3. Remote Execution via `ssh aida` (Slurm)

Compute runs execute on the Cornell CAC Slurm cluster via `ssh aida` (repository typically at `~/what-makes-a-good-latent-thought`).

1. **Sync explicitly:** Local workspace edits do **not** automatically appear on `aida`. Before launching or auditing remote runs:
   - Check checksums (`md5sum`) or `git status` when verifying what a running job actually executed.
   - Sync updated scripts/tests/sbatch files explicitly with `scp` or `rsync`.
2. **Never run heavy compute on the login node:**
   - Use `sbatch` for training/evals and `srun` for quick CPU/data checks.
   - Follow existing `.sbatch` headers in the repo for environment setup (CUDA module loading, virtualenv activation, scratch/mirror model paths, `PYTHONUNBUFFERED=1`, and allocator flags).
3. **Inspect cluster capacity before submitting:**
   - Check `sinfo -N -o '%N %P %T %G %m %e'`, `scontrol show node <node>` (`CfgTRES` vs. `AllocTRES`), and `squeue` to see which GPUs/MIG slices/CPU nodes are actually free or congested.
   - **Match `--gres` to VRAM needs:** Always specify the required GPU type (e.g., `--gres=gpu:a100:1` or `gpu:3g.40gb:1` for multi-model/BF16 LLM jobs; `--gres=gpu:v100:1` for synthetic runs, probes, or single-LLM 16 GB-compatible runs). Requesting generic `gpu:1` risks landing on a 16 GB V100 and OOMing.
   - Avoid queueing low-priority jobs onto scarce GPU types needed by gated/dependent pipeline stages when other suitable GPUs (e.g., V100s or MIG slices) are idle.
4. **Dependencies & Monitoring:**
   - Chain multi-stage pipelines with `sbatch --parsable` and `--dependency=afterok:<jobid>`.
   - Monitor with `squeue -u $USER`, `sacct -S today -u $USER`, `scontrol show job <id>` (to diagnose `Reason` / backfill ETA), and tail both `logs/*.out` and `logs/*.err`.
   - Treat a job as truly passed only after checking `ExitCode 0:0`, `.err` logs, and the produced `metrics*.json` / gate status.
