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

## 2. Automatic, Unconditional Pre-Submission & Bug-Freeness Audit Gate

**Run this audit automatically and unconditionally — without waiting for the user to ask — before adding or queuing ANY `sbatch`/`srun` job, invoking an existing script on a new `--dataset`/`--mode`/model combination, or committing code/test edits.** Never run `sbatch` first and audit afterward; treat any untouched script/dataset/mode pairing as unverified until audited end-to-end:

1. **Check track status against the active plan:**
   - Separate work into **Active**, **Parallel / Low-cost**, **Gated** (requires an upstream pass criterion), and **Paused**.
   - Never launch gated downstream sweeps before the upstream gate passes unless explicitly instructed.
   - When primary runs are executing or waiting on scarce GPUs, check whether non-conflicting parallel tracks (e.g., data/shortcut audits, mechanism controls, unified probes, or smaller-GPU baselines) can run simultaneously on idle resources.
2. **Audit recipe & plan compliance line-by-line (verbatim from NotebookLM):**
   - **Data & tokenization:** Verify dataset splits, prompt/target formatting, step delimiters, special tokens / BPE merge behavior, and whether variants unintentionally alter token content or sequence length.
   - **Model & architecture:** Verify conditioning scope (e.g., chunk-local vs. causal vs. full-trace), LoRA `target_modules` / rank / alpha, latent projections, and head architecture.
   - **Training & budget:** Verify base model, epochs/updates, effective vs. micro batch size, learning rate / schedule, precision (`bf16`/`fp16`/`fp32`), and seeds (`>= 3` training seeds for cited tables; label training-seed vs. eval-seed spread).
   - **Gates & outputs:** Verify reconstruction/validation gates are actually enforced (`ExitCode` != `0` or skip guard on gate failure, since some trainers save checkpoints even when failing), and ensure output/log paths are unique and never clobber earlier runs.
   - **Evaluation protocol:** Verify required metrics (ceiling, TF, FR, E2E, decodability, error breakdowns, `#L`, KV cache, `bs=1` + batched latency) and splits (dev vs. official test vs. OOD).
3. **Audit end-to-end bug-freeness across all touched & invoked paths:**
   - **Batching, shapes, padding & RoPE/positions:** Verify `B > 1` batched execution matches `bs=1`, left/right padding masks are honored, explicit `position_ids` are derived from attention masks, KV caches align, and active-length / stopping-token slicing excludes trailing PAD/dummy steps from loss, generation, and probes.
   - **Leakage & shortcuts:** Verify no future-token leakage in encoders/compressors, proper target masking in losses, and shortcut resistance on logic/synthetic benchmarks.
   - **Numeric precision & string/regex parsing:** Verify zero sequence truncation **on the actual target dataset/split being queued** (measure real tokenized lengths and check `max_len`, `max_cot_len`, `max_q_len`, and `max_new_tokens` against them rather than assuming an earlier dataset's lengths transfer), exact/high-precision numeric formatting and tolerance checks (no scientific-notation truncation), and exact step/answer normalization across train/val/test/OOD.
   - **Checkpoints, resuming, caches & offline safety:** Verify backward compatibility when loading older checkpoints, safe `resume_latest.pt` state restoration, complete cache keys (capturing variant, epochs, tokenization, and pooling flags), `mkdir(parents=True, exist_ok=True)` on output paths, and offline cluster cache flags (`HF_HUB_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`) where needed.
   - **Parallel & Slurm script safety:** Read every invoked training, post-eval, probe, and `.sbatch` entrypoint end-to-end for the specific `(script × dataset × mode)` pair being queued; verify `.sbatch` scripts write to disjoint output/probe cache paths (no parallel write collisions), pass all required flags identically to Python entrypoints, activate the right env/model mirrors, and wire `--dependency=afterok` / resume chains properly.
   - **Test suite & pre-`sbatch` gate:** Add or update targeted `pytest` tests covering any newly exercised path or failure mode, sync to `aida`, verify `md5sum` parity, and pass `pytest -q` both locally **and** on `aida` **before calling `sbatch`**. Summarize the audit outcome alongside the submitted JobIDs.

---

## 3. Remote Execution via `ssh aida` (Slurm)

Compute runs execute on the Cornell CAC Slurm cluster via `ssh aida` (repository typically at `~/what-makes-a-good-latent-thought`).

1. **Sync & verify checksums before acting:** Local workspace edits do **not** automatically appear on `aida` (and edits made directly on `aida`, such as to `results_log.md`, do not automatically appear in WSL). Always sync updated files explicitly (`scp`/`rsync`) and verify `md5sum` parity (and `git status`) before launching jobs, auditing what a running job executed, or editing `results_log.md` (see §4.4).
2. **Never run heavy compute on the login node:**
   - Use `sbatch` for training/evals and `srun` for quick CPU/data checks.
   - Always submit to `-p full` with `--qos=normal` (`-A allaccess`); do NOT submit to `regular` (account access is restricted to `full`).
   - Follow existing `.sbatch` headers in the repo for environment setup (CUDA module loading, virtualenv activation, scratch/mirror model paths, `PYTHONUNBUFFERED=1`, offline env vars, and allocator flags).
3. **Inspect cluster capacity before submitting:**
   - Check `sinfo -N -o '%N %P %T %G %m %e'`, `scontrol show node <node>` (`CfgTRES` vs. `AllocTRES`), and `squeue` to see which GPUs/MIG slices/CPU nodes are actually free or congested.
   - **Match `--gres` to VRAM needs:** Always specify the required GPU type (e.g., `--gres=gpu:a100:1` or `gpu:3g.40gb:1` for multi-model/BF16 LLM jobs; `--gres=gpu:v100:1` for synthetic runs, probes, or single-LLM 16 GB-compatible runs). Requesting generic `gpu:1` risks landing on a 16 GB V100 and OOMing.
   - Avoid queueing low-priority jobs onto scarce GPU types needed by gated/dependent pipeline stages when other suitable GPUs (e.g., V100s or MIG slices) are idle.
4. **Dependencies & Monitoring:**
   - Chain multi-stage pipelines with `sbatch --parsable` and `--dependency=afterok:<jobid>`.
   - Monitor with `squeue -u $USER`, `sacct -S today -u $USER`, `scontrol show job <id>` (to diagnose `Reason` / backfill ETA), and tail both `logs/*.out` and `logs/*.err`.
   - Treat a job as truly passed only after checking `ExitCode 0:0`, `.err` logs, and the produced `metrics*.json` / `probe_decomposition.json` / `efficiency*.json` / gate status.

---

## 4. Synchronization Invariant (With Plan-Verified Gate for the Clean Public Repo)

Keep artifacts synchronized at the end of every coding change, script addition, experiment check, or `results_log.md` update under the following conditional rule:

1. **Local dev repo (`/home/justin/what-makes-a-good-latent-thought`):** Always sync here. All code, tests, `.sbatch` scripts, `AGENTS.md`, and `results_log.md` live here; commit intentional changes cleanly (never stage local scratch/packaging/plot clutter) and push to `origin main`.
2. **Clean public repo (`/home/justin/good-latent-thought` — CONDITIONAL, Plan-Verified Only):**
   - **Pre-sync verification gate:** Before syncing ANY code, test, script, config, or `README.md` result to `/home/justin/good-latent-thought`, **verify against Yingheng's canonical experiment plan markdowns and emails in NotebookLM (`Research` notebook)** that the change or result is **explicitly part of Yingheng's plan** (not a personal test, exploratory diagnostic, unapproved pilot, or paused track).
   - **If verified as part of Yingheng's plan:** Port only the plan-verified shared code/tests/scripts/configs (keeping cluster-specific paths, `.sbatch` scripts, internal tracking files, and `results_log.md` excluded/stripped), update `README.md` with those verified results, verify `pytest -q`, commit, and push to `origin main`.
   - **If NOT verified as part of Yingheng's plan (or if it is an exploratory test/pilot on your end):** **Do NOT sync to `/home/justin/good-latent-thought`** — sync everywhere else (local dev repo, `aida`, and `results_log.md`) and leave `/home/justin/good-latent-thought` untouched.
3. **Remote cluster (`aida:~/what-makes-a-good-latent-thought`):** Always mirror all updated Python source, tests, `.sbatch` scripts, `AGENTS.md`, and `results_log.md` with exact `md5sum` parity.
4. **Canonical log (`results_log.md` — mandatory WSL ↔ `aida` parity at all times):**
   - Both copies — WSL `/home/justin/what-makes-a-good-latent-thought/results_log.md` and `aida:~/what-makes-a-good-latent-thought/results_log.md` — **must remain byte-for-byte identical (`md5sum` parity) at all times**, covering **every** update (`Changelog`, `Tables`, `Claim Ledger`, in-progress job refreshes, supersession notes, audit corrections, and partial/exploratory entries), regardless of which side was edited first.
   - **Before reading, citing, or editing `results_log.md`:** Compare `md5sum` on both WSL and `aida`. If hashes differ, **never blindly overwrite either side** — run `diff -u` first, inspect mtimes and authoritative cluster JSON outputs, merge all newer/non-conflicting verified updates into one unified file (asking the user if a conflict is genuinely ambiguous), and never discard entries from either copy.
   - **Immediately after ANY edit to `results_log.md` (on WSL or `aida`):** Mirror the file to the other side (`scp`/`rsync`), re-run `md5sum` on **both** paths to confirm exact equality before ending the turn or reporting results, and explicitly flag the unsynced state if `aida` is unreachable (never assume parity silently).
   - Keep numbers identical across `results_log.md`, actual cluster JSON outputs, and (for plan-verified results only) `good-latent-thought/README.md`.
