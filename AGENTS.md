# AGENTS.md

Durable operational guide for agents working on this repository. Always discover current plans, checkpoints, and cluster state dynamically rather than assuming prior runs or hardware availability.

---

## 1. Source of Truth: NotebookLM & Official Paper Repos

Canonical project knowledge lives in the user's **Research** notebook (`notebooklm-mcp`), holding experiment plans, collaborator emails/directives, and research papers.

1. **Discover:** Call `notebook_list`, locate `"Research"`, then call `notebook_get` and `note(action="list")` to inspect the latest experiment plan markdown, emails/directives, and relevant paper PDFs.
2. **Read verbatim:** Fetch plan docs, emails, and relevant paper sections with `source_get_content(source_id=...)` to preserve exact recipes, equations, hyperparameters, thresholds, gates, and paused items without paraphrasing drift.
3. **Compare against official Git repos:** Whenever implementing, reproducing, auditing, or comparing a paper method/baseline/metric/benchmark, inspect the authors' official (or canonical faithful) Git repo alongside the paper text. Verify parity line-by-line (dataset repo/split/fields, prompt/BOS/delimiter/special tokens, loss masking, architecture & trainable params, LoRA targets/rank/alpha, optimizer/LR/schedule/eff-bs, epochs, decoding/stopping/logit-slicing, dtype), record the commit SHA, and disclose every paper-vs.-repo and ours-vs.-repo delta in `results_log.md` `## External Recipe & Split Disclosures`.
4. **Auth recovery:** If `notebooklm-mcp` reports auth errors, follow its `instructions.md` (`nlm login` or ask the user).

---

## 2. Automatic Pre-Submission & Bug-Freeness Audit Gate

**Run automatically and unconditionally BEFORE queuing ANY `sbatch`/`srun` job, invoking a script on a new `--dataset`/`--mode`/model pair, or committing code/test edits.** Treat any untouched `(script × dataset × mode)` pairing as unverified until audited end-to-end:

1. **Track status vs. active plan:** Classify work into **Active**, **Parallel/Low-cost**, **Gated**, and **Paused**. Never launch gated downstream sweeps before the upstream gate passes unless instructed. Check whether non-conflicting parallel tracks can run on idle GPUs.
2. **Recipe & plan compliance (verbatim from NotebookLM + official repo, §1):**
   - **Data/tokenization:** Verify splits, prompt/target formatting, step delimiters, special tokens / BPE merges, and unintended length/token shifts.
   - **Model/architecture:** Verify conditioning scope (chunk-local vs. causal vs. full-trace), LoRA `target_modules`/rank/alpha, projections, and heads.
   - **Training/budget:** Verify base model, epochs/updates, effective vs. micro batch size, LR/schedule, precision (`bf16`/`fp16`/`fp32`), explicit active `--recipe` (never silently defaulting new runs to `"legacy"`), and seeds (`>= 3` training seeds for cited tables; label `ddof=0` vs. `ddof=1` and spread type per §4.2).
   - **Gates/outputs:** Verify reconstruction gates fail non-zero (`ExitCode != 0` or skip guard), enforce **`gate_passed is not True`** (never `is False`), and use unique non-clobbering output/log paths.
   - **Evaluation protocol:** Verify required metrics (ceiling, TF, FR, E2E, decodability, error breakdowns, `#L`, KV cache, `bs=1` + batched latency) and splits (dev vs. official test vs. OOD).
3. **End-to-end bug-freeness:**
   - **Batching/padding/RoPE:** Verify `B > 1` matches `bs=1`, padding masks & explicit `position_ids` align, KV caches match, and active-length/stop slicing excludes trailing PAD/dummy steps from loss, generation, and probes.
   - **Leakage/shortcuts:** Verify no future-token leakage in encoders/compressors, proper target masking, and logic/synthetic shortcut audits.
   - **Precision/truncation/parsing:** Measure real tokenized lengths on the target dataset/split (`max_len`, `max_cot_len`, `max_q_len`, `max_new_tokens`), avoid scientific-notation truncation (exact `Decimal` checks where needed), and keep step/answer normalization consistent across splits.
   - **Checkpoints/caches/offline:** Verify backward-compatible loading, safe `resume_latest.pt` restore, complete cache keys, `mkdir(parents=True, exist_ok=True)`, and `HF_HUB_OFFLINE=1` / `HF_DATASETS_OFFLINE=1`.
   - **Parallel & Slurm safety:** Audit every invoked training/eval/probe/`.sbatch` entrypoint end-to-end; verify disjoint output/cache paths, matching CLI flags, env/model mirrors, Unix `LF`, and `--dependency=afterok` / resume chains.
   - **Tests before `sbatch`:** Update targeted `pytest` tests for newly exercised paths/failure modes, sync to `aida`, verify `md5sum`, and pass `pytest -q` locally **and** on `aida` **before calling `sbatch`**. Summarize the audit alongside submitted JobIDs.

---

## 3. Remote Execution via `ssh aida` (Slurm)

Compute runs on Cornell CAC Slurm via `ssh aida` (`~/what-makes-a-good-latent-thought`).

1. **Sync & verify checksums first:** Local edits do not auto-sync to `aida` (nor vice versa). Always `scp`/`rsync` explicitly and verify `md5sum` parity (and `git status`) before launching jobs, auditing live runs, or editing `results_log*.md` (§5.4).
2. **Never run heavy compute on the login node:** Use `sbatch` for training/evals and `srun` for quick CPU/data checks. Always submit to `-p full --qos=normal -A allaccess` (not `regular`). Follow existing `.sbatch` headers (CUDA module, `~/.venvs/dlm/bin/activate`, mirror paths, `PYTHONUNBUFFERED=1`, offline vars, allocator flags).
3. **Inspect capacity & match `--gres`:** Check `sinfo -N -o '%N %P %T %G %m %e'`, `scontrol show node <node>`, and `squeue`. Specify exact GPU type (`gpu:a100:1` or `gpu:3g.40gb:1` for multi-model/BF16 LLM jobs; `gpu:v100:1` for synthetic/probe/16 GB-safe runs). Never request generic `gpu:1`. Avoid blocking scarce GPUs with low-priority work when V100/MIG slices are idle.
4. **Dependencies & monitoring:** Chain pipelines with `sbatch --parsable --dependency=afterok:<jobid>`. Monitor via `squeue -u $USER`, `sacct -S today -u $USER`, `scontrol show job <id>`, and both `logs/*.out` and `logs/*.err`. A job passes only after confirming `ExitCode 0:0`, clean `.err`, and valid output JSONs/gate status.

---

## 4. Results Log & Experiment Verification Policy

`results_log.md` is the **canonical truth source for active metrics**. Superseded/invalidated entries belong **verbatim** in `results_log_archive.md` (zero deleted provenance — never cite archived or quarantined rows as active). Follow all six rules before editing `results_log.md` or citing any metric:

1. **Raw disk artifacts win:** Inspect (a) Slurm `.out`/`.err` (`Namespace(...)` header, eff-bs, LR, LoRA targets/rank/alpha, updates, epochs, `--recipe`, seed, datasets; zero uncaught tracebacks/skips), (b) `sacct -j <jobid> --format=JobID,JobName,State,ExitCode,Elapsed,NodeList` (`ExitCode 0:0`; live `squeue`/`scontrol` for pending/running), and (c) raw `outputs/**/*.json|.txt` (recompute means, stds, deltas, ratios, counts directly). Disclose any disagreement with `.py` defaults or prose.
2. **Full metadata on every row/entry:** Never log a bare number. State: exact metric definition (micro/macro, exact/regex, parser version, pre/post-proj, level); exact `n`/denominator (note excluded/empty/malformed/dedup counts); variance convention (**`ddof=0`** vs. **`ddof=1`**, training-seed vs. eval-seed vs. bootstrap; list per-seed values when wide, bimodal, or `n_seeds <= 3` on headlines; never mix `ddof` silently); recipe/version & rescore provenance (`faithful` vs. `legacy`, regex/Decimal tag); hardware/dtype/batch (`A100 80GB PCIe` vs. `MIG 3g.40gb` vs. `V100`, `BF16`/`FP16`/`FP32`, `bs=1` vs. batched, device-matched flag); *"what it measures"* vs. *"what it does NOT prove"*; and JobID(s) (or `[PENDING — job_id]`) + `outputs/...` path(s).
3. **Canonical & plan faithfulness:** Check NotebookLM (`Research`, §1), official Git repos (with commit SHA & deltas), and `## External Recipe & Split Disclosures`. Propagate active `--recipe` explicitly, enforce **`gate_passed is not True`**, disclose external parity deltas, and tag exploratory/side pilots **`[POST-PLAN EXTENSION]`** (never synced to `/home/justin/good-latent-thought`).
4. **Never overwrite or leave stale numbers behind:** Archive superseded/invalidated rows verbatim to `results_log_archive.md` (with date, JobID, commit, reason). Quarantine temporarily retained non-faithful rows under `## Legacy <Method> (Non-Faithful — Pending Replacement)`. Mark awaiting-replacement active cells `[PENDING — job_id]`. Reconcile Queue Snapshot, Changelog, Tables, Claim Ledger, and External Disclosures in lockstep, flagging any stale embedded JSON constants.
5. **Evidence-or-`UNVERIFIED`:** Every `"verified"`, `"clean"`, `"exact"`, `"reproduced"`, or `"PASS"` claim requires session-inspected evidence (`file:line`, raw stdout/`sacct`, checksum, or JSON value). Never invent or memory-fill numbers/IDs/SHAs/citations; mark unconfirmed items `UNVERIFIED` or `BLOCKED`.
6. **Checks, anonymization & sync:** Before finalizing any `results_log.md` edit: run `scripts/verify_results_log.py` (+ spot-checks, metadata/consistency/diff review); before touching `/home/justin/good-latent-thought`, run:
   ```bash
   grep -rniE 'justin|/home/|/scratch/|/lustre/|/share/|aida|cac\.cornell|cornell|allaccess|sbatch|slurm|c00[0-9]{2}|gpu-[0-9a-f-]+|results_log|what-makes-a-good-latent-thought|yingheng|isjakewong|@[a-z0-9.-]+\.(edu|com)|\b1[0-9]{6}\b' <candidate_paths>
   ```
   and strip every real personal/collaborator/email/cluster/node/GPU-UUID/`.sbatch`/JobID/internal-repo/path leak; verify exact WSL ↔ `aida` `md5sum` parity on `results_log*.md` (§5.4).

---

## 5. Synchronization Invariant (Plan-Verified Gate for Public Repo)

1. **Local dev repo (`/home/justin/what-makes-a-good-latent-thought`):** Always keep code, tests, `.sbatch`, `AGENTS.md`, `results_log.md`, and `results_log_archive.md` here; commit intentional changes cleanly (no scratch/plot clutter) and push to `origin main`.
2. **Clean public repo (`/home/justin/good-latent-thought` — CONDITIONAL):** Before syncing ANY file or result here, verify against Yingheng's canonical plan markdowns and emails in NotebookLM (`Research`) that it is explicitly planned (not `[POST-PLAN EXTENSION]`, exploratory, unapproved, or paused).
   - If plan-verified: port only shared code/tests/scripts/configs (strip cluster paths, `.sbatch`, `AGENTS.md`, `results_log*.md`, internal specs), update `README.md` with §4-verified numbers, pass the §4.6 `grep -rniE` anonymization scan, verify `pytest -q`, commit, and push `origin main`.
   - Otherwise: leave `/home/justin/good-latent-thought` untouched.
3. **Remote cluster (`aida:~/what-makes-a-good-latent-thought`):** Always mirror Python source, tests, `.sbatch`, `AGENTS.md`, `results_log.md`, and `results_log_archive.md` with exact `md5sum` parity.
4. **Canonical log (`results_log.md` + `results_log_archive.md`):** Both WSL and `aida` copies must stay byte-for-byte identical (`md5sum`) at all times.
   - Before reading/citing/editing: compare `md5sum` on both sides. If different, never blindly overwrite — run `diff -u`, inspect mtimes and raw cluster JSONs, merge all verified non-conflicting updates (ask if ambiguous), and never drop entries.
   - After any edit: pass §4 checks, mirror via `scp`/`rsync`, confirm matching `md5sum` on both sides before ending the turn, and explicitly flag if `aida` is unreachable. Keep numbers identical across raw JSONs, `results_log.md`, and (for plan-verified results only) `good-latent-thought/README.md`.

---

## 6. Mandatory Pre-Run & Pre-Log Routine (Code-Enforced)

Run on every new task, training run, eval, ablation, or script (full 4-pillar milestone audit: [docs/prompts/full_results_audit.md](docs/prompts/full_results_audit.md); interactive checklist skill: `.agents/skills/results-truth-gate/SKILL.md`).

1. **Pre-Run Gate (BEFORE compute):** Read [docs/spec_contract.md](docs/spec_contract.md) and NotebookLM `Research` (`85b69393-908c-4b0a-9830-e01fce62be18`) for new methods/baselines/metrics/prompts. Verify active `--recipe`, `payload.get("gate_passed") is not True` (`>= 0.95`), `assert_disjoint_splits()` + shortcut audit, zero truncation/leakage/KV bugs, Unix `LF` on `.sh`/`.sbatch`, realistic wall time + `MAX_RUN_MIN`, and passing `pytest`. Tag explorations `[POST-PLAN EXTENSION]`. Register planned runs in `results_log.md` as `[PENDING — job_id]` before launching.
2. **Post-Run / Pre-Log Gate (BEFORE logging):** Verify directly from `.out` `Namespace(...)`, `sacct` `ExitCode 0:0`, and raw `outputs/**/*.json|.txt`. Include full metadata, *"what it measures"* vs. *"what it does NOT prove"*, `n`, `ddof`, spread type, recipe, GPU/dtype, and `bs=1`/batched. Archive/quarantine superseded rows immediately; enforce `Evidence-or-UNVERIFIED`. Run `python3 scripts/verify_results_log.py` (`--check-sacct` on `aida`), run §4.6 `grep -rniE` before touching `good-latent-thought`, and confirm WSL ↔ `aida` `md5sum` parity on `results_log.md`, `results_log_archive.md`, and `AGENTS.md`.
3. **Code-Enforced Gate:**
   - [scripts/verify_results_log.py](scripts/verify_results_log.py) (read-only, non-zero on fail) checks banned strings above `## Legacy CODI`, `*_INVALID_*` paths, malformed backticks, `outputs/` path presence, `±` `ddof`/spread-type metadata, table GPU/dtype/`bs` context, canonical split sizes, local Slurm `.out`/`.err` sanity (missing logs or manifest files block by default), `configs/verified_checkpoints.sha256` (when present), optional `--pre-run` `.sbatch`/`.sh` LF check, `--check-sacct` for active IDs, live labels and completed exit codes, and optional `--check-public-repo` anonymization scan.
   - `.githooks/pre-commit` runs `scripts/verify_results_log.py --source-only --staged` whenever `results_log.md` is staged (enabled via `git config core.hooksPath .githooks`).

Use `--source-only` only for checkout checks where logs or weights are stored remotely. It cannot be combined with `--check-sacct`. Artifact-host verification remains mandatory before citation. Explicit missing-header disclosures do not certify a run.
