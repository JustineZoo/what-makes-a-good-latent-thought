# AGENTS.md

Operational guide for agents working on this repository. Keep instructions durable: always discover current plans, checkpoints, and cluster state dynamically rather than assuming prior runs or hardware availability.

---

## 1. Source of Truth: NotebookLM (`notebooklm-mcp`) & Official Paper Repos

The canonical project knowledge lives in the user's **Research** notebook accessed through `notebooklm-mcp` — containing **the experiment plans, collaborator emails/directives, and the corresponding research papers** (baseline methods, benchmarks, cited tables, and equations).

1. **Discover the notebook:** Call `notebook_list` and locate the `"Research"` notebook (do not hardcode stale source lists).
2. **Locate active sources:** Call `notebook_get` on the Research notebook and `note(action="list")` to inspect available sources/notes — including the latest experiment plan markdown source (e.g., `*experiment_plan*.md`, `*plan*.md`, or the most recently modified roadmap document), relevant emails/directives, and any research paper PDFs/sources relevant to the current task.
3. **Read verbatim:** Always fetch plan documents, emails, and relevant paper sections with `source_get_content(source_id=...)` so exact recipes, equations, hyperparameters, published numbers, thresholds, gates, and paused items are preserved without AI paraphrasing or memory drift.
4. **Compare paper implementations against the official/faithful Git repo:** Whenever implementing, reproducing, auditing, or comparing against a method, baseline, metric, or benchmark from a paper, **always inspect the authors' official (or canonical faithful) Git repository in addition to the paper text**. Verify exact parity line-by-line (dataset repo/split/fields, prompt/BOS/delimiter/special-token formatting, loss terms & masking, architecture & trainable vs. frozen parameters, LoRA targets/rank/alpha, optimizer/LR/schedule/warmup/effective batch size, epochs, decoding/stopping/logit-slicing, and dtype/precision), record the repo commit SHA when inspected, and **explicitly document every paper-vs.-official-repo and ours-vs.-official-repo discrepancy** (e.g., in `results_log.md` `## External Recipe & Split Disclosures`).
5. **Auth recovery:** If `notebooklm-mcp` returns an auth error, follow its `instructions.md` (`nlm login` in terminal, or ask the user if interactive login is needed).

---

## 2. Automatic, Unconditional Pre-Submission & Bug-Freeness Audit Gate

**Run this audit automatically and unconditionally — without waiting for the user to ask — before adding or queuing ANY `sbatch`/`srun` job, invoking an existing script on a new `--dataset`/`--mode`/model combination, or committing code/test edits.** Never run `sbatch` first and audit afterward; treat any untouched script/dataset/mode pairing as unverified until audited end-to-end:

1. **Check track status against the active plan:**
   - Separate work into **Active**, **Parallel / Low-cost**, **Gated** (requires an upstream pass criterion), and **Paused**.
   - Never launch gated downstream sweeps before the upstream gate passes unless explicitly instructed.
   - When primary runs are executing or waiting on scarce GPUs, check whether non-conflicting parallel tracks (e.g., data/shortcut audits, mechanism controls, unified probes, or smaller-GPU baselines) can run simultaneously on idle resources.
2. **Audit recipe & plan compliance line-by-line (verbatim from NotebookLM — plan, emails, and relevant papers — plus the official Git repo for paper methods/baselines, §1):**
   - **Data & tokenization:** Verify dataset splits, prompt/target formatting, step delimiters, special tokens / BPE merge behavior, and whether variants unintentionally alter token content or sequence length.
   - **Model & architecture:** Verify conditioning scope (e.g., chunk-local vs. causal vs. full-trace), LoRA `target_modules` / rank / alpha, latent projections, and head architecture.
   - **Training & budget:** Verify base model, epochs/updates, effective vs. micro batch size, learning rate / schedule, precision (`bf16`/`fp16`/`fp32`), active `--recipe` (never silently defaulting a new run to `"legacy"`), and seeds (`>= 3` training seeds for cited tables; label `ddof=0` vs. `ddof=1` and training-seed vs. eval-seed spread per §4.2).
   - **Gates & outputs:** Verify reconstruction/validation gates are actually enforced (`ExitCode` != `0` or skip guard on gate failure, since some trainers save checkpoints even when failing), enforce **`gate_passed is not True`** (never `is False`, which silently accepts `None`/missing keys), and ensure output/log paths are unique and never clobber earlier runs.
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

1. **Sync & verify checksums before acting:** Local workspace edits do **not** automatically appear on `aida` (and edits made directly on `aida`, such as to `results_log.md`, do not automatically appear in WSL). Always sync updated files explicitly (`scp`/`rsync`) and verify `md5sum` parity (and `git status`) before launching jobs, auditing what a running job executed, or editing `results_log.md` / `results_log_archive.md` (see §5.4).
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

## 4. Results Log & Experiment Verification Policy

`results_log.md` is the **canonical truth source for active metrics**. Historical, invalidated, or superseded entries belong **verbatim** in `results_log_archive.md` (zero deleted provenance — never cite archived or quarantined rows as active claims). Apply all six steps below before adding, modifying, or refreshing **any** entry in `results_log.md` (tables, queue snapshot, changelog, claim ledger, or disclosures), and before repeating any metric in reports or downstream docs.

1. **Verify from raw disk artifacts — never summaries, memory, or `.py` defaults.**
   - Inspect all three raw sources for every completed run:
     - **Slurm `.out`/`.err` logs:** read the actual printed `Namespace(...)` header (effective batch size = micro × grad-accum × world size, LR, LoRA `target_modules`/rank/alpha, update denominator, epochs, `--recipe`, seed, dataset/split paths, optional module flags), and confirm zero uncaught tracebacks, silent skips, or fallback warnings in `.err`.
     - **Scheduler truth:** run `sacct -j <jobid> --format=JobID,JobName,State,ExitCode,Elapsed,NodeList` and confirm **`ExitCode 0:0`** (and matching runtime/node). For in-flight or queued runs, report live `squeue`/`scontrol` state rather than copying stale snapshots.
     - **Raw output files:** inspect `outputs/**/*.json` or `.txt` (and any referenced cache/audit JSONL). Recompute or spot-check derived means, stds, percentage-point deltas, ratios, and counts directly from raw per-seed values rather than copying prose summaries.
   - If a logged `Namespace(...)` or JSON disagrees with current `.py` defaults or prior `results_log.md` prose, **the raw artifact wins** — verify which script/commit actually ran and document the discrepancy instead of silently rewriting.

2. **Require full metadata on every row/entry.**
   Never log a bare number. Every row/entry (via table columns, footnotes, or adjacent disclosures) must explicitly state:
   - **Exact metric definition:** micro vs. macro, exact match vs. normalized/regex-parsed (note parser/regex version and answer-only vs. trace fallback rules), pre- vs. post-projection (for hooks/probes/edits), and level (token / step / problem / trace).
   - **Exact denominator / `n`:** flag any subset, excluded/empty/malformed traces, deduplicated count, or non-standard split size relative to external papers.
   - **Variance convention:** explicitly label **`ddof=0`** (population std) vs. **`ddof=1`** (sample std), and **training-seed** vs. **eval-seed** vs. bootstrap spread. List individual **per-seed values** whenever spread is wide, bimodal, or `n_seeds <= 3` on a headline comparison, and never silently mix `ddof` conventions within a table.
   - **Recipe / version & rescore provenance:** `faithful` vs. `legacy`, checkpoint/model tag, and any post-hoc rescore tag (e.g., fixed regex, exact `Decimal`).
   - **Hardware, precision & batch mode:** GPU type (e.g., `A100 80GB PCIe`, `MIG 3g.40gb`, `V100`), dtype (`BF16` vs. `FP16` vs. `FP32`), and batch mode (`bs=1` vs. batched; note whether latency/KV comparisons are device-matched).
   - **Interpretation & limits:** explicitly separate **"what it measures"** from **"what it does NOT prove"** (proxy/fallback behavior, shortcut/tiling status, latent/std collapse, truncation caps, precision/scientific-notation caveats, and unverified external baselines).
   - **Provenance pointers:** Slurm JobID(s) (or `[PENDING — job_id]`) and authoritative `outputs/...` path(s).

3. **Check canonical & plan faithfulness before logging new methods or baselines.**
   - Read Yingheng's canonical plan/directives, emails, **and corresponding research papers** verbatim in NotebookLM (`Research` notebook, §1) — and for any method/baseline from a paper, **compare our code against the official/faithful Git repo** (recording commit SHA and any paper-vs.-repo discrepancy) — together with `results_log.md` `## External Recipe & Split Disclosures` for external baseline deltas.
   - Verify that every new dataset, model, caller, or evaluator:
     - handles the active **`--recipe`** cleanly (explicit propagation; never silently defaulting new training/eval runs to `"legacy"`, while preserving explicit `"legacy"` loading only for historical comparisons),
     - enforces **`gate_passed is not True`** (never `is False`, which silently accepts `None`, missing keys, or invalid metadata), and
     - documents every external-baseline parity delta (split sizes, source HF dataset/revision, prompt/BOS/delimiter format, LoRA targets, epochs, decoding mode, dtype).
   - Label intentional explorations, diagnostics, or side pilots as **`[POST-PLAN EXTENSION]`** so they are never conflated with baseline plan items (and never synced to `/home/justin/good-latent-thought` — see §5.2).

4. **Never overwrite or silently leave stale numbers behind.**
   - **Archive verbatim:** move superseded, corrected, or invalidated rows and prose **verbatim** into `results_log_archive.md` with original date, JobID(s), commit/source, and reason for supersession/invalidation. Never delete provenance or retroactively alter archived numbers.
   - **Quarantine pending replacements:** if historical rows must stay visible briefly for before-vs-after comparison, move them out of active tables into a quarantined bottom section (e.g., `## Legacy <Method> (Non-Faithful — Pending Replacement)`) with an explicit *"Do not cite as active"* banner.
   - **Mark pending rows explicitly:** replace invalidated/awaiting-replacement active cells with **`[PENDING — job_id]`** (or `[PENDING — <reason>]` if not yet queued) rather than leaving stale numbers in active rows next to a disclaimer footnote.
   - **Update in lockstep:** whenever any metric changes, reconcile `Current Queue Snapshot`, `Recent Changelog`, `Tables`, `Claim Ledger`, and `External Recipe & Split Disclosures` together, and flag any saved `outputs/*.{json,txt}` files that still retain stale embedded constants.

5. **Evidence-or-`UNVERIFIED`.**
   - Every claim of `"verified"`, `"clean"`, `"exact"`, `"reproduced"`, or `"PASS"` must include **session-inspected evidence**: exact `file:line` quotes, raw stdout / `sacct` output, checksums, or JSON values read **in this session**.
   - Never invent, extrapolate, or memory-fill JobIDs, metrics, denominators, p-values, hashes, commit SHAs, or citations.
   - Mark any unconfirmed item **`UNVERIFIED`** or **`BLOCKED`** (naming the missing evidence or blocker). Treat numbers carried over from earlier logs without re-reading raw artifacts as attributed prior logs, never newly verified.

6. **Run the automated checks, anonymization gate & sync before finalizing.**
   Before finalizing **any** `results_log.md` edit:
   - **Verification checks:** run any repo log-verification checks present, and verify raw-JSON spot-checks, metadata/`ddof`/denominator completeness, cross-section consistency with zero active stale/contradictory claims, clean archive/pending tags, and `diff` review; fix or explicitly report every failure.
   - **Anonymization gate before touching `/home/justin/good-latent-thought`:** run a case-insensitive regex scan on all candidate files/diffs:
     ```bash
     grep -rniE 'justin|/home/|/scratch/|/lustre/|/share/|aida|cac\.cornell|cornell|allaccess|sbatch|slurm|c00[0-9]{2}|gpu-[0-9a-f-]+|results_log|what-makes-a-good-latent-thought|yingheng|@[a-z0-9.-]+\.(edu|com)|\b1[0-9]{6}\b' <candidate_paths>
     ```
     Manually review every match (ignoring benign false positives such as paper IDs or non-JobID integers) and strip any personal, collaborator, email, cluster/node/GPU-UUID, `.sbatch`, JobID, internal-repo, or absolute-path leakage before copying, committing, or pushing.
   - **WSL ↔ `aida` parity:** verify exact byte-for-byte matching `md5sum` on `results_log.md` (and `results_log_archive.md` whenever edited) across both sides before ending the turn or reporting results (see §5.4).

---

## 5. Synchronization Invariant (With Plan-Verified Gate for the Clean Public Repo)

Keep artifacts synchronized at the end of every coding change, script addition, experiment check, or `results_log.md` update under the following conditional rule:

1. **Local dev repo (`/home/justin/what-makes-a-good-latent-thought`):** Always sync here. All code, tests, `.sbatch` scripts, `AGENTS.md`, `results_log.md`, and `results_log_archive.md` live here; commit intentional changes cleanly (never stage local scratch/packaging/plot clutter) and push to `origin main`.
2. **Clean public repo (`/home/justin/good-latent-thought` — CONDITIONAL, Plan-Verified Only):**
   - **Pre-sync verification gate:** Before syncing ANY code, test, script, config, or `README.md` result to `/home/justin/good-latent-thought`, **verify against Yingheng's canonical experiment plan markdowns and emails in NotebookLM (`Research` notebook)** that the change or result is **explicitly part of Yingheng's plan** (not a `[POST-PLAN EXTENSION]`, personal test, exploratory diagnostic, unapproved pilot, or paused track).
   - **If verified as part of Yingheng's plan:** Port only the plan-verified shared code/tests/scripts/configs (keeping cluster-specific paths, `.sbatch` scripts, internal tracking files, `AGENTS.md`, `results_log.md`, `results_log_archive.md`, and internal specs excluded/stripped), update `README.md` with those §4-verified results, **pass the case-insensitive `grep -rniE` anonymization check (§4.6)**, verify `pytest -q`, commit, and push to `origin main`.
   - **If NOT verified as part of Yingheng's plan (or if it is a `[POST-PLAN EXTENSION]` / exploratory test / pilot on your end):** **Do NOT sync to `/home/justin/good-latent-thought`** — sync everywhere else (local dev repo, `aida`, and `results_log.md`) and leave `/home/justin/good-latent-thought` untouched.
3. **Remote cluster (`aida:~/what-makes-a-good-latent-thought`):** Always mirror all updated Python source, tests, `.sbatch` scripts, `AGENTS.md`, `results_log.md`, and `results_log_archive.md` with exact `md5sum` parity.
4. **Canonical log (`results_log.md` + `results_log_archive.md` — mandatory WSL ↔ `aida` parity at all times):**
   - Both copies — WSL `/home/justin/what-makes-a-good-latent-thought/results_log.md` and `aida:~/what-makes-a-good-latent-thought/results_log.md` (and `results_log_archive.md` whenever created or edited) — **must remain byte-for-byte identical (`md5sum` parity) at all times**, covering **every** update (`Queue Snapshot`, `Changelog`, `Tables`, `Claim Ledger`, `External Recipe & Split Disclosures`, archived/quarantined rows, audit corrections, and `[PENDING]` refreshes), regardless of which side was edited first.
   - **Before reading, citing, or editing `results_log.md` (or `results_log_archive.md`):** Compare `md5sum` on both WSL and `aida`. If hashes differ, **never blindly overwrite either side** — run `diff -u` first, inspect mtimes and authoritative cluster JSON outputs, merge all newer/non-conflicting verified updates into one unified file (asking the user if a conflict is genuinely ambiguous), and never discard entries from either copy.
   - **Immediately after ANY edit to `results_log.md` (or `results_log_archive.md`, on WSL or `aida`):** Pass the §4 verification checks, mirror the file to the other side (`scp`/`rsync`), re-run `md5sum` on **both** paths to confirm exact equality before ending the turn or reporting results, and explicitly flag the unsynced state if `aida` is unreachable (never assume parity silently).
   - Keep numbers identical across raw cluster JSON outputs, `results_log.md`, and (for plan-verified results only) `good-latent-thought/README.md`.

---

## 6. Mandatory Pre-Run & Pre-Log Routine (Code-Enforced)

Run this routine on **every** new task, training run, eval, ablation, or script (if `GEMINI.md`/`CLAUDE.md` symlinks are added, keep them pointing here). Full 4-pillar milestone audit (pre-advisor / pre-submission only): [docs/prompts/full_results_audit.md](docs/prompts/full_results_audit.md).

1. **Pre-Run Gate (BEFORE launching compute):**
   - Read [docs/spec_contract.md](docs/spec_contract.md) and query the NotebookLM `Research` notebook (`85b69393-908c-4b0a-9830-e01fce62be18`) when adding any new method, baseline, metric, or prompt.
   - Verify active `--recipe` handling across **all** downstream callers, `payload.get("gate_passed") is not True` (`>= 0.95` step-exact gate), `assert_disjoint_splits()` + shortcut audit for datasets, zero truncation / leakage / KV-cache bugs, Unix `LF` endings on `.sh`/`.sbatch`, realistic Slurm wall time + `MAX_RUN_MIN` checkpoint-resume slices, and passing targeted `pytest` / smoke tests.
   - Label intentional explorations **`[POST-PLAN EXTENSION]`** (never conflating them with required plan items or syncing them to `/home/justin/good-latent-thought`).
   - Register the run in `results_log.md` as `[PENDING — job_id]` with planned implementation details (`file:line`, recipe, split `n`, seeds, GPU/dtype/batch mode) **before** launching — never overwrite a certified row.

2. **Post-Run / Pre-Log Gate (BEFORE writing ANY result into `results_log.md`):**
   - Verify directly from raw disk artifacts (`.out` `Namespace(...)` header, `sacct` `ExitCode 0:0`, raw `outputs/**/*.json` or `.txt`) — never summaries or `.py` defaults.
   - Include full metadata, plain-code implementation ref, *"what it measures"* vs. *"what it does NOT prove"* (proxy/fallback/collapse/significance caveats), `n`/denominator, `ddof=0` vs. `ddof=1`, training-seed vs. eval-seed, recipe, GPU/dtype, and `bs=1` vs. batched.
   - Archive/quarantine superseded or invalidated rows verbatim into `results_log_archive.md` (or `## Legacy CODI`) immediately; enforce `Evidence-or-UNVERIFIED` on every claim.
   - Run `python3 scripts/verify_results_log.py`, run the §4.6 case-insensitive `grep -rniE` anonymization check before touching `good-latent-thought`, and verify matching WSL ↔ `aida` `md5sum` on `results_log.md`, `results_log_archive.md`, and `AGENTS.md`.

3. **Code-Enforced Gate:**
   - [scripts/verify_results_log.py](scripts/verify_results_log.py) (read-only, non-zero on failure) checks banned stale strings above `## Legacy CODI`, `*_INVALID_*` paths, malformed backticks, `outputs/` path presence, `±` `ddof` + spread-type metadata, table GPU/dtype/`bs` context, canonical split sizes, local Slurm `.out`/`.err` sanity, `configs/verified_checkpoints.sha256` (when present), and optional public-repo anonymization scan (`--check-public-repo`).
   - `.githooks/pre-commit` runs `scripts/verify_results_log.py --staged` whenever `results_log.md` is staged (enabled via `git config core.hooksPath .githooks`).

