# Experiment Spec Contract

Concise 1-page anchor for active, non-superseded project rules. Canonical full text lives in the NotebookLM **Research** notebook (`85b69393-908c-4b0a-9830-e01fce62be18`: `next_phase_experiment_plan (3).md`, `paper_outline_reframe.md`, plus cited paper PDFs and official Git repos). Always re-read verbatim sources before adding a new method, baseline, metric, or prompt.

## Track Status
- **Active (Track M — Method paper):**
  - M1 (`R=1` chunk-local two-stage, CoLaR-recipe generator): **Accepted for progression on Dec 3**. The dev step gate passed and the historical Stage-2 summary printed FAIL against the approximate test target. See Table 5 for the raw reconstruction and generated answers.
  - M2 (matched-latent `c ≈ 5`, `3 ep`, 7-module LoRA, 3 seeds): **PASSED** (`Compute-Aware Codec-Gen` / `route_b` `12/4`: `35.86 ± 0.46%` vs. `CoLaR c=5` `25.57 ± 0.24%` [`+10.29 pp`] and `CoLaR c=4` `27.65 ± 0.43%` [`+8.21 pp`]; historical gate adjusted `+8.00 → +7.50` after initial `+7.96` check).
  - M3 (10-ep GSM8K-Aug + OOD math, 15-ep ProntoQA-NL v2 & ProsQA, Llama-3.2-1B-Instruct): **IN PROGRESS**. Use the [current queue](../results_log.md#current-queue-snapshot-2026-12-28) and Tables 7–8 for completion and parser status. The ProsQA CODI cohort is incomplete after collapse. Keep historical and corrected protocols separate. The [M3 implementation register](codi_protocol.md#m3-execution-and-verification) binds each new GSM8K seed to protocol v2. Treat ProsQA as shortcut-sensitive and exclude the collapsed ProntoQA CODI baseline from the summary.
- **Parallel / Completed (Track A — Analysis fallback, reused by Track M):**
  - Unified 4-layer tied-embedding CoLaR probe (`c ∈ {1,2,3,5}`), step-count/C1/LoRA data audits, C3a synthetic mechanism controls (BBH R32K8, 25k), C1 3-seed identical-token check (`c=2, 3`).
- **Optional per experiment plan** — `causal_q` may attend to the question and preceding steps only. The historical question truncation is specific to that pilot.
- **`[POST-PLAN EXTENSION]` (do NOT sync to `/home/justin/good-latent-thought`):**
  - Surprisal / Tail-Surprisal / PeakDual / `nl_clause_pd` (`clause_delimited=True` uses `'='` delimiter heuristic — disclose explicitly), Rank-4 Pareto (`8/8, 8/3, 16/5`), scheduled-stop 1-ep pilots, causal audit (`§8d`), Step-2 multi-slot redundancy audit (`§8e`), V100 FP16 semantic/GSM-Symbolic audits (incl. **`1156342`** `s0` replication, `faithful_e2e=74.12%` vs BF16 `73.75%`; **`1160257–1160260, 1160274`** full `apple/GSM-Symbolic` `main/test` `n=5,000` on `24/24` Table 8 + `sched_*` checkpoints: `CoT 45.77%`, `Route B 27.65%`, `Token-MTP 27.56%`, `CoLaR+CA 24.87%`, `CoLaR c=4 21.63%`, `CoLaR c=5 17.27%`, `No-CoT 12.70%`), verifier risk-coverage / cascade pilots.
- **Paused:** Phase 2b (frozen-codec confirmation), 3B/8B scaling, C2/C3a on LLM, extra C1 tweaks, whole-trace LLM diffusion, GRU/EntitySlot buffers, S5–S10 scaling, 5-seed runs, `D > 12` sweeps.

## Mandatory Training & Evaluation Invariants
- **Base model & LoRA (Track M):** `meta-llama/Llama-3.2-1B-Instruct`, LoRA `r=128, α=32`, 7 modules (`q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj`). Phase 2a/2c historical baselines used `q_proj,v_proj` only.
- **Reconstruction gate:** Stage-1 codecs must pass `>= 0.95` step-exact dev reconstruction before training any generator; loaders must reject **`payload.get("gate_passed") is not True`**. Report the ceiling alongside every generation result.
- **Dataset integrity & splits:** Always enforce `assert_disjoint_splits()` + prompt-only shortcut audits on logic datasets before training.
  - Synthetic: fixed `n=2,048` (`3 train seeds × 3 eval seeds` where cited).
  - GSM8K-Aug (`whynlp/gsm8k-aug`): test `n=1,319` (`1,301` non-empty-step subset for probe).
  - OOD math: SVAMP test `n=300`, MultiArith test `n=180` (`178` unique), GSM-Hard `n=1,319` (`reasoning-machines/gsm-hard`, exact `Decimal` formatting).
  - Logic: ProntoQA-NL v2 `9,000/200/800` (clean disjoint, shortcut `PASS`); ProsQA `17,886/300/500` (disjoint, shortcut **`FAIL`** `66.20%` test — disclose).
- **Seeds & variance:** Cited table cells require `>= 3` training seeds. Label every `±` explicitly as **`ddof=0`** (population) or **`ddof=1`** (sample) and as **training-seed**, **eval-seed**, or **per-example** spread. List individual per-seed values when `n_seeds <= 3` on headline comparisons or when clustered/wide.
- **Required metrics:** E2E answer accuracy, ceiling, TF, FR, decodability (`StepFullDecod`, `ProbAllSteps`, `ValidStep`), error breakdowns, `#L`, KV cache (KB), and latency (`bs=1` + batched, device/dtype explicitly disclosed).
- **Recipes & precision:** Pass `--recipe` explicitly (`faithful` default for new CODI runs; `legacy` only for backward-compatible loading). Disclose any V100 FP16 vs A100 BF16 mixing. Keep Unix `LF` endings on `.sh`/`.sbatch`.

## Canonical External Recipe & Split Disclosures
- **CODI (`zhenyi4/codi` `2c23146`, `2502.21074v3.pdf`):** Faithful recipe uses `Eff=128`, `lr=8e-4`, `wd=0.1`, `warmup=0.03`, cosine, `max_grad_norm=2.0`, `LoRA dropout=0.1`, `β=20` (paper App. A `"γ"` typo), `prj_dim=2048`, 17/17-layer KD (incl. layer 0), `include_last_cot=False`, BOS-prepended prompt, `"The answer is: "` for the answer target. See [the protocol comparison](codi_protocol.md) for versioned filtering, remainder weights and logit slicing. Keep faithful v1 and v2 results separate. Legacy checkpoints remain quarantined.
- **CoLaR (`xiaomi-research/colar` `4d8aced`, `2505.16552v6.pdf`):** Our M3 `m3_colar7` (`33.74%`) differs from paper Table 1 (`26.8%`) on fresh init, fixed `c=5`, 7-mod LoRA (`dropout=0.05`), greedy decode (`max_new=24`), `10 ep` vs `50 ep`, `V100 FP16`, clamped `log_std`, and isolated Chunk-0 `'###'`. `entropy_weight=-1e-6` matches released `colar_best.ckpt` `hparams.yaml:54`.
- **Coconut:** `45.3%` is CODI's reproduction (via Chen et al., 2025 Survey Table 1, `2505.16782v3`); CoLaR Table 1 reports `23.1 ± 0.28%`; Zheng et al. (`2612.26220v1`) reports `35.63%`.
- **OOD splits & HF pinning (`65d2632`):** SVAMP `n=300` (vs `1,000` upstream); MultiArith `n=180` (matches `codi/test.py:114-115`; CODI paper Table A2 prints `500`); GSM-Hard `reasoning-machines/gsm-hard` (`input`/`target`) vs official `codi/test.py` `juyoung-trl/gsm-hard` (`instruction`/`response`; live parity across all `1,319` rows: `q_diff=0, target_str_diff=0`). Default HF `revision=` pins enforced in `dlm/data/gsm8k_aug.py` (`whynlp/gsm8k-aug` `62440e94…`, `whynlp/gsm8k-aug-nl` `88f8ada3…`), `dlm/data/ood_math.py` (`ChilleD/SVAMP` `5e0bf1e5…`, `reasoning-machines/gsm-hard` `960448f7…`, `ChilleD/MultiArith` `144d44c3…`), and optional `revision=` arg in `dlm/data/prosqa.py`.

## Public Repo Sync Boundary (`/home/justin/good-latent-thought`)
- Sync **only** plan-verified shared code/tests/scripts/configs and §4-verified results.
- Never sync `[POST-PLAN EXTENSION]` items, `.sbatch` scripts, `AGENTS.md`, `results_log*.md`, `docs/`, or personal/cluster identifiers.
- Mandatory case-insensitive `grep -rniE` anonymization scan (plus HF handle & git author metadata check) before any public release or push.
