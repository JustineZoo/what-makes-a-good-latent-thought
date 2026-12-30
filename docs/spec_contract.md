# Experiment Spec Contract

Concise 1-page anchor for active, non-superseded project rules. Canonical full text lives in the NotebookLM **Research** notebook (`85b69393-908c-4b0a-9830-e01fce62be18`: `next_phase_experiment_plan (3).md`, `paper_outline_reframe.md`, plus cited paper PDFs and official Git repos). Always re-read verbatim sources before adding a new method, baseline, metric, or prompt.

## Track Status
- **Active (Track M — Method paper):**
  - M1 tests a chunk-local codec at `R=1` with a CoLaR generator. The December progression decision is historical. See [archived Table 5](../results_log_archive.md#pre-certification-snapshot-1624a13).
  - M2 compares the matched-latent systems at `c ≈ 5` for three epochs using seven-module LoRA. Preserve the original threshold, later amendment and selection history in archived Table 6. The progression decision alone cannot certify a measurement.
  - The December 3 email requires validation-only checkpoint selection. Record fixed-final evaluations separately from validation-selected checkpoints. The [historical progression guard](offline_provenance.md#selection-and-source-history) used test results. Future model choices require a validation criterion fixed before test evaluation.
  - M3 uses Llama-3.2-1B-Instruct. The matched budgets are ten epochs for GSM8K-Aug with OOD math evaluation and fifteen for ProntoQA-NL v2 and ProsQA. Use the [active register](../results_log.md) for the exact scope of current replacements. Hold ProsQA after the failed shortcut audit and keep unstable ProntoQA CODI results out of the summary. Keep older and corrected protocols separate.
- **Parallel (Track A — analysis fallback).** Historical evidence remains in the archive.
  - Unified 4-layer tied-embedding CoLaR probe (`c ∈ {1,2,3,5}`), step-count/C1/LoRA data audits, C3a synthetic mechanism controls (BBH R32K8, 25k), C1 3-seed identical-token check (`c=2, 3`).
- **Optional per experiment plan** — `causal_q` may attend to the question and preceding steps only. The historical question truncation is specific to that pilot.
- **`[POST-PLAN EXTENSION]` (do NOT sync to `/home/justin/good-latent-thought`):**
  - Surprisal, tail-surprisal, PeakDual, clause segmentation (the `=` heuristic), extra compression settings, scheduled stops, causal and redundancy studies, GSM-Symbolic, cascade and diagnostic pilots remain outside active claims.
- **Paused:** Phase 2b (frozen-codec confirmation), 3B/8B scaling, C2/C3a on LLM, extra C1 tweaks, whole-trace LLM diffusion, GRU/EntitySlot buffers, S5–S10 scaling, 5-seed runs, `D > 12` sweeps.

## Mandatory Training & Evaluation Invariants
- **Base model & LoRA (Track M):** `meta-llama/Llama-3.2-1B-Instruct`, LoRA `r=128, α=32`, 7 modules (`q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj`). Phase 2a/2c historical baselines used `q_proj,v_proj` only.
- **Reconstruction gate:** Stage-1 codecs must pass `>= 0.95` step-exact dev reconstruction before training any generator; loaders must reject **`payload.get("gate_passed") is not True`**. Report the ceiling alongside every generation result.
- **Dataset integrity & splits:** Always enforce `assert_disjoint_splits()` + prompt-only shortcut audits on logic datasets before training.
  - Synthetic: fixed `n=2,048` (`3 train seeds × 3 eval seeds` where cited).
  - GSM8K-Aug (`whynlp/gsm8k-aug`): test `n=1,319` (`1,301` non-empty-step subset for probe).
  - OOD math: SVAMP test `n=300`, MultiArith test `n=180` (`178` unique), GSM-Hard `n=1,319` (`reasoning-machines/gsm-hard`, exact `Decimal` formatting).
  - Logic: ProntoQA-NL v2 `9,000/200/800` (clean disjoint, shortcut `PASS`); ProsQA `17,886/300/500` (disjoint, shortcut **`FAIL`** `66.20%` test — disclose).
  - See [offline provenance](offline_provenance.md) for exact generation and split hashes, overlapping math benchmarks, historical logic error exclusions and the step parser limitation. Preserve the official labels and full denominators.
- **Seeds & variance:** Cited table cells require `>= 3` training seeds. Label every `±` explicitly as **`ddof=0`** (population) or **`ddof=1`** (sample) and as **training-seed**, **eval-seed**, or **per-example** spread. List individual per-seed values when `n_seeds <= 3` on headline comparisons or when clustered/wide.
- **Required metrics:** E2E answer accuracy, ceiling, TF, FR, decodability (`StepFullDecod`, `ProbAllSteps`, `ValidStep`), error breakdowns, `#L`, KV cache (KB), and latency (`bs=1` + batched, device/dtype explicitly disclosed).
- **Recipes & precision:** Pass `--recipe` explicitly (`faithful` default for new CODI runs; `legacy` only for backward-compatible loading). Disclose any V100 FP16 vs A100 BF16 mixing. Keep Unix `LF` endings on `.sh`/`.sbatch`.

## Canonical External Recipe & Split Disclosures
- **CODI (`zhenyi4/codi` `2c23146`, `2502.21074v3.pdf`):** Faithful recipe uses `Eff=128`, `lr=8e-4`, `wd=0.1`, `warmup=0.03`, cosine, `max_grad_norm=2.0`, `LoRA dropout=0.1`, `β=20` (paper App. A `"γ"` typo), `prj_dim=2048`, 17/17-layer KD (incl. layer 0), `include_last_cot=False`, BOS-prepended prompt, `"The answer is: "` for the answer target. See [the protocol comparison](codi_protocol.md) for versioned filtering, remainder weights and logit slicing. Keep faithful v1 and v2 results separate. Legacy checkpoints remain quarantined.
- **CoLaR (`xiaomi-research/colar` `4d8aced`, `2505.16552v6.pdf`).** Our controlled comparison uses fresh initialization, fixed compression, seven LoRA targets, greedy decoding and the matched epoch budget. Do not report it as a reproduction of the published table.
- **Coconut.** Keep paper values separate from third-party reproductions. See the archived external recipe disclosures for attribution.
- **OOD splits & HF pinning (`65d2632`):** SVAMP `n=300` (vs `1,000` upstream); MultiArith `n=180` (matches `codi/test.py:114-115`; CODI paper Table A2 prints `500`); GSM-Hard `reasoning-machines/gsm-hard` (`input`/`target`) vs official `codi/test.py` `juyoung-trl/gsm-hard` (`instruction`/`response`; live parity across all `1,319` rows: `q_diff=0, target_str_diff=0`). Default HF `revision=` pins enforced in `dlm/data/gsm8k_aug.py` (`whynlp/gsm8k-aug` `62440e94…`, `whynlp/gsm8k-aug-nl` `88f8ada3…`), `dlm/data/ood_math.py` (`ChilleD/SVAMP` `5e0bf1e5…`, `reasoning-machines/gsm-hard` `960448f7…`, `ChilleD/MultiArith` `144d44c3…`), and optional `revision=` arg in `dlm/data/prosqa.py`.

## Public Repo Sync Boundary (`/home/justin/good-latent-thought`)
- Sync **only** plan-verified shared code/tests/scripts/configs and §4-verified results.
- Never sync `[POST-PLAN EXTENSION]` items, `.sbatch` scripts, `AGENTS.md`, `results_log*.md`, `docs/`, or personal/cluster identifiers.
- Mandatory case-insensitive `grep -rniE` anonymization scan (plus HF handle & git author metadata check) before any public release or push.
