# Experiment Spec Contract

Concise 1-page anchor for active, non-superseded project rules. Canonical full text lives in the NotebookLM **Research** notebook (`85b69393-908c-4b0a-9830-e01fce62be18`: `next_phase_experiment_plan (3).md`, `paper_outline_reframe.md`, plus cited paper PDFs and official Git repos). Always re-read verbatim sources before adding a new method, baseline, metric, or prompt.

## Track Status
- **Active (Track M — Method paper):**
  - M1 (`R=1` chunk-local two-stage, CoLaR-recipe generator): **PASSED** (`47.16%` test / `53.60%` val vs. `50%` approx target; `local_colar_gen_r1_s0`).
  - M2 (matched-latent `c ≈ 5`, `3 ep`, 7-module LoRA, 3 seeds): **PASSED** (`Compute-Aware Codec-Gen` / `route_b` `12/4`: `35.86 ± 0.46%` vs. `CoLaR c=5` `25.57 ± 0.24%` [`+10.29 pp`] and `CoLaR c=4` `27.65 ± 0.43%` [`+8.21 pp`]; historical gate adjusted `+8.00 → +7.50` after initial `+7.96` check).
  - M3 (10-ep GSM8K-Aug + OOD math, 15-ep ProntoQA-NL v2 & ProsQA, Llama-3.2-1B-Instruct): **IN PROGRESS** — non-CODI baselines complete (ProntoQA v2 full-A100 BF16 `bs=1` timing pending); **`1156580`** completed `No-CoT SFT` fixed-regex ID (`28.05 ± 0.27%` test / `26.33 ± 1.33%` val) and `60/60` exact-`Decimal` `GSM-Hard` rescores (`Dec%`: `CoT` `14.35 ± 0.09%`, `No-CoT` `6.37 ± 0.67%`, all 54/60 non-SFT `F!=D=0`). Logic 12/12 EOS-supervised 4L probes (`--probe-eos-stop`, opt-in; default remains off) completed via **`1156582` + `1156756`** (`4k` steps; V100 follow-ups: **`1157555`/`1157556`** GSM8K `16k/20k` `COMPLETED 0:0`, **`1157558`** ProsQA `1.5k/2k` `COMPLETED 0:0`, **`1157557`** ProntoQA v2 `colar_ca+colar7` `8k` `RUNNING`, **`1156755`** GSM8K `8k/12k` `COMPLETED 0:0`; held pending final step-count decision). Faithful `CODI k=6` (`recipe="faithful"`, `Eff=128`): `1153424` (`pq2_codif_s0`) completed `50.75%` (constant `"True"`), `1154544` cancelled, remaining 20 pending (`1153425/26, 1153444–53, 1154545–52`; all have `MAX_RUN_MIN` exported: `210`/`540`/`780`).
- **Parallel / Completed (Track A — Analysis fallback, reused by Track M):**
  - Unified 4-layer tied-embedding CoLaR probe (`c ∈ {1,2,3,5}`), step-count/C1/LoRA data audits, C3a synthetic mechanism controls (BBH R32K8, 25k), C1 3-seed identical-token check (`c=2, 3`).
- **`[POST-PLAN EXTENSION]` (do NOT sync to `/home/justin/good-latent-thought`):**
  - Surprisal / Tail-Surprisal / PeakDual / `nl_clause_pd` (`clause_delimited=True` uses `'='` delimiter heuristic — disclose explicitly), Rank-4 Pareto (`8/8, 8/3, 16/5`), scheduled-stop 1-ep pilots, `causal_q` (`:128` legacy truncation), causal audit (`§8d`), Step-2 multi-slot redundancy audit (`§8e`), V100 FP16 semantic/GSM-Symbolic audits (incl. **`1156342`** `s0` replication, `faithful_e2e=74.12%` vs BF16 `73.75%`), verifier risk-coverage / cascade pilots.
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
- **CODI (`zhenyi4/codi` `2c23146`, `2502.21074v3.pdf`):** Faithful recipe uses `Eff=128`, `lr=8e-4`, `wd=0.1`, `warmup=0.03`, cosine, `max_grad_norm=2.0`, `LoRA dropout=0.1`, `β=20` (paper App. A `"γ"` typo), `prj_dim=2048`, 17/17-layer KD (incl. layer 0), `include_last_cot=False`, BOS-prepended prompt, `"The answer is: "` (+4 tok delta → `383,809` vs `383,820` kept rows), frozen resized `<bot>/<eot>` embeddings, `:orig_vocab_size` logit slicing (cleaner than official `:vocab_size-1`). Legacy CODI (`Eff=256`, `include_last_cot=True`, no BOS, `Answer:`) is quarantined in `results_log.md`.
- **CoLaR (`xiaomi-research/colar` `4d8aced`, `2505.16552v6.pdf`):** Our M3 `m3_colar7` (`33.74%`) differs from paper Table 1 (`26.8%`) on fresh init, fixed `c=5`, 7-mod LoRA (`dropout=0.05`), greedy decode (`max_new=24`), `10 ep` vs `50 ep`, `V100 FP16`, clamped `log_std`, and isolated Chunk-0 `'###'`. `entropy_weight=-1e-6` matches released `colar_best.ckpt` `hparams.yaml:54`.
- **Coconut:** `45.3%` is CODI's reproduction (via Chen et al., 2025 Survey Table 1, `2505.16782v3`); CoLaR Table 1 reports `23.1 ± 0.28%`; Zheng et al. (`2612.26220v1`) reports `35.63%`.
- **OOD splits:** SVAMP `n=300` (vs `1,000` upstream); MultiArith `n=180` (matches `codi/test.py:114-115`; CODI paper Table A2 prints `500`); GSM-Hard `reasoning-machines/gsm-hard` (`input`/`target`) vs official `codi/test.py` `juyoung-trl/gsm-hard` (`instruction`/`response`).

## Public Repo Sync Boundary (`/home/justin/good-latent-thought`)
- Sync **only** plan-verified shared code/tests/scripts/configs and §4-verified results.
- Never sync `[POST-PLAN EXTENSION]` items, `.sbatch` scripts, `AGENTS.md`, `results_log*.md`, `docs/`, or personal/cluster identifiers.
- Mandatory case-insensitive `grep -rniE` anonymization scan (plus HF handle & git author metadata check) before any public release or push.
