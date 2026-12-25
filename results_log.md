# Results Log

> Historical changelogs, invalidated Dec 4 tiled ProntoQA-NL rows, superseded pre-fix metrics, and dead-reference prose live verbatim (zero deleted provenance) in [results_log_archive.md](results_log_archive.md).

## Current Queue Snapshot (2026-12-25)
- **`1150943`** (`red_mt_pa`, `prosqa:colar_ca` `m_of_t`, `PENDING` — final remaining Step-2 redundancy `m_of_t` job).
- **`1153424–1153453`** (faithful `CODI k=6`, `recipe="faithful"`, `Eff=128`, `PENDING` / `Dependency`: ProntoQA v2 `1153424, 1153444, 1153445`; GSM8K-Aug `1153425, 1153426, 1153452, 1153453`; ProsQA `1153446–1153451`).
- **A100 BF16 `bs=1` ProntoQA v2 timing** (`PENDING` — Table 7 currently reports V100 batch timings).
- **`M3 No-CoT SFT` fixed-regex rescore** (`PENDING` — Table 8 `28.20 ± 0.42%` pending rescore under fixed `_FINAL_HASH_RE`).
- **`GSM-Hard` exact-`Decimal` rescore** (`PENDING` — post-`d24e90a` fix to `_clean_numeric_answer()` in `dlm/data/ood_math.py`; Tables 4, 5, 6, 8 tagged inline).
- **`scripts/analyze_codi_redundancy.py` final verdict & figures** (`PENDING` — gated on `1150943` and faithful CODI runs as applicable).

---

## Recent Changelog (Dec 24–25 Active Summary)
- **2026-12-25 (Audit & Faithful-CODI Commits `636a618` / `859e164` / `d24e90a`):**
  - **`636a618`:** Implemented faithful CODI recipe matching paper v3 (`2502.21074v3.pdf`) and `zhenyi4/codi` (`2c23146`) in `dlm/models/codi.py`, `dlm/train/train_codi.py`, `run_m3_codi_faithful.sbatch`, eval/audit callers, and `tests/test_codi.py` (faithful runs `1153424–1153453` queued; legacy CODI quarantined below).
  - **`859e164`:** Fixed faithful-CODI callers (`causal_latent_eval.py`, `codi_redundancy_audit.py`, `eval_gsm8k_rq3_3seed.py`, `eval_verifier_risk_coverage.py`, `refresh_affected_evals.py`, `.sbatch`), tightened gate checks (`serial_compute.py`, `entropy_hybrid.py`, `train_llm_generator.py`), added tests (`test_codi_redundancy_audit.py`, `test_llm_phase1b.py`), and reconciled logs/disclosures.
  - **`d24e90a`:** Closed remaining Dec 25 audit fixes: exact `Decimal` formatting for `GSM-Hard` in `dlm/data/ood_math.py` (`[PENDING]` GPU rescore), answer-only scoring (`dlm/eval/gsm8k_metrics.py`, `scripts/eval_cot_verified_flagged_split.py`), shortcut audit exit handling (`audit_prontoqa_shortcut.py`, `audit_prosqa_shortcut.py`), explicit legacy CODI flags (`train_codi.py` and legacy `.sbatch` scripts), and log/doc parity.
- **2026-12-24 (Clean ProntoQA-NL v2 — 21/24 Non-CODI Stage-2/SFT + 6/6 Stage-1 Codecs Complete):**
  - Clean disjoint `9,000/200/800` splits (`0` cross-split overlaps, `100.00%` unique train, shortcut `PASS`, `gap=+2.38 pp`, `n=800` test, `15 ep`, `540` upd, 7-mod LoRA, V100 batch timings; matched full-A100 BF16 `bs=1` timing `[PENDING]`). Refreshed clean `outputs/prontoqa_valid_audit.{json,txt}` on `data/prontoqa/prontoqa_valid.json` (`n=200`: `true_rate=52.50%`, `neg_cue=51.50%`, `pred_mention=52.50%`, `gap=+2.50 pp`, **`PASS`**).
    - **Stage-1 Codecs (`rb1`/`rap1`, `s0..s2`):** All 6 passed the clean-split guard and `>=95%` gate at **`100.00%`** Dev/Test Step Exact (`rb_s1` `11,815,815` tok, `#L=14.54`; `rap_s1` `10,904,025` tok, `#L=16.54`).
    - **`Route B` (`CA 12/4`, `1149533/1149544/1149555`, `31.52M` tok):** Test E2E **`99.88 ± 0.00%`** (`99.88, 99.88, 99.88`), `TF=99.78 ± 0.14%`, `FR=99.55 ± 0.16%`, `StepFull=99.55 ± 0.16%`, **`ProbAllSteps=97.75 ± 0.98%`** (`97.12, 97.25, 98.88`), `StepVal=99.65 ± 0.14%`, `ProbVal=98.38 ± 0.75%`, `ValidStep=99.99 ± 0.01%`, `FR wrong_operand=[23, 22, 9]`, `#L=14.54 ± 0.00`, `KV=7344.7 ± 0.1 KB` (`229.5 tok`), batch `157.3 ± 7.1 ms/ex`.
    - **`Route A′` (`chunk_local R=5`, `1149535/1149546/1149557`, `31.79M` tok):** Test E2E **`99.67 ± 0.19%`** (`99.50, 99.88, 99.62`), `TF=99.72 ± 0.06%`, `FR=98.89 ± 0.27%`, `StepFull=98.89 ± 0.27%`, **`ProbAllSteps=92.83 ± 0.64%`** (`92.12, 93.38, 93.00`), `StepVal=99.13 ± 0.31%`, `ProbVal=94.50 ± 1.25%`, `ValidStep=99.89 ± 0.05%`, `FR wrong_operand=[63, 53, 56]`, `#L=16.54 ± 0.01`, `KV=7408.8 ± 0.2 KB` (`231.5 tok`), batch `162.1 ± 6.8 ms/ex`.
    - **`CoLaR c=5` (`7-mod`, `1149536/1149547/1149558` + probe `1149565`):** Test E2E **`99.58 ± 0.26%`** (`99.38, 99.88, 99.50`), Probe Ceil `99.38%` (`ProbAll=25.00%`, `ReconDrop=0.62%`), `TF=96.93 ± 0.78%`, `FR=83.01 ± 3.84%` (`79.48, 87.10, 82.44`), `StepVal=86.75 ± 2.93%`, `ProbVal=10.12 ± 2.71%`, **`ProbAllSteps=8.54 ± 2.70%`** (`6.62, 11.62, 7.38`), `ValidStep=92.14 ± 0.54%`, `GenDrop=16.37 ± 3.84%`, `#L=17.03 ± 0.06`, `KV=7424.4 ± 1.9 KB` (`232.0 tok`), batch `75.7 ± 1.6 ms/ex`.
    - **`CoLaR + CA 12/4` (`1149537/1149548/1149559` + probe `1149566`):** Test E2E **`99.08 ± 0.69%`** (`99.12, 98.38, 99.75`), Probe Ceil **`92.34%`** (`ProbAll=50.00%`, `ReconDrop=7.66%`), `TF=87.76 ± 1.82%`, `FR=82.20 ± 3.28%` (`85.72, 79.22, 81.68`), `StepVal=86.95 ± 2.52%`, `ProbVal=28.71 ± 4.39%`, **`ProbAllSteps=21.96 ± 5.55%`** (`28.25, 19.88, 17.75`), `ValidStep=95.17 ± 0.17%`, `GenDrop=10.14 ± 3.28%`, `#L=14.51 ± 0.04`, `KV=7344.0 ± 1.3 KB` (`229.5 tok`), batch `74.8 ± 5.9 ms/ex`.
    - **`Token-MTP c=5` (`1149542/1149553/1149564`):** Test E2E **`99.79 ± 0.07%`** (`99.88, 99.75, 99.75`), `#L=17.17 ± 0.01`, `KV=9534.7 ± 0.9 KB` (`298.0 tok`), batch `88.9 ± 0.7 ms/ex` (zero step decodability).
    - **`CoT SFT` (`1149540/1149551/1149562`, `38.71M` tok):** Val `99.67 ± 0.29%` (Step `99.70%`), Test E2E **`99.79 ± 0.07%`** (`99.75, 99.88, 99.75`), Step Exact **`99.47 ± 0.16%`** (`99.58, 99.28, 99.55`), `wrong_operand=[7, 9, 8]`.
    - **`No-CoT SFT` (`1149541/1149552/1149563`, `27.80M` tok):** Val `96.17 ± 0.58%`, Test E2E **`95.96 ± 1.13%`** (`95.12, 97.25, 95.50`).
  - **`CODI k=6`:** [PENDING — faithful 1153424–1153453; legacy quarantined below].
- **2026-12-24 / 2026-12-23 (Active Completed Audits & Rescores — `1149504`, `1151223`, `1148980`, `1150940`, `1150941`, `1150942`):**
  - **`1149504` (`COMPLETED 0:0`, `17:11`, `c0020` `A100 BF16` — Fixed `_FINAL_HASH_RE` CoT SFT Rescore & Paired Split):** Made `$` optional and switched to `findall()[-1]` (`dlm/eval/gsm8k_metrics.py:14`). Fixed-regex A100 BF16 scores (`outputs/cot_rescore_fixed_regex/` + `outputs/cot_verified_flagged_split_fixed_regex.{json,txt}`): GSM8K Val **`61.67 ± 1.89%`** (`[61.00, 60.20, 63.80]`), Test **`56.79 ± 0.95%`** (`[56.86, 55.80, 57.70]`), SVAMP **`63.11 ± 2.17%`** (`[65.33, 63.00, 61.00]`), GSM-Hard **`14.73 ± 0.12%`** (`[14.71, 14.86, 14.63]`; `[PENDING: exact-Decimal rescore]`), MultiArith **`98.15 ± 1.79%`** (`[98.89, 99.44, 96.11]`). Paired `Route B` vs `CoT SFT` (`valid_frac == 1.00`, `46.60 ± 1.76%` coverage; `Route B` reconciled **`+0.00 pp`** across all 3 seeds/thresholds): CoT accepted **`75.49 ± 2.01%`** / flagged **`40.39 ± 1.28%`**, empirical cascade **`54.92 ± 0.73%`** (`96.7%` of standalone `56.79%`; `3×3` `75.12 / 40.78 / 55.12%`; pooled 2×2 `n=1,844`: `1,179 / 140 / 214 / 311`, McNemar `p=0.000769 / 0.8522 / 0.002618`).
  - **`1151223` (`ca_rq12_cot_fix`, `COMPLETED 0:0`, `01:24:55`, `c0017` `A100 80GB PCIe BF16` — `gsm8k_cot` RQ1/RQ2):** `8,648` RQ1 + `12,114` RQ2 rows, `fb=0`, `compute_lm_head=False`, `n_ex=1,318` (`idx=88` emitted `0` parsed CoT steps and directly answered `8000` correctly; `base_acc=56.68%` after CPU rescore of `gsm8k_cot_cache_{val,test}.jsonl`; `RQ2 kl_answer_tf` `max_diff=0.0`). RQ1 (`n=4,324`/op): `mean_step Flip = 36.26%` (`r2w=33.44%`, `w2r=2.82%`; `flip|correct=63.59%`, `flip|wrong=5.95%`); `zero Flip = 22.11%` (`r2w=18.55%`, `w2r=3.56%`; `flip|correct=35.27%`, `flip|wrong=7.51%`). RQ2 (`#L_pred == 6`, `n=52`): `mean_step Loc=0.5426, Span=1.7009, EO=0.6165, LI=0.3782, sumW=8.764`; `zero Loc=0.5492, Span=1.6817, EO=0.6085, LI=0.4042, sumW=8.414`.
  - **`1148980` & `1150940` (`COMPLETED 0:0` — Step-2 3-Seed `var_decomp`/`all_slot`, `21/21`):** All `21/21` `smoke pass=True`, `var_decomp`, and `all_slot` complete (GSM8K `s1/s2` `1148980`, ProsQA `s1/s2` `1150940`; dynamic regimes in **§8e**, legacy CODI quarantined below).
  - **`1150941` (`red_mt_pc`, `prosqa:codi` `m_of_t`, `COMPLETED 0:0`, `c0017`):** Legacy CODI — [PENDING — faithful 1153424–1153453; legacy quarantined below].
  - **`1150942` (`red_mt_pr`, `prosqa:route_b` `m_of_t`, `COMPLETED 0:0`, `c0019`):** `n_rows=34,334, m0=0/0, m1_cl_aflip=18.40%, m1_co_aflip=2.93%, m1_cl_cflip=17.60%, m1_co_cflip=2.73%, fb=306` (`prosqa:colar_ca` `1150943` `[PENDING]`).

---

## Tables

### 1. Track A — Unified CoLaR Probe (Official 50-Epoch `colar_best.ckpt`, GSM8K-Aug Test `n=1,301` non-empty-step traces of `1,319`)
Architecture: 4-layer `CoLaRProbeDecoder` (`d_probe=512`, frozen tied LLM embeddings, newline-joined steps, `4,000` steps). Ceilings reported as probe lower bounds.

| Compression $c$ | Recon Lower Bound | Teacher-Forced Step | Free-Running Step | Ratio (FR / Recon) | Drop (Recon / Gen) |
| :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | 97.17% | 82.66% | 46.83% | 0.482 | 2.83% / 50.34% |
| 2 | 90.70% | 74.83% | 42.17% | 0.465 | 9.30% / 48.53% |
| 3 | 86.42% | 65.64% | 37.73% | 0.437 | 13.58% / 48.69% |
| 5 | 75.53% | 51.68% | 32.80% | 0.434 | 24.47% / 42.73% |

*(Resolves Gate A `59.0%` vs Gate B `73.9%` at $c=5$: the weaker 3-layer untied-head Gate A probe underestimated the lower bound.)*

### 2. Track A — C3a Mechanism Controls (BBH R32K8, 25k steps, `n=2048 x 3 eval x 3 train seeds`; `±` is `ddof=0`)
All spreads are training-seed population std (`ddof=0`, `±`).

| System | Params | Depth 1 | Depth 2 | Depth 4 | Depth 8 |
| :--- | :-: | :-: | :-: | :-: | :-: |
| Baseline AR (`MARHead(4,3)`) | 12.63M | 100.00 ± 0.00% | 100.00 ± 0.00% | 99.79 ± 0.17% | 2.10 ± 0.55% (`2.25, 1.37, 2.69`) |
| AR + Larger Head (`MARHead(6,5)`) | 20.50M | 99.82 ± 0.12% | 99.97 ± 0.01% | 78.78 ± 4.73% | 2.62 ± 0.41% |
| AR + 2nd Backbone Pass/Latent (`--two-pass`) | 12.69M | 100.00 ± 0.00% | 100.00 ± 0.00% | 99.71 ± 0.17% | 1.94 ± 0.24% |
| C3a (`ConceptARRefinement`, `T=1`) | 15.06M | — | — | 98.18 ± 2.56% | 61.22 ± 12.24% (`44.60, 65.32, 73.73`) |
| C3a (`ConceptARRefinement`, `T=4`) | 15.06M | — | — | 99.02 ± 1.34% | 80.83 ± 11.14% (`65.62, 84.90, 91.98`) |

### 3. Track A — Data & LoRA Audit Summary
- **Step count (`51,879`):** `gsm8k-aug` `train[:5000]` has `12,970` raw (`12,968` non-empty) steps (`2.59` steps/trace); `test` (`n=1,319`) has `4,282` steps (`3.25` steps/trace). `train[:20000]` has **`51,879`** raw steps, matching the prior `n_steps=51879` log.
- **C1 `#L` and token content:** On test (`n=1,319`), C1 has **more** gold chunks (`9.97 vs 8.63` at `c'=3`; `6.47 vs 5.39` at `c'=6`) and identical token counts (`24.93` tokens/trace, `4,282` `<<>>` pairs); fewer inference latents come from baseline CoLaR over-generating before `###`. BPE merges `>>\n` into `'>>\n'` under `\n`-joining (`6.3%` exact ID match vs per-step C1).
- **LoRA targets:** Phase 1a, Phase 1b, and M1 target 7 modules (`q,k,v,o,gate,up,down`); Phase 2a and Phase 2c target 2 modules (`q_proj, v_proj`).

---

### 4. Track A — C1 3-Seed Identical-Token Check at `c=2` and `c=3` (Gate B, GSM8K-Aug Test `n=1,319`; `±` is `ddof=0`)
All spreads are training-seed population std (`ddof=0`, `±`; `ddof=1`: `0.81, 0.81, 0.37, 1.25%`). `colar` uses `--identical-tokens` so flat token IDs match `colar_c1` bit-for-bit.

| System | $c$ / $c'$ | Seeds | GSM8K E2E | `#L` | SVAMP | GSM-Hard `[PENDING: exact-Decimal rescore]` | MultiArith |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `colar` (`--identical-tokens`) | 2 | 3 (`s0,s1,s2`) | 27.27 ± 0.66% (`26.84, 28.20, 26.76`) | 12.53 | 44.78% | 6.39% | 91.11% |
| `colar_c1` | 2 / 2 | 3 (`s0,s1,s2`) | 28.61 ± 0.66% (`29.49, 28.43, 27.90`) | 13.23 | 47.78% | 6.85% | 92.96% |
| `colar` (`--identical-tokens`) | 3 | 3 (`s0,s1,s2`) | 19.23 ± 0.31% (`19.48, 18.80, 19.41`) | 9.26 | 35.78% | 4.65% | 79.07% |
| `colar_c1` | 3 / 3 | 3 (`s0,s1,s2`) | 19.61 ± 1.02% (`20.85, 19.64, 18.35`) | 9.42 | 35.89% | 4.45% | 73.52% |

---

### 5. Track M — M1 Chunk-Local `R=1` Two-Stage Pipeline (Gate B, 3 epochs, `seed=0`)
| Stage / System | GSM8K Val E2E | GSM8K Test E2E | Recon Ceiling | TF Step | FR Step | `#L` | KV Cache | Lat (ms/ex) | SVAMP | GSM-Hard `[PENDING: exact-Decimal rescore]` | MultiArith |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| Phase 1b (causal codec + Flow-AR, `s0`) | — | 4.70% | 99.29% | 58.35% | 14.66% | — | — | — | — | — | — |
| M1 Stage 1 (`local_codec_r1_s0`, chunk-local) | 100.00% (clean) | 100.00% (clean) | 99.85% dev / 99.95% test | — | — | — | — | — | — | — | — |
| M1 Flow-AR (`local_flow_gen_r1_s0`, Flow head)$^*$ | — | 8.87% (2.58% @1x) | 99.95% | 64.05% (54.89% Ans) | 22.04% (8.04% @1x) | 52.84 | — (161.2 ctx) | 405.6 | — | — | — |
| **M1 Stage 2 (`local_colar_gen_r1_s0`, CoLaR head)** | **53.60%** | **47.16%** | 99.95% | **85.48%** | **49.82%** | 25.07 | 3200.3 KB (`bs=1`; 3224.4 batch) | 191.7 (batch) / `[archived: pre-EOS bs=1]` | **61.33%** | **10.77%** | **95.56%** |
| M1 Stage 1 (`causal_q_codec_r1_s0`, causal+Q)$^\ddagger$ | 100.00% | 100.00% | 100.00% dev / 99.97% test | — | — | — | — | — | — | — | — |
| **M1 Stage 2 (`causal_q_colar_gen_r1_s0`, causal+Q)$^\ddagger$** | **53.60%** | **48.07%** | 99.97% | **88.69%** | **51.14%** | 25.94 | 3232.8 KB (`bs=1`; 3252.4 batch) | 220.0 (batch) / `[archived: pre-EOS bs=1]` | **59.00%** | **11.68%** | **96.11%** |
| M2 Route A′ Stage 1 (`local_codec_r5_s0`, `R=5`) | 99.60% | 99.17% | 99.83% dev / 99.66% test | — | — | — | — | — | — | — | — |
| M2 Route A Stage 1 (`m2_res_colar_r5_lam0.02_s0`, `λ=0.02`) | 93.00%$^\dagger$ | 91.51%$^\dagger$ | **99.90% dev / 99.92% test** (99.86% full-step) | — | — | 5.39 (gold) | — | — | — | — | — |
| M2 Route A Stage 1 (`m2_res_colar_r5_lam0.1_s0`, `λ=0.10`) | 93.00%$^\dagger$ | 91.43%$^\dagger$ | **99.87% dev / 99.89% test** (99.72% full-step) | — | — | 5.39 (gold) | — | — | — | — | — |
| M2 Route A Stage 1 (`m2_res_colar_r5_lam0.5_s0`, `λ=0.50`) | 93.20%$^\dagger$ | 91.43%$^\dagger$ | **99.64% dev / 99.54% test** (98.97% full-step) | — | — | 5.39 (gold) | — | — | — | — | — |
| M2 Route B Stage 1 (`m2_compute_aware_b12_4_s0`, `12/4`) | 93.20%$^\dagger$ | 91.43%$^\dagger$ | **100.00% dev / 99.87% test** (99.30% full-step) | — | — | 6.50 (gold) | — | — | — | — | — |
| M2 Route B Stage 1 (`m2_compute_aware_b12_4_s1`, `12/4`) | 93.20%$^\dagger$ | 91.51%$^\dagger$ | **100.00% dev / 99.80% test** (99.32% full-step) | — | — | 6.50 (gold) | — | — | — | — | — |
| M2 Route B Stage 1 (`m2_compute_aware_b12_4_s2`, `12/4`) | 93.20%$^\dagger$ | 91.51%$^\dagger$ | **100.00% dev / 99.88% test** | — | — | 6.50 (gold) | — | — | — | — | — |
| Surprisal Stage 1 (`surprisal_step_aligned_codec_s0`, `tau=13.135`, `<EOC>+K4`) | 93.20%$^\dagger$ | 91.51%$^\dagger$ | **100.00% dev / 99.85% test** (99.67% full-step) | — | — | 6.60 (gold) | — | — | — | — | — |
| Surprisal Stage 1 (`surprisal_unaligned_codec_s0`, `tau=5.878`, `<EOC>+K4`) | 92.80%$^\dagger$ | 91.43%$^\dagger$ | **99.87% dev / 99.87% test** (99.67% full-step) | — | — | 6.54 (gold) | — | — | — | — | — |
| Surprisal Stage 1 NL (`surprisal_nl_step_aligned_codec_s0`, `GSM8K-NL`, `tau=13.135`, `<EOC>+K4`) | 97.00%$^\dagger$ | 96.66%$^\dagger$ | **89.31% dev / 89.70% test** (GATE FAIL, 93.41% full-step) | — | — | 11.44 (gold) | — | — | — | — | — |
| Tail-Surprisal Stage 1 (`tail_surp_s1_aug_s0`, `r=[2,12], r_tail=6`, `<EOC>+K4`) | 93.20%$^\dagger$ | 91.51%$^\dagger$ | **99.83% dev / 99.71% test** (99.14% full-step) | — | — | 6.54 (gold) | — | — | — | — | — |
| Tail-Surprisal Stage 1 NL (`tail_surp_s1_nl_s0`, `GSM8K-NL`, `r=[2,12], r_tail=6`) | 97.00%$^\dagger$ | 96.66%$^\dagger$ | **77.18% dev / 76.62% test** (GATE FAIL, 82.59% full-step) | — | — | 10.51 (gold) | — | — | — | — | — |
| PeakDual Stage 1 (`peak_dual_s1_aug_s0`, `R=4/12`, `tau_t=0.001, tau_s=32.65`) | 93.00%$^\dagger$ | 91.51%$^\dagger$ | **99.76% dev / 99.85% test** (99.37% full-step) | — | — | 6.64 (gold) | — | — | — | — | — |
| PeakDual Stage 1 NL (`peak_dual_s1_nl_s0`, `GSM8K-NL`, `R=4/16`, `tau_t=1.76, tau_s=29.30`) | 97.20%$^\dagger$ | 96.89%$^\dagger$ | **53.39% dev / 54.48% test** (GATE FAIL, 63.20% full-step) | — | — | 8.29 (gold) | — | — | — | — | — |
| Clause PeakDual Stage 1 NL (`nl_clause_pd_s1_s0`, `GSM8K-NL`, `R=6/20`, `K=6`) | 96.80%$^\dagger$ | 95.68%$^\dagger$ | **54.72% dev / 52.19% test** (GATE FAIL, 59.15% full-step) | — | — | 8.92 (gold) | — | — | — | — | — |
| Rank-4 Pareto Stage 1 (`ca_codec_b8_8_s0`, `CA 8/8`) | 93.20%$^\dagger$ | 91.58%$^\dagger$ | **100.00% dev / 99.97% test** (99.70% full-step) | — | — | 6.58 (gold) | — | — | — | — | — |
| Rank-4 Pareto Stage 1 (`ca_codec_b8_3_s0`, `CA 8/3`) | 93.20%$^\dagger$ | 91.58%$^\dagger$ | **100.00% dev / 99.97% test** (99.79% full-step) | — | — | 6.72 (gold) | — | — | — | — | — |
| Rank-4 Pareto Stage 1 (`ca_codec_b16_5_s0`, `CA 16/5`) | 93.20%$^\dagger$ | 91.58%$^\dagger$ | **99.96% dev / 99.81% test** (99.53% full-step) | — | — | 6.49 (gold) | — | — | — | — | — |

### 6. Track M — M2 Matched-Latent Stage-2 Comparison (`c ≈ 5`, Gate B 3 ep, 7-module LoRA `q,k,v,o,gate,up,down`; 3-seed `±` is `ddof=1`)
*(CoLaR and CoLaR+CA ceilings are 4L probe lower bounds.)*

| System | GSM8K Val E2E | GSM8K Test E2E | Recon Ceiling | TF Step | FR Step | Decodability (`StepFull / ProbAllSteps / Valid`) | `#L` | KV Cache | Lat (Batch / `bs=1`, ms/ex) | SVAMP | GSM-Hard `[PENDING: exact-Decimal rescore]` | MultiArith |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `CoLaR c=5` (`7-mod`, 3 seeds `s0..s2`) | 28.67% | **25.57 ± 0.24%** (25.40, 25.47, 25.85) | 74.01 ± 0.00% | 49.71 ± 0.77% | 31.31 ± 0.34% | 10.75 ± 0.24% / **1.04 ± 0.19%** / 22.06 ± 0.59% | 5.80 | 2602.8 KB (81.3 tok) | — / 303.7 | 46.00 ± 0.88% | 5.53 ± 0.35% | 83.15 ± 1.16% |
| `CoLaR c=4` (`7-mod`, 3 seeds `s0..s2`) | 30.80 ± 1.31% | **27.65 ± 0.43%** (27.29, 28.13, 27.52) | 80.71 ± 0.00% | 60.94 ± 1.21% | 34.64 ± 0.08% | 10.65 ± 0.25% / **1.57 ± 0.16%** / 22.50 ± 0.47% | 7.16 ± 0.29 | 2648.9 ± 9.4 KB (`bs=1`) | — / 336.5 ± 6.9 | 47.44 ± 2.78% | 6.22 ± 0.15% | 90.93 ± 1.40% |
| `CoLaR + compute_aware 12/4` (`7-mod` mean-pool, 3 seeds `s0..s2`) | 39.07 ± 0.61% | **33.41 ± 1.31%** (33.97, 31.92, 34.34) | 85.17 ± 0.00% | 69.06 ± 2.20% | 36.82 ± 0.47% | 11.39 ± 0.31% / **0.05 ± 0.04%** / 23.16 ± 0.67% | 6.18 ± 0.07 | 2615.4 ± 2.7 KB (`bs=1`) | — / 307.9 ± 3.3 | 53.78 ± 2.69% | 7.38 ± 0.50% | 92.41 ± 1.16% |
| `CoLaR + step_aligned_surprisal` (`7-mod` mean-pool, `s0`) | 28.20% | 26.61% | 64.85% | 36.95% | 27.78% | 13.19% / **0.30%** / 26.70% | 6.24 | 2619.7 KB (`bs=1`, 81.9 tok) | 36.1 / 308.6 | 38.33% | 6.29% | 78.33% |
| `CoLaR + tail_surprisal` (`7-mod` mean-pool, `s0`) | 37.20% | 32.83% | 84.87% | 69.17% | 36.85% | 11.00% / **0.00%** / 22.67% | 5.96 | 2609.8 KB (`bs=1`, 81.6 tok) | 36.0 / 309.2 | 52.67% | 7.43% | 92.22% |
| `step_aligned_surprisal` Stage 2 (`s0`, `<EOC>+K4`) | 36.80% | 31.39% | 99.85% | 57.36% | 38.76% | 24.03% / **10.39%** / 54.68% | 6.38 | 2626.5 KB (82.1 tok) | 75.6 / 319.4 | 46.00% | 7.81% | 81.11% |
| `unaligned_surprisal` Stage 2 (`s0`, `<EOC>+K4`) | 34.20% | 28.13% | 99.87% | 51.19% | 37.01% | 22.58% / **10.16%** / 47.75% | 6.83 | 2640.7 KB (82.5 tok) | 80.6 / 332.6 | 43.00% | 6.52% | 84.44% |
| `tail_surprisal` Stage 2 (`s0`, `r=[2,12], r_tail=6, <EOC>+K4`) | 43.20% | 35.56% | 99.71% | 79.27% | 41.59% | 26.65% / **12.21%** / 55.62% | 6.40 | 2619.7 KB (`bs=1`, 81.9 tok) | 82.9 / 347.2 | 57.00% | 8.26% | 92.22% |
| `PeakDual` Stage 2 (`s0`, `R=4/12`) | 39.60% | 33.89% | 99.85% | 66.73% | 38.53% | 23.94% / **11.07%** / 55.64% | 6.36 | 2621.3 KB (`bs=1`, 81.9 tok) | 84.2 / 420.8 | 55.33% | 8.11% | 93.89% |
| `CODI` (`k=6`, `7-mod`, 3 seeds `s0..s2`) | [PENDING — faithful 1153424–1153453; legacy quarantined below] | — | — | — | — | — | — | — | — | — | — | — |
| Route A′ (`chunk_local R=5`, `s0`) | 32.40% | 29.04% | 99.66% | 58.34% | 35.49% | 20.83% / **7.13%** / 45.53% | 5.69 | 2603.8 KB (`bs=1`) | 111.4 / 308.5 | 47.67% | 6.97% | 87.22% |
| Route A (`residual_colar λ=0.02`, `s0`) | 25.60% | 23.43% | 99.92% | 57.06% | 33.68% | 12.31% / 3.79% / 26.05% | 5.60 | 2601.5 KB (81.3 tok) | 76.0 (`bs=16`+TF) / — | 40.00% | 4.85% | 80.56% |
| Route A (`residual_colar λ=0.10`, `s0`) | 24.20% | 24.41% | 99.89% | 56.85% | 32.25% | 12.63% / 3.79% / 27.06% | 5.66 | 2602.2 KB (`bs=1`) | 75.6 / 308.1 | 40.00% | 5.31% | 81.67% |
| Route A (`residual_colar λ=0.50`, `s0`) | 25.40% | 23.05% | 99.54% | 53.05% | 29.98% | 9.39% / 2.35% / 22.89% | 5.63 | 2602.5 KB (81.3 tok) | 76.1 (`bs=16`+TF) / — | 41.00% | 4.85% | 83.33% |
| `CA 8/8` Stage 2 (`s0`, sym, `7-mod`) | 41.40% | 34.50% | 99.97% | 87.57% | 42.89% | 27.25% / **13.65%** / 55.80% | 6.60 | 2629.1 KB (`bs=1`, 82.2 tok) | 117.1 / 275.4$^\S$ | 54.67% | 8.26% | 92.22% |
| `CA 8/3` Stage 2 (`s0`, fine, `7-mod`) | 43.80% | 35.56% | 99.97% | 86.64% | 43.33% | 28.00% / **13.72%** / 58.67% | 6.77 | 2633.8 KB (`bs=1`, 82.3 tok) | 118.9 / 275.9$^\S$ | 55.00% | 7.96% | 91.11% |
| `CA 16/5` Stage 2 (`s0`, aggr, `7-mod`) | 40.00% | 34.65% | 99.81% | 86.22% | 42.50% | 27.14% / **13.65%** / 56.92% | 6.45 | 2621.3 KB (`bs=1`, 81.9 tok) | 130.2 / 268.6$^\S$ | 55.00% | 8.04% | 91.67% |
| **Route B (`compute_aware 12/4`, 3 seeds `s0..s2`)** | **42.27 ± 0.31%** | **35.86 ± 0.46%** (36.16, 35.33, 36.09) | **99.85%** (99.80–99.88%) | **88.00 ± 0.98%** | **43.79 ± 0.53%** | **27.95 ± 0.65%** / **13.62 ± 0.52%** / **58.51 ± 1.14%** | 6.45 ± 0.10 | 2624.6 KB (`bs=1`; 2628.6 batch) | — / 314.3 | **53.89 ± 2.17%** | **8.06 ± 0.12%** | **92.41 ± 0.32%** |

*(FR errors on GSM8K Test: `local_colar_gen_r1_s0`: `{'none': 473, 'arithmetic_error': 293, 'wrong_operand': 521, 'malformed_step': 32}` [`StepFullDecod=34.91%`, `ProbAllSteps=19.86%`, `ValidStep=80.85%`]; `causal_q_colar_gen_r1_s0`: `{'none': 484, 'arithmetic_error': 262, 'wrong_operand': 551, 'malformed_step': 22}` [`StepFullDecod=35.38%`, `ProbAllSteps=19.41%`, `ValidStep=82.13%`]; `local_flow_gen_r1_s0`: `{'none': 99, 'arithmetic_error': 827, 'wrong_operand': 285, 'malformed_step': 108}`, `First-Err=0.41`, `z_0=99.92%`. $^*$Flow-AR rolls out fixed batch-padded `#L=52.84` without dynamic `###` stopping (`evaluate_generator` now slices decoded tokens to `[:valid_len]`). $^\dagger$Stage-1 chunk-local codecs reconstruct `ex.steps` only without `#### ans`, so `Answer Acc` uses last-step fallback while `Step Exact` measures exact trace reconstruction; `res_ratio=0.177`. $^\ddagger$Exploratory `causal_q` checkpoint was trained & evaluated under legacy `:128` question truncation (`3/500` val and `15/1,319` test GSM8K prompts > 128 tok); code default `max_q_len` is now `512` and `causal_q` is left un-retrained per strict `chunk_local` focus. $^\S$Rank-4 `CA 8/8, 8/3, 16/5` `bs=1` latencies were timed on `c0020` `A100-2g.20gb BF16` and are not directly device-matched to prior `314.3 / 324.0 ms/ex` `Route B 12/4` timings.)*

---

### 7. Track M — M3 Non-Math Verification (`ProntoQA v2 n=800 [clean]` & `ProsQA n=500`, `15 epochs`, 7-mod LoRA; 3-seed `±` is `ddof=1`; `bs=1` on matched full A100 BF16 where measured)
*(**Audit notice 2026-12-25:** Clean disjoint **ProntoQA-NL v2** splits [`9,000/200/800`, `0` cross-split overlaps, `100.00%` unique train, shortcut `PASS`, `gap=+2.38 pp`] replace the invalidated Dec 4 tiled rows (moved verbatim to [results_log_archive.md](results_log_archive.md)). Legacy `CODI k=6` rows are quarantined in `## Legacy CODI (Non-Faithful — Pending Replacement)` below; faithful `CODI k=6` [`1153424/1153444/1153445`, `recipe="faithful"`, `Eff=128`] is queued. Matched full-A100 BF16 `bs=1` timing for clean ProntoQA v2 is `[PENDING]`, so ProntoQA v2 latency/KV cells currently report V100 batch timings. **ProsQA (`17,886/300/500`) verified strictly disjoint & shortcut-free (`max=52.00%`, `gap=+2.00 pp`, `0` overlaps).**)*

| Dataset | System | Test E2E Ans | Recon Ceiling | TF Step | FR Step | Decodability (`StepFull / ProbAllSteps / Valid`) | `#L` | KV Cache (`bs=1` / V100 batch `[PENDING: A100 BF16 bs=1]` for ProntoQA v2) | Lat (V100 Batch / Matched `bs=1`, ms/ex) |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| ProntoQA v2 (`n=800`, clean) | `CoT SFT` (3 seeds `s0..s2`) | 99.79 ± 0.07% (99.75, 99.88, 99.75; Step 99.47%) | — | — | — | — / — / — | — | `[PENDING: A100 BF16 bs=1]` | `[PENDING: A100 BF16 bs=1]` |
| ProntoQA v2 (`n=800`, clean) | `No-CoT SFT` (3 seeds `s0..s2`) | 95.96 ± 1.13% (95.12, 97.25, 95.50) | — | — | — | — / — / — | — | `[PENDING: A100 BF16 bs=1]` | `[PENDING: A100 BF16 bs=1]` |
| ProntoQA v2 (`n=800`, clean) | `CoLaR c=5` (`7-mod`, 3 seeds `s0..s2`) | 99.58 ± 0.26% (99.38, 99.88, 99.50) | 99.38% | 96.93 ± 0.78% | 83.01 ± 3.84% | 83.01% / 8.54 ± 2.70% / 92.14% | 17.03 ± 0.06 | 7424.4 KB (batch) | 75.7 / `[PENDING: A100 BF16 bs=1]` |
| ProntoQA v2 (`n=800`, clean) | `CoLaR + CA 12/4` (3 seeds `s0..s2`) | 99.08 ± 0.69% (99.12, 98.38, 99.75) | 92.34% | 87.76 ± 1.82% | 82.20 ± 3.28% | 82.20% / 21.96 ± 5.55% / 95.17% | 14.51 ± 0.04 | 7344.0 KB (batch) | 74.8 / `[PENDING: A100 BF16 bs=1]` |
| ProntoQA v2 (`n=800`, clean) | `Token-MTP c=5` (3 seeds `s0..s2`) | 99.79 ± 0.07% (99.88, 99.75, 99.75) | — | — | — | — / — / — | 17.17 ± 0.01 | 9534.7 KB (batch) | 88.9 / `[PENDING: A100 BF16 bs=1]` |
| ProntoQA v2 (`n=800`, clean) | `Route A′` (`chunk_local R=5`, 3 seeds `s0..s2`) | 99.67 ± 0.19% (99.50, 99.88, 99.62) | **100.00%** | 99.72 ± 0.06% | 98.89 ± 0.27% | 98.89% / 92.83 ± 0.64% / 99.89% | 16.54 ± 0.01 | 7408.8 KB (batch) | 162.1 / `[PENDING: A100 BF16 bs=1]` |
| ProntoQA v2 (`n=800`, clean) | `CODI` (`k=6`, 3 seeds `s0..s2`) | [PENDING — faithful 1153424–1153453; legacy quarantined below] | — | — | — | — | — | — | `[PENDING: A100 BF16 bs=1]` |
| ProntoQA v2 (`n=800`, clean) | **Route B (`CA 12/4`, 3 seeds `s0..s2`)** | **99.88 ± 0.00%** (99.88, 99.88, 99.88) | **100.00%** | **99.78 ± 0.14%** | **99.55 ± 0.16%** | **99.55% / 97.75 ± 0.98% / 99.99%** | 14.54 ± 0.00 | **7344.7 KB (batch)** | 157.3 / `[PENDING: A100 BF16 bs=1]` |
| ProsQA (`n=500`) | `CoT SFT` (3 seeds `s0..s2`) | 96.53 ± 0.61% (Step 72.63%) | — | — | — | — / — / — | — | 11881.0 KB (11670.2 pre-ans) | — / 1023.7 |
| ProsQA (`n=500`) | `No-CoT SFT` (3 seeds `s0..s2`) | **99.87 ± 0.12%** (100.00, 99.80, 99.80) | — | — | — | — / — / — | — | 10719.0 KB (10472.6 pre-ans) | — / 183.3 |
| ProsQA (`n=500`) | `CoLaR c=5` (`7-mod`, 3 seeds `s0..s2`) | 94.27 ± 1.29% (92.80, 94.80, 95.20) | 97.54% | 84.06% | 60.82% | 59.69% / 1.93 ± 0.58% / 82.46% | 7.46 | 11104.8 KB | — / 390.3 |
| ProsQA (`n=500`) | `CoLaR + CA 12/4` (3 seeds `s0..s2`) | 95.60 ± 1.06% (94.80, 96.80, 95.20) | 98.45% | **94.99%** | 69.63% | 69.01% / 2.73 ± 0.23% / 92.11% | 8.71 | 11162.4 KB | — / 446.6 |
| ProsQA (`n=500`) | `Token-MTP c=5` (3 seeds `s0..s2`) | 96.27 ± 1.22% (95.20, 96.00, 97.60) | — | — | — | — / — / — | 8.33 | 12120.0 KB (12083.3 batch) | 98.5 / 433.6 |
| ProsQA (`n=500`) | `Route A′` (`chunk_local R=5`, 3 seeds `s0..s2`) | **97.00 ± 1.11%** (95.80, 98.00, 97.20) | 100.00% | 87.89% | 70.51% | 70.23% / 58.87 ± 1.33% / 99.60% | 7.35 | 11103.4 KB (11080.1 batch) | 277.8 / 403.2 |
| ProsQA (`n=500`) | `CODI` (`k=6`, 3 seeds `s0..s2`) | [PENDING — faithful 1153424–1153453; legacy quarantined below] | — | — | — | — | — | — | — |
| ProsQA (`n=500`) | **Route B (`CA 12/4`, 3 seeds `s0..s2`)** | 96.60 ± 1.06% (97.00, 95.40, 97.40) | **100.00%** | 89.03% | **72.85%** | **72.22%** / **63.07 ± 0.83%** / **99.68%** | 8.09 | 11119.9 KB (11103.8 batch) | 288.1 / 414.2 |

### 8. Track M — M3 GSM8K-Aug `10-Epoch` Scaling (Completed Cells, 7-mod LoRA; 3-seed `±` is `ddof=1`; `bs=1` on matched full A100 BF16)
| System | Seeds | GSM8K Test | `#L` | Probe `TF / FR` | `StepFullDecod / ProbAllSteps / ValidStep` | `bs=1` Lat (ms/ex) / KV Cache | SVAMP | GSM-Hard `[PENDING: exact-Decimal rescore]` | MultiArith |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `CoT SFT` | 3 (`s0..s2`) | 56.79 ± 0.95% (A100 BF16, fixed regex: 56.86, 55.80, 57.70; Val 61.67 ± 1.89%) | — | — / — | — / — / — | 695.8 / 2987.5 KB (2883.9 pre-ans) | 63.11% | 14.73% | 98.15% |
| **Route B (`CA 12/4`)** | 3 (`s0..s2`) | **42.00 ± 0.77%** (41.85, 41.32, 42.84) | 6.48 | **89.53% / 46.05%** | **31.25% / 17.16% / 69.96%** | 267.4 (292.1 w/ ver) / 2626.7 KB | 55.89% | **9.65%** | **97.04%** |
| `CODI` (`k=6`) | [PENDING — faithful 1153424–1153453; legacy quarantined below] | — | — | — | — | — | — | — | — |
| `Token-MTP c=5` | 3 (`s0..s2`) | 40.66 ± 0.80% (40.79, 39.80, 41.39) | 5.68 | — / — | — / — / — | 245.1 / 3226.4 KB | **56.56%** | 9.15% | 93.33% |
| `CoLaR + CA 12/4` | 3 (`s0..s2`) | 39.93 ± 0.31% (40.26, 39.65, 39.88) | 6.32 | 73.48% / 42.06% | 14.02% / 0.15% / 26.89% | 256.7 / 2621.1 KB | 54.56% | 8.90% | 94.26% |
| `CoLaR c=5` | 3 (`s0..s2`) | 33.74 ± 0.50% (34.27, 33.66, 33.28) | 5.75 | 54.37% / 36.31% | 14.23% / 1.44% / 27.92% | 256.9 / 2602.6 KB | 51.44% | 7.86% | 86.67% |
| `CoLaR c=4` | 3 (`s0..s2`) | 35.10 ± 0.72% (34.27, 35.56, 35.48) | 6.77 | 63.93% / 39.03% | 14.04% / 2.20% / 29.88% | 271.7 / 2638.4 KB | 53.00% | 8.29% | 94.81% |
| `No-CoT SFT` | 3 (`s0..s2`) | 28.20 ± 0.42% (28.28, 27.75, 28.58) `[PENDING: fixed-regex rescore]` | — | — / — | — / — / — | 102.8 / 2176.2 KB (2040.5 pre-ans) | 43.56% | 6.72% | 57.78% |

*(Matched A100 pre-answer KV: `CoT` `2883.9 KB`, `No-CoT` `2040.5 KB`. Verifier-guided Best-of-N (`wave1_bon`, `m3_route_b_10ep_s0`, `temp=1.0`, greedy answer): `Unweighted Maj@1/@4/@8` and `Verifier Maj@1/@4/@8` all give `41.77%` vs `41.70%` greedy [`Pass@8=41.85%`, `ValidStep 70.42% -> 71.04%`] due to collapsed `LatentPolicy` `std`; high-temp `s0` BoN `T_lat=3..10, T_ans=0.7` (`rb_risk_cov`) lifts `Pass@8` only to `43.14%` [`UnwMaj@8=42.00–42.15%`, `VerMaj@8=41.62–42.08%`, `UniqAns@8=1.41–1.43`]. Scheduled sampling + stop-weight 1-ep fine-tunes from `m3_route_b_10ep_s0`: `wave1_sched_stop` (`p_ss 0->0.5, sw=2.5`) reaches `40.64%` GSM8K Test [`#L=5.74`, `Exact=51.33%`, `Early=35.56%`, `ProbAllSteps=16.83%`, `bs=1 246.5 ms / 2598.9 KB`, `SVAMP=56.67%`, `GSM-Hard=9.40%`, `MultiArith=96.67%`]; gentle `sched_ss035_sw10` (`p_ss 0->0.35, sw=1.0`) reaches `40.41%` [`#L=5.98`, `Exact=53.15%`, `Early=31.39%`, `ProbAllSteps=16.68%`, `bs=1 305.4 ms / 2612.0 KB`, `SVAMP=58.33%`, `GSM-Hard=9.25%`, `MultiArith=95.00%`]; `sched_ss035_sw13` (`p_ss 0->0.35, sw=1.3`) reaches `39.73%` [`#L=6.05`, `Exact=53.75%`, `Early=30.10%`, `ProbAllSteps=17.21%`, `bs=1 315.5 ms / 2614.9 KB`, `SVAMP=57.00%`, `GSM-Hard=9.33%`, `MultiArith=95.00%`]. By contrast, paired 3-seed verifier risk-coverage (`cot_verified_flagged_split_fixed_regex`, `1149504`) lifts `Route B` selective accuracy from `41.95 ± 0.66%` to **`71.55 ± 0.98%`** at `46.60 ± 1.76%` coverage (`valid_frac == 1.00`, rejected acc `16.14%`), while paired `CoT SFT` scores `75.49 ± 2.01%` accepted / `40.39 ± 1.28%` flagged → **`54.92 ± 0.73%`** empirical cascade [`663.6 ms, 1.05×` w/ verify; `639.0 ms, 1.09×` no check; `2819.4 KB` KV] vs standalone `CoT SFT` `56.79 ± 0.95%`.)*

### 8a. Gatekeeper Diagnostic on `m3_route_b_10ep_s0` (`n=1,319` GSM8K-Aug Test, `diag_rb_12_4`)
*(Executed without changing model code; `FP16` V100 sanity: `E2E=41.70%`, `TF Step=89.83%`, `FR Step=45.89%`, `#L_gold=6.50` vs `#L_pred=6.50`.)*

| Diagnostic Slice | `n` | Codec Ceil (tok) | TF Exact (tok / val) | FR-Present (tok) | FR-Prefix-Clean (tok) | Causal Surprisal (`AUC` / `r|L` vs TF fail) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| **`R=12` Expr (`all`)** | 4,291 | 99.39% | 47.45% / 47.45% | 35.77% (`n=3,908`) | 52.24% (`n=2,121`) | `AUC=0.6208` / `r|L=+0.1912` (Q1 `37.4%` → Q4 `64.6%`) |
| `R=12` Expr (`L=1..4`) | 84 | 100.00% | 5.95% / 5.95% | 0.00% | 0.00% | — |
| `R=12` Expr (`L=5..7`) | 4,036 | 99.83% | 49.80% / 49.80% | 37.42% | 54.39% | `AUC=0.6145` (`L<8`) |
| `R=12` Expr (`L=8..12`) | 171 | 88.89% | **12.28%** / 12.28% | 13.84% | 24.00% | `AUC=0.7381` / `r|L=+0.2615` (Q1 `76.7%` → Q4 `100.0%`) |
| **`R=4` Res (`all`)** | 4,285 | 99.98% | **93.68% / 94.63%** | 46.62% (`n=3,891`) | **95.85%** (`n=1,109`) | **`AUC=0.8514` / `r|L=+0.3630`** (Q1 `0.7%` → Q4 `19.6%`) |
| `R=4` Res (`L=2`) | 3,685 | 99.97% | 96.53% / 96.88% | 49.33% | 96.97% | — |
| `R=4` Res (`L=3, 4`) | 404 / 193 | 100.00% | 77.97% / 79.46% (`L=3`), 72.02% / 84.97% (`L=4`) | 29.55% / 29.38% | 82.00% / 83.33% | — |

- **Stop-horizon (`#L_pred` vs `#L_gold`):** `Exact = 55.42%` (`731/1,319`, E2E `58.69%`), `Early = 23.05%` (`304`, E2E `11.51%`), `Late = 21.53%` (`284`, E2E `30.28%`); `Delta` `mean=-0.004 ± 1.965`, `MAE=1.174`, `±2: 430`, `±4: 103`, `odd: 19`; `#L_gold>=9` (`n=227`) stops early `61.67%` of the time (`E2E=14.98%`), whereas `#L_gold<=4` (`n=436`) stops late `37.16%`. Under TF, `82.26%` emit exact end `###` (`8.11%` premature, `9.86%` missed).

### 8b. Pre-Architecture Mechanistic Diagnostic Suite (`diag_pre_arch`, `1115846`)
*(Zero-training `BF16` diagnostics on `m3_route_b_10ep_s0..s2` (`n=1,319` GSM8K-Aug, `n=1,319` GSM8K-Aug-NL, `n=500` ProsQA) + `M1 R=1` [`local_colar_gen_r1_s0`]; `outputs/pre_arch_diagnostics.{json,txt}`.)*

| Diagnostic | Key Slice / Comparison | Headline Verified Metrics |
| :--- | :--- | :--- |
| **1. `R=12` Taxonomy & `L=1..4`** | `TF` (`n=2,247`) / `FR-clean` (`n=1,003`) | `WrongOpnd`: **59.41%** / **54.74%**; `Benign`: 27.37% / 36.29%; `WrongOp`: 4.76% / 5.08%; `Malformed`: 8.46% / 3.09%; `L=1..4` (`n=84`): `76` `sub_chunk=0` short steps, `8` expr tails |
| **2. Counterfactual `M1 R=1` vs `Route B`** | `All` / `L<=5` / `L=6..7` / `L>=8` | `M1 R=1` (`#L=25.10`) E2E: **47.46% / 56.33% / 42.45% / 24.50%** vs `Route B` (`#L=6.52`): **41.77% / 50.22% / 37.42% / 18.54%** (`+5.69 / +6.11 / +5.03 / +5.96` pp) |
| **3. Boundary Simulation** | `Aug` (`12/4` vs `surp_2_8` vs `hnet_after`) | `#L=6.50 / 6.54 / 6.27`; `surp_var`: `144.29 -> 38.14 (-73.6%)` / `135.80 (-5.9%)`; `stepCross`: `0.0% / 32.9% / 26.8%` |
| **3b. Boundary Simulation (NL)** | `Aug-NL` (`12/4` vs `6/4` vs `rate-matched`) | `#L=7.88 / 13.92 / 9.81`; `surp_var`: `69.10 -> 28.05 (-59.4%) / 37.44 (-45.8%)`; `stepCross`: `0.0% / 0.0% / 20.2%` |
| **4. ProsQA `Route B` (`s0`)** | `Expr` (`n=1,891`) vs `Res` (`n=1,891`) | `Expr`: **TF 100.00% / FR-clean 99.58%** vs `Res`: **TF 89.00% / FR-clean 87.12%** (`E2E=97.40%`, `#L_pred=8.29 vs 7.56`, `surprisal AUC=0.7867`) |
| **5. Drift & `Snap-to-Text`** | `j=1..6` FR & `Snap` rollout (`s0`) | `FR-Step`: `59.72% -> 3.45%` (`L2: 8.59 -> 16.74`, `clean: 7.80 -> 1.43`); `Snap`: E2E **39.50%** (`-2.27` pp), `ValidStep=88.64%` (+18.6 pp), `ProbAll=18.20%` |
| **6. 3-Seed Error Overlap** | `m3_route_b_10ep_s0..s2` (`n=1,319`) | `3/3 right`: 29.42% (`388`); `0/3 wrong`: **44.28%** (`584`, `69.54%` at `L>=8`); `Oracle=55.72%`, `Majority=40.71%`, `kappa=0.627–0.664` |

### 8c. Matched Full-A100 BF16 `bs=1` Benchmarks (`c0019`, `n=200`) & Paired Verify-Then-Fallback (`cot_rb_split`, fixed regex `1149504`; 3-seed `±` is `ddof=1`)
*(Tables 7 and 8 above now report these matched full-A100 BF16 `bs=1` latencies and KVs; pre-answer SFT KV on full A100 BF16: GSM8K `CoT` `2883.9 KB`, `No-CoT` `2040.5 KB`; ProsQA `11670.2 / 10472.6 KB`; ProntoQA v2: 21/24 non-CODI Stage-2/SFT runs done; faithful CODI k=6 (`1153424/44/45`) + A100 BF16 `bs=1` `[PENDING]`. Table updated 2026-12-23 with fixed `_FINAL_HASH_RE` CoT SFT re-score `1149504`.)*

| Operating Mode (`cot_rb_split`, `n=1,319`, 3 seeds) | Accepted Share | `Route B` Acc. (Acc / Flag) | Paired `CoT SFT` Acc. (Acc / Flag) | Empirical Cascade | Matched A100 Lat (`w/ Ver` / `no-Ver`) | Weighted KV |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| `Route B` only | 100.00% | 41.95 ± 0.66% / — | 56.79 ± 0.95% / — | 41.95 ± 0.66% | 292.1 (2.38×) / 267.4 ms (2.60×) | 2626.7 KB |
| `valid_frac >= 0.50` | 79.20 ± 0.70% | 51.18 ± 1.02% / 6.80 ± 1.41% | 63.84 ± 1.15% / 29.89 ± 0.89% | 46.75 ± 0.68% | 436.8 (1.59×) / 412.1 ms (1.69×) | 2701.8 KB |
| `valid_frac >= 0.75` | 55.95 ± 1.78% | 63.78 ± 0.54% / 14.21 ± 0.83% | 70.78 ± 1.98% / 38.91 ± 1.94% | 52.84 ± 0.79% | 598.5 (1.16×) / 573.9 ms (1.21×) | 2785.6 KB |
| `valid_frac == 1.00` | 46.60 ± 1.76% | **71.55 ± 0.98%** / 16.14 ± 0.22% | **75.49 ± 2.01%** / 40.39 ± 1.28% | **54.92 ± 0.73%** | **663.6 (1.05×)** / 639.0 ms (1.09×) | 2819.4 KB |

### 8d. Causal Structure & Counterfactual Audit (`s0`, Exploratory — `outputs/causal_audit/`, Complete)
*(Stand-alone read-only audit adapting Li et al., ICML 2026, arXiv:2602.08783v3; full `NVIDIA A100 80GB PCIe BF16` on `c0020`/`c0021`. Not synced to `good-latent-thought`. Completed via `1144310/1144311/1144325/1144341–1144344` + patched `1145123–1145126` + CPU `scripts/analyze_causal_audit.py` [`summary.{json,txt}`, 4 PDF+PNG figures].)*

**Step 3 Baseline Reconciliation & No-Op Smoke (`1144310`, `1144311`, 8/8 `PASS`):**

| Model Key | Dataset | `s0` Test Acc | Expected Acc | Diff | Mean `#L` | `max_logit_diff` | No-op Mismatch | Zero Flip (`n=16`) | Extra |
| :--- | :---: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :--- |
| `gsm8k_route_b` | GSM8K-Aug | 41.55% | 41.85% | -0.30 pp | 6.51 | 0.00e+00 | 0 | 8/16 (50.0%) | `valid=70.90%`, `eq100=48.45%`, role-parity `99.66%` |
| `gsm8k_cot` | GSM8K-Aug | 56.71% | 56.86% | -0.15 pp | 3.28 | 0.00e+00 | 0 | 6/56 (10.7%)* | Layer-0 `inputs_embeds` span hook (CPU-rescored fixed `_FINAL_HASH_RE`; `*`smoke pre-fix) |
| `gsm8k_codi` | [PENDING — faithful 1153424–1153453; legacy quarantined below] | — | — | — | — | — | — | — | — |
| `gsm8k_colar_ca` | GSM8K-Aug | 40.03% | 40.26% | -0.23 pp | 6.31 | 0.00e+00 | 0 | 6/16 (37.5%) | `valid=25.95%`, `eq100=0.76%` |
| `gsm8k_colar_c5` | GSM8K-Aug | 34.72% | 34.27% | +0.45 pp | 5.90 | 0.00e+00 | 0 | 5/16 (31.2%) | Pre-`embeds_std` `sample_val` |
| `prosqa_route_b` | ProsQA | 97.00% | 97.00% | 0.00 pp | 8.31 | 0.00e+00 | 0 | 2/16 (12.5%) | Pre-`codec_in_proj` `z_next` |
| `prosqa_codi` | [PENDING — faithful 1153424–1153453; legacy quarantined below] | — | — | — | — | — | — | — | — |
| `prosqa_colar_ca` | ProsQA | 95.20% | 94.80% | +0.40 pp | 8.66 | 0.00e+00 | 0 | 5/16 (31.3%) | Pre-`embeds_std` `sample_val` |

**GSM8K-Aug Full 5-Model RQ1 / RQ2 Comparison (`1144342` `Route B`, `1151223` `CoT-SFT`, `1144344` `CODI k=6`, `1145123` `CoLaR+CA`, `1145124` `CoLaR c=5`; `fb=0` on all 5):**

| Model / Operator | RQ1 Overall `flip (r2w/w2r)` | `flip\|correct` / `flip\|wrong` | `valid=1.00` / `<1.00` | `#L=6` TF `Loc/Span/EO/LI` | `#L=6` TF `sumW` | `#L=6` `W^LM` `Loc/Span/EO/LI` (`sumW`) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| `gsm8k_route_b` `mean_step` (`n=8,532`) | **`36.17%`** (`34.92/1.25`) | **`92.89%`** / `2.01%` | `65.28%` / `14.29%` | `0.283 / 2.527 / 0.538 / 0.694` | **`76.051`** | `0.326 / 2.298 / 0.604 / 0.595` (`34.997`) |
| `gsm8k_route_b` `zero` (`n=8,532`) | **`33.73%`** (`32.28/1.45`) | **`85.87%`** / `2.33%` | `60.78%` / `13.41%` | `0.260 / 2.559 / 0.588 / 0.682` | **`69.720`** | `0.322 / 2.433 / 0.565 / 0.603` (`83.315`) |
| `gsm8k_colar_ca` `mean_step` (`n=8,300`) | **`34.83%`** (`33.60/1.23`) | **`92.57%`** / `1.93%` | `27.27%*` / `34.89%` | `0.280 / 2.543 / 0.555 / 0.696` | **`77.090`** | — *(disabled)* |
| `gsm8k_colar_ca` `zero` (`n=8,300`) | **`25.58%`** (`23.52/2.06`) | **`64.79%`** / `3.23%` | `19.70%*` / `25.63%` | `0.253 / 2.532 / 0.585 / 0.679` | **`50.457`** | — *(disabled)* |
| `gsm8k_colar_c5` `mean_step` (`n=7,585`) | **`27.01%`** (`26.12/0.90`) | **`93.22%`** / `1.25%` | — / `27.01%` | `0.263 / 2.579 / 0.590 / 0.701` | **`80.335`** | — *(disabled)* |
| `gsm8k_colar_c5` `zero` (`n=7,585`) | **`21.69%`** (`19.35/2.33`) | **`69.08%`** / `3.24%` | — / `21.69%` | `0.247 / 2.600 / 0.603 / 0.682` | **`56.857`** | — *(disabled)* |
| `gsm8k_cot` `mean_step` (`n=4,324`) | `36.26%` (`33.44/2.82`) | `63.59%` / `5.95%` | `40.37%` / `9.67%` | `0.543 / 1.701 / 0.616 / 0.378` | `8.764` | — *(disabled)* |
| `gsm8k_cot` `zero` (`n=4,324`) | `22.11%` (`18.55/3.56`) | `35.27%` / `7.51%` | `23.95%` / `10.19%` | `0.549 / 1.682 / 0.608 / 0.404` | `8.414` | — *(disabled)* |
| `gsm8k_codi` `mean_step` | [PENDING — faithful 1153424–1153453; legacy quarantined below] | — | — | — | — | — |
| `gsm8k_codi` `zero` | [PENDING — faithful 1153424–1153453; legacy quarantined below] | — | — | — | — | — |

*(`#L=6` TF sample counts: `Route B` `n=419` [`ge_L6_prefix6` `n=905`: `Loc=0.299/0.277, sumW=59.741/55.906`]; `CoLaR+CA` `n=415` [`ge_L6_prefix6` `n=873`: `Loc=0.302/0.262, sumW=62.548/43.100`; `*valid=1.00` has only **`n_ex=10, n_steps=66`** (`1–3` decoded steps/ex)]; `CoLaR c=5` `n=207` [`ge_L6_prefix6` `n=591`: `Loc=0.277/0.263, sumW=65.408/46.915`; `0` traces at `valid=1.00`]; `CoT-SFT` `n=52` [`ge_L6_prefix6` `n=76`: `Loc=0.500/0.521, sumW=10.694/10.057`; `exact L=2..7` `mean_step Loc = 1.000/0.984/0.774/0.641/0.543/0.444`, `Span = 1.000..1.997`; `idx=88` had `0` parsed steps, leaving `n_ex=1,318`, `base_acc=56.68%`]. `Route B` pre- vs. post-`codec_in_proj` `zero` check [`n=100`, `626` pairs]: `||b||=0.6362`, `flip 36.90% vs 38.02%`, exact pred agreement `9.58%`. `Route B` role flips: `mean_step` `R12_expr 36.89%` vs `R4_res 35.59%`, `zero` `31.57%` vs `36.04%`; `cf_len_changed` `31.17%` / `54.75%`; stop-horizon `early/exact/late` [`n_ex=303/731/285`, base acc `10.89/58.14/31.58%`] `mean_step` flip = `10.70/50.65/28.65%` [`zero`: `10.70/46.70/27.18%`]; `W^LM` `#L=6` `zero` asymmetry: `t=1,3,5→6` = `7.52, 9.99, 7.43` vs `t=2,4→6` = `1.01, 0.98`. `CoLaR+CA` role flips: `mean_step` `R12_expr 36.91% [n=3,709], R4_res 37.83% [n=3,680], unknown 14.06% [n=882]`, `zero` `23.05% / 31.49% / 11.45%`; `cf_len_changed` `28.54% [1,170 sh/1,199 lg, empty=101]` / `72.77% [3,342 sh/2,698 lg, empty=162]`. `CoLaR c=5` `cf_len_changed`: `62.83% [1,708 sh/3,058 lg, empty=250]` / `71.94% [2,969 sh/2,488 lg, empty=92]`. `#L_gold` buckets [`<=4, 5-6, 7-8, >=9`]: `Route B` `mean_step 50.80/44.50/34.51/15.71%` [`zero 47.56/41.74/32.11/14.30%`]; `CoLaR+CA` `52.29/41.65/31.94/14.29%` [`zero 36.55/30.63/24.19/11.40%`]; `CoLaR c=5` `40.39/31.05/16.14/9.81%` [`zero 30.80/24.94/13.56/9.56%`]; `CoT-SFT` [`<=4, 5-6, 7-8`] `40.03/26.70/15.38%` [`zero 23.05/20.22/14.20%`].)*

**GSM8K-Aug Early-Stop `Acc(k) / S(k)`, Corrected 5-Way Stop-Step Stability & 3-Seed Disagreement `RQ3` (`1145125`, `1145126`):**

| Audit / Model | Slice / Step | Key Metrics |
| :--- | :---: | :--- |
| `gsm8k_codi` Early-Stop (`1145125`) | [PENDING — faithful 1153424–1153453; legacy quarantined below] | — |
| `gsm8k_colar_ca` Early-Stop (`1145125`) | `k=1..12` (`n=1,319`) | `Acc=[3.9, 11.4, 12.6, 26.5, 25.0, 34.4, 34.8, 38.8, 38.2, 39.7, 39.8, 40.0]%`; `S=[3.9..46.9]%` (`fixed_L6 n=415: Acc=[2.9, 3.9, 3.6, 24.6, 21.2, 44.6]%`) |
| `gsm8k_route_b` Early-Stop (`1145125`) | `k=1..12` (`n=1,319`) | `Acc=[3.9, 12.0, 11.1, 25.5, 23.9, 34.3, 34.8, 39.3, 39.5, 41.2, 41.0, 41.5]%`; `S=[3.9..48.0]%` (`fixed_L6 n=419: Acc=[3.8, 4.8, 4.5, 23.4, 18.6, 44.9]%`) |
| `gsm8k_route_b` 5-Way Stop-Step (`1145125`) | Pooled (`KL` / `Ent`) | `prem_final` (`n=297/298`): **`5.0024±4.5061 / 0.2701±0.5393`** (`correct n=33: 4.0282 / 0.1226`; `wrong n=264/265: 5.1242 / 0.2885`); `exact_final` (`725`): **`4.6607±5.0833 / 0.1743±0.4766`**; `late_final` (`275`): **`5.5891±4.9310 / 0.2957±0.5913`**; `cont_odd` (`2942/4260`): `1.7392±2.2357 / 1.3280±1.0487`; `cont_even` (`2974`): `3.7203±3.4041 / 1.2346±1.0253` |
| `gsm8k_route_b` 5-Way by `k` | `k=2, 4, 6, 8, 10, 12` | `k=2`: `prem=2.58/0.22(22), ex=3.49/0.49(9), late=7.15/0.99(8), cont_e=3.25/1.25(1279)`; `k=4`: `4.99/0.31(75), 3.62/0.10(246), 5.42/0.15(50), 4.01/1.18(908)`; `k=6`: `4.95/0.18(90), 4.71/0.15(249), 5.06/0.16(80), 3.99/1.24(486)`; `k=8`: `5.17/0.34(61), 5.37/0.26(153), 5.98/0.33(54), 4.22/1.25(215)`; `k=10`: `5.54/0.29(36), 6.78/0.23(54), 5.82/0.41(57), 4.90/1.45(65)`; `k=12`: `7.58/0.25(9), 6.81/0.56(12), 6.03/0.40(21), 5.19/1.42(21)` |
| MWU + 95% Boot CI (`diff=g1-g2`) | `prem` vs `exact` / `late` vs `exact` | `prem-ex`: pooled `KL +0.342 [-0.287,+1.025] p=1.36e-2`, `Ent +0.096 [+0.028,+0.170] p=3.67e-12`; `k=4`: `KL +1.373 p=5.50e-3`, `Ent +0.210 p=2.45e-5`; `k=6`: `KL +0.245 p=0.281`, `Ent +0.034 p=9.73e-6`; `k=8`: `KL -0.201 p=0.526`, `Ent +0.078 p=0.127`. `late-ex`: pooled `KL +0.928 [+0.226,+1.649] p=4.87e-4`, `Ent +0.121 [+0.046,+0.204] p=1.03e-7`; `k=4`: `KL +1.798 p=2.19e-2`, `Ent +0.052 p=2.95e-3`; `k=6`: `KL +0.353 p=0.633`, `Ent +0.014 p=0.456`; `k=8`: `KL +0.613 p=0.078`, `Ent +0.071 p=0.164` |
| `gsm8k_route_b` `RQ3` 3-Seed Disagr. (`1145126`) | `n=298` (`gvw=178, wvw=120`, RB-defined) | `t=0 → term`: `SS_sum 0.1086 → 0.0082`, `Mass(A+B) 0.1072 → 0.8754`, `P(s0)_s 0.5530 → 0.9513` (self-strat: `own_eq_gold n=110: 0.6305→0.9999 [Mass 0.990]`, `own_eq_wrong n=55: 0.5046→0.0174 [Mass 0.929]`, `other n=13: 0.6687→0.3115 [Mass 0.050]`) |
| `gsm8k_codi` `RQ3` 3-Seed Disagr. (`1145126`) | [PENDING — faithful 1153424–1153453; legacy quarantined below] | — |

**Idea 2 — On-Manifold Semantic `do`-Edits (`1144341`, GSM8K-Aug Test, `gsm8k_route_b`: `420` eligible / `400` unique `y_cf != y_base`; `gsm8k_colar_ca`: `0` eligible):**

| Arm (`gsm8k_route_b`) | Local Uptake (`n=420`) | Faithful E2E (`y_cf`) | Operand Copied + Err | Pure Bypass (no uptake) | Collapse | Other Drift |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| `pos_control` (re-enc `v`) | 0.00% | 1 (0.25%) | 0 (0.00%) | **396 (99.00%)** *(416/420 = 99.05% preserved)* | 0 (0.00%) | 3 (0.75%) |
| **`semantic_edit` (`v → v'`)** | **98.10%** | **295 (73.75%)** | **100 (25.00%)** | **0 (0.00%)** | **3 (0.75%)** | **2 (0.50%)** |
| `zero` (`z_j ← 0`) | 2.38% | 5 (1.25%) | 10 (2.50%) | 12 (3.00%) | 201 (50.25%) | 172 (43.00%) |
| `mean_step` (`z_j ← μ_t`) | 4.05% | 8 (2.00%) | 15 (3.75%) | 9 (2.25%) | 160 (40.00%) | 208 (52.00%) |
*(Precedence note: `scripts/causal_latent_eval.py:772` checks `local_uptake` before `y_base`: `0/400 (0.00%)` reverted to `y_base` without local uptake, while `8/400 (2.00%)` inside `operand_copied_error` still emitted `y_base` after propagating the edited operand.)*

**ProsQA Early-Stop `Acc(k) / S(k)` & `RQ3` Concept-Probe Calibration (`1144325` `ExitCode 0:0`, all 3/3 complete; exact CUDA vs. CPU parity `max_abs_pair_acc_diff = 0.0`, `n=500`):**

| Model / Step | `Acc(k)` | `S(k)` | `two_mode` | `TF SS_sum` | Probe `SS(t)` | `pair_acc` | `AUROC` | `mean(max p)` | `Brier` | Overconf. Gap |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `prosqa_codi` `t=1..6` | [PENDING — faithful 1153424–1153453; legacy quarantined below] | — | — | — | — | — | — | — | — | — |
| `prosqa_colar_ca` `t=1` | 3.0% | 3.0% | 8/500 | 0.017 | 0.098 | 0.504 | 0.499 | 0.902 | 0.424 | +0.398 |
| `prosqa_colar_ca` `t=2` | 22.0% | 23.4% | 8/500 | 0.026 | 0.095 | 0.506 | 0.509 | 0.905 | 0.422 | +0.399 |
| `prosqa_colar_ca` `t=3` | 26.0% | 37.2% | 8/500 | 0.015 | 0.098 | 0.552 | 0.574 | 0.902 | 0.385 | +0.350 |
| `prosqa_colar_ca` `t=4` | 48.6% | 60.6% | 8/500 | 0.027 | 0.111 | 0.544 | 0.568 | 0.889 | 0.378 | +0.345 |
| `prosqa_colar_ca` `t=5` | 55.4% | 65.6% | 8/500 | 0.026 | 0.081 | 0.718 | 0.805 | 0.919 | 0.239 | +0.201 |
| `prosqa_colar_ca` `t=6` | 63.4% | 80.8% | 8/500 | 0.026 | 0.084 | 0.686 | 0.769 | 0.916 | 0.257 | +0.230 |
| `prosqa_colar_ca` `t=7` (`n=307`) | 69.8% | 83.0% | 8/500 | 0.035 | 0.066 | 0.801 | 0.915 | 0.934 | 0.151 | +0.132 |
| `prosqa_colar_ca` `t=8` (`n=307`) | 83.2% | 92.4% | 8/500 | 0.022 | 0.067 | 0.811 | 0.884 | 0.933 | 0.157 | +0.122 |
| `prosqa_colar_ca` `t=9` (`n=113`) | 87.2% | 93.6% | 8/500 | 0.042 | 0.093 | 0.726 | 0.825 | 0.907 | 0.211 | +0.181 |
| `prosqa_colar_ca` `t=10` (`n=112`) | 92.4% | 97.0% | 8/500 | 0.030 | 0.100 | 0.696 | 0.797 | 0.900 | 0.234 | +0.204 |
| `prosqa_colar_ca` `t=11..12` (`n=39`) | 93.6/94.2% | 97.2/97.4% | 8/500 | 0.072/0.074 | 0.165/0.179 | 0.538/0.462 | 0.569/0.517 | 0.835/0.821 | 0.349/0.372 | +0.297/+0.359 |
| `prosqa_route_b` `t=1` | 28.4% | 28.4% | 4/500 | 0.054 | 0.102 | 0.528 | 0.524 | 0.898 | 0.404 | +0.370 |
| `prosqa_route_b` `t=2` | 19.2% | 39.4% | 4/500 | 0.044 | 0.091 | 0.532 | 0.514 | 0.909 | 0.417 | +0.377 |
| `prosqa_route_b` `t=3` | 43.2% | 59.4% | 4/500 | 0.044 | 0.103 | 0.500 | 0.520 | 0.897 | 0.415 | +0.397 |
| `prosqa_route_b` `t=4` | 50.6% | 72.6% | 4/500 | 0.024 | 0.095 | 0.530 | 0.534 | 0.905 | 0.408 | +0.375 |
| `prosqa_route_b` `t=5` (`n=499`) | 79.4% | 87.4% | 4/500 | 0.026 | 0.092 | 0.713 | 0.783 | 0.908 | 0.245 | +0.195 |
| `prosqa_route_b` `t=6` (`n=499`) | 83.2% | 94.0% | 4/500 | 0.014 | 0.079 | 0.685 | 0.780 | 0.921 | 0.257 | +0.235 |
| `prosqa_route_b` `t=7` (`n=317`) | 87.4% | 95.0% | 4/500 | 0.018 | 0.058 | 0.827 | 0.938 | 0.942 | 0.133 | +0.115 |
| `prosqa_route_b` `t=8` (`n=317`) | 93.4% | 98.0% | 4/500 | 0.008 | 0.057 | 0.833 | 0.927 | 0.943 | 0.130 | +0.110 |
| `prosqa_route_b` `t=9..10` (`n=109`) | 94.2/95.8% | 98.0/98.6% | 4/500 | 0.020/0.006 | 0.056/0.065 | 0.780/0.725 | 0.816/0.772 | 0.944/0.935 | 0.179/0.222 | +0.164/+0.210 |
| `prosqa_route_b` `t=11..12` (`n=32`) | 96.0/96.4% | 98.6/98.8% | 4/500 | 0.017/0.021 | 0.134/0.133 | 0.656/0.563 | 0.525/0.475 | 0.866/0.867 | 0.370/0.425 | +0.209/+0.305 |

*(Baseline `TF SS_sum(t=0)`: `prosqa_colar_ca` `0.023`, `prosqa_route_b` `0.060`. `fixed_L6` subsets: `prosqa_colar_ca` `n=193` `Acc=[2.1, 18.7, 24.4, 63.7, 68.9, 99.0]%`, `S=[2.1, 19.7, 34.2, 69.9, 74.6, 99.5]%`; `prosqa_route_b` `n=182` `Acc=[35.7, 24.7, 46.7, 66.5, 95.1, 98.4]%`, `S=[35.7, 50.0, 67.6, 85.7, 97.3, 99.5]%`. `max_abs_ss_diff`: `colar_ca 6.24e-08`, `route_b 3.38e-07`.)*

---

### 8e. Step 2 Multi-Slot Redundancy & Static-Bias Audit (`21/21` `var_decomp`/`all_slot` + `4/4` GSM8K `m_of_t` + `2/3` ProsQA `m_of_t` Complete; 3-seed `±` is `ddof=1`)

*(Exploratory audit under `outputs/causal_audit/redundancy_step2/`; all runs on full `NVIDIA A100 80GB PCIe` in `torch.bfloat16`, `torch 2.14.1+cu126`, strict `bs=1` greedy. Jobs: `stats_cache`/`smoke` `1145143` [GSM8K `s0`] & `1145144` [ProsQA `s0`]; `var_decomp`/`rq1_crosscheck` `1145187`; `all_slot` `s0` `1145198`/`1145280`/`1145559`; `batch_verify_all` `1145560` [`c0019`]; `gsm8k` `m_of_t` `1145626–1145629` [`COMPLETED 0:0`]; `gsm8k` `s1/s2` `1148980` [superseded `1145621`]; `prosqa` `s1/s2` `1150940` [`COMPLETED 0:0`, `19:19 EST`, replacing `1145622`]; `prosqa` `m_of_t` `1150941` [`red_mt_pc`, `prosqa:codi`, legacy quarantined below] & `1150942` [`red_mt_pr`, `c0019`, `COMPLETED 0:0`, `n_rows=34,334, m0=0/0, m1_cl_aflip=18.40%, m1_co_aflip=2.93%, m1_cl_cflip=17.60%, m1_co_cflip=2.73%, fb=306`]. All `21/21` `smoke` checks report `pass=True`. Remaining: `prosqa:colar_ca` `m_of_t` `1150943` `[PENDING]` + `analyze_codi_redundancy.py` final verdict/figures.)*

#### Reconciliation, Load Verification, `val` vs `train_1000` Agreement & BF16 Batch Check (`s0`)

| Dataset : Model (`s0`) | Base Acc (ref, diff) | `#L_pred` | `miss` (`ign`, `bad`) / `unexp` | `val` vs `train_1k` `cos` / `rel_L2` | `fb` (val / tr1k, matched) | `batch_verify` `maxΔ` (`cl` / `co`), `mis`/`N` (`spd`) |
|---|---:|---:|---:|---:|---:|---|
| `gsm8k:route_b` (`||b||=0.6362`, parity `99.66%`) | **41.55%** (41.85%, `-0.30 pp`) | 6.51 | 899 (752, 0) / 0 | 0.9206 / 0.3726 | 51 / 51 | FAIL: `1.562 / 0.488`, `(17,4)/200` (`13.2×`) |
| `gsm8k:codi` (`k=6`) | [PENDING — faithful 1153424–1153453; legacy quarantined below] | — | — | — | — | — |
| `gsm8k:colar_ca` (`12/4`) | **40.03%** (40.26%, `-0.23 pp`) | 6.31 | 147 (0, 0) / 0 | 0.9894 / 0.1177 | 114 / 114 | FAIL: `9.402 / 0.375`, `(15,4)/200` (`14.3×`) |
| `gsm8k:colar_c5` (`c=5`) | **34.72%** (34.27%, `+0.45 pp`) | 5.90 | 147 (0, 0) / 0 | 0.9843 / 0.1604 | 242 / 300 | FAIL: `14.250 / 0.594`, `(31,10)/147` (`11.2×`) |
| `prosqa:route_b` (`||b||=0.0746`, parity `99.83%`) | **97.00%** (97.00%, `+0.00 pp`) | 8.31 | 899 (752, 0) / 0 | 0.9369 / 0.2686 | 306 / 242 | FAIL: `4.625 / 0.703`, `(14,6)/241` (`7.6×`) |
| `prosqa:codi` (`k=6`) | [PENDING — faithful 1153424–1153453; legacy quarantined below] | — | — | — | — | — |
| `prosqa:colar_ca` (`12/4`) | **95.20%** (94.80%, `+0.40 pp`) | 8.66 | 147 (0, 0) / 0 | 0.9945 / 0.0833 | 493 / 415 | FAIL: `18.961 / 0.500`, `(38,14)/242` (`8.5×`) |

*(All 7/7: `anti_leakage` `tv=0, tt=0`, `max_logit_diff_noop=0.00e+00`, `noop=m0_cl=m0_co=mT_cl_vs_co=iso=0`. Checkpoints: `m3_route_b_10ep_s0/colar_codec_gen_final.pt` + `m2_compute_aware_b12_4_s0/codec_final.pt`; `m3_colar_ca_b12_4_10ep_s0/colar_final.pt`; `m3_colar7_10ep_s0/colar_final.pt`; `m3_prosqa_rb_gen_15ep_s0/colar_codec_gen_final.pt` + `m3_prosqa_rb_codec_15ep_s0/codec_final.pt`; `m3_prosqa_colar_ca_b12_4_15ep_s0/colar_final.pt`. `gsm8k:route_b`: `valid_step_micro=70.90%` [`2,989/4,216`], `valid_frac_macro=72.00%`, `eq100=48.45%` [`0/1,319` trace diffs vs `1144310`]. `natural_stop` raw logged `fb=68588`/`71226`/`26000`/`27000` reflect pre-populating `rmap` for unused high `t<=64`; effective fallbacks at `t<=max_L_cf` are `gsm8k:route_b` `val=7,073` [`max_L=63`] / `tr1k=4,813` [`64`], `gsm8k:colar_ca` `335` [`16`] / `275` [`15`], `gsm8k:colar_c5` `tr1k=0` [`5`], `prosqa:route_b` `22,140` [`64`] / `22,308` [`64`]. `gsm8k:colar_c5` `fb=242` (`all_mean_lat_val_matched`) spans `ts=[12..64]` (`t=11` `ref_count=20`, no fallback), whereas `all_mean_lat_train1k_matched` (`fb=300`) and `all_mean_lat_train1k_natural` (`fb=71,226`) span `ts=[11..64]` (`t=11` `ref_count=16 < 20`). `smoke` `rq1_crosscheck` (`n=100`, answer-str flip): `gsm8k:route_b` `95.87%` [`604/630`].)*

#### ANOVA Variance Decomposition & Static-Bias Geometry (`s0`, `1145187`)

| Dataset : Model (`view`) | Balanced `#L=6` (`n`): `VarT / VarI / VarR` | Full Unbal (`n_ex, n_pts`): `VarT / VarI / VarR` (`cross%`) | Role-Split `bal_first3`: `VarT / VarI / VarR` | `pair_cos` (`t=1..6`) | `cos_tr1k / relDev / normR` (`mu_t` pooled; `mu_g` in fn) | PCA `top1` / `PR` / `erank` | `ref_res` (`tr1k`) |
|---|---|---|---:|---:|---:|---:|---:|
| `gsm8k:route_b` (`hook`) | `419`: 16.82 / 25.23 / **57.95%** | `1319, 8583`: 16.08 / 24.68 / 59.66% (`-0.42%`) | `R12` (`907`): 9.05/44.32/46.63%; `R4` (`902`): **0.34**/51.31/48.35% | 0.0150 | 0.4287 / 0.8960 / 0.4129 | 12.8% / 28.58 / 53.50 | 84.26% |
| `gsm8k:route_b` (`post_proj`) | `419`: 19.75 / 25.03 / **55.23%** | `1319, 8583`: 18.89 / 24.43 / 57.02% (`-0.34%`) | `R12` (`907`): 5.89/45.43/48.68%; `R4` (`902`): 0.41/52.34/47.25% | 0.0284 | — | 17.6% / 19.88 / 41.20 | — |
| `gsm8k:codi` (`hook`) | [PENDING — faithful 1153424–1153453; legacy quarantined below] | — | — | — | — | — | — |
| `gsm8k:colar_ca` (`hook`) | `415`: 40.94 / 21.77 / 37.29% | `1319, 8318`: 39.87 / 21.79 / 38.54% (`-0.20%`) | `R12` (`879`): 8.82/46.98/44.19%; `R4` (`873`): **0.19**/49.20/50.61% | 0.5509 | 0.8454 / 0.5217 / 0.8357 | 41.7% / 5.35 / 19.76 | 28.88% |
| `gsm8k:colar_c5` (`hook`) | `207`: 20.61 / 25.15 / **54.24%** | `1319, 7788`: 13.27 / 26.09 / 61.95% (`-1.31%`) | — | 0.5776 | 0.8008 / 0.5849 / 0.7771 | 24.4% / 11.22 / 27.44 | 37.54% |
| `prosqa:route_b` (`hook`) | `182`: 21.27 / 15.81 / **62.92%** | `500, 4156`: 22.12 / 13.58 / 66.03% (`-1.72%`) | `odd` (`499`): 18.90/27.09/54.01%; `even` (`499`): **0.15**/32.49/67.36% | 0.0032 | 0.4482 / 0.8887 / 0.4469 | 14.7% / 17.59 / 34.18 | 81.81% |
| `prosqa:route_b` (`post_proj`) | `182`: 49.88 / 10.37 / 39.75% | `500, 4156`: 50.87 / 8.90 / 41.54% (`-1.31%`) | `odd` (`499`): 45.35/18.26/36.39%; `even` (`499`): 0.15/32.72/67.13% | 0.0058 | — | 41.1% / 4.57 / 9.20 | — |
| `prosqa:codi` (`hook`) | [PENDING — faithful 1153424–1153453; legacy quarantined below] | — | — | — | — | — | — |
| `prosqa:colar_ca` (`hook`) | `193`: 37.02 / 14.31 / **48.67%** | `500, 4332`: 36.56 / 13.86 / 50.44% (`-0.86%`) | `odd` (`500`): 20.06/26.61/53.33%; `even` (`500`): **0.14**/32.53/67.32% | 0.4556 | 0.7967 / 0.5859 / 0.7967 | 31.9% / 6.72 / 17.77 | 37.89% |

*(Table column updated to sample-weighted per-step `mu_t` across `geometry_by_step[1..6]`; `geometry_pooled_1_6` vs `mu_global` gives `cos_tr1k/relDev/normR`: `gsm8k` `rb=0.0823/0.9971/0.0768`, `ca=0.7337/0.6852/0.7305`, `c5=0.7720/0.6311/0.7465`; `prosqa` `rb=0.0369/0.9995/0.0491`, `ca=0.6679/0.7437/0.6776`. All balanced `#L=6` and `bal_first3` slices satisfy exact ANOVA orthogonality `|cross| <= 2.96e-12`. Role-specific `pair_cos`: `gsm8k:route_b` `R12=0.1223, R4=0.1612`; `gsm8k:colar_ca` `R12=0.7545, R4=0.6337`; `prosqa:route_b` `odd=0.1413, even=0.1484`; `prosqa:colar_ca` `odd=0.7331, even=0.4976`. `prosqa:route_b` `all_zero` pre `30.60%` [`mal=51.6%`] vs post `65.00%` [`mal=10.4%`] reflects `RMSNorm(eps=1e-5)` scaling `codec_in_proj(0)=b` [`RMS_1e-5=0.003566`, `cos(b,real)=0.0215`] by `280.40×` [`606.51×` ignoring `eps`, `28.60×` above real `post_proj` gain `9.81×`] vs `RMSNorm(0)=0`.)*

#### Simultaneous All-Slot Ablations & Aswal et al. Fig. 20 Variance-Component Arms (`s0`, `n=1,319` / `n=500`)

*(Ref `No-CoT SFT` 3-seed: GSM8K `28.20%`, ProsQA `99.87%`. Dynamic `all_mean_*` and `all_zero*` rows report `natural / matched_base_L`; McNemar `p` / BH `q` / 95% bootstrap CI [`1,000` resamples, `seed=12345`] shown for key `matched` arms.)*

| Condition (`s0`) | `gsm8k:route_b` (`41.55%`) | `gsm8k:codi` `[PENDING]` | `gsm8k:colar_ca` (`40.03%`) | `gsm8k:colar_c5` (`34.72%`) | `prosqa:route_b` (`97.00%`) | `prosqa:codi` `[PENDING]` | `prosqa:colar_ca` (`95.20%`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `k0_strip` (`Acc_{K=0}`) | 5.69% (`-35.86`, `q=5.8e-111`) | [PENDING — faithful 1153424–1153453; legacy quarantined below] | 5.31% (`-34.72`, `q=6.4e-105`) | 5.99% (`-28.73`, `q=4.6e-79`) | 22.40% (`mal=69.4%`) | [PENDING — faithful 1153424–1153453; legacy quarantined below] | 0.60% (`mal=99.2%`) |
| `all_mean_val` (`nat / mat`) | 1.36 / 1.36% | `[PENDING]` | 1.52 / 1.21% | 1.14 / 2.12% | 48.00 / 40.60% | `[PENDING]` | 32.60 / 17.40% |
| `all_mean_tr1k` (`nat / mat`) | 0.91 / 1.67% (`b=541,c=15`) | `[PENDING]` | 1.14 / 1.14% (`b=522,c=9`) | 1.36 / 1.29% (`b=452,c=11`) | 44.00 / 41.40% (`b=283,c=5`) | `[PENDING]` | 27.80 / 15.20% (`b=404,c=4`) |
| `all_zero` pre (`nat / mat`) | 2.43 / 2.43% (`mal=16.8/8.0%`) | `[PENDING]` | 2.43 / 1.82% (`mal=12.7/11.6%`) | 2.73 / 3.56% | 0.20 / 30.60% (`mal=81.4/51.6%`) | `[PENDING]` | 0.00 / 0.40% (`mal=99.8/99.6%`) |
| `all_zero` post-proj (`nat / mat`) | 0.53 / 1.14% (`mal=20.2/6.5%`) | `[PENDING]` | — | — | 0.40 / **65.00%** (`mal=97.4/10.4%`) | `[PENDING]` | — |
| `vc_ablate_time` | 41.17% (`-0.38`, `q=0.285`) | `[PENDING]` | 39.50% (`-0.53`, `q=0.204`) | 33.97% (`-0.76`, `q=0.143`) | 97.20% (`+0.20`, `q=1.00`) | `[PENDING]` | 94.80% (`-0.40`, `q=0.688`) |
| `vc_ablate_inst` | 38.21% (`-3.34`, `q=1.2e-9`) | `[PENDING]` | 38.06% (`-1.97`, `q=1.2e-4`) | 29.64% (`-5.08`, `q=5.1e-12`) | 96.80% (`-0.20`, `q=1.00`) | `[PENDING]` | 94.80% (`-0.40`, `q=0.538`) |
| `vc_ablate_resid` | **8.64%** (`-32.90`, `q=1.4e-109`) | `[PENDING]` | **8.34%** (`-31.69`, `q=3.3e-104`) | **11.98%** (`-22.74`, `q=6.4e-70`) | **62.40%** (`-34.60`, `q=4.0e-48`) | `[PENDING]` | **18.20%** (`-77.00`, `q=9.2e-111`) |
| `vc_isolate_time` (`== tr1k mat`) | 1.67% (`0` mis) | `[PENDING]` | 1.14% (`0` mis) | 1.29% (`0` mis) | 41.40% (`0` mis) | `[PENDING]` | 15.20% (`0` mis) |
| `vc_isolate_inst` | 10.01% (`-31.54`, `q=6.1e-103`) | `[PENDING]` | 9.93% (`-30.10`, `q=6.6e-100`) | 13.12% (`-21.61`, `q=1.8e-62`) | 71.40% (`-25.60`, `q=4.3e-34`) | `[PENDING]` | 64.20% (`-31.00`, `q=1.5e-36`) |
| `vc_isolate_resid` | **36.77%** (`-4.78`, `q=1.2e-13`) | `[PENDING]` | **37.30%** (`-2.73`, `q=9.3e-7`) | **28.96%** (`-5.76`, `q=1.0e-15`) | **97.60%** (`+0.60`, `q=0.308`) | `[PENDING]` | **91.60%** (`-3.60`, `q=1.5e-4`) |
| `vc_matched_norm_rand` | 41.55% (`+0.00`, `q=1.00`) | `[PENDING]` | 39.88% (`-0.15`, `q=0.804`) | 34.65% (`-0.08`, `q=1.00`) | 97.00% (`+0.00`, `q=1.00`) | `[PENDING]` | 94.60% (`-0.60`, `q=0.292`) |

*(Key 95% paired bootstrap CIs on `Delta`, pp: `gsm8k:route_b` `all_mean_tr1k_mat [-42.76, -37.07]`, `vc_ablate_resid [-35.86, -30.17]`, `vc_isolate_resid [-5.99, -3.49]`; `prosqa:route_b` `all_mean_tr1k_mat [-60.20, -51.20]`, `vc_ablate_resid [-39.00, -30.40]`; `prosqa:colar_ca` `all_mean_tr1k_mat [-83.40, -76.20]`, `vc_ablate_resid [-80.60, -73.20]`.)*

#### 3-Seed (`s0..s2`, `ddof=1`) ANOVA & Simultaneous All-Slot Confirmation (`21/21`, `1148980` + `1150940`)

| Dataset : Model (`n_L6` `s0,s1,s2`) | `VarT / VarI / VarR` (`bal #L=6`, `hook_space`) | `role_bal_first3 VarT` (`R12/odd` vs `R4/even`) | Base Acc | `k0_strip` | `all_mean_val` (`nat / mat`) | `all_mean_tr1k` (`nat / mat`) | `all_zero` (`nat / mat`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `gsm8k:route_b` (`419,420,382`) | 16.87±2.84 / 25.01±0.66 / **58.11±2.22%** | 8.10±0.96% / **0.30±0.04%** | 41.82±0.62% | 5.66±0.12% | 1.69±0.57 / 1.77±0.52% | 1.52±0.55 / 1.62±0.23% | 2.02±0.42 / 2.22±0.19% |
| `gsm8k:codi` (`1319,1319,1319`) | [PENDING — faithful 1153424–1153453; legacy quarantined below] | — | — | — | — | — | — |
| `gsm8k:colar_ca` (`415,420,419`) | 40.48±1.13 / 21.94±0.32 / 37.59±0.81% | 8.77±0.25% / **0.18±0.02%** | 40.01±0.12% | 5.31±0.45% | 2.12±0.53 / 2.00±0.73% | 1.92±0.73 / 1.52±0.38% | 2.43±0.15 / 2.50±0.59% |
| `gsm8k:colar_c5` (`207,218,198`) | 20.83±0.63 / 24.88±0.83 / **54.29±0.20%** | — | 33.79±0.82% | 5.26±0.64% | 1.67±0.50 / 1.87±0.27% | 1.31±0.09 / 1.09±0.29% | 2.60±0.22 / 3.26±0.46% |
| `prosqa:route_b` (`182,190,191`) | 19.42±1.81 / 16.16±0.42 / **64.42±1.41%** | 16.54±2.05% / **0.15±0.01%** | 96.53±1.36% | 40.40±15.95%$^\dagger$ | 43.93±4.00 / 36.93±4.73% | 39.20±5.25 / 37.00±6.61% | 30.73±30.60 / 55.67±21.77%$^\dagger$ |
| `prosqa:codi` (`500,500,500`) | [PENDING — faithful 1153424–1153453; legacy quarantined below] | — | — | — | — | — | — |
| `prosqa:colar_ca` (`193,176,182`) | 37.43±0.64 / 14.41±0.25 / **48.16±0.53%** | 20.27±0.24% / **0.13±0.02%** | 96.00±0.72% | 2.07±1.62% | 25.13±16.15 / 26.20±13.71% | 28.40±9.31 / 25.27±13.49% | 1.00±1.73 / 0.20±0.20% |

*($^\dagger$Per-seed split on `prosqa:route_b` (`s0, s1, s2`): `k0_strip = (22.40, 52.80, 46.00)%`, `all_zero_nat = (0.20, 61.40, 30.60)%`, `all_zero_mat = (30.60, 66.60, 69.80)%`. `s1/s2` `all_slot` ran the core simultaneous arms without `vc_*` or `post_proj`.)*

#### GSM8K-Aug `m_of_t` Cumulative Curves, `leave_one_in`, & Role-Only Ablations (`s0`, `ref_stats=val`, `1145626–1145629`)

*(Strict `bs=1` BF16; `is_L6` `random` curves report `acc (ansFlip / corrFlip)`. `m0_mismatch` (`closed_loop / cached_override`): `route_b` `0/0`, `colar_ca` `0/0`, `colar_c5` `0/0`. `fb` = `51` on `route_b`, `114` on `colar_ca`.)*

| Model (`is_L6` `base`) | Semantics | `m=1` (`random`) | `m=2` | `m=3` | `m=4` | `m=5` | `leave_one_in` (`m=5`) | `all_mean` (`L6` / `all`) | Role-Only (`all`: `rep R12` / `rep R4`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `gsm8k:codi` (`cached_override`) | [PENDING — faithful 1153424–1153453; legacy quarantined below] | — | — | — | — | — | — | — | — |
| `gsm8k:codi` (`closed_loop`) | [PENDING — faithful 1153424–1153453; legacy quarantined below] | — | — | — | — | — | — | — | — |
| `gsm8k:route_b` (`44.87%`, `n=419×3`) | `cached_override` | 38.66% (`18.9/7.5`) | 29.91% (`38.6/15.9`) | 24.11% (`54.3/22.5`) | 16.79% (`69.6/30.3`) | 9.55% (`84.5/38.0`) | 8.95% (`84.4/38.2`) | 1.91% / 1.36% | **38.85%** (`21.9/3.6`) / **6.30%** (`90.8/37.9`) |
| `gsm8k:route_b` (`44.87%`, `n=419×3`) | `closed_loop` | **4.77%** (`94.4/43.3`) | 2.07% (`98.1/45.0`) | 1.67% (`98.4/44.6`) | 1.99% (`98.0/45.0`) | 2.63% (`98.3/46.2`) | 1.95% (`98.5/45.7`) | 1.91% / 1.36% | 1.37% (`98.9/41.7`) / 2.05% (`97.5/41.8`) |
| `gsm8k:colar_ca` (`44.58%`, `n=415×3`) | `cached_override` | 37.35% (`21.9/8.4`) | 29.80% (`39.6/16.6`) | 24.10% (`53.8/22.3`) | 16.31% (`68.1/29.7`) | 8.92% (`83.4/37.6`) | 9.20% (`83.1/36.9`) | 1.69% / 1.21% | **39.73%** (`18.6/1.7`) / **4.93%** (`94.2/37.8`) |
| `gsm8k:colar_ca` (`44.58%`, `n=415×3`) | `closed_loop` | **4.42%** (`94.0/42.9`) | 1.69% (`98.4/45.0`) | 1.20% (`98.5/44.5`) | 1.93% (`98.1/43.6`) | 2.25% (`98.2/44.1`) | 2.13% (`98.2/44.1`) | 1.69% / 1.21% | 1.14% (`98.5/39.8`) / 2.05% (`98.4/40.3`) |
| `gsm8k:colar_c5` (`26.57%`, `n=207×3`) | `cached_override` | 21.42% (`28.7/6.4`) | 14.17% (`50.2/13.0`) | 10.95% (`66.7/16.3`) | 6.44% (`79.7/20.5`) | 3.38% (`90.2/23.8`) | 3.78% (`89.9/23.6`) | 0.48% / 2.12% | — |
| `gsm8k:colar_c5` (`26.57%`, `n=207×3`) | `closed_loop` | **2.25%** (`96.8/26.3`) | 0.64% (`99.5/26.6`) | 0.32% (`98.9/26.6`) | 0.16% (`99.7/26.4`) | 0.00% (`99.7/26.6`) | 0.40% (`99.6/27.0`) | 0.48% / 2.12% | — |

*(ProsQA `m_of_t` (`s0`, `ref_stats=val`): `prosqa:route_b` (`1150942`, `COMPLETED 0:0`, `c0019`): `n_rows=34,334, m0=0/0, m1_cl_aflip=18.40%, m1_co_aflip=2.93%, m1_cl_cflip=17.60%, m1_co_cflip=2.73%, fb=306`; `prosqa:codi` (`1150941`): [PENDING — faithful 1153424–1153453; legacy quarantined below]; `prosqa:colar_ca` (`1150943`): `[PENDING]`.)*

---

## Claim Ledger
- **Step 2 Multi-Slot Redundancy & Static-Bias Audit (`21/21` `var_decomp`/`all_slot` + `4/4` GSM8K `m_of_t` Complete; `prosqa` `m_of_t` Pending — exploratory`, `2026-12-22 / 2026-12-24`, `1145143/1145144/1145187/1145559/1145560/1145626–1145629/1148980/1150940`):** All `21/21` runs passed anti-leakage, `smoke` (`pass=True`), `max_logit_diff_noop=0.00e+00`, and `<= 0.45 pp` baseline reconciliation on full `A100 80GB PCIe BF16` (`batch_verify_all` `1145560` failed `strict_1e3_pass` on 7/7 `s0` models, so `m_of_t` runs strict `bs=1`). **3-seed confirmation (`s0..s2`, `ddof=1`) sharply separates all three regimes:** **(a) GSM8K-Aug `CODI k=6` & (b) ProsQA `CODI k=6`:** [PENDING — faithful 1153424–1153453; legacy quarantined below]. **(c) Dynamic models (`Route B`, `CoLaR+CA`, `CoLaR c=5`) → sequential residual computation:** on GSM8K-Aug (`s0..s2`), `k0_strip` (`5.26–5.66%`) and `all_mean_tr1k` matched (`1.09–1.62%`) collapse completely, `s0` `vc_ablate_resid` drops to `8.34–11.98%` vs `vc_isolate_resid` `28.96–37.30%`, and `m_of_t` `closed_loop` amplifies single-slot replacement (`m=1`) from `18.9–28.7%` (`cached_override`) to **`94.0–96.8%` answer flip** (`acc=2.25–4.77%`), with `cached_override` role ablations exposing sharp **`R4` vs `R12` asymmetry** (`Route B`: `38.85%` vs `6.30%`; `CoLaR+CA`: `39.73%` vs `4.93%`). Separating alternating step roles eliminates artificial `Var_time` across all 3 seeds (`R4_res_bal_first3 VarT=0.18–0.30%`, `even_commit_bal_first3 VarT=0.13–0.15%`). *(Note: `prosqa:route_b` shows wide seed variance on `k0_strip` [`40.40±15.95%`: `22.4, 52.8, 46.0%`] and `all_zero` [`mat 55.67±21.77%`]. Completed `prosqa` `m_of_t` (`s0`, `ref_stats=val`): `1150941` `prosqa:codi` [legacy quarantined below], `1150942` `prosqa:route_b` `18.40%` `closed_loop` / `2.93%` `cached_override` (`m0=0/0, fb=306`). Pending: `prosqa:colar_ca` `m_of_t` `1150943` `[PENDING]` and `analyze_codi_redundancy.py` final verdict/figures.)*
- **Causal Structure & Counterfactual Audit (`1-seed s0, exploratory — COMPLETE`, `2026-12-21/22`, `1144310/1144311/1144325/1144341/1144342/1144344/1151223/1144496/1144499/1144511/1144589/1145123–1145126`):** All 6 non-CODI `s0` checkpoints passed A100 BF16 reconciliation (`<= 0.45 pp`, `max_logit_diff = 0.00e+00`, `noop_mismatches = 0`), with `gsm8k_route_b` decoded-role vs. parity agreement at **`99.66%`** (`8,534/8,563`) and `gsm8k_cot` layer-0 span hook producing `10.7%` (`6/56`) zero-ablation flips. Across the **4 non-CODI GSM8K-Aug models (`fb=0`)** (`gsm8k_codi` [PENDING — faithful 1153424–1153453; legacy quarantined below]): (1) **All three dynamic latent models (`Route B`, `CoLaR+CA`, `CoLaR c=5`)** share the same high-KL, distributed profile at `#L=6` (`Loc=0.247–0.283, Span=2.527–2.600, EO=0.538–0.603, LI=0.679–0.701, sumW=50.457–80.335`; `mean_step` `flip=27.01–36.17%`, **`flip|correct=92.57–93.22%`**; `zero` `flip=21.69–33.73%`, `flip|correct=64.79–85.87%`); (2) **`gsm8k_cot` (`56.68%` on `n=1,318`; `56.71%` full `n=1,319`, post-fix `1151223`)** chains steps more locally at moderate KL (`Loc=0.543/0.549, Span=1.701/1.682, sumW=8.764/8.414`, `flip|correct=63.59%/35.27%`; unconditional `mean_step` `Flip=36.26%` matches dynamic models solely from higher baseline accuracy, whereas `flip|correct` stays ~29–30 pp lower). On **GSM8K-Aug early-stop, 5-way stop-step stability, & 3-seed disagreement `RQ3` (`1145125/1145126`)**, `CoLaR+CA` and `Route B` build steadily across steps (`Acc(k=1..12)=3.9→40.0% / 41.5%`; `fixed_L6` jumps at `k=4, 6`: `24.6→44.6% / 23.4→44.9%`). **Corrected 5-way stop-step control on `gsm8k_route_b`** removes the prior `is_final_step` / parity confound: *every* `###` stop step exhibits sharp, low-entropy jumps relative to continuing `R4_res` (`cont_even`: `KL=3.720±3.404, Ent=1.235±1.025`), and relative to `exact_final` (`n=725, KL=4.661, Ent=0.174`), both `prem_final` (`n=298, KL=5.002, Ent=0.270`; MWU `KL p=1.36e-2, Ent p=3.67e-12`) and `late_final` (`n=275, KL=5.589, Ent=0.296`; `KL p=4.87e-4, Ent p=1.03e-7`) are slightly *higher* entropy/KL (with `prem_final_correct n=33: 4.028/0.123` vs `prem_final_wrong n=265: 5.124/0.289`). On `n=298` **Route-B-defined** 3-seed disagreement prompts (`178 gvw / 120 wvw`, TF-only), `Route B` commits cleanly to `s0` (`SS_sum 0.109→0.008`, `Mass(A+B) 0.107→0.875`, `P(s0)_s 0.553→0.951`) (`gsm8k_codi` `RQ3` axis [PENDING — faithful 1153424–1153453; legacy quarantined below]). On **Idea-2 semantic `do`-edits** (`gsm8k_route_b`, `n=420` eligible / `400` unique `y_cf != y_base`, `0` round-trip failures), `Route B` propagates edited `R=4` numeric results faithfully to `y_cf` **`73.75%`** (`295/400`), copies the operand with an arithmetic/final error **`25.00%`** (`100/400`), shows **`0.00%` pure bypass without local uptake (`0/400`; `8/400 [2.00%]` inside `operand_copied_error` still emitted `y_base`)**, and collapses only **`0.75%`** (`3/400`), with **`98.10%`** local next-step operand uptake and **`99.05%`** positive-control preservation (vs. `50.25%`/`40.00%` collapse under off-manifold `zero`/`mean_step`), whereas `gsm8k_colar_ca` yields `0` eligible traces (`3/528` correct traces at `valid=1.00`, all probe-misaligned). On **ProsQA early-stop (`1144325`, 2/3 non-CODI complete, `n=500`)**, dynamic `CoLaR+CA 12/4` (`Acc(1..12)=3.0% → 94.2%`, `S(12)=97.4%`, `fixed_L6 n=193: 2.1% → 99.0%`, `two_mode=8/500`) and `Route B 12/4` (`Acc(1..12)=28.4% → 96.4%`, `S(12)=98.8%`, `fixed_L6 n=182: 35.7% → 98.4%`, `two_mode=4/500`) build reasoning across steps. Pairing the 38-class `d=2048` concept linear probe (`max_abs_pair_acc_diff=0.0` on all 3; `max_abs_ss_diff <= 3.11e-06`) with **AUROC and calibration** prevents misreading uncalibrated probe sharpness: `prosqa_codi` is [PENDING — faithful 1153424–1153453; legacy quarantined below], while both `prosqa_colar_ca` (`t=1..2`: `SS=0.098/0.095`, `AUROC=0.499/0.509`, Gap `+0.398/+0.399`) and `prosqa_route_b` (`t=1..4`: `SS=0.091–0.103`, `AUROC=0.514–0.534`, Gap `+0.370..+0.397`) sit at pure chance early before sharp concept emergence at `t=5..8` (`colar_ca`: `AUROC=0.805 → 0.915/0.884`; `route_b`: `AUROC=0.783 → 0.938/0.927`). *(CPU `scripts/analyze_causal_audit.py` complete: `summary.{json,txt}` + 4 PDF/PNG figures.)*
- **Matched full-A100 BF16 `bs=1` timing & paired verify-then-fallback (`2026-12-20` + fixed `_FINAL_HASH_RE` re-score `2026-12-23`, `1139440/1139447` & `1149504`):** Re-benchmarking converged M3 checkpoints (`c0019` `A100 80GB PCIe BF16`, `n=200`) gives `Route B` **`267.4 ms (2.60×)`** on GSM8K (`292.1 ms, 2.38×` incl. `+24.64 ms/ex` Stage-1 decode+check; `2626.7 KB` KV) and **`414.2 ms (2.47×)`** on ProsQA (`11119.9 KB`; ProntoQA v2: 21/24 non-CODI Stage-2/SFT runs done; faithful CODI k=6 (`1153424/44/45`) + A100 BF16 `bs=1` `[PENDING]`). On matched full A100, **`Token-MTP c=5` is `22.4 ms` faster than `Route B` on GSM8K (`245.1 ms, 2.84×`)** while using **`+22.8%` more KV (`3226.4 vs 2626.7 KB`)** and zero checkable steps. Paired per-example evaluation of `Route B` vs. fixed-regex `CoT SFT` (`56.79 ± 0.95%` on A100 BF16, `1149504`) shows at `valid_frac == 1.00` (`46.60%` coverage), accepted problems are easier for both models (`Route B` `71.55%` vs `CoT` `75.49%`; flagged `16.14%` vs `40.39%`), yielding **`54.92 ± 0.73%`** empirical cascade (`96.7%` of standalone `CoT SFT`, `1.05×` w/ measured verify, `1.09×` without check).
- **M3 GSM8K-Aug `10-epoch` 3-seed confirmation (`Route B s0..s2` vs baselines):** Over 3 training seeds, **`Route B` reaches `42.00 ± 0.77%`** (`#L=6.48`, `TF=89.53%`, `FR=46.05%`, `StepFullDecod=31.25 ± 0.37%`, `ProbAllSteps=17.16 ± 0.57%`, `ValidStep=69.96%`, `SVAMP=55.89%`, `GSM-Hard=9.65%`, `MultiArith=97.04%`, matched full-A100 BF16 `bs=1` `267.4 ± 1.8 ms/ex [292.1 ± 1.5 w/ verify] / 2626.7 ± 2.3 KB`), [`CODI k=6`: [PENDING — faithful 1153424–1153453; legacy quarantined below]], 3-seed `Token-MTP c=5` (`40.66 ± 0.80%`, `bs=1` `245.1 ± 3.6 ms/ex` with `+22.8%` larger KV `3226.4 KB` and zero step decodability), 3-seed `CoLaR+CA` (`39.93 ± 0.31%`, `ProbAllSteps=0.15 ± 0.13%` — `~114×` lower whole-trace decodability), 3-seed matched **`CoLaR c=5` (`33.74 ± 0.50%`, `ProbAllSteps=1.44 ± 0.13%` — `+8.26` pts E2E and `11.9×` higher `ProbAllSteps`)**, and 3-seed **`CoLaR c=4` (`35.10 ± 0.72%`, `ProbAllSteps=2.20 ± 0.20%` — `+6.90` pts E2E and `7.8×` higher `ProbAllSteps`)**, alongside 3-seed `CoT SFT` (`56.79 ± 0.95%` A100 BF16 fixed regex) and `No-CoT SFT` (`28.20 ± 0.42%` `[PENDING: fixed-regex rescore]`). Verifier-guided Best-of-N (`wave1_bon`, `m3_route_b_10ep_s0`, `temp=1.0`, greedy answer) gives zero E2E gain (`41.77%` at `N=1,4,8`, `Pass@8=41.85%` vs `41.70%` greedy) because `LatentPolicy` `std` collapses under `lat_mse` (`entropy_weight=-1e-6`), and even high-temperature BoN (`rb_risk_cov`, `T_lat=3..10, T_ans=0.7`) yields only `UniqAns@8=1.41–1.43`, `Pass@8=42.76–43.14%`, and `VerMaj@8=41.62–42.08%`. Instead, `Route B`'s decodable step verifier unlocks high-precision selective prediction and cascading (`cot_verified_flagged_split_fixed_regex`, `1149504`, 3 seeds): gating on `valid_frac == 1.00` (`46.60 ± 1.76%` coverage) lifts selective accuracy from `41.95%` to **`71.55 ± 0.98%`** (rejected accuracy `16.14 ± 0.22%`), while paired `CoT SFT` scores `75.49 ± 2.01%` accepted / `40.39 ± 1.28%` flagged, yielding **`54.92 ± 0.73%`** empirical cascade (`96.7%` of standalone `CoT SFT` `56.79 ± 0.95%`, `1.05×` w/ measured verify / `1.09×` no check).
- **M3 Non-Math Verification (`ProsQA n=500` clean & verified; `ProntoQA-NL v2 n=800` clean, 7/8 systems complete — `CODI k=6` & A100 `bs=1` pending):** On **ProsQA** (`17,886/300/500`, `0` cross-split overlaps, `100.00%` unique train, shortcut audit `PASS`, `gap=+2.00 pp`), even where `No-CoT SFT` (`99.87 ± 0.12%`, zero reasoning trace), mean-pooling `CoLaR + CA` (`95.60 ± 1.06%`), `CoLaR c=5` (`94.27 ± 1.29%`), `Token-MTP c=5` (`96.27 ± 1.22%`, zero step decodability and highest KV `12120.0 KB`), reaches high in-distribution accuracy (`ProsQA CODI k=6`: [PENDING — faithful 1153424–1153453; legacy quarantined below]), **`Route B` (`96.60 ± 1.06%`) delivers `~23×–33×` higher whole-trace decodability (`63.07 ± 0.83%` vs `2.73 ± 0.23%` `CoLaR+CA` and `1.93 ± 0.58%` `CoLaR c=5`)**, while also outperforming 3-seed uniform chunk-local **`Route A′`** (`97.00 ± 1.11%` / `58.87 ± 1.33%` whole-proof) at matched full-A100 BF16 speed (`414.2 ms, 2.47×`) and KV (`11119.9 KB`). On clean disjoint **ProntoQA-NL v2** (`9,000/200/800`, `0` overlaps, `100.00%` unique train, shortcut audit `PASS`, `gap=+2.38 pp`, `1149532–1149566`), **`No-CoT SFT` drops from `100.00%` (old tiled) to `95.96 ± 1.13%`**, while **`Route B` (`99.88 ± 0.00%`, `#L=14.54`, `KV=7344.7 KB` batch)** delivers **`97.75 ± 0.98%` whole-trace decodability (`ProbAllSteps`)** — **`+4.92 pp` ahead of `Route A′`** (`99.67 ± 0.19%`, `ProbAllSteps=92.83 ± 0.64%`, widened from `+1.25 pp` on the old tiled split), **`~4.5×` ahead of `CoLaR + CA 12/4`** (`99.08 ± 0.69%`, `ProbAllSteps=21.96 ± 5.55%`, Probe Ceil `92.34%`), and **`~11.4×` ahead of `CoLaR c=5`** (`99.58 ± 0.26%`, `ProbAllSteps=8.54 ± 2.70%`, Probe Ceil `99.38%`), while matching `CoT SFT` (`99.79 ± 0.07%`, Step `99.47%`) and `Token-MTP c=5` (`99.79 ± 0.07%`, `KV=9534.7 KB` batch, zero step decodability). *(`CODI k=6`: [PENDING — faithful 1153424–1153453; legacy quarantined below]; matched full-A100 BF16 `bs=1` timing `[PENDING]`.)*
- **M2 matched-latent selection & Step 1 3-seed confirmation (`c ≈ 5`, 7-mod LoRA):** Matching M2's 7 LoRA targets raises 3-epoch `CoLaR c=5` to **`25.57 ± 0.24%`** (`#L=5.80`), and `CoLaR c=4` to **`27.65 ± 0.43%`** (`#L=7.16`). Against these 3-seed baselines, **Route B (`compute_aware 12/4`, 3 seeds) reaches `35.86 ± 0.46%` (`#L=6.45`, Val `42.27 ± 0.31%`, `TF=88.00%`, `FR=43.79%`, `StepFullDecod=27.95 ± 0.65%`, `ProbAllSteps=13.62 ± 0.52%`, `ValidStep=58.51 ± 1.14%`)** — beating **`CoLaR c=5` by `+10.29` pts**, **stricter `CoLaR c=4` by `+8.21` pts**, **`CoLaR + compute_aware` mean-pooling (`33.41 ± 1.31%`, `#L=6.18`, `ProbAllSteps=0.05 ± 0.04%`) by `+2.45` pts E2E and `>270×` on exact whole-trace decodability** (`M2 CODI k=6`: [PENDING — faithful 1153424–1153453; legacy quarantined below]) (`SVAMP 53.89%`, `GSM-Hard 8.06%`, `MultiArith 92.41%`).
- **M1 pipeline fix (`R=1`):** Over the same chunk-local codec (`99.95%` test step recon), Flow-AR improves only modestly over the causal codec (`4.70% -> 8.87%` Ans, `14.66% -> 22.04%` FR Step) despite `99.92%` `z_0` accuracy and `54.89%` TF Ans (`64.05%` TF Step), whereas switching to the CoLaR-recipe generator (`local_colar_gen_r1_s0`) reaches **`47.16%` Test E2E / `53.60%` Val E2E / `49.82%` FR Step** (`+42.5` pts over Phase 1b, beating 50-epoch CoLaR `c=1` `45.12%` [`n=82` slice; full `n=1,319` greedy `colar_best.ckpt` = `46.85%`]). The optional `causal_with_question` codec (`causal_q_colar_gen_r1_s0`, exploratory `:128` question-truncation cap on `15/1,319` test prompts; code default raised to `512`) finishes close to strict `chunk_local` on E2E (**`48.07%` Test / `53.60%` Val**) with slightly higher TF/FR Step (`88.69% / 51.14%`). Thus both non-future-leaking latents and CoLaR's CE+stopping generator objective matter, with the generator recipe driving most of the Stage-2 rollout fix.
- **C3a gain mechanism (synthetic BBH R32K8):** C3a's Depth-8 gain (`61.22%` at `T=1`) comes from its `x0`-denoising / DiT `adaLN` parameterization, not extra head capacity (`2.62%`) or a 2nd causal backbone pass (`1.94%`).
- **C1 at `c=2, 3` with identical token content:** Once `\n`-merge differences are removed, C1 matches baseline CoLaR within noise at `c=3` (`19.61 ± 1.02%` vs `19.23 ± 0.31%`, `#L = 9.42` vs `9.26`) and gains only `+1.34` pts at `c=2` (`28.61 ± 0.66%` vs `27.27 ± 0.66%`) at slightly higher latent count (`13.23` vs `12.53`).
- **Probe lower bound at $c=5$:** Under one unified 4-layer tied-embedding probe, CoLaR $c=5$ retains `>= 75.53%` step-exact information (matching Gate B's `73.9%`), and `FR / Recon` stays `~0.43–0.48` across $c \in \{1,2,3,5\}$.
- **Route B `12/4` Gatekeeper Diagnostic (`m3_route_b_10ep_s0`, `n=1,319`):** Under teacher forcing, `R=4` result chunks already succeed **`93.68%` tok / `94.63%` val** overall (`96.53% / 96.88%` at `L=2`, dropping to `77.97–72.02%` tok / `79.46–84.97%` val at `L=3, 4`) and **`95.85%`** in prefix-clean `FR`, whereas `R=12` expression chunks are only `47.45%` tok-exact under TF (`53.91%` at `L=5`, `37.10–34.44%` at `L=6..7`, `12.28%` at `L>=8`, with codec ceiling dropping to `69.2–10.0%` at `L=10..12`) and `52.24%` in prefix-clean `FR` (`1,013` first-errors vs `46` on `R=4`). Frozen-LLM cumulative surprisal strongly separates TF failures (`AUC=0.8393` overall, `AUC=0.8514` / `r|L=+0.3630` on `R=4`, `AUC=0.7381` on `expr L>=8`). In addition, **`44.58%`** of test traces fail `#L_pred == #L_gold` (`23.05%` early, `21.53%` late; `61.67%` early on `#L_gold >= 9`), collapsing E2E from `98.96%` to `8.70%` (early) / `19.05%` (late) even when emitted steps are value-exact.
- **Pre-Architecture Mechanistic Suite (`diag_pre_arch`, `m3_route_b_10ep_s0..s2` & `M1 R=1`):** (1) `59.41%` of TF and `54.74%` of `FR-prefix-clean` `R=12` expr errors are semantic `WrongOpnd` (`27.37%` / `36.29%` are benign commutative/alt-step), while `76/84` `L=1..4` anomalies are short single-number steps (`L=3..4`); (2) `M1 R=1` outperforms `Route B` uniformly across expression length (`+5.0` to `+6.1` pp), confirming compression + generator capacity/alignment both matter; (3) dynamic surprisal boundary rules cut surprisal variance by `70.1–73.6%` (`GSM8K-Aug`) and `45.8%` (`GSM8K-Aug-NL`, rate-matched) vs `12/4` (`6/4` explodes to `#L=13.92` on NL), but unaligned boundaries cross `20–33%` of gold steps; (4) on `ProsQA`, `Expr` reaches `100.00%` TF / `99.58%` FR-clean while `Res` drops to `89.00%` TF / `87.12%` FR-clean; (5) `FR-Step` drifts monotonically (`59.72% -> 3.45%` `j=1..6`, `L2: 8.59 -> 16.74`), and inference-only `Snap-to-Text` hurts E2E (`-2.27` pp) despite `+18.6` pp `ValidStep`; (6) `44.28%` (`584/1,319`) fail across all 3 seeds (`69.54%` at `L>=8`, `err_Jaccard=0.728–0.755`).
- **Surprisal, Tail-Surprisal, PeakDual, Rank-4 Pareto (`8/8, 8/3, 16/5`), & Scheduled-Stop Pilots (`s0`, 3 ep, `GSM8K-Aug` & `GSM8K-Aug-NL`):** On `GSM8K-Aug`, Stage-1 `<EOC>` + `K=4` codecs pass `>=95%` cleanly across `step_aligned_surprisal` (`100.00%` dev / `99.85%` test, `#L=6.60`), `unaligned_surprisal` (`99.87%` / `99.87%`, `#L=6.54`), `tail_surprisal` (`99.83%` / `99.71%`, `#L=6.54`), `PeakDual R=4/12` (`99.76%` / `99.85%`, `#L=6.64`, `mode_acc=100.00%`), and Rank-4 Compute-Aware Pareto codecs `(8,8)` (`100.00% / 99.97%`, `#L=6.58`), `(8,3)` (`100.00% / 99.97%`, `#L=6.72`), `(16,5)` (`99.96% / 99.81%`, `#L=6.49`). In Stage 2 (`3 ep, s0`), Rank-4 Compute-Aware variants cluster tightly at `#L=6.45–6.77` — `CA 8/3` **`35.56%`** (`ProbAllSteps=13.72%`, `ValidStep=58.67%`), `CA 16/5` **`34.65%`** (`ProbAllSteps=13.65%`), and symmetric `CA 8/8` **`34.50%`** (`ProbAllSteps=13.65%`), all trailing `Route B 12/4` (`s0: 36.16%`, 3-seed `35.86 ± 0.46%`, `ProbAllSteps=13.62 ± 0.52%`) modestly (`-0.60` to `-1.66` pp; `CA 8/8` vs `12/4 s0` shows a `+1.66` pp `s0` edge from asymmetric allocation with matched `Expr FRc 49.04% vs 49.29%` and `Res FRc 93.37% vs 93.32%`), while dynamic chunkers also trail `Route B`: `tail_surprisal` **`35.56%`** (`#L=6.40`, `TF=79.27%`, `FR=41.59%`, `ProbAllSteps=12.21%`, `SVAMP=57.00%`, `MultiArith=92.22%`), `PeakDual R=4/12` **`33.89%`** (`#L=6.36`, `TF=66.73%`, `FR=38.53%`, `ProbAllSteps=11.07%`), `step_aligned_surprisal` **`31.39%`** (`#L=6.38`, `TF=57.36%`, `FR=38.76%`, `ProbAllSteps=10.39%`), and `unaligned_surprisal` **`28.13%`** (`#L=6.83`, `TF=51.19%`, `FR=37.01%`); meanwhile single-stage `CoLaR + tail_surprisal` (`32.83%`, `#L=5.96`, `Probe Ceil=84.87%`) matches `CoLaR + CA` (`33.41 ± 1.31%`). On untemplated `GSM8K-Aug-NL`, all four variable-length Stage-1 codecs **FAIL** the `>=95%` gate (`surprisal_nl_step_aligned`: `89.31% / 89.70%`, `#L=11.44`; `tail_surprisal`: `77.18% / 76.62%`, `#L=10.51`; `PeakDual R=4/16`: `53.39% / 54.48%`, `#L=8.29`; clause-delimited `PeakDual R=6/20 K=6`: `54.72% / 52.19%`, `#L=8.92`), while single-stage `CoLaR + step_aligned_surprisal` (`13.34%`, `#L=10.43`) and `CoLaR + tail_surprisal` (`12.96%`, `#L=12.84`, `Probe Ceil Step=0.12%`) only edge out uniform `CoLaR c=5` (`11.90%`, `#L=18.94`). On `Route B` stop-horizon (`1 ep` fine-tunes from `m3_route_b_10ep_s0`), both aggressive (`wave1_sched_stop`, `p_ss 0->0.5, sw=2.5`: `40.64%`, `Early 23.05% -> 35.56%`) and gentle scheduled sampling (`p_ss 0->0.35`, `sw=1.0 / 1.3`: `40.41% / 39.73%`, `Exact 55.42% -> 53.15% / 53.75%`, `Early -> 31.39% / 30.10%`) shift stopping earlier and degrade E2E. CPU boundary diagnostics (`outputs/tail_surp_cpu_diag.{json,txt}`) explain the NL Stage-1 failures: `tail_surprisal` (`r_setup_max=12, r_tail_max=6`) gives `98.41%`/`98.67%` clean `=`-alignment on `GSM8K-Aug` but only `37.23%`/`38.94%` tail numeric capture on `GSM8K-Aug-NL` (`62.64%`/`60.95%` stranded in setup by `>=2` trailing words), which `peak_anchored_keep` lifts to `85.0%` (`#L=9.860`), while reaching `#L=6.5–8.0` on NL requires raising `r_setup_max` to `16–20`.

---

## External Recipe & Split Disclosures
- **CODI (`recipe="faithful"` vs. paper/official repo):** Matches `zhenyi4/codi` (`2c23146`) on `Eff=128`, `lr=8e-4`, `wd=0.1`, `warmup=0.03`, `cosine`, `max_grad_norm=2.0`, `LoRA r=128/α=32`, `β=20` (`distill_loss_factor=20`), `prj_dim=2048`, 17/17 layer KD (incl. layer 0), and `max_token_num=200`. Resized `<bot>`/`<eot>` embedding rows are **frozen** (`requires_grad=False`, `max_abs_diff=2.9989e-06`, `cos=1.0`, matching `zhenyi4/codi` under LoRA despite paper §3.3 wording *"learnable `<bot>`... `<eot>`"*). CODI paper (`2502.21074v3.pdf`) App. A writes *"set `γ` to 20"* as a typo; Eq. 1 / Table A4 / official shell use **`β=20`**. Our `codi_generate` slices logits to `:orig_vocab_size` (`128256`), cleaner than official `test.py:257`'s `:vocab_size-1` (which retains `PAD`/`<bot>`), and honors full `attention_mask` (vs. `fix_attn_mask=False`). Dilgren et al. (`2604.04902v2.pdf`) **Table 5** trains Llama-3.2-1B-Instruct **CODI** for **`10` epochs** on GSM8K-Aug, ProsQA, and PrOntoQA (`Table 6` uses **`20` epochs** for PrOntoQA **CoT**, not CODI). Historical legacy `m3_codi` / `pq2_codi` (`1152923/25/27`) used `Eff=256`, `include_last_cot=True`, no BOS, `Answer:`, and mixed/V100 precision; faithful CODI jobs (`1153424–1153453`) are queued.
- **CoLaR (`xiaomi-research/colar` `4d8aced` / `2505.16552v6.pdf`):** Controlled-parity deltas explaining our `+6.94 pp` gap on 10-ep `m3_colar7` (`33.74%`) vs. paper Table 1 `CoLaR-5` (`26.8 ± 0.17%`): (1) fresh `Llama-3.2-1B-Instruct` init vs. pretrained `cot_model.ckpt`; (2) fixed `c=5` vs. `random.randint(1, 5)`; (3) 7-module LoRA (`dropout=0.05`) vs. 2-module `q_proj, v_proj` (`dropout=0.0`); (4) greedy decode (`temp=0, max_new=24`) vs. stochastic (`temp=1, top_p=0.9, max_new=16`); (5) fixed `10 ep` vs. `50 ep / 12h` best-val; (6) `V100 FP16`, `entropy_weight=-1e-6`, `log_std.clamp(-10,4)` vs. `bf16-mixed`, `0.0`, unclamped. Note `p1c_colar_1079717.out` (`45.12 / 41.46 / 26.83%`) reflects an **`n=82`** slice (`37/82, 34/82, 22/82`, no JSON saved), **not** full `n=1,319` (`colar_best.ckpt` greedy `n=1,319` from `logs/colar_c1c2_1084166_0.out`: `c=1` **`46.85%`**, `c=2` **`40.79%`**).
- **OOD math split sizes & `gsm_hard` repo/formatting:** `dlm/data/ood_math.py` evaluates `ChilleD/SVAMP` test (**`n=300`**) and `ChilleD/MultiArith` test (**`n=180`**, `178` unique), vs. `1,000` and `500` in CODI Table A2 (`train+test` = `1,000` in official `test.py` / CoLaR `svamp.py`). `GSM-Hard` is full `n=1,319` (`ov_train=ov_val=0`, `ov_test=329`) from **`reasoning-machines/gsm-hard`** (`train`, fields `input`/`target`), whereas official `zhenyi4/codi` `test.py:109-112` loads **`juyoung-trl/gsm-hard`** (`train`, fields `instruction`/`response`). *(2026-12-25 bug fix: `_clean_numeric_answer()` in `dlm/data/ood_math.py` previously truncated `34/1,319` targets via `:.6f` and emitted `26/1,319` in scientific notation via `:.12g`; switched to exact `Decimal` fixed-point formatting — GPU `gsm_hard` rescore `[PENDING]`.)*
- **Coconut Llama-1B GSM8K citations:** `2505.16552v6.pdf` (CoLaR) Table 1 reports **`23.1 ± 0.28%`** (`#L=6.00`); `2612.26220v1.pdf` (Zheng et al.) Table 1 reports **`35.63%`** (`9.23` tok); original `2412.06769v4.pdf` has no Llama-1B row (GPT-2 `34.1±1.5%`, Llama-3.2-3B `31.7%`, Llama-3-8B `43.6%`); **`45.3%`** is **CODI's reproduction (via Chen et al., 2025 Survey Table 1, `2505.16782v3`)**.
- **Paired significance tests (`McNemar exact`, 4,000-resample bootstrap 95% CIs, `seed=42`):** Fixed-regex `CoT vs Route B` (`n=1,319`): `s0 +15.09 pp [+12.51, +17.74] (p=1.221e-28)`, `s1 +14.40 pp [+11.75, +17.13] (p=4.517e-25)`, `s2 +15.01 pp [+12.36, +17.74] (p=1.458e-27)`. `Cascade - CoT`: `s0 -2.73 pp (p=0.000769)`, `s1 -0.23 pp (p=0.8522)`, `s2 -2.65 pp (p=0.002618)`. Single-seed **`s0` A100 BF16** GSM8K (`n=1,319`): `Route B vs CoLaR+CA` **`+1.52 pp [-0.76, +3.79] (p=0.2161, n.s.)`**; `Route B vs CoLaR c=5` `+6.82 pp [+4.25, +9.25] (p=9.096e-8)`. **`ProsQA s0`** (`n=500`): `Route B vs CoLaR+CA` `+1.80 pp (p=0.1877, n.s.)`. *(Legacy `CODI` pairwise tests quarantined in `## Legacy CODI` below.)*
- **ProntoQA-NL v2 provenance & SHA-256 manifest:** The generation script used to create clean disjoint `data/prontoqa/` v2 (`9,000/200/800`, official `asaparov/prontoqa` 5-hop fictional random trials, seeds `101–104`) is **not present on disk** locally or on `aida`. Observed `aida:data/prontoqa/` SHA-256 hashes: `prontoqa_train.json` `b2b14ba7727c55d218169c012896fa9d3096221a4b6c362007e01d9315ebd284` (`n=9,000`), `prontoqa_valid.json` `8fa8df338424a3debf9b8ede655edd40ce82d5f3ea1ea582cffa5361fa4379dd` (`n=200`), `prontoqa_test.json` `2149b87262bb73448ec0e59d7781b2fa29bf4021f6b800f9b2be1c5c5eaf27ad` (`n=800`).
- **Hardware / dtype & M2→M3 gate history:** M3 training mixes `V100 FP16` (`c0011–c0014`: `m3_colar7`, `m3_cot`, `m3_nocot`, `m3_mtp`, `m3_rb_10ep_1`, `m3_prosqa_rb2/rap/col7/nocot_s0`, `pq2_*`) and `A100 BF16` (`c0016/c0021`: `m3_prosqa_cot_s0`, `m3_prosqa_mtp_s0`; `m3_codi` mixed `c0011/13/19/20/21`). All matched GSM8K/ProsQA latency/KV numbers come from `c0019` full `A100 80GB PCIe BF16` `bs=1` (`n=200`); clean ProntoQA v2 full-A100 BF16 `bs=1` timing is still pending. Note on historical M2→M3 gate: `1099425/1099390` initially tripped at **`+7.96` vs. `+8.00` pts**; threshold was lowered to **`+7.50` pts** (`1104727/1109146`), and final 3-seed margin vs. `CoLaR c=4` reached **`+8.21` pts** (`35.86 - 27.65`).
- **Saved stale risk-coverage file & synthetic buffer params:** `outputs/route_b_verifier_risk_coverage.{json,txt}` retains pre-fix embedded constants (`cot_sft_acc=0.5631`, `cot_sft_bs1_ms=933.6`, `route_b_bs1_ms=311.8`); authoritative cascade numbers live in `outputs/cot_verified_flagged_split_fixed_regex.{json,txt}` (`1149504`). Exact synthetic memory-buffer parameter counts (`dlm/generators/ar.py`): `GRUMemoryBuffer(256) = 526,848` (`GRUCell = 394,752`); `EntitySlotBuffer(256, 5, 4) = 693,509`.

---

## Legacy CODI (Non-Faithful — Pending Replacement)

> All entries below are from **non-faithful legacy CODI** (`Eff=256`, `include_last_cot=True`, no BOS, `Answer:`, mixed/V100 precision) and are retained verbatim solely for before-vs-after comparison until faithful `1153424–1153453` (`recipe="faithful"`, `Eff=128`) complete. Do **not** cite these as faithful CODI results.

### Table 6 — Legacy M2 `CODI k=6` (`3 ep`, `s0..s2`, L363)

| System | GSM8K Val E2E | GSM8K Test E2E | Recon Ceiling | TF Step | FR Step | Decodability (`StepFull / ProbAllSteps / Valid`) | `#L` | KV Cache | Lat (Batch / `bs=1`, ms/ex) | SVAMP | GSM-Hard | MultiArith |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `CODI` (`k=6`, `7-mod`, 3 seeds `s0..s2`) | 33.80 ± 0.92% | 34.27 ± 0.40% (33.81, 34.57, 34.42) | — | — | 15.05 ± 2.13% | 0.47 ± 0.12% / **0.00%** / 9.89 ± 2.27% | 6.00 | 2488.5 KB (`bs=1`) | — / 246.6 ± 72.3 | 43.44 ± 0.77% | 7.91 ± 0.18% | 62.59 ± 4.24% |

### Table 7 — Legacy `pq2_codi` (`1152923/25/27`, `V100 FP16`, `Eff=256`) & `ProsQA CODI k=6` (`15 ep`, `s0..s2`, L388, L404)

> Context from original Table 7 notice (L378): Legacy `CODI k=6` [`1152923/25/27`, `recipe="legacy"`, `Eff=256`, `15 ep`, `V100 FP16`] finished near chance [`50.58 ± 1.80%`].

| Dataset | System | Test E2E Ans | Recon Ceiling | TF Step | FR Step | Decodability (`StepFull / ProbAllSteps / Valid`) | `#L` | KV Cache (`bs=1` / batch) | Lat (Batch / Matched `bs=1`, ms/ex) |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| ProntoQA v2 (`n=800`, clean) | `CODI` (`k=6`, legacy) | 50.58 ± 1.80% (49.88, 49.25, 52.62; `1152923/25/27`, `V100 FP16`, `Eff=256`; faithful `1153424/44/45` queued) | — | — | *pending* | *pending* | 6.00 | 6943.6 KB (batch) | *pending* |
| ProsQA (`n=500`) | `CODI` (`k=6`, 3 seeds `s0..s2`) | **98.47 ± 1.79%** (96.40, 99.60, 99.40) | — | — | 0.06% | 0.07% / 0.00% / 70.36% | 6.00 | 10920.6 KB | 49.9 / 320.7 |

### Table 8 — Legacy M3 GSM8K-Aug `10-ep CODI k=6` (`s0..s2`, L412; `ProbVal=5.51 ± 2.09%` from L419)

| System | Seeds | GSM8K Test | `#L` | Probe `TF / FR` | `StepFullDecod / ProbAllSteps / ValidStep` | `bs=1` Lat (ms/ex) / KV Cache | SVAMP | GSM-Hard | MultiArith |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `CODI` (`k=6`) | 3 (`s0..s2`) | 40.97 ± 2.08% (41.85, 38.59, 42.46) | 6.00 | — / 17.39% | 0.30% / 0.00% / 8.10% | **210.9 / 2488.5 KB** | 46.78% | 9.50% | 85.74% |

### §8d — Legacy Causal Audit `gsm8k_codi` & `prosqa_codi` Slices (`s0`)

**Reconciliation (L469, L473):**

| Model Key | Dataset | `s0` Test Acc | Expected Acc | Diff | Mean `#L` | `max_logit_diff` | No-op Mismatch | Zero Flip (`n=16`) | Extra |
| :--- | :---: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :--- |
| `gsm8k_codi` | GSM8K-Aug | 42.00% | 41.85% | +0.15 pp | 6.00 | 0.00e+00 | 0 | 0/16 (0.0%) | Post-`prj` thought `t=1..6` |
| `prosqa_codi` | ProsQA | 96.20% | 96.40% | -0.20 pp | 6.00 | 0.00e+00 | 0 | 0/16 (0.0%) | Post-`prj` thought `t=1..6` |

**GSM8K-Aug RQ1 / RQ2 (`1144344`, L488–L489):**

| Model / Operator | RQ1 Overall `flip (r2w/w2r)` | `flip\|correct` / `flip\|wrong` | `valid=1.00` / `<1.00` | `#L=6` TF `Loc/Span/EO/LI` | `#L=6` TF `sumW` | `#L=6` `W^LM` `Loc/Span/EO/LI` (`sumW`) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| `gsm8k_codi` `mean_step` (`n=7,914`) | **`3.45%`** (`2.25/1.20`) | **`5.35%`** / `2.07%` | — / `3.45%` | `0.578 / 1.769 / 0.475 / 0.473` | **`1.326`** | `0.594 / 1.798 / 0.288 / 0.757` (`3.681`) |
| `gsm8k_codi` `zero` (`n=7,914`) | **`4.01%`** (`2.49/1.52`) | **`5.93%`** / `2.61%` | — / `4.01%` | `0.499 / 1.793 / 0.630 / 0.334` | **`2.566`** | `0.608 / 1.585 / 0.372 / 0.601` (`20.306`) |

*(Original L491 CODI excerpts: `CODI k=6` `n=1,319` [nontrivial norms verified: `mean_test_norm = 35.9–37.8`, `mu_t_norm = 21.8–35.2`]. `CODI` slot `by_t` [`t=1..6`]: `mean_step [4.32, 0.83, 2.27, 4.55, 5.69, 3.03]%`, `zero [4.62, 3.64, 5.31, 6.44, 3.34, 0.68]%`.)*

**GSM8K-Aug Early-Stop (`1145125`, L497) & 3-Seed Disagreement `RQ3` (`1145126`, Both Axes Verbatim: L503–L504):**

| Audit / Model | Slice / Step | Key Metrics |
| :--- | :---: | :--- |
| `gsm8k_codi` Early-Stop (`1145125`) | `k=1..6` (`n=1,319`) | `Acc=[17.8, 24.2, 40.6, 41.7, 41.9, 42.0]%`; `S=[17.8, 25.5, 44.0, 46.4, 47.9, 48.7]%` |
| `gsm8k_route_b` `RQ3` 3-Seed Disagr. (`1145126`) | `n=298` (`gvw=178, wvw=120`, RB-defined) | `t=0 → term`: `SS_sum 0.1086 → 0.0082`, `Mass(A+B) 0.1072 → 0.8754`, `P(s0)_s 0.5530 → 0.9513` (self-strat: `own_eq_gold n=110: 0.6305→0.9999 [Mass 0.990]`, `own_eq_wrong n=55: 0.5046→0.0174 [Mass 0.929]`, `other n=13: 0.6687→0.3115 [Mass 0.050]`) |
| `gsm8k_codi` `RQ3` 3-Seed Disagr. (`1145126`) | `n=298` (`gvw=178, wvw=120`, **RB-defined `(A,B)`**) | `t=0 → term`: `SS_sum 0.1480 → 0.0652`, `Mass(A+B) 0.1419 → 0.3585`, `P(s0)_s 0.5352 → 0.5787`; **RB-defined `s0_rb_eq_wrong_in_gvw` (`n=67`)**: `P(gold)_s 0.7606 → 0.7952` (`CODI` `bs=1`: `codi==gold` **`28/67=41.8%`**, `codi==rb_wrong` **`5/67=7.5%`** [`idx=124,854,901,1059,1295`], `other=34/67`; separate axis `rb==gold`: **`3/67=4.5%`** in `bs=1`, `0/67` in `source_split_json`; `7/178` total `rb_cache` vs `source_split_json` drift across `gvw`: `17,142,539,1196: T->F`; `237,761,995: F->T`). Self-strat: `own_eq_gold n=90: 0.8345→0.9875 [Mass 0.920]`, `own_eq_wrong n=8: 0.2659→0.0588 [Mass 0.829]`, `other n=80: 0.7355→0.7680 [Mass 0.059]` |

**ProsQA Early-Stop & Concept-Probe Calibration (`1144325`, L520–L525):**

| Model / Step | `Acc(k)` | `S(k)` | `two_mode` | `TF SS_sum` | Probe `SS(t)` | `pair_acc` | `AUROC` | `mean(max p)` | `Brier` | Overconf. Gap |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `prosqa_codi` `t=1` | 95.6% | 95.6% | 33/500 | 0.024 | 0.099 | 0.734 | 0.813 | 0.901 | 0.221 | +0.167 |
| `prosqa_codi` `t=2` | 96.0% | 96.2% | 33/500 | 0.023 | 0.139 | 0.678 | 0.745 | 0.861 | 0.242 | +0.183 |
| `prosqa_codi` `t=3` | 96.2% | 96.6% | 33/500 | 0.021 | 0.142 | 0.666 | 0.722 | 0.858 | 0.254 | +0.192 |
| `prosqa_codi` `t=4` | 96.4% | 97.0% | 33/500 | 0.020 | 0.127 | 0.662 | 0.719 | 0.873 | 0.262 | +0.211 |
| `prosqa_codi` `t=5` | 96.4% | 97.0% | 33/500 | 0.020 | 0.119 | 0.670 | 0.742 | 0.881 | 0.256 | +0.211 |
| `prosqa_codi` `t=6` | 96.2% | 97.0% | 33/500 | 0.019 | 0.119 | 0.680 | 0.764 | 0.881 | 0.243 | +0.201 |

*(Original L548 CODI excerpts: `TF SS_sum(t=0)`: `prosqa_codi` `0.027`; `max_abs_ss_diff`: `codi 3.11e-06`.)*

### §8e — Legacy Step-2 Multi-Slot Redundancy `gsm8k:codi` & `prosqa:codi` Slices (`s0..s2`)

**Reconciliation (`s0`, L561, L565):**

| Dataset : Model (`s0`) | Base Acc (ref, diff) | `#L_pred` | `miss` (`ign`, `bad`) / `unexp` | `val` vs `train_1k` `cos` / `rel_L2` | `fb` (val / tr1k, matched) | `batch_verify` `maxΔ` (`cl` / `co`), `mis`/`N` (`spd`) |
|---|---:|---:|---:|---:|---:|---|
| `gsm8k:codi` (`k=6`) | **42.00%** (41.85%, `+0.15 pp`) | 6.00 | 147 (0, 0) / 0 | 0.9704 / 0.2306 | 0 / 0 | FAIL: `0.406 / 0.125`, `(2,2)/205` (`18.1×`) |
| `prosqa:codi` (`k=6`) | **96.20%** (96.40%, `-0.20 pp`) | 6.00 | 147 (0, 0) / 0 | **1.0000 / 0.0003** | 0 / 0 | FAIL: `0.125 / 0.125`, `(0,0)/205` (`11.1×`) |

*(Original L568 CODI excerpts: `m3_codi_k6_10ep_s0/codi_final.pt`; `m3_prosqa_codi_k6_15ep_s0/codi_final.pt`; `smoke` `rq1_crosscheck`: `gsm8k:codi` `16.50%` [`99/600`].)*

**ANOVA Variance Decomposition (`s0`, `1145187`, L576, L581):**

| Dataset : Model (`view`) | Balanced `#L=6` (`n`): `VarT / VarI / VarR` | Full Unbal (`n_ex, n_pts`): `VarT / VarI / VarR` (`cross%`) | Role-Split `bal_first3`: `VarT / VarI / VarR` | `pair_cos` (`t=1..6`) | `cos_tr1k / relDev / normR` (`mu_t` pooled; `mu_g` in fn) | PCA `top1` / `PR` / `erank` | `ref_res` (`tr1k`) |
|---|---|---|---:|---:|---:|---:|---:|
| `gsm8k:codi` (`hook`) | `1319`: 22.82 / **51.59** / 25.58% | `1319, 7914`: 22.82 / 51.59 / 25.58% (`-0.00%`) | — | 0.3695 | 0.6892 / 0.6625 / 0.6500 | 14.4% / 18.88 / 40.53 | 50.91% |
| `prosqa:codi` (`hook`) | `500`: **99.10** / 0.19 / 0.72% | `500, 3000`: 99.10 / 0.19 / 0.72% (`-0.00%`) | — | **0.9860** | **0.9999 / 0.0056 / 0.9999** | **99.4% / 1.01 / 1.05** | **0.01%** |

*(Original L584 CODI excerpts: `mu_global` `gsm8k` `codi=0.6007/0.7956/0.5476`; `prosqa` `codi=0.9944/0.0791/0.9943`.)*

**Simultaneous All-Slot Ablations (`s0`, extracted columns `[0, 2, 6]` from L590–L603):**

| Condition (`s0`) | `gsm8k:codi` (`42.00%`) | `prosqa:codi` (`96.20%`) |
| --- | ---: | ---: |
| `k0_strip` (`Acc_{K=0}`) | **29.57%** (`-12.43`, `q=1.9e-23`) | **95.40%** (`-0.80`, `q=1.00`) |
| `all_mean_val` (`nat / mat`) | 24.72% (`-17.29`, `q=1.8e-41`) | **96.20%** (`0.00%` flip) |
| `all_mean_tr1k` (`nat / mat`) | **19.11%** (`b=345,c=43, q=6.1e-59`) | **96.20%** (`b=0,c=0, q=1.00`) |
| `all_zero` pre (`nat / mat`) | 22.97% (`-19.03`, `q=2.9e-47`) | 96.00% (`-0.20`, `q=1.00`) |
| `all_zero` post-proj (`nat / mat`) | — | — |
| `vc_ablate_time` | 41.85% (`-0.15`, `q=0.791`) | 96.40% (`+0.20`, `q=1.00`) |
| `vc_ablate_inst` | 41.17% (`-0.83`, `q=0.212`) | 96.20% (`+0.00`, `q=1.00`) |
| `vc_ablate_resid` | **41.77%** (`-0.23`, `q=0.782`) | 96.20% (`+0.00`, `q=1.00`) |
| `vc_isolate_time` (`== tr1k mat`) | 19.11% (`0` mis) | 96.20% (`0` mis) |
| `vc_isolate_inst` | **41.77%** (`-0.23`, `q=0.782`) | 96.40% (`+0.20`, `q=1.00`) |
| `vc_isolate_resid` | **40.86%** (`-1.14`, `q=0.124`) | 96.40% (`+0.20`, `q=1.00`) |
| `vc_matched_norm_rand` | 41.77% (`-0.23`, `q=0.698`) | 96.20% (`+0.00`, `q=1.00`) |

*(Original L605 CODI bootstrap CIs: `gsm8k:codi` `k0_strip [-14.79, -10.01]`, `all_mean_tr1k [-25.63, -20.24]`, `vc_ablate_resid [-0.99, +0.45]`, `vc_isolate_inst [-1.06, +0.53]`, `vc_isolate_resid [-2.27, -0.08]`; `prosqa:codi` `k0_strip [-2.41, +0.80]`, `all_mean_tr1k [+0.00, +0.00]`.)*

**3-Seed (`s0..s2`, `ddof=1`) ANOVA & All-Slot Confirmation (`1148980` + `1150940`, L612, L616):**

| Dataset : Model (`n_L6` `s0,s1,s2`) | `VarT / VarI / VarR` (`bal #L=6`, `hook_space`) | `role_bal_first3 VarT` (`R12/odd` vs `R4/even`) | Base Acc | `k0_strip` | `all_mean_val` (`nat / mat`) | `all_mean_tr1k` (`nat / mat`) | `all_zero` (`nat / mat`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `gsm8k:codi` (`1319,1319,1319`) | 18.70±4.40 / **57.43±9.00** / 23.87±5.10% | — | 40.94±2.04% | **25.80±4.86%** | 20.52±4.64% | **16.76±4.67%** | 24.87±2.65% |
| `prosqa:codi` (`500,500,500`) | **92.02±8.00** / 1.45±1.41 / 6.53±6.59% | — | 98.40±1.91% | **97.60±2.03%** | **98.40±1.91%** (`0%` flip) | **98.40±1.91%** (`0%` flip) | **97.87±1.80%** |

*(Original L619 CODI excerpt: Per-seed `prosqa:codi` `VarT = (99.10, 93.63, 83.34)%`, `gsm8k:codi` `VarI = (51.59, 67.79, 52.89)%`.)*

**GSM8K-Aug `m_of_t` (`s0`, `ref_stats=val`, `1145626`, L627–L628):**

| Model (`is_L6` `base`) | Semantics | `m=1` (`random`) | `m=2` | `m=3` | `m=4` | `m=5` | `leave_one_in` (`m=5`) | `all_mean` (`L6` / `all`) | Role-Only (`all`: `rep R12` / `rep R4`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `gsm8k:codi` (`42.00%`, `n=1319×5`) | `cached_override` | 41.44% (`10.1/2.1`) | 40.91% (`17.9/4.2`) | 39.39% (`27.0/6.9`) | 37.10% (`37.6/10.7`) | 32.51% (`49.5/16.1`) | 32.23% (`49.5/16.1`) | 24.72% / 24.72% | — |
| `gsm8k:codi` (`42.00%`, `n=1319×5`) | `closed_loop` | 41.09% (`13.5/3.5`) | 39.86% (`23.4/6.6`) | 37.76% (`33.9/10.2`) | 34.80% (`43.7/13.9`) | 30.60% (`53.7/18.3`) | 30.15% (`54.2/18.6`) | 24.94% / 24.94% | — |

*(Original L623 CODI excerpt: `m0_mismatch` (`closed_loop / cached_override`): `codi` `0/6` [`0.45%` ansFlip, `0.08%` corrFlip at `m=0`; mismatches `idx=150,727,745,1060,1102,1110`, with **`idx=1060` (`'31'->'34'`, `gold='31'`, `corr_flip=True`)** the sole correctness flip]; `fb` = `0` on `codi`.)*

**ProsQA `m_of_t` (`1150941`, `red_mt_pc`, `prosqa:codi`, `c0017`, `COMPLETED 0:0`, from L554 verbatim):**

- `1150941` [`red_mt_pc`, `c0017`, `COMPLETED 0:0`, `n_rows=43,000, m0=0/0, m1_cl_aflip=0.08%, m1_co_aflip=0.08%, m1_cl_cflip=0.08%, m1_co_cflip=0.08%, fb=0`].

### Legacy CODI Paired Significance Tests (from L660 verbatim)

- Single-seed `s0` A100 BF16 GSM8K (`n=1,319`): `Route B vs CODI` **`-0.45 pp [-3.11, +2.12] (p=0.7806, n.s.)`**; `CODI vs CoLaR+CA` `+1.97 pp (p=0.1608, n.s.)`; `CODI vs CoLaR c=5` `+7.28 pp (p=5.965e-8)`. `ProsQA s0` (`n=500`): `Route B vs CODI` `+0.80 pp (p=0.5847, n.s.)`.
