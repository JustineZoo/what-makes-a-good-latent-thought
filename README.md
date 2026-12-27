# What Makes a Good Latent Thought for Reasoning?

Research codebase studying continuous and discrete latent reasoning codecs, latent autoregressive generators, step-decodability probes, and prompt-shortcut diagnostics across GSM8K-Aug, OOD math (SVAMP, GSM-Hard, MultiArith), natural-language ProntoQA, ProsQA, and controlled synthetic reasoning benchmarks. For full provenance, Slurm JobIDs, raw artifact paths, and `[POST-PLAN EXTENSION]` audits, see [results_log.md](results_log.md) and [results_log_archive.md](results_log_archive.md).

## Key Ideas

1. **Compute-Aware Chunk-Local Latent Codec (`dlm.models.llm_codec`, `dlm.train.train_llm_codec`)**
   Separates CoT reasoning steps into arithmetic expressions vs. intermediate results (`--chunk-strategy compute_aware`), encoding each local chunk into continuous latent thoughts with exact whole-trace reconstruction gating (`--gate-threshold 0.95`).
2. **Stage-2 Codec-Target CoLaR Generator (`dlm.models.codec_colar_gen`, `dlm.train.train_colar_codec_gen`)**
   Freezes the validated Stage-1 chunk-local codec and trains a Llama-3.2-1B-Instruct LoRA generator (`q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj`) with continuous latent prediction + answer supervision (`Route B`).
3. **Mechanistic & Decodability Diagnostics (`dlm.eval`, `scripts/`)**
   - **Unified 4-Layer Step-Decodability Probe (`dlm.eval.colar_probe`, `dlm.eval.eval_phase2_suite`, `dlm.eval.eval_codi_probe`):** Measures Reconstruction Ceiling, Teacher-Forced (`TF`), Free-Running (`FR`), `StepFullDecod`, per-problem `ProbAllSteps`, and `ValidStep` across compressed CoLaR, Codec-Target CoLaR, and CODI (`dlm.models.codi`).
   - **Prompt-Only Shortcut Audits (`scripts/audit_prontoqa_shortcut.py`, `scripts/audit_prosqa_shortcut.py`):** Verifies ProntoQA and ProsQA splits against majority-class, negation-cue, and surface entity-mention shortcuts.
   - **Synthetic Concept-Reasoning Suite (`reproduce/`, `dlm.concept`, `dlm.generators`):** Controlled BBH Shuffled Objects, ProntoQA, Function Composition, and Graph Reachability diagnostics (AR, AR + Iterative Refinement, Uniform Masked Diffusion).

## Repository Layout

```text
.
├── configs/                 # Manifest and claim-to-model configs for the synthetic benchmark suite
├── dlm/
│   ├── analysis/            # Scaling law fitting helpers
│   ├── concept/             # Discrete VQ/FSQ & continuous concept autoencoders
│   ├── data/                # GSM8K-Aug, OOD math, ProntoQA-NL, ProsQA, chunking, synthetic tasks
│   ├── eval/                # Step-decodability probes, GSM8K scoring, KV/latency/suite evaluators
│   ├── generators/          # Concept AR, iterative refinement, diffusion, token baselines
│   ├── models/              # Backbone, Codec-Target CoLaR, CoLaR, CODI, Token-MTP, DiT/heads
│   └── train/               # Stage-1 codec, Stage-2 CoLaR/CodecGen/CODI/Token-MTP/SFT trainers
├── reproduce/               # Standalone synthetic benchmark evaluation, probes & training wrappers
├── scripts/                 # Checkpoint downloader, shortcut audits, probes, OOD & efficiency eval
└── tests/                   # Unit and integration tests
```

## Installation

Python `>= 3.10` is required.

```bash
# Minimal install (data loaders, metrics, shortcut audits — no torch)
pip install -e ".[dev]"

# Run CPU/synthetic test suite & reproduce/ workflows (requires torch from [train])
pip install -e ".[train,dev]"
pytest -q

# Full LLM codec / CoLaR / CODI / LoRA experiments & LLM tests (GPU recommended)
pip install -e ".[train,llm,hub,dev]"
pytest -q
```

> **Note:** `data/` is gitignored and not bundled in this repository. GSM8K-Aug, SVAMP, GSM-Hard, MultiArith, and ProsQA download from Hugging Face (`whynlp/gsm8k-aug`, `ChilleD/SVAMP`, `reasoning-machines/gsm-hard`, `ChilleD/MultiArith`, `whynlp/prosqa`), while natural-language ProntoQA expects Coconut-format JSON splits at `data/prontoqa/prontoqa_{train,valid,test}.json` (or explicit `--prontoqa-{train,val,test}` paths).

## Quick Start: LLM Latent Reasoning

### 1. Shortcut Audits (ProsQA / ProntoQA)

```bash
# ProsQA (downloads whynlp/prosqa unless --local-path is provided)
python -m scripts.audit_prosqa_shortcut --split test

# ProntoQA (requires Coconut prontoqa_test.json locally)
python -m scripts.audit_prontoqa_shortcut --split test --local-path data/prontoqa/prontoqa_test.json
```

### 2. Route B: Stage-1 Compute-Aware Chunk-Local Codec

```bash
python -m dlm.train.train_llm_codec \
  --model-name meta-llama/Llama-3.2-1B-Instruct \
  --dataset gsm8k \
  --R 5 --d-z 256 \
  --chunk-strategy compute_aware --c-expr 12 --c-res 4 \
  --chunk-local --chunk-local-decode \
  --gate-threshold 0.95 \
  --epochs 3 --batch-size 256 --micro-batch-size 4 --lr 1e-4 --seed 0 \
  --out-dir outputs/route_b_codec_s0
```

### 3. Route B: Stage-2 Codec-Target CoLaR Generator

```bash
python -m dlm.train.train_colar_codec_gen \
  --codec-ckpt outputs/route_b_codec_s0/codec_final.pt \
  --model-name meta-llama/Llama-3.2-1B-Instruct \
  --dataset gsm8k \
  --max-n-latent-forward 64 \
  --epochs 3 --batch-size 256 --micro-batch-size 4 --lr 1e-4 --seed 0 \
  --out-dir outputs/route_b_gen_s0
```

### 4. Matched CoLaR, CODI, Token-MTP, & SFT Baselines

```bash
# CoLaR with compute-aware chunking (7-module LoRA, mean-pool compression)
python -m dlm.train.train_phase2_colar \
  --system colar_compute_aware \
  --target-modules q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj \
  --c-expr 12 --c-res 4 --epochs 3 --seed 0 \
  --out-dir outputs/colar_ca_s0

# CoLaR fixed compression (c=4 or c=5)
python -m dlm.train.train_phase2_colar \
  --system colar --c 4 \
  --target-modules q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj \
  --epochs 3 --seed 0 \
  --out-dir outputs/colar_c4_s0

# CODI baseline (--recipe faithful, eff_bs=128, n_latents=6 continuous self-distillation)
python -m dlm.train.train_codi \
  --dataset gsm8k --recipe faithful --n-latents 6 --epochs 3 --seed 0 \
  --out-dir outputs/codi_3ep_s0

# Token-MTP baseline (c=5)
python -m dlm.train.train_phase2_token_mtp \
  --c 5 --epochs 10 --seed 0 --out-dir outputs/mtp_c5_10ep_s0

# Standard CoT / No-CoT SFT baselines
python -m dlm.train.train_llm_baseline --mode cot --epochs 3 --seed 0 --out-dir outputs/sft_cot_s0
python -m dlm.train.train_llm_baseline --mode no_cot --epochs 3 --seed 0 --out-dir outputs/sft_nocot_s0
```

### 5. Unified 4-Layer Probe, OOD Math, & Synchronized `bs=1` Latency Suite

```bash
# 4L probe, snapshots & efficiency suite (CoLaR / Token-MTP)
python -m dlm.eval.eval_phase2_suite \
  --model-name meta-llama/Llama-3.2-1B-Instruct \
  --dataset gsm8k \
  --run-dirs outputs/colar_ca_s0 outputs/colar_c4_s0

# 4L step-decodability probe for CODI checkpoints
python -m dlm.eval.eval_codi_probe \
  --model-name meta-llama/Llama-3.2-1B-Instruct \
  --run-dirs outputs/codi_3ep_s0

# OOD math + bs=1 KV/latency benchmark
python -m scripts.eval_m3_efficiency_ood \
  --model-name meta-llama/Llama-3.2-1B-Instruct \
  --colar-dirs outputs/colar_ca_s0 \
  --codec-gen-dirs outputs/route_b_gen_s0

# Re-evaluate saved checkpoints (Stage-1, Stage-2, CoLaR, or CODI)
python -m scripts.refresh_affected_evals \
  --model-name meta-llama/Llama-3.2-1B-Instruct \
  --stage2-dirs outputs/route_b_gen_s0 \
  --colar-dirs outputs/colar_ca_s0
```

*(For non-GSM8K datasets, pass `--dataset prosqa` or `--dataset prontoqa` to the training scripts in §§2–4 with `--{prosqa,prontoqa}-{train,val,test}` pointing to Coconut-format JSON splits; `eval_phase2_suite`, `eval_codi_probe`, `eval_m3_efficiency_ood`, and `refresh_affected_evals` read `data/{prosqa,prontoqa}/{prosqa,prontoqa}_{train,test}.json` by default.)*

## Synthetic Concept-Reasoning Benchmark (`reproduce/`)

Data are generated procedurally with exact oracles; no dataset download is needed for synthetic tasks.

### Checkpoints & Claim Evaluation

The companion [Hugging Face repository](https://huggingface.co/yingheng/what-makes-a-good-latent-thought-checkpoints) hosts **16 representative models and 10 codecs (~3.62 GB)** verified against [configs/checkpoints.json](configs/checkpoints.json):

```bash
# Download and verify checkpoints for a specific claim (or --claim all)
python -m scripts.checkpoints download --claim compression \
  --repo-id yingheng/what-makes-a-good-latent-thought-checkpoints --root checkpoints

# Evaluate a claim (add --n 2 --depths 2 --T 2 --device cpu for a fast CPU smoke check)
python -m reproduce.evaluate --claim compression \
  --checkpoint-root checkpoints --out outputs/compression.json
```

Supported claims in [configs/main.json](configs/main.json): `compression`, `structure`, `capacity`, `refinement`, `walker`.

```bash
# Mechanism probes & retraining on synthetic tasks
python -m reproduce.probe --model s5_ar_r32_k8 --probe prefix \
  --checkpoint-root checkpoints --out outputs/prefix.json
python -m reproduce.probe --model walker_diffusion_r3 --probe context \
  --checkpoint-root checkpoints --out outputs/context.json
python -m reproduce.train --model s5_ar_r16_k4 --seed 1 \
  --checkpoint-root checkpoints --out outputs/s5_ar_r16_k4_s1.pt
```

## Summary of Verified Results

Canonical metrics below are synchronized with [results_log.md](results_log.md) (and spot-checked directly against raw `outputs/**/*.json` artifacts). All Track M results use **Llama-3.2-1B-Instruct** with `LoRA r=128, alpha=32` (`q,k,v,o,gate,up,down`), `batch_size=256`, `lr=1e-4` (`CODI`: `--recipe faithful`, `eff_bs=128`, `lr=8e-4`, `wd=0.1`, `warmup=0.03`, cosine, `max_grad_norm=2.0`, `LoRA dropout=0.1`, `kd_weight=20.0`, `n_latents=6`, `include_last_cot=False`, BOS-prepended, `"The answer is:"` [+4 tok delta vs. official `383,820` kept rows -> `383,809`], frozen resized `<bot>/<eot>`; `ProntoQA v2` `s0` complete, remaining seeds/datasets pending; `Route B` Stage-2: `--max-n-latent-forward 64`). Multi-seed Track M entries report `mean ± std` (`ddof=1`, sample std) across training seeds `s0..s2`; `Track A` multi-seed tables explicitly use `ddof=0` (population std). `bs=1 Lat` and `KV` are measured at `bs=1` (`n=200`).

**External recipe, split & device/dtype disclosures:**
- **OOD math splits:** `SVAMP` test `n=300` (vs. `1,000` in upstream CODI/CoLaR), `GSM-Hard` `n=1,319` (`reasoning-machines/gsm-hard` `train`, fields `input`/`target`, `ov_test=329`, vs. `juyoung-trl/gsm-hard` `instruction`/`response` in upstream `codi/test.py`; exact `Decimal` rescore complete via `1156580` — on all non-SFT rows strict exact-`Decimal` `Dec%` equals fixed-regex float-tolerance `New%`, while SFT baselines show both `New%` and `Dec%`), and `MultiArith` test `n=180` (`178` unique; matches upstream `codi/test.py:114-115`, while CODI Table A2 prints `500`).
- **CoLaR parity deltas:** Our 10-epoch `CoLaR c=5` (`33.74%`) differs from published 50-epoch `CoLaR-5` (`26.8 ± 0.17%`) on fresh `Llama-3.2-1B-Instruct` init (vs. pretrained `cot_model.ckpt`), fixed `c=5` (vs. `random.randint(1,5)`), 7-module LoRA `dropout=0.05` (vs. `q_proj,v_proj`, `dropout=0.0`), greedy decoding `max_new=24` (vs. stochastic `temp=1, top_p=0.9, max_new=16`), `10 ep` (vs. `50 ep / 12h` best-val), `V100 FP16` / clamped `log_std` / isolated Chunk-0 `'###'` (`entropy_weight=-1e-6` matches released `colar_best.ckpt` `hparams.yaml:54`).
- **Coconut Llama-1B GSM8K citations:** `45.3%` is CODI's reproduction (via Chen et al., 2025 survey Table 1, `2505.16782v3`); CoLaR Table 1 reports `23.1 ± 0.28%`; Zheng et al. (`2612.26220v1`) reports `35.63%`.
- **Device/dtype disclosures:** training mixes `V100 FP16` (e.g., 10-ep GSM8K `CoLaR c=5`, `CoT SFT`, `No-CoT SFT`, `Token-MTP`, `Route B s1`; ProsQA `Route B`/`Route A′`/`CoLaR c=5`/`No-CoT` `s0`; non-CODI ProntoQA v2 runs) and `A100 BF16` (e.g., ProsQA `CoT SFT`/`Token-MTP` `s0`; ProntoQA v2 faithful `CODI s0`); all matched latency/KV benchmarks in the 10-epoch GSM8K and ProsQA tables run on `A100 80GB PCIe BF16` (`bs=1`, `n=200`), whereas 3-epoch GSM8K latencies are mixed-device and ProntoQA v2 currently shows `V100` batch timings.
- **Removed / archived entries:** Non-faithful legacy CODI entries, invalidated Dec 4 tiled ProntoQA-NL rows, pre-fix `CoT SFT` / proxy metrics, the retracted ProsQA shortcut-free claim, and pre-EOS M1 `bs=1` latency have been removed from this README (archived/quarantined verbatim in [results_log.md](results_log.md) and [results_log_archive.md](results_log_archive.md)).

### Track M — GSM8K-Aug (`whynlp/gsm8k-aug`, Test `n=1,319`, 3 Epochs)

| Method | Seeds | Val / Test E2E | `#L` | Ceiling | Probe `TF / FR` | `StepFull / ProbAll / Valid` | KV (`bs=1` Lat) | SVAMP (`n=300`) | GSM-Hard (`n=1,319`, `Dec%`) | MultiArith (`n=180`) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **Route B** (`CA 12/4`) | 3 | **42.27% / 35.86 ± 0.46%** | 6.45 | **99.85%** | **88.00% / 43.79%** | **27.95% / 13.62% / 58.51%** | 2624.6 KB (314.3 ms) | **53.89%** | **8.06%** | **92.41%** |
| `CODI` (`k=6`) | 3 | `[PENDING — faithful CODI re-run]` | — | — | — | — | — | — | — | — |
| `CoLaR + CA` (`12/4`)$^\dagger$ | 3 | 39.07% / 33.41 ± 1.31% | 6.18 | 85.17% | 69.06% / 36.82% | 11.39% / 0.05% / 23.16% | 2615.4 KB (307.9 ms) | 53.78% | 7.35% | **92.41%** |
| `Route A′` (`R=5` local) | 1 | 32.40% / 29.04% | 5.69 | 99.66% | 58.34% / 35.49% | 20.83% / 7.13% / 45.53% | 2603.8 KB (308.5 ms) | 47.67% | 6.90% | 87.22% |
| `CoLaR` (`c=4`)$^\dagger$ | 3 | 30.80% / 27.65 ± 0.43% | 7.16 | 80.71% | 60.94% / 34.64% | 10.65% / 1.57% / 22.50% | 2648.9 KB (336.5 ms) | 47.44% | 6.22% | 90.93% |
| `CoLaR` (`c=5`)$^\dagger$ | 3 | 28.67% / 25.57 ± 0.24% | 5.80 | 74.01% | 49.71% / 31.31% | 10.75% / 1.04% / 22.06% | 2602.8 KB (303.7 ms) | 46.00% | 5.53% | 83.15% |
| `Route A` (`λ=0.10`) | 1 | 24.20% / 24.41% | 5.66 | 99.89% | 56.85% / 32.25% | 12.63% / 3.79% / 27.06% | 2602.2 KB (308.1 ms) | 40.00% | 5.31% | 81.67% |

*(Per-seed Test E2E `s0, s1, s2`: `Route B` `[36.16, 35.33, 36.09]%` [Val `[42.00, 42.60, 42.20]%`; `TF=88.00 ± 0.98%` from raw `metrics_gsm8k.json` (`88.0034%`), `FR=43.79 ± 0.53%`, `StepFull=27.95 ± 0.65%`, `ProbAll=13.62 ± 0.52%`, `Valid=58.51 ± 1.14%`]; `CoLaR+CA` `[33.97, 31.92, 34.34]%`; `CoLaR c=4` `[27.29, 28.13, 27.52]%`; `CoLaR c=5` `[25.40, 25.47, 25.85]%`. 3-epoch `s0` ablations: `Route A` `λ=0.02/0.50` get `23.43%/23.05%` [Val `25.60%/25.40%`]; `M1 chunk_local R=1` Stage 2 gets **47.16%** [Val `53.60%`, `#L=25.07`, `Ceiling=99.95%`, `TF=85.48%`, `FR=49.82%`, `StepFull=34.91%`, `ProbAll=19.86%`, `Valid=80.85%`, `bs=1 KV`: `3200.3 KB`, batch `191.7 ms`, `SVAMP=61.33%`, `GSM-Hard=10.84%`, `MultiArith=95.56%`] vs. `M1 Flow-AR` `8.87%`. `CoLaR` / `CoLaR+CA` ceilings are 4-layer probe lower bounds. $^\dagger$**GSM8K probe caveat:** `CoLaR` / `CoLaR+CA` `ProbAll` and `Valid` columns on GSM8K remain **pending full EOS-supervised 4L probe sweep** (on 10-ep `s0` `CoLaR+CA`, EOS `4k→8k→12k` raised `Ceil 77.01%→84.44%→90.76%` [vs. pre-EOS `85.17%`] and `FR ProbAll 0.61%→1.21%→1.52%` [`20/1,319`, `~11.1×` below `Route B s0` `16.76%`, down from `221×` pre-EOS], with train loss still falling at `12k`). Do **not** treat current GSM8K `ProbAll`/`Valid` ratios vs. `Route B` as final.)*

### Track M — GSM8K-Aug (`10 Epochs`; Matched Full-A100 80GB PCIe BF16 `bs=1`, `n=200`)

| Method | Seeds | Test E2E | `#L` | Probe `TF / FR` | `StepFull / ProbAll / Valid` | KV (`bs=1` Lat) | SVAMP (`n=300`) | GSM-Hard (`n=1,319`, `New%` / `Dec%`*) | MultiArith (`n=180`) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `CoT SFT` | 3 | 56.79 ± 0.95% | — | — | — | 2987.5 KB (695.8 ms) | 63.11% | 14.73% (`Dec`: **14.35%***) | 98.15% |
| **Route B** (`CA 12/4`) | 3 | **42.00 ± 0.77%** | 6.48 | **89.53% / 46.05%** | **31.25% / 17.16% / 69.96%** | 2626.7 KB (267.4 ms) | 55.89% | **9.63%** | **97.04%** |
| `CODI` (`k=6`) | 3 | `[PENDING — faithful CODI re-run]` | — | — | — | — | — | — | — |
| `Token-MTP` (`c=5`) | 3 | 40.66 ± 0.80% | 5.68 | — | — | 3226.4 KB (245.1 ms) | **56.56%** | 9.45% | 93.33% |
| `CoLaR + CA` (`12/4`)$^\dagger$ | 3 | 39.93 ± 0.31% | 6.32 | 73.48% / 42.06% | 14.02% / 0.15% / 26.89% | 2621.1 KB (256.7 ms) | 54.56% | 8.90% | 94.26% |
| `CoLaR` (`c=4`)$^\dagger$ | 3 | 35.10 ± 0.72% | 6.77 | 63.93% / 39.03% | 14.04% / 2.20% / 29.88% | 2638.4 KB (271.7 ms) | 53.00% | 8.29% | 94.81% |
| `CoLaR` (`c=5`)$^\dagger$ | 3 | 33.74 ± 0.50% | 5.75 | 54.37% / 36.31% | 14.23% / 1.44% / 27.92% | 2602.6 KB (256.9 ms) | 51.44% | 7.73% | 86.67% |
| `No-CoT SFT` | 3 | **28.05 ± 0.27%** | — | — | — | 2176.2 KB (102.8 ms) | 43.56% `[PENDING]` | 6.82% (`Dec`: **6.37%***) | 57.78% `[PENDING]` |

*(Per-seed Test E2E `s0, s1, s2`: `CoT SFT` `[56.86, 55.80, 57.70]%` [Val `61.67 ± 1.89%`, Test Step Exact `53.00 ± 1.00%`, updated after fixing the optional-`$` regex in `gsm8k_metrics.py`]; `Route B` `[41.85, 41.32, 42.84]%` [`StepFull=31.25 ± 0.37%`, `ProbAll=17.16 ± 0.57%`, `Valid=69.96 ± 0.38%`, `bs=1`: `267.4 ± 1.8 ms / 2626.7 ± 2.3 KB`]; `Token-MTP` `[40.79, 39.80, 41.39]%` [`bs=1`: `245.1 ± 3.6 ms / 3226.4 ± 9.3 KB`]; `CoLaR+CA` `[40.26, 39.65, 39.88]%`; `CoLaR c=4` `[34.27, 35.56, 35.48]%`; `CoLaR c=5` `[34.27, 33.66, 33.28]%`; `No-CoT SFT` `[27.98, 27.82, 28.35]%` [Val `26.33 ± 1.33%`, fixed regex; `SVAMP`/`MultiArith` fixed-regex rescores `[PENDING]`]. *`GSM-Hard`:* `New%` (fixed-regex float tolerance) equals strict exact-`Decimal` `Dec%` on all non-SFT rows; only SFT differs (`CoT`: `Dec% 14.25, 14.40, 14.40%`, `parsed=1319`; `No-CoT`: `Dec% 5.84, 6.14, 7.13%`, `parsed=1318, 1317, 1319`). `Token-MTP` (`9.45%`) vs. `Route B` (`9.63%`) is within seed noise. SFT pre-answer KV: `CoT` `2883.9 KB`, `No-CoT` `2040.5 KB`. Optional Stage-1 decode+check on `Route B` adds `+24.6 ms/ex` [`292.1 ± 1.5 ms`, `2.38×` vs. `CoT SFT` `695.8 ± 10.7 ms`]. $^\dagger$`CoLaR` / `CoLaR+CA` `ProbAll` and `Valid` remain **pending full EOS-supervised 4L probe sweep** (see 3-epoch footnote for `s0` pilot); do **not** treat current ratios vs. `Route B` as final.)*

### Track M — Logic Reasoning: ProntoQA-NL (`n=800`, Clean Disjoint v2) & ProsQA (`n=500`, 15 Epochs, 3 Seeds)

> **Audit notice (2026-12-26):** Previous ProntoQA-NL rows (from tiled Dec 4 local `data/prontoqa/` files) have been replaced by clean disjoint **ProntoQA-NL v2** splits (`9,000/200/800`, `0` cross-split overlaps, `100.00%` unique train, shortcut audit `PASS`, `gap=+2.38 pp`). All 7 non-CODI ProntoQA-NL v2 systems are complete (`V100 FP16` training/batch timings shown while matched full-A100 BF16 `bs=1` timing is `[PENDING: A100 BF16 bs=1]`). Faithful `CODI k=6` (`--recipe faithful`, `eff_bs=128`) has completed `s0` on ProntoQA v2 (`50.75%`, predicting constant `"The answer is: True"`); remaining seeds/datasets are pending. **ProsQA** (`17,886/300/500`, official Coconut data) is strictly disjoint (`0` cross-split overlaps, `100.00%` unique train) but **fails** the updated prompt-only shortcut audit: inverted premise-frequency (`min_freq_acc`), object-count (`min`), and out-minus-in degree (`max`) all reach **`66.20%`** on test (**`+16.20 pp`** above 50% chance; `66.67%` valid, `67.82%` train; whole-word latest first-mention `59.00%` test, `58.00%` valid, `57.92%` train). This **retracts** the prior `"shortcut-free"` claim (which checked only max premise frequency = `33.80%`), while noting that a `66.20%` linear cue does not by itself fully explain `No-CoT SFT = 99.87%`. ProsQA latency/KV cells use matched full-A100 BF16 `bs=1` (`n=200`; training mixed V100 FP16 / A100 BF16 across baselines).

| Dataset | Method | Test E2E | `#L` | Ceiling | Probe `TF / FR` | `StepFull / ProbAll / Valid` | KV (`bs=1` Lat) |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| ProntoQA v2 | **Route B** (`CA 12/4`) | **99.88 ± 0.00%** | 14.54 | **100.00%** | **99.78% / 99.55%** | **99.55% / 97.75% / 99.99%** | 7344.7 KB batch (157.3 ms V100 batch; `[PENDING: A100 BF16 bs=1]`) |
| ProntoQA v2 | `CoT SFT` | 99.79 ± 0.07% | — | — | — | — | `[PENDING: A100 BF16 bs=1]` |
| ProntoQA v2 | `Token-MTP` (`c=5`) | 99.79 ± 0.07% | 17.17 | — | — | — | 9534.7 KB batch (88.9 ms V100 batch; `[PENDING: A100 BF16 bs=1]`) |
| ProntoQA v2 | `Route A′` (`R=5` local) | 99.67 ± 0.19% | 16.54 | **100.00%** | 99.72% / 98.89% | 98.89% / 92.83% / 99.89% | 7408.8 KB batch (162.1 ms V100 batch; `[PENDING: A100 BF16 bs=1]`) |
| ProntoQA v2 | `CoLaR` (`c=5`, EOS probe `[4k provisional — checking 8k in 1157557]`) | 99.58 ± 0.26% | 17.03 | 95.35% | 90.84% / 75.35% | 75.35% / **19.38%** / 96.78% | 7424.4 KB batch (75.7 ms V100 batch; `[PENDING: A100 BF16 bs=1]`) |
| ProntoQA v2 | `CoLaR + CA` (`12/4`, EOS probe$^\ddagger$ `[4k provisional — checking 8k in 1157557]`) | 99.08 ± 0.69% | 14.51 | 85.27%$^\ddagger$ | 82.23% / 73.29% | 73.29% / **21.46%** / 94.92% | 7344.0 KB batch (74.8 ms V100 batch; `[PENDING: A100 BF16 bs=1]`) |
| ProntoQA v2 | `No-CoT SFT` | 95.96 ± 1.13% | — | — | — | — | `[PENDING: A100 BF16 bs=1]` |
| ProntoQA v2 | `CODI` (`k=6`) | `[PENDING — faithful CODI re-run]` *(provisional `s0`: 50.75%, constant `"True"`)* | 6.00 (`s0`) | — | — | — | 6623.6 KB batch (`s0`; `[PENDING: A100 BF16 bs=1]`) |
| ProsQA | `No-CoT SFT` | **99.87 ± 0.12%** | — | — | — | — | 10719.0 KB (183.3 ms) |
| ProsQA | `CODI` (`k=6`) | `[PENDING — faithful CODI re-run]` | — | — | — | — | — |
| ProsQA | `Route A′` (`R=5` local) | 97.00 ± 1.11% | 7.35 | 100.00% | 87.89% / 70.51% | 70.23% / 58.87% / 99.60% | 11103.4 KB (403.2 ms) |
| ProsQA | **Route B** (`CA 12/4`) | 96.60 ± 1.06% | 8.09 | **100.00%** | 89.03% / **72.85%** | **72.22% / 63.07% / 99.68%** | 11119.9 KB (414.2 ms) |
| ProsQA | `CoT SFT` | 96.53 ± 0.61% | — | — | — | — | 11881.0 KB (1023.7 ms) |
| ProsQA | `Token-MTP` (`c=5`) | 96.27 ± 1.22% | 8.33 | — | — | — | 12120.0 KB (433.6 ms) |
| ProsQA | `CoLaR + CA` (`12/4`, EOS probe) | 95.60 ± 1.06% | 8.71 | 98.18% | 84.33% / 67.69% | 66.84% / **28.00%** / 97.22% | 11162.4 KB (446.6 ms) |
| ProsQA | `CoLaR` (`c=5`, EOS probe) | 94.27 ± 1.29% | 7.46 | 95.86% | 87.13% / 61.14% | 60.00% / **34.47%** / 91.40% | 11104.8 KB (390.3 ms) |

*(Per-seed Test E2E `s0, s1, s2`: ProntoQA v2 — `Route B` `[99.88, 99.88, 99.88]%` [`799/800 = 99.875%` exact, half-up], `CoT SFT` `[99.75, 99.88, 99.75]%` [Val `99.67 ± 0.29%`, Step `99.47%`], `Token-MTP` `[99.88, 99.75, 99.75]%`, `Route A′` `[99.50, 99.88, 99.62]%`, `CoLaR c=5` `[99.38, 99.88, 99.50]%` [EOS `ProbAll`: `13.00, 25.50, 19.62%`, `ddof=1 ±6.25%`], `CoLaR+CA` `[99.12, 98.38, 99.75]%` [EOS `ProbAll`: `27.75, 16.50, 20.12%`, `ddof=1 ±5.74%`], `No-CoT SFT` `[95.12, 97.25, 95.50]%` [Val `96.17 ± 0.58%`], `CODI s0` `406/800 = 50.75%` (`A100 BF16`, `s1/s2` pending); ProsQA — `No-CoT SFT` `[100.00, 99.80, 99.80]%`, `Route A′` `[95.80, 98.00, 97.20]%`, `Route B` `[97.00, 95.40, 97.40]%` [`ProbAll`: `62.40, 62.80, 64.00%`], `CoT SFT` `[97.20, 96.40, 96.00]%` [Step `72.63%`], `Token-MTP` `[95.20, 96.00, 97.60]%`, `CoLaR+CA` `[94.80, 96.80, 95.20]%` [EOS `ProbAll`: `28.40, 27.60, 28.00%`, `ddof=1 ±0.40%`], `CoLaR c=5` `[92.80, 94.80, 95.20]%` [EOS `ProbAll`: `33.20, 34.60, 35.60%`, `ddof=1 ±1.21%`]. Pre-answer KV: `ProsQA` `11670.2 / 10472.6 KB`, `ProntoQA v2` `[PENDING: A100 BF16 bs=1]`. All 12 logic `CoLaR`/`CoLaR+CA` rows use EOS-supervised 4L probes (`probe_steps=4000`, constant `lr=3e-4`, math-marker `trailing_junk=0/0` on all 12), narrowing `Route B` vs. `CoLaR` `ProbAll` ratios to `1.83×` / `2.25×` on ProsQA and `5.04×` / `4.56×` on ProntoQA v2 (`[4k provisional — checking 8k in 1157557]`; pre-EOS ref: `CoLaR c=5` `99.38%/8.54%`, `CoLaR+CA` `92.34%/21.96%`). $^\ddagger$`ProntoQA v2 CoLaR+CA` `4k` probe ended at `loss=0.0290` (`Ceil 85.27%` vs. pre-EOS `92.34%`); `ProsQA CoLaR+CA` `TF 84.33%` reflects sharper `gold_comp`-only fit at `loss=0.0005` under `gold↔tf` shift (`cos=0.705`).)*

### Track A — Analysis & Mechanism Controls

**Unified 4-Layer CoLaR Probe (official 50-epoch `colar_best.ckpt`, GSM8K-Aug Test `n=1,301` non-empty-step traces of `1,319`; single probe seed `s0`; ceilings are probe lower bounds):**

| Compression $c$ | Recon Lower Bound | Teacher-Forced Step | Free-Running Step | Ratio (`FR / Recon`) | Drop (`Recon / Gen`) |
| :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | 97.17% | 82.66% | 46.83% | 0.482 | 2.83% / 50.34% |
| 2 | 90.70% | 74.83% | 42.17% | 0.465 | 9.30% / 48.53% |
| 3 | 86.42% | 65.64% | 37.73% | 0.437 | 13.58% / 48.69% |
| 5 | 75.53% | 51.68% | 32.80% | 0.434 | 24.47% / 42.73% |

**C3a Mechanism Controls (`BBH R32K8`, `25k` steps, `n=2,048 × 3 eval × 3 train seeds`; `±` is training-seed `ddof=0`):**

| System | Params | Depth 1 | Depth 2 | Depth 4 | Depth 8 |
| :--- | :-: | :-: | :-: | :-: | :-: |
| Baseline AR (`MARHead(4,3)`) | 12.63M | 100.00 ± 0.00% | 100.00 ± 0.00% | 99.79 ± 0.17% | 2.10 ± 0.55% |
| AR + Larger Head (`MARHead(6,5)`) | 20.50M | 99.82 ± 0.12% | 99.97 ± 0.01% | 78.78 ± 4.73% | 2.62 ± 0.41% |
| AR + 2nd Backbone Pass/Latent (`--two-pass`) | 12.69M | 100.00 ± 0.00% | 100.00 ± 0.00% | 99.71 ± 0.17% | 1.94 ± 0.24% |
| C3a (`ConceptARRefinement`, `T=1`) | 15.06M | — | — | 98.18 ± 2.56% | 61.22 ± 12.24% |
| C3a (`ConceptARRefinement`, `T=4`) | 15.06M | — | — | 99.02 ± 1.34% | 80.83 ± 11.14% |

*(Per-seed Depth 8: Baseline AR `[2.25, 1.37, 2.69]%`, Larger Head `[2.08, 2.73, 3.06]%`, Two-Pass `[1.61, 2.18, 2.03]%`, C3a `T=1` `[44.60, 65.32, 73.73]%`, C3a `T=4` `[65.62, 84.90, 91.98]%`.)*

**C1 3-Seed Identical-Token Check (GSM8K-Aug Test `n=1,319`, `3 ep`, `q_proj,v_proj`; `±` is training-seed `ddof=0`):**

| System | $c$ / $c'$ | GSM8K E2E (`s0, s1, s2`) | `#L` | SVAMP (`n=300`) | GSM-Hard (`n=1,319`, `Dec%`) | MultiArith (`n=180`) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| `colar` (`--identical-tokens`) | 2 | 27.27 ± 0.66% (`26.84, 28.20, 26.76`) | 12.53 | 44.78% | 6.19% | 91.11% |
| `colar_c1` | 2 / 2 | 28.61 ± 0.66% (`29.49, 28.43, 27.90`) | 13.23 | 47.78% | 6.95% | 92.96% |
| `colar` (`--identical-tokens`) | 3 | 19.23 ± 0.31% (`19.48, 18.80, 19.41`) | 9.26 | 35.78% | 4.55% | 79.07% |
| `colar_c1` | 3 / 3 | 19.61 ± 1.02% (`20.85, 19.64, 18.35`) | 9.42 | 35.89% | 4.52% | 73.52% |

### Measurement Scope & Limitations

- **What these tables measure:** End-to-end answer accuracy, Stage-1 reconstruction ceilings (`>= 0.95` gate), 4-layer probe recoverability bounds (`TF`/`FR`/`StepFull`/`ProbAll`/`Valid`), latent counts `#L`, and `bs=1`/batch KV cache and latency on GSM8K-Aug, OOD math (`SVAMP`, `GSM-Hard`, `MultiArith`), clean ProntoQA-NL v2, ProsQA, and synthetic `BBH R32K8`.
- **What they do NOT prove:** Parity of 10-epoch `Route B` vs. `CoT SFT` on GSM8K-Aug (`-14.79 pp`); final `CODI` comparisons (remaining faithful runs pending); shortcut-free reasoning on `ProsQA` (`FAIL`, `66.20%` test linear cue, `No-CoT SFT=99.87%`); final GSM8K `CoLaR`/`CoLaR+CA` `ProbAll`/`Valid` ratios (pending full `>=12k` EOS-supervised 4L probe sweep); converged `8k+` probe ceiling on `ProntoQA v2 CoLaR+CA` (`loss=0.0290` at `4k`); final `No-CoT SFT` `SVAMP`/`MultiArith` fixed-regex scores (pending); matched `A100 BF16 bs=1` latency on ProntoQA-NL v2 (pending); or 3-seed significance of `s0` pilots (`M1`, `Route A`, `Route A′`) or LLM transfer of synthetic `C3a` controls.

## `[POST-PLAN EXTENSION]` Diagnostics & Full Provenance (Dev Repo Only)

Additional exploratory diagnostics, pilots, and paired analyses — including the paired verify-then-fallback cascade (`results_log.md` §8c), Gatekeeper/Pre-Architecture diagnostics (§8a–§8b), Causal Structure & Counterfactual Audit (§8d), Step-2 Multi-Slot Redundancy Audit (§8e), and Surprisal/Tail-Surprisal/PeakDual/Rank-4 Pareto/scheduled-stop pilots — are tracked solely in [results_log.md](results_log.md) and are **not** synced to the clean public repository. For full Slurm JobIDs, raw `outputs/` paths, dataset SHA-256 hashes, and archived/quarantined rows, consult [results_log.md](results_log.md) and [results_log_archive.md](results_log_archive.md).
