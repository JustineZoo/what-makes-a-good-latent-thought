# What Makes a Good Latent Thought for Reasoning?

> **Status notice (stale since 2026-12-11):** This dev repository `README.md` is not updated automatically with newer results, audit fixes, or ProntoQA-NL v2 replacements. For canonical up-to-date tables, errata, and audit status see [results_log.md](results_log.md); for the clean public benchmark summary see the `good-latent-thought` repository's `README.md`.

Research codebase studying continuous and discrete latent reasoning codecs, latent autoregressive generators, step-decodability probes, and prompt-shortcut diagnostics across GSM8K-Aug, OOD math (SVAMP, GSM-Hard, MultiArith), natural-language ProntoQA, ProsQA, and controlled synthetic reasoning benchmarks.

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

# CODI baseline (n_latents=6 continuous self-distillation)
python -m dlm.train.train_codi \
  --dataset gsm8k --n-latents 6 --epochs 3 --seed 0 \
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

All results below use **Llama-3.2-1B-Instruct** with `LoRA r=128, alpha=32` (`q,k,v,o,gate,up,down`), `batch_size=256`, `lr=1e-4` (`CODI`: `lr=8e-4`, `kd_weight=20.0`, `n_latents=6`; `Route B` Stage-2: `--max-n-latent-forward 64`). Multi-seed entries report `mean ± std` across `s0..s2`; `bs=1 Lat` and `KV` are measured at `bs=1` (`n=200`).

### GSM8K-Aug (`whynlp/gsm8k-aug`, Test `n=1,319`, 3 Epochs)

| Method | Seeds | Val / Test E2E | `#L` | Ceiling | Probe `TF / FR` | `StepFull / ProbAll / Valid` | KV (`bs=1` Lat) | SVAMP | GSM-Hard | MultiArith |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **Route B** (`CA 12/4`) | 3 | **42.27% / 35.86 ± 0.46%** | 6.45 | **99.85%** | **88.00% / 43.79%** | **27.95% / 13.62% / 58.51%** | 2628.6 KB (314.3 ms) | **53.89%** | **8.06%** | **92.41%** |
| `CODI` (`k=6`) | 1 | 34.60% / 33.81% | 6.00 | — | — / 14.06% | 0.40% / 0.00% / 11.87% | 2486.3 KB (330.1 ms) | 43.00% | 7.81% | 58.89% |
| `CoLaR + CA` (`12/4`) | 3 | 39.07% / 33.41 ± 1.31% | 6.18 | 85.17% | 69.06% / 36.82% | 11.39% / 0.05% / 23.16% | 2615.4 KB (307.9 ms) | 53.78% | 7.38% | **92.41%** |
| `Route A′` (`R=5` local) | 1 | 32.40% / 29.04% | 5.69 | 99.66% | 58.34% / 35.49% | 20.83% / 7.13% / 45.53% | 2604.2 KB (308.5 ms) | 47.67% | 6.97% | 87.22% |
| `CoLaR` (`c=4`) | 3 | 30.80% / 27.65 ± 0.43% | 7.16 | 80.71% | 60.94% / 34.64% | 10.65% / 1.57% / 22.50% | 2648.9 KB (336.5 ms) | 47.44% | 6.22% | 90.93% |
| `CoLaR` (`c=5`) | 3 | 28.67% / 25.57 ± 0.24% | 5.80 | 74.01% | 49.71% / 31.31% | 10.75% / 1.04% / 22.06% | 2602.8 KB (303.7 ms) | 46.00% | 5.53% | 83.15% |
| `Route A` (`λ=0.10`) | 1 | 24.20% / 24.41% | 5.66 | 99.89% | 56.85% / 32.25% | 12.63% / 3.79% / 27.06% | 2603.4 KB (308.1 ms) | 40.00% | 5.31% | 81.67% |

*(3-epoch `s0` ablations: `Route A` `λ=0.02/0.50` get `23.43%/23.05%`; `M1 chunk_local R=1` Stage 2 gets **47.16%** [`#L=25.07`, `TF=85.48%`, `FR=49.82%`, `ProbAll=19.86%`, `KV=3224.4 KB`, `191.7 ms`, `SVAMP=61.33%`, `GSM-Hard=10.77%`, `MultiArith=95.56%`] vs. `M1 Flow-AR` `8.87%`.)*

### GSM8K-Aug (`10 Epochs`)

| Method | Seeds | Test E2E | `#L` | Probe `TF / FR` | `StepFull / ProbAll / Valid` | KV (`bs=1` Lat) | SVAMP | GSM-Hard | MultiArith |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `CoT SFT` | 3 | 56.31 ± 0.90% | — | — | — | 2985.4 KB (933.6 ms) | 62.89% | 14.71% | 98.52% |
| **Route B** (`CA 12/4`) | 3 | **42.00 ± 0.77%** | 6.48 | **89.53% / 46.05%** | **31.25% / 17.16% / 69.96%** | **2626.6 KB (311.8 ms)** | 55.89% | **9.65%** | **97.04%** |
| `Token-MTP` (`c=5`) | 3 | 40.66 ± 0.80% | 5.68 | — | — | 3225.2 KB (330.7 ms) | **56.56%** | 9.15% | 93.33% |
| `CoLaR + CA` (`12/4`) | 3 | 39.93 ± 0.31% | 6.32 | 73.48% / 42.06% | 14.02% / 0.15% / 26.89% | 2621.2 KB (307.0 ms) | 54.56% | 8.90% | 94.26% |
| `CoLaR` (`c=4`) | 2 | 34.91 ± 0.91% | 6.80 | 64.07% / 38.70% | 13.69% / 2.12% / 29.53% | 2638.8 KB (332.9 ms) | 52.83% | 8.19% | 94.17% |
| `CoLaR` (`c=5`) | 3 | 33.74 ± 0.50% | 5.75 | 54.37% / 36.31% | 14.23% / 1.44% / 27.92% | 2604.1 KB (337.7 ms) | 51.44% | 7.86% | 86.67% |
| `No-CoT SFT` | 3 | 28.20 ± 0.42% | — | — | — | 2176.2 KB (143.8 ms) | 43.56% | 6.72% | 57.78% |

*(SFT pre-answer KV: `CoT` `2882.5 KB`, `No-CoT` `2040.5 KB`; `CoT` Step Exact `52.86%`. `CoLaR c=4` `s2` and `CODI` 10-epoch runs are ongoing.)*

### Logic Reasoning: ProntoQA (`n=800`) & ProsQA (`n=500`, 15 Epochs, 3 Seeds)

Both test splits pass prompt-only shortcut audits (`ProntoQA`: `max=53.50%`; `ProsQA`: `max=52.00%`).

| Dataset | Method | Test E2E | `#L` | Ceiling | Probe `TF / FR` | `StepFull / ProbAll / Valid` | KV (`bs=1` Lat) |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| ProntoQA | `CoT SFT` | **100.00 ± 0.00%** | — | — | — | — | 9155.8 KB (2708.3 ms) |
| ProntoQA | `No-CoT SFT` | **100.00 ± 0.00%** | — | — | — | — | 6577.0 KB (92.6 ms) |
| ProntoQA | `Token-MTP` (`c=5`) | **100.00 ± 0.00%** | 17.18 | — | — | — | 9525.8 KB (726.0 ms) |
| ProntoQA | `Route A′` (`R=5` local) | **100.00 ± 0.00%** | 16.55 | 100.00% | **99.97%** / 99.72% | 99.72% / 97.33% / 99.97% | 7403.6 KB (623.6 ms) |
| ProntoQA | **Route B** (`CA 12/4`) | **99.92 ± 0.07%** | 14.47 | **100.00%** | **99.89% / 99.82%** | **99.82% / 98.58% / 99.99%** | 7337.2 KB (584.1 ms) |
| ProntoQA | `CoLaR + CA` (`12/4`) | 99.88 ± 0.00% | 14.48 | 73.56% | 78.00% / 76.58% | 76.58% / 15.21% / 95.06% | 7328.4 KB (584.7 ms) |
| ProntoQA | `CoLaR` (`c=5`) | 98.58 ± 0.51% | 16.95 | 100.00% | 99.43% / 88.07% | 88.07% / 12.08% / 90.01% | 7407.6 KB (703.7 ms) |
| ProntoQA | `CODI` (`k=6`) | 50.54 ± 1.00% | 6.00 | — | — / 0.28% | 0.28% / 0.00% / 54.04% | 6929.0 KB (259.9 ms) |
| ProsQA | `No-CoT SFT` | **99.87 ± 0.12%** | — | — | — | — | 10719.0 KB (227.8 ms) |
| ProsQA | `CODI` (`k=6`) | **98.47 ± 1.79%** | 6.00 | — | — / 0.06% | 0.07% / 0.00% / 70.36% | 10920.6 KB (389.6 ms) |
| ProsQA | `Route A′` (`R=5` local) | 97.00 ± 1.11% | 7.35 | 100.00% | 87.89% / 70.51% | 70.23% / 58.87% / 99.60% | 11080.1 KB (608.1 ms) |
| ProsQA | **Route B** (`CA 12/4`) | 96.60 ± 1.06% | 8.09 | **100.00%** | 89.03% / **72.85%** | **72.22% / 63.07% / 99.68%** | 11103.8 KB (614.9 ms) |
| ProsQA | `CoT SFT` | 96.53 ± 0.61% | — | — | — | — | 11880.1 KB (1445.2 ms) |
| ProsQA | `Token-MTP` (`c=5`) | 96.27 ± 1.22% | 8.33 | — | — | — | 12083.3 KB (608.6 ms) |
| ProsQA | `CoLaR + CA` (`12/4`) | 95.60 ± 1.06% | 8.71 | 98.45% | **94.99%** / 69.63% | 69.01% / 2.73% / 92.11% | 11158.8 KB (652.7 ms) |
| ProsQA | `CoLaR` (`c=5`) | 94.27 ± 1.29% | 7.46 | 97.54% | 84.06% / 60.82% | 59.69% / 1.93% / 82.46% | 11103.7 KB (559.7 ms) |

*(SFT Step Exact: `ProntoQA` `100.00%`, `ProsQA` `72.63%`; pre-answer KV: `ProntoQA` `9091.8 / 6481.0 KB`, `ProsQA` `11669.4 / 10472.6 KB`.)*
