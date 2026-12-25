#!/bin/bash
#SBATCH --job-name=causal_smoke
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH -A allaccess
#SBATCH -p full
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=48G
#SBATCH --time=01:30:00

set -euo pipefail

module load cuda/12.6
source ~/.venvs/dlm/bin/activate
cd "$HOME/what-makes-a-good-latent-thought"
mkdir -p logs outputs/causal_audit

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

MODEL="/mnt/beegfs/bulk/mirror/jsz45/colar/models/llms/Llama-3.2-1B-Instruct"
OUT_DIR="outputs/causal_audit"

echo "================================================================="
echo " Causal Audit Step 3: Full Baseline Cache + Reconciliation + Smoke"
echo " JobID=${SLURM_JOB_ID:-local} | Node=$(hostname)"
echo " GPU=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -n 1)"
echo "================================================================="

for m in gsm8k_route_b gsm8k_cot gsm8k_codi gsm8k_colar_ca gsm8k_colar_c5; do
  echo ">>> [$(date -u +%Y-%m-%dT%H:%M:%SZ)] cache + smoke: $m"
  python -m scripts.causal_latent_eval --mode cache --model "$m" --model-name "$MODEL" --out-dir "$OUT_DIR" --require-bf16
  python -m scripts.causal_latent_eval --mode smoke --model "$m" --model-name "$MODEL" --out-dir "$OUT_DIR" --n 16 --require-bf16
done

for m in prosqa_route_b prosqa_codi prosqa_colar_ca; do
  echo ">>> [$(date -u +%Y-%m-%dT%H:%M:%SZ)] cache + smoke: $m"
  python -m scripts.causal_latent_eval --mode cache --model "$m" --model-name "$MODEL" --out-dir "$OUT_DIR" --skip-val-means --require-bf16
  python -m scripts.causal_latent_eval --mode smoke --model "$m" --model-name "$MODEL" --out-dir "$OUT_DIR" --n 16 --require-bf16
done

echo "=== STEP 3 SMOKE & RECONCILIATION PASSED ==="
