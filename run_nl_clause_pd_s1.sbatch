#!/bin/bash
#SBATCH --job-name=nl_clause_pd_s1
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH -A allaccess
#SBATCH -p full
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:v100:1
#SBATCH --mem=32G
#SBATCH --time=12:00:00

set -e
module load cuda/12.6
source ~/.venvs/dlm/bin/activate
cd $HOME/what-makes-a-good-latent-thought
mkdir -p logs outputs

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

MODEL="/mnt/beegfs/bulk/mirror/jsz45/colar/models/llms/Llama-3.2-1B-Instruct"

echo "================================================================="
echo " Track A Stage 1: Clause-Delimited PeakDual R={6,20} K=6 (GSM8K-NL)"
echo " Node: $(hostname) | GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"
echo "================================================================="

python -m dlm.train.train_peak_dual_codec \
  --model-name "$MODEL" \
  --dataset gsm8k_nl \
  --surprisal-cache-dir outputs/surprisal_cache_tail \
  --r-min 2 \
  --r-commit-max 6 \
  --r-setup-max 20 \
  --k-pool-queries 6 \
  --clause-delimited \
  --clause-min-comma 12 \
  --target-val-latents 8.55 \
  --max-cot-len 512 \
  --d-z 256 \
  --lora-r 128 \
  --lora-alpha 32 \
  --epochs 3 \
  --batch-size 256 \
  --micro-batch-size 8 \
  --lr 1e-4 \
  --gate-threshold 0.95 \
  --resume \
  --max-run-minutes 300 \
  --seed 0 \
  --out-dir outputs/nl_clause_pd_s1_s0
