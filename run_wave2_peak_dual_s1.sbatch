#!/bin/bash
#SBATCH --job-name=pd_s1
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
#SBATCH --time=1-12:00:00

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
DATASET="${DATASET:-gsm8k}"
CODEC_OUT="${CODEC_OUT:?Must set CODEC_OUT}"
CACHE_DIR="${CACHE_DIR:-outputs/surprisal_cache_tail}"
R_SETUP_MAX="${R_SETUP_MAX:-0}"
TARGET_VAL_L="${TARGET_VAL_L:-0.0}"
MICRO_BS="${MICRO_BS:-8}"
SEED="${SEED:-0}"

echo "================================================================="
echo " Track 3 Stage 1 (PeakDual Codec): ds=${DATASET} Out=${CODEC_OUT}"
echo " Node: $(hostname) | GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"
echo "================================================================="

python -m dlm.train.train_peak_dual_codec \
  --model-name "$MODEL" \
  --dataset "$DATASET" \
  --surprisal-cache-dir "$CACHE_DIR" \
  --r-min 2 \
  --r-commit-max 4 \
  --r-setup-max "$R_SETUP_MAX" \
  --target-val-latents "$TARGET_VAL_L" \
  --k-pool-queries 4 \
  --d-z 256 \
  --lora-r 128 \
  --lora-alpha 32 \
  --epochs 3 \
  --batch-size 256 \
  --micro-batch-size "$MICRO_BS" \
  --lr 1e-4 \
  --gate-threshold 0.95 \
  --seed "$SEED" \
  --out-dir "$CODEC_OUT"
