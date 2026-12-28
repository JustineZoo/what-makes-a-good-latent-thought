#!/bin/bash
#SBATCH --job-name=r2d_pq
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH -A allaccess
#SBATCH -p full
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:v100:1
#SBATCH --mem=32G
#SBATCH --time=03:00:00

set -euo pipefail
module load cuda/12.6
source ~/.venvs/dlm/bin/activate
cd "$HOME/what-makes-a-good-latent-thought"
mkdir -p logs outputs/rank2_prontoqa_codi_diag_20261227

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

MODEL="/mnt/beegfs/bulk/mirror/jsz45/colar/models/llms/Llama-3.2-1B-Instruct"
TARGET_MODS="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"
TAG="${TAG:?Must set TAG}"
KD_WEIGHT="${KD_WEIGHT:?Must set KD_WEIGHT}"
LR="${LR:?Must set LR}"
EPOCHS="${EPOCHS:-5}"
SEED="${SEED:-0}"
MICRO_BS="${MICRO_BS:-4}"
OUT_DIR="outputs/rank2_prontoqa_codi_diag_20261227/${TAG}"

python3 -m dlm.train.train_codi \
  --recipe faithful \
  --dataset prontoqa \
  --model-name "$MODEL" \
  --n-latents 6 \
  --kd-weight "$KD_WEIGHT" \
  --epochs "$EPOCHS" \
  --batch-size 128 \
  --micro-batch-size "$MICRO_BS" \
  --eval-batch-size 16 \
  --lr "$LR" \
  --seed "$SEED" \
  --log-every 10 \
  --target-modules "$TARGET_MODS" \
  --out-dir "$OUT_DIR"
