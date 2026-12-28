#!/bin/bash
#SBATCH --job-name=r5_gsub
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
#SBATCH --time=04:00:00

set -euo pipefail
module load cuda/12.6
source ~/.venvs/dlm/bin/activate
cd "$HOME/what-makes-a-good-latent-thought"
mkdir -p logs outputs/rank5_grad_subspace_20261227

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

MODELS="${MODELS:?Must set MODELS (space-separated model keys)}"
BATCH_SIZE="${BATCH_SIZE:-16}"
python3 -m scripts.rank5_grad_subspace \
  --models $MODELS \
  --loss-types gold pred \
  --batch-size "$BATCH_SIZE" \
  --out-dir outputs/rank5_grad_subspace_20261227
