#!/bin/bash
#SBATCH --job-name=surp_precomp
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
#SBATCH --time=02:00:00

set -e
module load cuda/12.6
source ~/.venvs/dlm/bin/activate
cd $HOME/what-makes-a-good-latent-thought
mkdir -p logs outputs/surprisal_cache

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

MODEL="/mnt/beegfs/bulk/mirror/jsz45/colar/models/llms/Llama-3.2-1B-Instruct"

echo "[surp_precomp] NODE=$(hostname) GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"

python -m scripts.precompute_surprisal_cache \
  --model-name "$MODEL" \
  --cache-dir outputs/surprisal_cache \
  --batch-size 32 \
  --r-min 2 \
  --r-max 8 \
  --target-val-latents 6.312 \
  --datasets gsm8k gsm8k_nl
