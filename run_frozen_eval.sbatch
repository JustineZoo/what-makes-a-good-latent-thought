#!/bin/bash
#SBATCH --job-name=frozen
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH -A allaccess
#SBATCH -p full
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=48G
#SBATCH --time=05:00:00

set -euo pipefail
module load cuda/12.6
source ~/.venvs/dlm/bin/activate
cd "$HOME/what-makes-a-good-latent-thought"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -m scripts.frozen_eval "$@"
