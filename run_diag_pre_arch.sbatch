#!/bin/bash
#SBATCH --job-name=diag_pre_arch
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH -A allaccess
#SBATCH -p regular,full
#SBATCH --qos=high
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=32G
#SBATCH --time=00:25:00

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

echo "[diag-pre-arch] NODE=$(hostname) GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"

python -m scripts.diag_pre_architecture_suite \
  --model-name "$MODEL" \
  --batch-size 32 \
  --device cuda \
  --dtype auto \
  --out-json outputs/pre_arch_diagnostics.json \
  --out-txt outputs/pre_arch_diagnostics.txt
