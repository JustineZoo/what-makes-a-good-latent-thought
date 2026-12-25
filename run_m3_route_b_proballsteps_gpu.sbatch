#!/bin/bash
#SBATCH --job-name=rb_proball_gpu
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH -A allaccess
#SBATCH -p full
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=32G
#SBATCH --time=00:30:00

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

echo "[gpu-eval] NODE=$(hostname) GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"

python -m scripts.analyze_route_b_proballsteps \
  --model-name "$MODEL" \
  --run-dirs \
    outputs/m3_route_b_10ep_s0 \
    outputs/m3_route_b_10ep_s1 \
    outputs/m3_route_b_10ep_s2 \
  --batch-size 32 \
  --device cuda \
  --dtype auto \
  --out-json outputs/m3_route_b_10ep_proballsteps_analysis.json \
  --out-plot outputs/m3_route_b_10ep_step_exact_by_index.png
