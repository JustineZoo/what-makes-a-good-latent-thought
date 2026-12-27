#!/bin/bash
#SBATCH --job-name=v100_rescores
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
#SBATCH --time=01:00:00

set -euo pipefail
module load cuda/12.6
source ~/.venvs/dlm/bin/activate
cd "$HOME/what-makes-a-good-latent-thought"
mkdir -p logs outputs/audit_rescores_v100_20261227

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-/mnt/beegfs/bulk/mirror/jsz45/cache/huggingface}"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

MODEL="/mnt/beegfs/bulk/mirror/jsz45/colar/models/llms/Llama-3.2-1B-Instruct"
GPU_INFO=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -n 1)
echo "=== v100_rescores (JobID=${SLURM_JOB_ID}) | Node=${SLURMD_NODENAME} | Requested=V100 | Dtype=FP16 ==="
echo "GPU=${GPU_INFO} | OUT=outputs/audit_rescores_v100_20261227/"

python -m scripts.rescore_v100_pending \
  --model-name "$MODEL" \
  --out-dir outputs/audit_rescores_v100_20261227 \
  --batch-size 32

echo "=== v100_rescores DONE ==="
