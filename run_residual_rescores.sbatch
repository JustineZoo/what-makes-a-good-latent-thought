#!/bin/bash
#SBATCH --job-name=residual_rescores
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH -A allaccess
#SBATCH -p full
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
# Override via: sbatch --gres=gpu:3g.40gb:1 for MIG
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=32G
#SBATCH --time=02:00:00

set -euo pipefail

module load cuda/12.6
source ~/.venvs/dlm/bin/activate
cd "$HOME/what-makes-a-good-latent-thought"
mkdir -p logs outputs/audit_rescores_20261225

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-/mnt/beegfs/bulk/mirror/jsz45/cache/huggingface}"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

MODEL="/mnt/beegfs/bulk/mirror/jsz45/colar/models/llms/Llama-3.2-1B-Instruct"

GPU_INFO="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -n 1)"
TRES_INFO="${SLURM_TRES_PER_TASK:-${SLURM_JOB_TRES:-unknown}}"
ALLOC_DEV="${CUDA_VISIBLE_DEVICES:-unset}"
if [[ "$TRES_INFO" == *"3g.40gb"* || "$TRES_INFO" == *"2g.20gb"* || "$TRES_INFO" == *"1g.10gb"* || "$ALLOC_DEV" == MIG-* ]]; then
  DEV_TAG="MIG BF16 (${TRES_INFO})"
elif [[ "$GPU_INFO" == *"A100"* ]]; then
  DEV_TAG="A100 BF16 (${TRES_INFO})"
else
  DEV_TAG="${GPU_INFO} (${TRES_INFO})"
fi
echo "================================================================="
echo " Residual Rescores & ProntoQA-NL v2 Sample Proofs (${DEV_TAG})"
echo " Host: $(hostname) | GPU: ${GPU_INFO} | CUDA_VISIBLE_DEVICES=${ALLOC_DEV}"
echo " Out:  outputs/audit_rescores_20261225/"
echo "================================================================="

python -m scripts.run_residual_rescores \
  --model-name "$MODEL" \
  --out-dir outputs/audit_rescores_20261225 \
  --batch-size 32 \
  --prontoqa-run-dir outputs/m3_prontoqa_v2_rb_gen_15ep_s0 \
  --prontoqa-test data/prontoqa/prontoqa_test.json \
  --n-proofs 5 \
  --max-run-minutes 108 \
  --require-a100-bf16
