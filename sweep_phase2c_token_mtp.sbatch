#!/bin/bash
#SBATCH --job-name=p2c_mtp
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH -A allaccess
#SBATCH -p full
#SBATCH --gres=gpu:1
#SBATCH -c 6
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --array=0-4%5

set -e
module load cuda/12.6
source ~/.venvs/dlm/bin/activate
cd $HOME/what-makes-a-good-latent-thought
mkdir -p logs outputs

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

case $SLURM_ARRAY_TASK_ID in
  0) C=5; SEED=0 ;;
  1) C=5; SEED=1 ;;
  2) C=5; SEED=2 ;;
  3) C=2; SEED=0 ;;
  4) C=3; SEED=0 ;;
esac

OUT="outputs/p2c_token_mtp_c${C}_s${SEED}"

echo "================================================================="
echo " Phase 2c Discrete Token-MTP: c=${C} | seed=${SEED}"
echo " Node: $(hostname) | Target: ${OUT}"
echo "================================================================="

python -m dlm.train.train_phase2_token_mtp \
  --model-name "/mnt/beegfs/bulk/mirror/jsz45/colar/models/llms/Llama-3.2-1B-Instruct" \
  --c "${C}" \
  --mtp-hidden 1024 \
  --epochs 3 \
  --batch-size 256 \
  --micro-batch-size 4 \
  --eval-batch-size 32 \
  --lr 1e-4 \
  --seed "${SEED}" \
  --out-dir "${OUT}"

echo "================================================================="
echo " Completed Phase 2c Token-MTP: c=${C} seed=${SEED}"
echo "================================================================="
