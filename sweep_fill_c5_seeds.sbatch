#!/bin/bash
#SBATCH --job-name=fill_c5
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH -A allaccess
#SBATCH -p full
#SBATCH --gres=gpu:1
#SBATCH -c 6
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --array=0-5%6

set -e
module load cuda/12.6
source ~/.venvs/dlm/bin/activate
cd $HOME/what-makes-a-good-latent-thought
mkdir -p logs outputs

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

case $SLURM_ARRAY_TASK_ID in
  0) SYSTEM="colar";           SEED=1 ;;
  1) SYSTEM="colar";           SEED=2 ;;
  2) SYSTEM="colar_c2";        SEED=1 ;;
  3) SYSTEM="colar_c2";        SEED=2 ;;
  4) SYSTEM="colar_c1_c2_c3a"; SEED=1 ;;
  5) SYSTEM="colar_c1_c2_c3a"; SEED=2 ;;
esac

C=5
CP=6
OUT="outputs/full_p2a_${SYSTEM}_c${C}_cp${CP}_s${SEED}"

echo "================================================================="
echo " Completing 3-Seed Coverage (c=5): ${SYSTEM} | seed=${SEED}"
echo " Node: $(hostname) | Target: ${OUT}"
echo "================================================================="

python -m dlm.train.train_phase2_colar \
  --system "${SYSTEM}" \
  --model-name "/mnt/beegfs/bulk/mirror/jsz45/colar/models/llms/Llama-3.2-1B-Instruct" \
  --c "${C}" \
  --c-prime "${CP}" \
  --K 4 \
  --refine-steps 4 \
  --epochs 3 \
  --batch-size 256 \
  --micro-batch-size 4 \
  --eval-batch-size 32 \
  --lr 1e-4 \
  --seed "${SEED}" \
  --out-dir "${OUT}"

echo "================================================================="
echo " Completed 3-Seed Fill: ${SYSTEM} c=${C} seed=${SEED}"
echo "================================================================="
