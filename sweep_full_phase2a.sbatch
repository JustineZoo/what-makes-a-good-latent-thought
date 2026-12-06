#!/bin/bash
#SBATCH --job-name=full_p2a
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH -A allaccess
#SBATCH -p full
#SBATCH --gres=gpu:1
#SBATCH -c 6
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --array=0-17%10

set -e
module load cuda/12.6
source ~/.venvs/dlm/bin/activate
cd $HOME/what-makes-a-good-latent-thought
mkdir -p logs outputs

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

case $SLURM_ARRAY_TASK_ID in
  0)  SYSTEM="colar_c1_c3a";    C=5; CP=6; SEED=0 ;;
  1)  SYSTEM="colar_c1_c3a";    C=5; CP=6; SEED=1 ;;
  2)  SYSTEM="colar_c1_c3a";    C=5; CP=6; SEED=2 ;;
  3)  SYSTEM="colar_c1_c2_c3a"; C=5; CP=6; SEED=0 ;;
  4)  SYSTEM="colar_c1";        C=5; CP=6; SEED=0 ;;
  5)  SYSTEM="colar_c1";        C=5; CP=6; SEED=1 ;;
  6)  SYSTEM="colar_c1";        C=5; CP=6; SEED=2 ;;
  7)  SYSTEM="colar_c1_c2";     C=5; CP=6; SEED=0 ;;
  8)  SYSTEM="colar_c1_c2";     C=5; CP=6; SEED=1 ;;
  9)  SYSTEM="colar_c1_c2";     C=5; CP=6; SEED=2 ;;
  10) SYSTEM="colar_c2";        C=5; CP=6; SEED=0 ;;
  11) SYSTEM="colar";           C=5; CP=6; SEED=0 ;;
  12) SYSTEM="colar";           C=2; CP=2; SEED=0 ;;
  13) SYSTEM="colar_c1";        C=2; CP=2; SEED=0 ;;
  14) SYSTEM="colar_c1_c2";     C=2; CP=2; SEED=0 ;;
  15) SYSTEM="colar";           C=3; CP=3; SEED=0 ;;
  16) SYSTEM="colar_c1";        C=3; CP=3; SEED=0 ;;
  17) SYSTEM="colar_c1_c2";     C=3; CP=3; SEED=0 ;;
esac

OUT="outputs/full_p2a_${SYSTEM}_c${C}_cp${CP}_s${SEED}"

echo "================================================================="
echo " Full Section 2a CoLaR: ${SYSTEM} | c=${C} c'=${CP} K=4 T=4 | seed=${SEED}"
echo " Node: $(hostname) | Target: ${OUT}"
echo "================================================================="

python -m dlm.train.train_phase2_colar \
  --system "${SYSTEM}" \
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
echo " Completed Full Section 2a: ${SYSTEM} c=${C} seed=${SEED}"
echo "================================================================="
