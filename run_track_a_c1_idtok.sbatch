#!/bin/bash
#SBATCH --job-name=ta_c1_idtok
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH -A allaccess
#SBATCH -p full
#SBATCH --gres=gpu:v100:1
#SBATCH -c 6
#SBATCH --mem=32G
#SBATCH --time=14:00:00
#SBATCH --array=0-9%10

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
EXTRA=""

case $SLURM_ARRAY_TASK_ID in
  0) SYSTEM="colar";    C=2; CP=2; SEED=0; EXTRA="--identical-tokens"; OUT="outputs/ta_idtok_colar_c2_s0" ;;
  1) SYSTEM="colar";    C=2; CP=2; SEED=1; EXTRA="--identical-tokens"; OUT="outputs/ta_idtok_colar_c2_s1" ;;
  2) SYSTEM="colar";    C=2; CP=2; SEED=2; EXTRA="--identical-tokens"; OUT="outputs/ta_idtok_colar_c2_s2" ;;
  3) SYSTEM="colar_c1"; C=2; CP=2; SEED=1; OUT="outputs/full_p2a_colar_c1_c2_cp2_s1" ;;
  4) SYSTEM="colar_c1"; C=2; CP=2; SEED=2; OUT="outputs/full_p2a_colar_c1_c2_cp2_s2" ;;
  5) SYSTEM="colar";    C=3; CP=3; SEED=0; EXTRA="--identical-tokens"; OUT="outputs/ta_idtok_colar_c3_s0" ;;
  6) SYSTEM="colar";    C=3; CP=3; SEED=1; EXTRA="--identical-tokens"; OUT="outputs/ta_idtok_colar_c3_s1" ;;
  7) SYSTEM="colar";    C=3; CP=3; SEED=2; EXTRA="--identical-tokens"; OUT="outputs/ta_idtok_colar_c3_s2" ;;
  8) SYSTEM="colar_c1"; C=3; CP=3; SEED=1; OUT="outputs/full_p2a_colar_c1_c3_cp3_s1" ;;
  9) SYSTEM="colar_c1"; C=3; CP=3; SEED=2; OUT="outputs/full_p2a_colar_c1_c3_cp3_s2" ;;
esac

echo "================================================================="
echo " Track A C1 Identical-Tokens Check: ${SYSTEM} c=${C} c'=${CP} seed=${SEED}"
echo " Node: $(hostname) | Extra: ${EXTRA:-none} | Out: ${OUT}"
echo "================================================================="

python -m dlm.train.train_phase2_colar \
  --system "${SYSTEM}" \
  --model-name "$MODEL" \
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
  $EXTRA \
  --out-dir "${OUT}"

echo "================================================================="
echo " Completed Track A C1 Identical-Tokens Check: ${SYSTEM} c=${C} seed=${SEED}"
echo "================================================================="
