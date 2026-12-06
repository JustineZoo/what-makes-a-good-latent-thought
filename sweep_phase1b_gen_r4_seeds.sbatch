#!/bin/bash
#SBATCH --job-name=p1b_r4_seeds
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH -A allaccess
#SBATCH -p full
#SBATCH --gres=gpu:1
#SBATCH -c 6
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --array=0-1%2

set -e
module load cuda/12.6
source ~/.venvs/dlm/bin/activate
cd $HOME/what-makes-a-good-latent-thought
mkdir -p logs outputs

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

case $SLURM_ARRAY_TASK_ID in
  0) SEED=1 ;;
  1) SEED=2 ;;
esac

CODEC_CKPT="outputs/phase1b_codec_r4_s${SEED}/codec_final.pt"
OUT="outputs/phase1b_gen_r4_s${SEED}"

if [ ! -f "$CODEC_CKPT" ]; then
  echo "Error: Codec checkpoint $CODEC_CKPT not found!"
  exit 1
fi

echo "================================================================="
echo " Phase 1c Generator R=4 Missing Seed=${SEED}"
echo " Codec: ${CODEC_CKPT} | Node: $(hostname)"
echo "================================================================="

python -m dlm.train.train_llm_generator \
  --codec-ckpt "$CODEC_CKPT" \
  --model-name "/mnt/beegfs/bulk/mirror/jsz45/colar/models/llms/Llama-3.2-1B-Instruct" \
  --epochs 3 \
  --batch-size 256 \
  --micro-batch-size 8 \
  --lr 1e-4 \
  --head-inner-steps 4 \
  --seed "${SEED}" \
  --out-dir "$OUT"

echo "================================================================="
echo " Completed Generator R=4 Seed=${SEED}"
echo "================================================================="
