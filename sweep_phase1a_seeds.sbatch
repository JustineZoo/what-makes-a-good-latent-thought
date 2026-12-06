#!/bin/bash
#SBATCH --job-name=p1a_seeds
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH -A general
#SBATCH -p regular
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH --time=10:00:00
#SBATCH --array=0-3%4

set -e
module load cuda/12.6
source ~/.bashrc
source ~/.venvs/dlm/bin/activate
cd $HOME/what-makes-a-good-latent-thought
mkdir -p logs outputs

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

case $SLURM_ARRAY_TASK_ID in
  0) MODE="cot"; SEED=1; MAX_LEN=256; OUT="outputs/phase1a_cot_s1" ;;
  1) MODE="cot"; SEED=2; MAX_LEN=256; OUT="outputs/phase1a_cot_s2" ;;
  2) MODE="no_cot"; SEED=1; MAX_LEN=160; OUT="outputs/phase1a_nocot_s1" ;;
  3) MODE="no_cot"; SEED=2; MAX_LEN=160; OUT="outputs/phase1a_nocot_s2" ;;
esac

echo "================================================================="
echo " Phase 1a/2c Baseline Seed Parity: mode=${MODE} seed=${SEED}"
echo " Node: $(hostname) | Out: ${OUT}"
echo "================================================================="

python -m dlm.train.train_llm_baseline \
  --model-name meta-llama/Llama-3.2-1B-Instruct \
  --mode "${MODE}" \
  --epochs 3 \
  --batch-size 256 \
  --micro-batch-size 4 \
  --eval-batch-size 32 \
  --max-len "${MAX_LEN}" \
  --lr 1e-4 \
  --seed "${SEED}" \
  --out-dir "${OUT}"
