#!/bin/bash
#SBATCH --job-name=m1_cq_codec
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH -A allaccess
#SBATCH -p full
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:v100:1
#SBATCH --mem=32G
#SBATCH --time=30:00:00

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
CODEC_OUT="outputs/causal_q_codec_r1_s0"

echo "================================================================="
echo " M1 Optional Stage 1: Causal+Question Codec at R=1 (No Future)"
echo " Node: $(hostname) | GPU: V100 FP16 | Out: ${CODEC_OUT}"
echo "================================================================="

python -m dlm.train.train_llm_codec \
  --model-name "$MODEL" \
  --R 1 \
  --causal-with-question \
  --d-z 256 \
  --epochs 3 \
  --batch-size 256 \
  --micro-batch-size 4 \
  --lr 1e-4 \
  --gate-threshold 0.95 \
  --seed 0 \
  --out-dir "$CODEC_OUT"

echo "================================================================="
echo " Completed M1 Causal+Question R=1 Codec"
echo "================================================================="
