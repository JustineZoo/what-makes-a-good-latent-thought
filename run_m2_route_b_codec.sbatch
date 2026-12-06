#!/bin/bash
#SBATCH --job-name=m2_route_b_c1
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH -A allaccess
#SBATCH -p full
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:2g.20gb:1
#SBATCH --mem=32G
#SBATCH --time=24:00:00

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
CODEC_OUT="outputs/m2_compute_aware_b12_4_s0"

echo "================================================================="
echo " M2 Route B Stage 1: Compute-Aware Codec (c_expr=12, c_res=4)"
echo " Node: $(hostname) | GPU: A100-2g.20gb BF16 | Out: ${CODEC_OUT}"
echo "================================================================="

python -m dlm.train.train_llm_codec \
  --model-name "$MODEL" \
  --R 5 \
  --chunk-strategy compute_aware \
  --c-expr 12 \
  --c-res 4 \
  --d-z 256 \
  --epochs 3 \
  --batch-size 256 \
  --micro-batch-size 4 \
  --lr 1e-4 \
  --gate-threshold 0.95 \
  --seed 0 \
  --out-dir "$CODEC_OUT"

echo "================================================================="
echo " Completed M2 Route B Stage 1 (compute_aware b12_4, s0)"
echo "================================================================="
