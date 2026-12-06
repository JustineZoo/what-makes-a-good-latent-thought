#!/bin/bash
#SBATCH --job-name=m2_route_a_c1
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH -A allaccess
#SBATCH -p full
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:v100:1
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --array=0-2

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
LAMBDAS=("0.02" "0.1" "0.5")
LAM=${LAMBDAS[$SLURM_ARRAY_TASK_ID]}
CODEC_OUT="outputs/m2_res_colar_r5_lam${LAM}_s0"

echo "================================================================="
echo " M2 Route A Stage 1: CoLaR + Residual (R=5, lambda=${LAM}, s0)"
echo " Node: $(hostname) | GPU: V100 FP16 | Out: ${CODEC_OUT}"
echo "================================================================="

python -m dlm.train.train_llm_codec \
  --model-name "$MODEL" \
  --R 5 \
  --residual-colar \
  --lambda-res "$LAM" \
  --chunk-strategy fixed \
  --epochs 3 \
  --batch-size 256 \
  --micro-batch-size 4 \
  --lr 1e-4 \
  --gate-threshold 0.95 \
  --seed 0 \
  --out-dir "$CODEC_OUT"

echo "================================================================="
echo " Completed M2 Route A Stage 1 (lambda=${LAM}, s0)"
echo "================================================================="
