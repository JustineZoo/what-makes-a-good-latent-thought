#!/bin/bash
#SBATCH --job-name=ca_pareto_s1
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH -A allaccess
#SBATCH -p full
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:2g.20gb:1
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --array=0-2%2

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

case "${SLURM_ARRAY_TASK_ID}" in
  0) TAG="b8_8";  C_EXPR=8;  C_RES=8 ;;
  1) TAG="b8_3";  C_EXPR=8;  C_RES=3 ;;
  2) TAG="b16_5"; C_EXPR=16; C_RES=5 ;;
  *) echo "Unknown SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}" >&2; exit 1 ;;
esac

CODEC_OUT="outputs/ca_codec_${TAG}_s0"

if [ -f "${CODEC_OUT}/codec_final.pt" ] && [ -f "${CODEC_OUT}/codec_metrics.json" ]; then
  if python -c "import json, sys; m=json.load(open('${CODEC_OUT}/codec_metrics.json')); sys.exit(0 if m.get('gate_passed', False) else 1)"; then
    echo "[skip] ${CODEC_OUT} already passed >=95% gate."
    exit 0
  fi
fi

echo "================================================================="
echo " Rank 4 Stage 1: compute_aware(${C_EXPR},${C_RES}) | seed=0"
echo " Node: $(hostname) | GPU: A100-2g.20gb BF16 | Out: ${CODEC_OUT}"
echo "================================================================="

python -m dlm.train.train_llm_codec \
  --model-name "$MODEL" \
  --R 5 \
  --chunk-strategy compute_aware \
  --c-expr "$C_EXPR" \
  --c-res "$C_RES" \
  --d-z 256 \
  --epochs 3 \
  --batch-size 256 \
  --micro-batch-size 4 \
  --lr 1e-4 \
  --gate-threshold 0.95 \
  --max-q-len 512 \
  --max-cot-len 160 \
  --seed 0 \
  --out-dir "$CODEC_OUT"

echo "================================================================="
echo " Completed Rank 4 Stage 1: ${CODEC_OUT}"
echo "================================================================="
