#!/bin/bash
#SBATCH --job-name=surp_stage1
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH -A allaccess
#SBATCH -p full
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:v100:1
#SBATCH --mem=32G
#SBATCH --time=36:00:00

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
DATASET="${DATASET:-gsm8k}"
STRATEGY="${STRATEGY:?Must set STRATEGY (step_aligned_surprisal or unaligned_surprisal)}"
CODEC_OUT="${CODEC_OUT:?Must set CODEC_OUT}"
SEED="${SEED:-0}"
R_MIN="${R_MIN:-2}"
R_MAX="${R_MAX:-8}"
K_POOL="${K_POOL:-4}"
MAX_COT_LEN="${MAX_COT_LEN:-160}"
MICRO_BS="${MICRO_BS:-8}"
TAU="${TAU:-0.0}"

if [ "$DATASET" = "gsm8k_nl" ] && [ "$TAU" = "0.0" ]; then
  TAU=$(python -c "import json; print(json.load(open('outputs/surprisal_cache/calibration_summary.json'))['gsm8k']['step_aligned_surprisal']['tau'])")
fi

echo "================================================================="
echo " Surprisal Stage-1 Codec: ds=${DATASET} strat=${STRATEGY} tau=${TAU}"
echo " Node: $(hostname) | GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"
echo " r=[${R_MIN},${R_MAX}] K=${K_POOL} max_cot=${MAX_COT_LEN} micro=${MICRO_BS} Out=${CODEC_OUT}"
echo "================================================================="

python -m dlm.train.train_llm_codec \
  --model-name "$MODEL" \
  --dataset "$DATASET" \
  --R 5 \
  --chunk-strategy "$STRATEGY" \
  --use-eoc-codec \
  --k-pool-queries "$K_POOL" \
  --r-min "$R_MIN" \
  --r-max "$R_MAX" \
  --surprisal-tau "$TAU" \
  --surprisal-cache-dir outputs/surprisal_cache \
  --max-q-len 512 \
  --max-cot-len "$MAX_COT_LEN" \
  --d-z 256 \
  --lora-r 128 \
  --lora-alpha 32 \
  --epochs 3 \
  --batch-size 256 \
  --micro-batch-size "$MICRO_BS" \
  --lr 1e-4 \
  --gate-threshold 0.95 \
  --seed "$SEED" \
  --out-dir "$CODEC_OUT"

echo "================================================================="
echo " Completed Surprisal Stage 1: ${CODEC_OUT}"
echo "================================================================="
