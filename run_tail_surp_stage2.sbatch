#!/bin/bash
#SBATCH --job-name=tail_surp_s2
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
CODEC_DIR="${CODEC_DIR:?Must set CODEC_DIR}"
GEN_OUT="${GEN_OUT:?Must set GEN_OUT}"
CACHE_DIR="${CACHE_DIR:-outputs/surprisal_cache_tail}"
MAX_LAT="${MAX_LAT:-64}"
SEED="${SEED:-0}"
MICRO_BS="${MICRO_BS:-4}"
TARGET_MODS="${TARGET_MODS:-q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj}"

CODEC_CKPT="${CODEC_DIR}/codec_final.pt"
CODEC_METRICS="${CODEC_DIR}/codec_metrics.json"

if [ ! -f "$CODEC_CKPT" ]; then
  echo "Error: Codec checkpoint $CODEC_CKPT not found!"
  exit 1
fi

python - <<PY
import json, sys
m = json.load(open("$CODEC_METRICS"))
dev_step = m["dev_ceiling"]["step_exact_accuracy"]
test_step = m["test_ceiling"]["step_exact_accuracy"]
print(f"[gate] gate_passed={m.get('gate_passed')} dev_step={dev_step*100:.2f}% test_step={test_step*100:.2f}%")
if not m.get("gate_passed", False) or dev_step < 0.95:
    print("Error: Stage-1 reconstruction gate (<95.0%) failed! Aborting Stage 2.")
    sys.exit(1)
PY

echo "================================================================="
echo " Tail-Surprisal Stage 2 Generator: ds=${DATASET} | Codec=${CODEC_DIR}"
echo " Node: $(hostname) | GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"
echo " MAX_LAT=${MAX_LAT} | MICRO_BS=${MICRO_BS} | SEED=${SEED} | Out=${GEN_OUT}"
echo "================================================================="

python -m dlm.train.train_colar_codec_gen \
  --codec-ckpt "$CODEC_CKPT" \
  --model-name "$MODEL" \
  --dataset "$DATASET" \
  --surprisal-cache-dir "$CACHE_DIR" \
  --target-modules "$TARGET_MODS" \
  --epochs 3 \
  --batch-size 256 \
  --micro-batch-size "$MICRO_BS" \
  --eval-batch-size 32 \
  --max-n-latent-forward "$MAX_LAT" \
  --lr 1e-4 \
  --seed "$SEED" \
  --resume \
  --run-bs1-eff \
  --out-dir "$GEN_OUT"

echo "================================================================="
echo " Completed Tail-Surprisal Stage 2: ${GEN_OUT}"
echo "================================================================="
