#!/bin/bash
#SBATCH --job-name=m2_stage2
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH -A allaccess
#SBATCH -p full
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:3g.40gb:1
#SBATCH --mem=32G
#SBATCH --time=20:00:00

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
CODEC_DIR="${CODEC_DIR:?Must set CODEC_DIR}"
GEN_OUT="${GEN_OUT:?Must set GEN_OUT}"
MAX_LAT="${MAX_LAT:-64}"
SEED="${SEED:-0}"
TARGET_MODS="${TARGET_MODS:-q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj}"

CODEC_CKPT="${CODEC_DIR}/codec_final.pt"
CODEC_METRICS="${CODEC_DIR}/codec_metrics.json"

if [ ! -f "$CODEC_CKPT" ]; then
  echo "Error: Codec checkpoint $CODEC_CKPT not found!"
  exit 1
fi

python -c "
import json, sys
m = json.load(open('$CODEC_METRICS'))
print('Codec gate_passed =', m.get('gate_passed'), 'dev_step =', m['dev_ceiling']['step_exact_accuracy'])
if m.get('gate_passed') is not True:
    print('Error: Codec reconstruction gate (<0.95) failed! Aborting Stage 2.')
    sys.exit(1)
"

echo "================================================================="
echo " M2 Stage 2 CoLaR Generator | Codec: ${CODEC_DIR}"
echo " Node: $(hostname) | MAX_LAT=${MAX_LAT} | SEED=${SEED} | Out: ${GEN_OUT}"
echo "================================================================="

python -m dlm.train.train_colar_codec_gen \
  --codec-ckpt "$CODEC_CKPT" \
  --model-name "$MODEL" \
  --target-modules "$TARGET_MODS" \
  --epochs 3 \
  --batch-size 256 \
  --micro-batch-size 4 \
  --eval-batch-size 32 \
  --max-n-latent-forward "$MAX_LAT" \
  --lr 1e-4 \
  --seed "$SEED" \
  --out-dir "$GEN_OUT"

echo "================================================================="
echo " Completed M2 Stage 2: ${GEN_OUT}"
echo "================================================================="
