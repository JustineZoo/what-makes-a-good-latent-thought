#!/bin/bash
#SBATCH --job-name=m2_codi_3ep
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH -A allaccess
#SBATCH -p full
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:2g.20gb:1
#SBATCH --mem=32G
#SBATCH --time=18:00:00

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
TARGET_MODS="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"
SEED="${SEED:-0}"
EPOCHS="${EPOCHS:-3}"
MICRO_BS="${MICRO_BS:-8}"
MAX_RUN_MIN="${MAX_RUN_MIN:-300}"
CODI_LR="${CODI_LR:-8e-4}"
NO_GRAD_CKPT="${NO_GRAD_CKPT:-1}"
OUT_DIR="outputs/m2_codi_faithful_k6_${EPOCHS}ep_s${SEED}"

if [ -f "${OUT_DIR}/summary.txt" ]; then
  echo "[CODI 3ep] ${OUT_DIR}/summary.txt already exists; skipping slice cleanly."
  exit 0
fi

EXTRA_ARGS=(--resume --max-run-minutes "$MAX_RUN_MIN")
if [ "$NO_GRAD_CKPT" = "1" ]; then
  EXTRA_ARGS+=(--no-grad-ckpt)
fi

echo "================================================================="
echo " Matched ${EPOCHS}-Epoch CODI Baseline (k=6, seed=${SEED})"
echo " Node: $(hostname) | Out: ${OUT_DIR} | MicroBS=${MICRO_BS} | NoGradCkpt=${NO_GRAD_CKPT} | MaxMin=${MAX_RUN_MIN}"
echo "================================================================="

python -m dlm.train.train_codi \
  --recipe faithful \
  --model-name "$MODEL" \
  --n-latents 6 \
  --kd-weight 20.0 \
  --epochs "$EPOCHS" \
  --batch-size 128 \
  --micro-batch-size "$MICRO_BS" \
  --eval-batch-size 32 \
  --lr "$CODI_LR" \
  --seed "$SEED" \
  --target-modules "$TARGET_MODS" \
  --out-dir "$OUT_DIR" \
  "${EXTRA_ARGS[@]}"
