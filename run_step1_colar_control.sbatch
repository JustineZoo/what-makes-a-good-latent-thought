#!/bin/bash
#SBATCH --job-name=m2_colar_ctrl
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH -A allaccess
#SBATCH -p full
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:v100:1
#SBATCH --mem=32G
#SBATCH --time=16:00:00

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
MODE="${MODE:?Must set MODE: c4 | ca_meanpool}"
SEED="${SEED:-0}"
EPOCHS="${EPOCHS:-3}"
MICRO_BS="${MICRO_BS:-4}"
NO_GRAD_CKPT="${NO_GRAD_CKPT:-0}"
RUN_PROBE="${RUN_PROBE:-1}"

EXTRA_ARGS=(--resume)
if [ "$NO_GRAD_CKPT" = "1" ]; then
  EXTRA_ARGS+=(--no-grad-ckpt)
fi

case "$MODE" in
  c4)
    OUT_DIR="outputs/m2_colar_7mod_c4_s${SEED}"
    SYS="colar"
    CH_ARGS=(--c 4 --c-prime 6)
    ;;
  ca_meanpool)
    OUT_DIR="outputs/m2_colar_ca_b12_4_s${SEED}"
    SYS="colar_compute_aware"
    CH_ARGS=(--c 5 --chunk-strategy compute_aware --c-expr 12 --c-res 4 --max-cot-len 160)
    ;;
  *)
    echo "Unknown MODE=$MODE (expected c4 or ca_meanpool)" >&2
    exit 1
    ;;
esac

echo "================================================================="
echo " Step 1 Confirmation: MODE=${MODE} (seed=${SEED}, epochs=${EPOCHS})"
echo " Node: $(hostname) | Out: ${OUT_DIR} | MicroBS=${MICRO_BS} | NoGradCkpt=${NO_GRAD_CKPT}"
echo "================================================================="

python -m dlm.train.train_phase2_colar \
  --system "$SYS" \
  --model-name "$MODEL" \
  "${CH_ARGS[@]}" \
  --epochs "$EPOCHS" \
  --batch-size 256 \
  --micro-batch-size "$MICRO_BS" \
  --eval-batch-size 32 \
  --lr 1e-4 \
  --seed "$SEED" \
  --target-modules "$TARGET_MODS" \
  --out-dir "$OUT_DIR" \
  "${EXTRA_ARGS[@]}"

if [ "$RUN_PROBE" = "1" ] && [ -f "${OUT_DIR}/colar_final.pt" ]; then
  echo "--- Running Unified Probe + FullStepDecod/ValidStep on ${OUT_DIR} ---"
  python -m dlm.eval.eval_phase2_suite \
    --model-name "$MODEL" \
    --run-dirs "$OUT_DIR" \
    --skip-snapshots \
    --skip-efficiency
fi
