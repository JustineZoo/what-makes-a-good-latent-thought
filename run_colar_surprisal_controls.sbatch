#!/bin/bash
#SBATCH --job-name=colar_surp_ctrl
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
TARGET_MODS="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"
MODE="${MODE:?Must set MODE: aug_step | c5_nl | nl_step}"
SEED="${SEED:-0}"
EPOCHS="${EPOCHS:-3}"
MICRO_BS="${MICRO_BS:-4}"
RUN_PROBE="${RUN_PROBE:-1}"
CACHE_DIR="${CACHE_DIR:-outputs/surprisal_cache}"

TAU=$(python -c "import json; print(json.load(open('${CACHE_DIR}/calibration_summary.json'))['gsm8k']['step_aligned_surprisal']['tau'])")

case "$MODE" in
  aug_step)
    OUT_DIR="outputs/colar_surp_aug_step_s${SEED}"
    DATASET="gsm8k"
    SYS="colar_step_surprisal"
    CH_ARGS=(--c 5 --chunk-strategy step_aligned_surprisal --r-min 2 --r-max 8 --surprisal-tau "$TAU" --surprisal-cache-dir "$CACHE_DIR" --max-cot-len 160 --max-n-latent-forward 64)
    ;;
  c5_nl)
    OUT_DIR="outputs/colar_c5_nl_s${SEED}"
    DATASET="gsm8k_nl"
    SYS="colar"
    CH_ARGS=(--c 5 --c-prime 6 --max-cot-len 512 --max-n-latent-forward 96)
    ;;
  nl_step)
    OUT_DIR="outputs/colar_surp_nl_step_s${SEED}"
    DATASET="gsm8k_nl"
    SYS="colar_step_surprisal"
    CH_ARGS=(--c 5 --chunk-strategy step_aligned_surprisal --r-min 2 --r-max 8 --surprisal-tau "$TAU" --surprisal-cache-dir "$CACHE_DIR" --max-cot-len 512 --max-n-latent-forward 96)
    ;;
  *)
    echo "Unknown MODE=$MODE (expected aug_step | c5_nl | nl_step)" >&2
    exit 1
    ;;
esac

echo "================================================================="
echo " Single-Stage CoLaR Control: MODE=${MODE} ds=${DATASET} sys=${SYS} tau=${TAU}"
echo " Node: $(hostname) | GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"
echo " Seed=${SEED} Epochs=${EPOCHS} MicroBS=${MICRO_BS} Out=${OUT_DIR}"
echo "================================================================="

python -m dlm.train.train_phase2_colar \
  --system "$SYS" \
  --dataset "$DATASET" \
  --model-name "$MODEL" \
  "${CH_ARGS[@]}" \
  --epochs "$EPOCHS" \
  --batch-size 256 \
  --micro-batch-size "$MICRO_BS" \
  --eval-batch-size 32 \
  --lr 1e-4 \
  --seed "$SEED" \
  --target-modules "$TARGET_MODS" \
  --resume \
  --run-bs1-eff \
  --out-dir "$OUT_DIR"

if [ "$RUN_PROBE" = "1" ] && [ -f "${OUT_DIR}/colar_final.pt" ]; then
  echo "--- Running Unified 4L Probe + Decodability on ${OUT_DIR} ---"
  python -m dlm.eval.eval_phase2_suite \
    --model-name "$MODEL" \
    --run-dirs "$OUT_DIR" \
    --skip-snapshots \
    --skip-efficiency \
    --skip-aggregate
fi

echo "================================================================="
echo " Completed Single-Stage CoLaR Control: ${OUT_DIR}"
echo "================================================================="
