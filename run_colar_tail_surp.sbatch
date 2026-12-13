#!/bin/bash
#SBATCH --job-name=colar_tail_surp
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
MODE="${MODE:?Must set MODE: aug_tail | nl_tail}"
SEED="${SEED:-0}"
EPOCHS="${EPOCHS:-3}"
MICRO_BS="${MICRO_BS:-4}"
RUN_PROBE="${RUN_PROBE:-1}"
CACHE_DIR="${CACHE_DIR:-outputs/surprisal_cache_tail}"

TAU_TAIL=$(python -c "import json; print(json.load(open('${CACHE_DIR}/calibration_summary.json'))['gsm8k']['tail_surprisal']['tau_tail'])")
TAU_SETUP=$(python -c "import json; print(json.load(open('${CACHE_DIR}/calibration_summary.json'))['gsm8k']['tail_surprisal']['tau_setup'])")

case "$MODE" in
  aug_tail)
    OUT_DIR="outputs/colar_tail_surp_aug_s${SEED}"
    DATASET="gsm8k"
    SYS="colar_tail_surprisal"
    CH_ARGS=(--c 5 --chunk-strategy tail_surprisal --r-min 2 --r-tail-max 6 --r-max 12 --surprisal-tau "$TAU_TAIL" --surprisal-tau-setup "$TAU_SETUP" --surprisal-cache-dir "$CACHE_DIR" --max-cot-len 160 --max-n-latent-forward 64)
    ;;
  nl_tail)
    OUT_DIR="outputs/colar_tail_surp_nl_s${SEED}"
    DATASET="gsm8k_nl"
    SYS="colar_tail_surprisal"
    CH_ARGS=(--c 5 --chunk-strategy tail_surprisal --r-min 2 --r-tail-max 6 --r-max 12 --surprisal-tau "$TAU_TAIL" --surprisal-tau-setup "$TAU_SETUP" --surprisal-cache-dir "$CACHE_DIR" --max-cot-len 512 --max-n-latent-forward 96)
    ;;
  *)
    echo "Unknown MODE=$MODE (expected aug_tail | nl_tail)" >&2
    exit 1
    ;;
esac

echo "================================================================="
echo " Single-Stage CoLaR Tail-Surprisal: MODE=${MODE} ds=${DATASET} sys=${SYS}"
echo " tau_tail=${TAU_TAIL} tau_setup=${TAU_SETUP} | Out=${OUT_DIR}"
echo " Node: $(hostname) | GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"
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
echo " Completed Single-Stage CoLaR Tail-Surprisal: ${OUT_DIR}"
echo "================================================================="
