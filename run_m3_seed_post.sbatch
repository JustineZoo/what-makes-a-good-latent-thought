#!/bin/bash
#SBATCH --job-name=m3_seed_post
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH -A allaccess
#SBATCH -p full
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:v100:1
#SBATCH --mem=24G
#SBATCH --time=02:00:00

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
MODE="${MODE:?Must set MODE: colar | codec_gen | mtp | baseline | codi}"
RUN_DIR="${RUN_DIR:?Must set RUN_DIR}"
DATASET="${DATASET:-gsm8k}"
EVAL_BS="${EVAL_BS:-16}"

echo "[post-eval] MODE=${MODE} DATASET=${DATASET} RUN_DIR=${RUN_DIR} NODE=$(hostname)"

case "$MODE" in
  colar)
    python -m dlm.eval.eval_phase2_suite \
      --model-name "$MODEL" \
      --dataset "$DATASET" \
      --eval-batch-size "$EVAL_BS" \
      --skip-snapshots \
      --skip-efficiency \
      --run-dirs "$RUN_DIR"
    python -m scripts.eval_m3_efficiency_ood --model-name "$MODEL" --colar-dirs "$RUN_DIR"
    ;;
  codec_gen)
    python -m scripts.eval_m3_efficiency_ood --model-name "$MODEL" --codec-gen-dirs "$RUN_DIR"
    ;;
  mtp)
    python -m scripts.eval_m3_efficiency_ood --model-name "$MODEL" --mtp-dirs "$RUN_DIR"
    ;;
  baseline)
    python -m scripts.eval_m3_efficiency_ood --model-name "$MODEL" --baseline-dirs "$RUN_DIR"
    ;;
  codi)
    python -m scripts.eval_m3_efficiency_ood --model-name "$MODEL" --codi-dirs "$RUN_DIR"
    ;;
  *)
    echo "Unknown MODE=${MODE}" >&2
    exit 1
    ;;
esac
