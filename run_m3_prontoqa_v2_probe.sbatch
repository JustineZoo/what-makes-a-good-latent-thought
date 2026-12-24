#!/bin/bash
#SBATCH --job-name=m3_pronto_v2_prb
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
#SBATCH --time=02:00:00

set -euo pipefail
module load cuda/12.6
source ~/.venvs/dlm/bin/activate
cd "$HOME/what-makes-a-good-latent-thought"
mkdir -p logs outputs outputs/m3_prontoqa_v2_probes

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

MODEL="/mnt/beegfs/bulk/mirror/jsz45/colar/models/llms/Llama-3.2-1B-Instruct"
PROBE_MODE="${PROBE_MODE:?Must set PROBE_MODE: colar | codi}"
RUN_DIRS="${RUN_DIRS:?Must set RUN_DIRS}"

echo "=== [m3_prontoqa_v2_probe] MODE=${PROBE_MODE} RUN_DIRS=${RUN_DIRS} NODE=$(hostname) ==="

case "$PROBE_MODE" in
  colar)
    python -m dlm.eval.eval_phase2_suite \
      --model-name "$MODEL" \
      --dataset prontoqa \
      --outputs-root outputs/m3_prontoqa_v2_probes \
      --eval-batch-size 16 \
      --skip-snapshots \
      --skip-efficiency \
      --skip-aggregate \
      --run-dirs $RUN_DIRS
    ;;
  codi)
    python -m dlm.eval.eval_codi_probe \
      --model-name "$MODEL" \
      --probe-steps 4000 \
      --batch-size 16 \
      --max-cot-len 192 \
      --run-dirs $RUN_DIRS
    ;;
  *)
    echo "Unknown PROBE_MODE: $PROBE_MODE" >&2
    exit 1
    ;;
esac
