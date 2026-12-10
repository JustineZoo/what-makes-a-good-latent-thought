#!/bin/bash
#SBATCH --job-name=ta_probe
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH -A allaccess
#SBATCH -p full
#SBATCH --gres=gpu:v100:1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH --time=06:00:00

set -e
module load cuda/12.6
source ~/.venvs/dlm/bin/activate
cd $HOME/what-makes-a-good-latent-thought
mkdir -p logs outputs

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

COLAR_DIR="/mnt/beegfs/bulk/mirror/jsz45/colar"
CKPT="${COLAR_DIR}/logs/colar/qsa-gsm/colar-final/checkpoints/colar_best.ckpt"
HPARAMS="${COLAR_DIR}/logs/colar/qsa-gsm/colar-final/hparams.yaml"

python -m scripts.run_unified_colar_probe \
  --colar-dir "$COLAR_DIR" \
  --ckpt "$CKPT" \
  --hparams "$HPARAMS" \
  --factors 1 2 3 5 \
  --probe-steps 4000 \
  --micro-batch-size 8 \
  --grad-accum 2 \
  --out-dir outputs/track_a_unified_probe
