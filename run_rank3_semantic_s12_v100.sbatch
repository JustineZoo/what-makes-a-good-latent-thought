#!/bin/bash
#SBATCH --job-name=r3_sem_s12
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
mkdir -p logs outputs/rank3_semantic_edit_fp16_20261227

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

OUT_DIR="outputs/rank3_semantic_edit_fp16_20261227"
SEED="${SEED:?Must set SEED=1 or 2}"

python3 -m scripts.run_semantic_edit_v100 \
  --mode all \
  --seed "$SEED" \
  --out-dir "$OUT_DIR"
