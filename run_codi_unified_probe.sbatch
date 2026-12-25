#!/bin/bash
#SBATCH --job-name=codi_probe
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
#SBATCH --time=2:00:00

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
RUN_DIRS="${RUN_DIRS:?Must set RUN_DIRS}"
PROBE_STEPS="${PROBE_STEPS:-4000}"

python -m dlm.eval.eval_codi_probe \
  --model-name "$MODEL" \
  --probe-steps "$PROBE_STEPS" \
  --batch-size 16 \
  --max-cot-len 192 \
  --run-dirs $RUN_DIRS
