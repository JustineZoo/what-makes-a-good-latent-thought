#!/bin/bash
#SBATCH --job-name=pq2_codif_s0_prb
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
mkdir -p logs outputs

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

MODEL="/mnt/beegfs/bulk/mirror/jsz45/colar/models/llms/Llama-3.2-1B-Instruct"
RUN_DIR="outputs/m3_prontoqa_codi_faithful_k6_15ep_s0"
GPU_INFO=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -n 1)
echo "=== pq2_codif_s0_prb (JobID=${SLURM_JOB_ID}) | Node=${SLURMD_NODENAME} | Requested=V100 | Backbone=FP16 Probe=FP32 ==="
echo "GPU=${GPU_INFO} | RUN_DIR=${RUN_DIR} | probe_steps=4000 | max_cot_len=192 | eos_fixed=True"

if [ ! -f "${RUN_DIR}/codi_final.pt" ]; then
  echo "ERROR: Missing ${RUN_DIR}/codi_final.pt" >&2
  exit 1
fi

python -m dlm.eval.eval_codi_probe \
  --model-name "$MODEL" \
  --probe-steps 4000 \
  --batch-size 16 \
  --max-cot-len 192 \
  --eos-fixed \
  --skip-existing \
  --run-dirs "$RUN_DIR"

echo "=== pq2_codif_s0_prb DONE ==="
