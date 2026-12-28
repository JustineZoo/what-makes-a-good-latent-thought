#!/bin/bash
#SBATCH --job-name=red_mt_pa_mig
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH -A allaccess
#SBATCH -p full
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:3g.40gb:1
#SBATCH --mem=48G
#SBATCH --time=10:00:00

set -euo pipefail

module load cuda/12.6
source ~/.venvs/dlm/bin/activate
cd "$HOME/what-makes-a-good-latent-thought"
mkdir -p logs outputs/causal_audit/redundancy_step2

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

MODEL="/mnt/beegfs/bulk/mirror/jsz45/colar/models/llms/Llama-3.2-1B-Instruct"
OUT_DIR="outputs/causal_audit/redundancy_step2"

echo "================================================================="
echo " Step 2 m_of_t prosqa:colar_ca (s0) on A100 MIG 3g.40gb BF16"
echo " JobID=${SLURM_JOB_ID:-local} | Node=$(hostname)"
echo " GPU=$(nvidia-smi -L 2>/dev/null | head -n 1 || nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader | head -n 1)"
echo "================================================================="

# Same flags as run_codi_redundancy_audit.sbatch m_of_t_one prosqa colar_ca,
# dropping only --require-full-a100 (this is strict bs=1 BF16 accuracy/flip,
# not a matched-device latency benchmark).
python -m scripts.codi_redundancy_audit \
  --mode m_of_t \
  --dataset prosqa \
  --models colar_ca \
  --seeds 0 \
  --model-name "$MODEL" \
  --out-dir "$OUT_DIR" \
  --dtype bfloat16 \
  --require-bf16 \
  --resume

echo "=== COMPLETED red_mt_pa_mig at $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
