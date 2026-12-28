#!/bin/bash
#SBATCH -A allaccess
#SBATCH -p full
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:v100:1
#SBATCH --mem=32G
#SBATCH --time=01:00:00

set -euo pipefail

module load cuda/12.6
source ~/.venvs/dlm/bin/activate
cd "$HOME/what-makes-a-good-latent-thought"
mkdir -p logs outputs/v100_audit_20261226

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

echo "================================================================="
echo " V100 FP16 Audit Job: ${AUDIT_TAG:-unnamed}"
echo " JobID=${SLURM_JOB_ID:-local} | Node=$(hostname) | QoS=${SLURM_JOB_QOS:-unknown}"
echo " GPU=$(nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader | head -n 1)"
echo " Date=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo " CMD=${*:-${AUDIT_CMD:-}}"
echo "================================================================="

if [ "$#" -gt 0 ]; then
  "$@"
else
  : "${AUDIT_CMD:?Must pass command args or set AUDIT_CMD}"
  mapfile -d '' -t CMD_ARR < <(python3 -c 'import os, shlex, sys
for tok in shlex.split(os.environ["AUDIT_CMD"]):
    sys.stdout.write(tok + "\0")')
  if [ "${#CMD_ARR[@]}" -eq 0 ]; then
    echo "AUDIT_CMD parsed to empty argv" >&2
    exit 1
  fi
  "${CMD_ARR[@]}"
fi
echo "=== COMPLETED ${AUDIT_TAG:-unnamed} at $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
