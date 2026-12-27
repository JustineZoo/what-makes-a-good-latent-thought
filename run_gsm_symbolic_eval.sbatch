#!/bin/bash
#SBATCH --job-name=gsm_sym_eval
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH -A allaccess
#SBATCH -p full
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=32G
#SBATCH --time=02:00:00

set -euo pipefail

module load cuda/12.6
source ~/.venvs/dlm/bin/activate
cd "$HOME/what-makes-a-good-latent-thought"
mkdir -p logs outputs/gsm_symbolic_eval

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

MODEL="${MODEL:-/mnt/beegfs/bulk/mirror/jsz45/colar/models/llms/Llama-3.2-1B-Instruct}"
OUT_DIR="${OUT_DIR:-outputs/gsm_symbolic_eval}"
BATCH_SIZE="${BATCH_SIZE:-32}"
GSM_SYM_PATH="${GSM_SYM_PATH:-data/gsm_symbolic/main/test.jsonl}"
if [ ! -f "$GSM_SYM_PATH" ] && [ -f "outputs/v100_audit_20261226/data_cache/gsm_symbolic/main/test.jsonl" ]; then
  GSM_SYM_PATH="outputs/v100_audit_20261226/data_cache/gsm_symbolic/main/test.jsonl"
fi

echo "================================================================="
echo " GSM-Symbolic Multi-Architecture Evaluation"
echo " JobID=${SLURM_JOB_ID:-local} | Node=$(hostname) | QoS=${SLURM_JOB_QOS:-unknown}"
echo " GPU=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -n 1)"
echo " DATA=${GSM_SYM_PATH} | OUT_DIR=${OUT_DIR} | BS=${BATCH_SIZE}"
echo "================================================================="

if [ "$#" -gt 0 ]; then
  python -m scripts.eval_gsm_symbolic \
    --model-name "$MODEL" \
    --gsm-symbolic-path "$GSM_SYM_PATH" \
    --out-dir "$OUT_DIR" \
    --batch-size "$BATCH_SIZE" \
    --skip-existing \
    "$@"
else
  # Default: all completed 10-ep non-CODI M3 GSM8K-Aug checkpoints (pass explicit args to include CODI / M2 / pilots).
  python -m scripts.eval_gsm_symbolic \
    --model-name "$MODEL" \
    --gsm-symbolic-path "$GSM_SYM_PATH" \
    --out-dir "$OUT_DIR" \
    --batch-size "$BATCH_SIZE" \
    --skip-existing \
    --baseline-dirs \
      outputs/m3_cot_10ep_s0 outputs/m3_cot_10ep_s1 outputs/m3_cot_10ep_s2 \
      outputs/m3_nocot_10ep_s0 outputs/m3_nocot_10ep_s1 outputs/m3_nocot_10ep_s2 \
    --codec-gen-dirs \
      outputs/m3_route_b_10ep_s0 outputs/m3_route_b_10ep_s1 outputs/m3_route_b_10ep_s2 \
    --colar-dirs \
      outputs/m3_colar_ca_b12_4_10ep_s0 outputs/m3_colar_ca_b12_4_10ep_s1 outputs/m3_colar_ca_b12_4_10ep_s2 \
      outputs/m3_colar7_10ep_s0 outputs/m3_colar7_10ep_s1 outputs/m3_colar7_10ep_s2 \
      outputs/m3_colar7_c4_10ep_s0 outputs/m3_colar7_c4_10ep_s1 outputs/m3_colar7_c4_10ep_s2 \
    --mtp-dirs \
      outputs/m3_mtp_c5_10ep_s0 outputs/m3_mtp_c5_10ep_s1 outputs/m3_mtp_c5_10ep_s2
fi

echo "=== COMPLETED GSM-Symbolic eval at $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
