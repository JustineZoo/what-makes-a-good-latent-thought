#!/bin/bash
#SBATCH --job-name=refresh_p2a_probes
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
#SBATCH --time=1:30:00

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

echo "[1/3] Refreshing full_p2a_* probe_decomposition.json & phase2_plan_audit_summary..."
python -m dlm.eval.eval_phase2_suite \
  --model-name "$MODEL" \
  --eval-batch-size 16 \
  --skip-snapshots \
  --skip-efficiency

echo "[2/3] Refreshing CoLaR + compute_aware sample_efficiency.json & probe_decomposition.json..."
python -m dlm.eval.eval_phase2_suite \
  --model-name "$MODEL" \
  --eval-batch-size 16 \
  --skip-efficiency \
  --run-dirs \
    outputs/m2_colar_ca_b12_4_s0 \
    outputs/m2_colar_ca_b12_4_s1 \
    outputs/m2_colar_ca_b12_4_s2

echo "[3/3] Refreshing 7-mod CoLaR c=4 & c=5 probe_decomposition.json..."
python -m dlm.eval.eval_phase2_suite \
  --model-name "$MODEL" \
  --eval-batch-size 16 \
  --skip-snapshots \
  --skip-efficiency \
  --run-dirs \
    outputs/m2_colar_7mod_c4_s0 \
    outputs/m2_colar_7mod_c4_s1 \
    outputs/m2_colar_7mod_c4_s2 \
    outputs/m2_colar_7mod_c5_s0 \
    outputs/m2_colar_7mod_c5_s1 \
    outputs/m2_colar_7mod_c5_s2
