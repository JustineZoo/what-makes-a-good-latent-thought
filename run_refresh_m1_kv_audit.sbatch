#!/bin/bash
#SBATCH --job-name=refresh_m1_kv
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH -A allaccess
#SBATCH -p full
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:2g.20gb:1
#SBATCH --mem=32G
#SBATCH --time=00:45:00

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

echo "[1/2] Refreshing M1 R=1 EOS-sliced Stage-2 evals (local_colar_gen_r1_s0 & causal_q_colar_gen_r1_s0)..."
python scripts/refresh_affected_evals.py \
  --model-name "$MODEL" \
  --stage2-dirs \
    outputs/local_colar_gen_r1_s0 \
    outputs/causal_q_colar_gen_r1_s0

echo "[2/2] Refreshing SFT pre-answer KV telemetry (m3_cot/nocot_10ep_s0 & phase1a_cot/nocot_s0)..."
python -m scripts.eval_m3_efficiency_ood \
  --model-name "$MODEL" \
  --baseline-dirs \
    outputs/m3_cot_10ep_s0 \
    outputs/m3_nocot_10ep_s0 \
    outputs/phase1a_cot_s0 \
    outputs/phase1a_nocot_s0
