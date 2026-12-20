#!/bin/bash
#SBATCH --job-name=cot_rb_split
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH -A allaccess
#SBATCH -p full
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100:1
#SBATCH --nodelist=c0020
#SBATCH --mem=16G
#SBATCH --time=01:00:00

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

echo "================================================================="
echo " Read-Only 3-Seed CoT SFT on Route B Verified vs. Flagged Subsets"
echo " Node: $(hostname) | GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -n 1)"
echo "================================================================="

python -m scripts.eval_cot_verified_flagged_split \
  --model-name "$MODEL" \
  --route-b-dirs outputs/m3_route_b_10ep_s0 outputs/m3_route_b_10ep_s1 outputs/m3_route_b_10ep_s2 \
  --cot-dirs outputs/m3_cot_10ep_s0 outputs/m3_cot_10ep_s1 outputs/m3_cot_10ep_s2 \
  --rb-risk-cov-json outputs/route_b_verifier_risk_coverage.json \
  --rb-batch-size 32 \
  --rb-max-new-tokens 24 \
  --cot-batch-size 32 \
  --cot-max-new-tokens 160 \
  --out-json outputs/cot_verified_flagged_split.json \
  --out-txt outputs/cot_verified_flagged_split.txt
