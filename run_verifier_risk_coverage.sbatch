#!/bin/bash
#SBATCH --job-name=rb_risk_cov
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH -A allaccess
#SBATCH -p full
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:3g.40gb:1
#SBATCH --mem=32G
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
echo " Route B (12/4, 10-ep) Risk-Coverage, Cascade & High-Temp BoN"
echo " Node: $(hostname) | GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"
echo "================================================================="

python -m scripts.eval_verifier_risk_coverage \
  --run-dirs outputs/m3_route_b_10ep_s0 outputs/m3_route_b_10ep_s1 outputs/m3_route_b_10ep_s2 \
  --model-name "$MODEL" \
  --batch-size 32 \
  --max-new-tokens 24 \
  --latent-temps 3.0 5.0 10.0 \
  --answer-temperature 0.7 \
  --n-values 1 4 8 \
  --eval-seed 1000 \
  --out-json outputs/route_b_verifier_risk_coverage.json \
  --out-txt outputs/route_b_verifier_risk_coverage.txt
