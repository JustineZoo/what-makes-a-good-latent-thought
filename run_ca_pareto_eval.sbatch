#!/bin/bash
#SBATCH --job-name=ca_pareto_eval
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH -A allaccess
#SBATCH -p full
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:2g.20gb:1
#SBATCH --mem=32G
#SBATCH --time=02:00:00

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
echo " Rank 4 Unified Evaluation & Pareto Frontier Summary (s0, 3 ep)"
echo " Node: $(hostname) | GPU: A100-2g.20gb BF16"
echo "================================================================="

python -m scripts.eval_compute_aware_pareto \
  --model-name "$MODEL" \
  --eval-bs1 \
  --run-missing-eval \
  --run-diag \
  --diag-ref-route-b \
  --batch-size 32 \
  --out-json outputs/compute_aware_pareto_s0.json \
  --out-txt outputs/compute_aware_pareto_s0.txt

echo "================================================================="
echo " Completed Rank 4 Unified Evaluation -> outputs/compute_aware_pareto_s0.{json,txt}"
echo "================================================================="
