#!/bin/bash
#SBATCH --job-name=wave1_bon
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH -A allaccess
#SBATCH -p full
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:v100:1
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
echo " Track 1 (Wave 1): Verifier-Guided Best-of-N Search"
echo " Node: $(hostname) | GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"
echo "================================================================="

python -m scripts.eval_verifier_bon \
  --run-dir outputs/m3_route_b_10ep_s0 \
  --model-name "$MODEL" \
  --n-values 1 4 8 \
  --latent-temperature 1.0 \
  --eval-seed 1000 \
  --batch-size 32 \
  --bs1-samples 100 \
  --out-json outputs/route_b_verifier_bon_s0.json \
  --out-txt outputs/route_b_verifier_bon_s0.txt
