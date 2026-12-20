#!/bin/bash
#SBATCH --job-name=m3_bs1_a100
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
#SBATCH --time=01:30:00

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
echo " Matched Full-A100 BF16 bs=1 Benchmark (8 models x 3 seeds = 24)"
echo " Node: $(hostname) | GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -n 1)"
echo "================================================================="

python -m scripts.bench_m3_bs1_matched \
  --model-name "$MODEL" \
  --n-samples 200 \
  --seeds 0 1 2 \
  --require-a100-bf16 \
  --out-json outputs/m3_gsm8k_bs1_a100_matched.json \
  --out-txt outputs/m3_gsm8k_bs1_a100_matched.txt
