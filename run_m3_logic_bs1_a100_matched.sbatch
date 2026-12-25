#!/bin/bash
#SBATCH --job-name=m3_logic_bs1
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH -A allaccess
#SBATCH -p full
#SBATCH --qos=normal
#SBATCH --nodelist=c0019
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=32G
#SBATCH --time=02:00:00

set -e
DATASET="${1:?Usage: sbatch run_m3_logic_bs1_a100_matched.sbatch <prontoqa|prosqa> [prefix]}"
PREFIX="${2:-m3_${DATASET}}"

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
echo " Matched Full-A100 BF16 bs=1 Logic Benchmark: ${DATASET} (8 x 3 = 24)"
echo " Node: $(hostname) | GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -n 1)"
echo "================================================================="

python -m scripts.bench_m3_logic_bs1_matched \
  --dataset "${DATASET}" \
  --prefix "${PREFIX}" \
  --model-name "$MODEL" \
  --n-samples 200 \
  --seeds 0 1 2 \
  --require-a100-bf16 \
  --out-json "outputs/${PREFIX}_bs1_a100_matched.json" \
  --out-txt "outputs/${PREFIX}_bs1_a100_matched.txt"
