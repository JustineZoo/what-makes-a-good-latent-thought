#!/bin/bash
#SBATCH --job-name=diag_rb_12_4
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH -A allaccess
#SBATCH -p full
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:v100:1
#SBATCH --mem=24G
#SBATCH --time=00:20:00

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

echo "[diag-12-4] NODE=$(hostname) GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"

python -m scripts.diagnose_route_b_12_4 \
  --run-dir outputs/m3_route_b_10ep_s0 \
  --model-name "$MODEL" \
  --batch-size 32 \
  --device cuda \
  --dtype auto \
  --out-json outputs/m3_route_b_10ep_s0_gatekeeper_diag.json \
  --out-txt outputs/m3_route_b_10ep_s0_gatekeeper_diag.txt
