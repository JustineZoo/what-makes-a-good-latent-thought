#!/bin/bash
#SBATCH --job-name=sched_ss035_sw10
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
#SBATCH --time=14:00:00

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
echo " Track B: Gentle Sched-Sampling (0.0->0.35, stop_weight=1.0)"
echo " Node: $(hostname) | GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"
echo "================================================================="

python -m dlm.train.train_sched_stop \
  --init-dir outputs/m3_route_b_10ep_s0 \
  --out-dir outputs/sched_ss035_sw10_rb_s0 \
  --model-name "$MODEL" \
  --epochs 1 \
  --batch-size 256 \
  --micro-batch-size 4 \
  --eval-batch-size 32 \
  --lr 1e-4 \
  --ss-start 0.0 \
  --ss-end 0.35 \
  --stop-weight 1.0 \
  --seed 0 \
  --out-json outputs/route_b_sched_ss035_sw10_s0.json \
  --out-txt outputs/route_b_sched_ss035_sw10_s0.txt
