#!/bin/bash
#SBATCH --job-name=probe_eos_g8k
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH -A allaccess
#SBATCH -p full
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:3g.40gb:1
#SBATCH --mem=32G
#SBATCH --time=03:00:00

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
GPU_INFO=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -n 1)
echo "=== probe_eos_g8k (JobID=${SLURM_JOB_ID}) | Node=${SLURMD_NODENAME} | Requested=MIG 3g.40gb | BF16 ==="
echo "GPU=${GPU_INFO} | LR_SCHED=constant_AdamW_lr3e-4_wd0.01_no_cosine"

echo "--- Running m3_colar_ca_b12_4_10ep_s0 at probe_steps=8000 ---"
python -m dlm.eval.eval_phase2_suite \
  --model-name "$MODEL" \
  --eval-batch-size 16 \
  --probe-eos-stop \
  --probe-steps 8000 \
  --probe-out-name probe_decomposition_eos_s8000.json \
  --skip-existing \
  --skip-snapshots \
  --skip-efficiency \
  --skip-aggregate \
  --run-dirs outputs/m3_colar_ca_b12_4_10ep_s0

echo "--- Running m3_colar_ca_b12_4_10ep_s0 at probe_steps=12000 ---"
python -m dlm.eval.eval_phase2_suite \
  --model-name "$MODEL" \
  --eval-batch-size 16 \
  --probe-eos-stop \
  --probe-steps 12000 \
  --probe-out-name probe_decomposition_eos_s12000.json \
  --skip-existing \
  --skip-snapshots \
  --skip-efficiency \
  --skip-aggregate \
  --run-dirs outputs/m3_colar_ca_b12_4_10ep_s0

echo "=== probe_eos_g8k DONE ==="
