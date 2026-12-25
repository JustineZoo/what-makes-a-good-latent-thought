#!/bin/bash
#SBATCH --job-name=logic_colar_probes
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH -A allaccess
#SBATCH -p full
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:v100:1
#SBATCH --mem=32G
#SBATCH --time=1:00:00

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

python -m dlm.eval.eval_phase2_suite \
  --model-name "$MODEL" \
  --eval-batch-size 16 \
  --skip-snapshots \
  --skip-efficiency \
  --run-dirs \
    outputs/m3_prontoqa_colar7_15ep_s0 \
    outputs/m3_prontoqa_colar_ca_b12_4_15ep_s0 \
    outputs/m3_prosqa_colar7_15ep_s0 \
    outputs/m3_prosqa_colar_ca_b12_4_15ep_s0
