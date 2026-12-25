#!/bin/bash
#SBATCH --job-name=refresh_logic_evals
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

python scripts/refresh_affected_evals.py \
  --model-name "$MODEL" \
  --stage1-dirs \
    outputs/m3_prontoqa_rb_codec_15ep_s0 \
    outputs/m3_prontoqa_rap_codec_15ep_s0 \
    outputs/m3_prosqa_rb_codec_15ep_s0 \
    outputs/m3_prosqa_rap_codec_15ep_s0 \
  --stage2-dirs \
    outputs/m3_prontoqa_rb_gen_15ep_s0 \
    outputs/m3_prontoqa_rap_gen_15ep_s0 \
    outputs/m3_prosqa_rb_gen_15ep_s0 \
    outputs/m3_prosqa_rap_gen_15ep_s0
