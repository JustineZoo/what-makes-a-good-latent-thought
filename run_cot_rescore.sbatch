#!/bin/bash
#SBATCH --job-name=cot_rescore_fix
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH -A allaccess
#SBATCH -p full
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=48G
#SBATCH --time=01:30:00

set -euo pipefail

module load cuda/12.6
source ~/.venvs/dlm/bin/activate
cd "$HOME/what-makes-a-good-latent-thought"
mkdir -p logs outputs/cot_rescore_fixed_regex

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

MODEL="/mnt/beegfs/bulk/mirror/jsz45/colar/models/llms/Llama-3.2-1B-Instruct"

echo "=== Step 1: Eval-only CoT SFT s0..s2 GSM8K (val+test) + OOD math w/ fixed _FINAL_HASH_RE ==="
python -m scripts.rescore_cot_gsm8k \
  --model-name "$MODEL" \
  --run-dirs outputs/m3_cot_10ep_s0 outputs/m3_cot_10ep_s1 outputs/m3_cot_10ep_s2 \
  --out-dir outputs/cot_rescore_fixed_regex \
  --batch-size 32 \
  --max-new-tokens 160 \
  --dtype bf16

echo "=== Step 2: Re-run paired Route B vs CoT SFT verified/flagged split w/ fixed regex ==="
python -m scripts.eval_cot_verified_flagged_split \
  --model-name "$MODEL" \
  --out-json outputs/cot_verified_flagged_split_fixed_regex.json \
  --out-txt outputs/cot_verified_flagged_split_fixed_regex.txt \
  --allow-reconciliation-mismatch

echo "=== Done ==="
