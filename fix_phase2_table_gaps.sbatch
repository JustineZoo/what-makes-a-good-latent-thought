#!/bin/bash
#SBATCH --job-name=p2a_fix_gaps
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH -A allaccess
#SBATCH -p full
#SBATCH --gres=gpu:1
#SBATCH -c 6
#SBATCH --mem=32G
#SBATCH --time=06:00:00

set -e
module load cuda/12.6
source ~/.venvs/dlm/bin/activate
cd $HOME/what-makes-a-good-latent-thought
mkdir -p logs outputs

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

MODEL="/mnt/beegfs/bulk/mirror/jsz45/colar/models/llms/Llama-3.2-1B-Instruct"

echo "=== Step 1: Backfill OOD for full_p2a_colar_c1_c3a_c5_cp6_s1 ==="
python -m dlm.train.train_phase2_colar \
  --system colar_c1_c3a \
  --model-name "$MODEL" \
  --c 5 \
  --c-prime 6 \
  --K 4 \
  --refine-steps 4 \
  --eval-batch-size 16 \
  --seed 1 \
  --eval-only-ckpt "outputs/full_p2a_colar_c1_c3a_c5_cp6_s1/colar_final.pt" \
  --skip-gsm8k \
  --out-dir "outputs/full_p2a_colar_c1_c3a_c5_cp6_s1"

echo "=== Step 2: Re-run Fixed 1b Probe Decomposition (with z_pos, tied emb, aligned C1 targets) ==="
python -m dlm.eval.eval_phase2_suite \
  --model-name "$MODEL" \
  --probe-steps 4000 \
  --eval-batch-size 32 \
  --skip-snapshots \
  --skip-efficiency

echo "=== Completed Phase 2a OOD backfill + Fixed 1b Probes ==="
