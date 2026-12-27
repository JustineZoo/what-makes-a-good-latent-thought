#!/bin/bash
#SBATCH --job-name=m2_eos_20k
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
#SBATCH --time=01:30:00

set -euo pipefail
module load cuda/12.6
source ~/.venvs/dlm/bin/activate
cd "$HOME/what-makes-a-good-latent-thought"
mkdir -p logs outputs

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

MODEL="/mnt/beegfs/bulk/mirror/jsz45/colar/models/llms/Llama-3.2-1B-Instruct"
GPU_INFO=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -n 1)
echo "=== m2_eos_20k (JobID=${SLURM_JOB_ID}) | Node=${SLURMD_NODENAME} | Requested=V100 | Backbone=FP16 Probe=FP32 ==="
echo "GPU=${GPU_INFO} | LR_SCHED=constant_AdamW_lr3e-4_wd0.01_no_cosine | CacheReuse=1157556/1159956/1159957"

# Guard: verify all three 20k EOS probes are already cached (avoids accidental retraining)
for p in \
  outputs/phase2_probes_v2/probe_fixed_c5_cp6_L192_s20000_nl4_09a3e243_eos.pt \
  outputs/phase2_probes_v2/probe_fixed_c4_cp6_L192_s20000_nl4_09a3e243_eos.pt \
  outputs/phase2_probes_v2/probe_ca_b12_4_L192_s20000_nl4_09a3e243_eos.pt; do
  if [ ! -f "$p" ]; then
    echo "ERROR: Expected cached 20k EOS probe missing: $p" >&2
    exit 1
  fi
done

python -m dlm.eval.eval_phase2_suite \
  --model-name "$MODEL" \
  --eval-batch-size 16 \
  --probe-eos-stop \
  --probe-steps 20000 \
  --probe-out-name probe_decomposition_eos_s20000.json \
  --skip-existing \
  --skip-snapshots \
  --skip-efficiency \
  --skip-aggregate \
  --run-dirs \
    outputs/m2_colar_7mod_c5_s0 \
    outputs/m2_colar_7mod_c5_s1 \
    outputs/m2_colar_7mod_c5_s2 \
    outputs/m2_colar_7mod_c4_s0 \
    outputs/m2_colar_7mod_c4_s1 \
    outputs/m2_colar_7mod_c4_s2 \
    outputs/m2_colar_ca_b12_4_s0 \
    outputs/m2_colar_ca_b12_4_s1 \
    outputs/m2_colar_ca_b12_4_s2

echo "=== m2_eos_20k DONE ==="
