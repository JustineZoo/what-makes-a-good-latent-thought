#!/bin/bash
#SBATCH --job-name=nl_clause_pd_s2
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH -A allaccess
#SBATCH -p full
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:3g.40gb:1
#SBATCH --mem=32G
#SBATCH --time=18:00:00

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
CODEC_DIR="outputs/nl_clause_pd_s1_s0"
CODEC_CKPT="${CODEC_DIR}/codec_final.pt"
CODEC_METRICS="${CODEC_DIR}/codec_metrics.json"
GEN_OUT="outputs/nl_clause_pd_s2_s0"

if [ ! -f "$CODEC_CKPT" ] || [ ! -f "$CODEC_METRICS" ]; then
  echo "Error: Stage-1 codec artifacts missing in $CODEC_DIR"
  exit 1
fi

python - <<PY
import json
m = json.load(open("$CODEC_METRICS"))
dev_step = float(m["dev_ceiling"]["step_exact_accuracy"])
test_step = float(m["test_ceiling"]["step_exact_accuracy"])
print(f"[gate] gate_passed={m.get('gate_passed')} dev_step={dev_step*100:.2f}% test_step={test_step*100:.2f}%")
assert m.get("gate_passed", False) is True, "Stage-1 gate_passed must be True"
assert dev_step >= 0.95, f"Stage-1 dev step exact {dev_step*100:.2f}% < 95.0%"
assert test_step >= 0.95, f"Stage-1 test step exact {test_step*100:.2f}% < 95.0%"
PY

echo "================================================================="
echo " Track A Stage 2: Clause-Delimited PeakDual Generator (GSM8K-NL)"
echo " Node: $(hostname) | GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"
echo "================================================================="

python -m dlm.train.train_peak_dual_gen \
  --codec-ckpt "$CODEC_CKPT" \
  --model-name "$MODEL" \
  --dataset gsm8k_nl \
  --surprisal-cache-dir outputs/surprisal_cache_tail \
  --target-modules q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj \
  --epochs 3 \
  --batch-size 256 \
  --micro-batch-size 4 \
  --eval-batch-size 32 \
  --lr 1e-4 \
  --seed 0 \
  --resume \
  --max-run-minutes 480 \
  --run-bs1-eff \
  --out-dir "$GEN_OUT"
