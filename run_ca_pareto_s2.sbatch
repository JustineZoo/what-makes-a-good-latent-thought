#!/bin/bash
#SBATCH --job-name=ca_pareto_s2
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH -A allaccess
#SBATCH -p full
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:2g.20gb:1
#SBATCH --mem=32G
#SBATCH --time=36:00:00
#SBATCH --array=0-2%2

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
TARGET_MODS="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"

case "${SLURM_ARRAY_TASK_ID}" in
  0) TAG="b8_8";  C_EXPR=8;  C_RES=8 ;;
  1) TAG="b8_3";  C_EXPR=8;  C_RES=3 ;;
  2) TAG="b16_5"; C_EXPR=16; C_RES=5 ;;
  *) echo "Unknown SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}" >&2; exit 1 ;;
esac

CODEC_DIR="outputs/ca_codec_${TAG}_s0"
GEN_OUT="outputs/ca_gen_${TAG}_s0"
CODEC_CKPT="${CODEC_DIR}/codec_final.pt"
CODEC_METRICS="${CODEC_DIR}/codec_metrics.json"

if [ ! -f "$CODEC_CKPT" ] || [ ! -f "$CODEC_METRICS" ]; then
  echo "Error: Missing Stage 1 artifacts in ${CODEC_DIR}!" >&2
  exit 1
fi

python - "$CODEC_METRICS" "$C_EXPR" "$C_RES" << 'PY'
import json, sys

metrics_path, exp_ce, exp_cr = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
m = json.load(open(metrics_path))
dev_step = float(m.get("dev_ceiling", {}).get("step_exact_accuracy", 0.0))
gate_ok = bool(m.get("gate_passed", False)) and (dev_step >= 0.95)
print(
    f"[Stage-1 Gate] {metrics_path} | c_expr={m.get('c_expr')} c_res={m.get('c_res')} | "
    f"dev_step={dev_step*100:.2f}% | gate_passed={m.get('gate_passed')}"
)
if int(m.get("c_expr", -1)) != exp_ce or int(m.get("c_res", -1)) != exp_cr:
    print(f"Error: Expected ({exp_ce},{exp_cr}), got ({m.get('c_expr')},{m.get('c_res')})!", file=sys.stderr)
    sys.exit(1)
if not gate_ok:
    print("Error: Stage 1 codec reconstruction gate (<95.0%) failed! Aborting Stage 2.", file=sys.stderr)
    sys.exit(1)
PY

echo "================================================================="
echo " Rank 4 Stage 2: compute_aware(${C_EXPR},${C_RES}) | seed=0 | 7-mod LoRA"
echo " Node: $(hostname) | GPU: A100-2g.20gb BF16 | Out: ${GEN_OUT}"
echo "================================================================="

python -m dlm.train.train_colar_codec_gen \
  --codec-ckpt "$CODEC_CKPT" \
  --model-name "$MODEL" \
  --target-modules "$TARGET_MODS" \
  --epochs 3 \
  --batch-size 256 \
  --micro-batch-size 4 \
  --eval-batch-size 32 \
  --max-n-latent-forward 64 \
  --lr 1e-4 \
  --seed 0 \
  --run-bs1-eff \
  --resume \
  --out-dir "$GEN_OUT"

echo "================================================================="
echo " Completed Rank 4 Stage 2: ${GEN_OUT}"
echo "================================================================="
