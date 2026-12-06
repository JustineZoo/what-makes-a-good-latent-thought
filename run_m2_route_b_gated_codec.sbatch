#!/bin/bash
#SBATCH --job-name=m2_rb_codec_seed
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH -A allaccess
#SBATCH -p full
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:v100:1
#SBATCH --mem=32G
#SBATCH --time=24:00:00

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
SEED="${SEED:?Must set SEED}"
CODEC_OUT="outputs/m2_compute_aware_b12_4_s${SEED}"

python - <<PY
import json, sys
from pathlib import Path

rb_p = Path("outputs/m2_compute_aware_gen_b12_4_s0/metrics_gsm8k.json")
if not rb_p.exists():
    print(f"[gate] Missing {rb_p}; aborting Stage 1 seed={SEED}.")
    sys.exit(1)
rb = json.loads(rb_p.read_text())
rb_acc = float(rb["answer_accuracy"])

colar_7_p = Path("outputs/m2_colar_7mod_c5_s0/metrics_gsm8k.json")
colar_2_p = Path("outputs/full_p2a_colar_c5_cp6_s0/metrics_gsm8k.json")
if colar_7_p.exists():
    ref_acc = float(json.loads(colar_7_p.read_text())["answer_accuracy"])
    ref_name = "m2_colar_7mod_c5_s0"
elif colar_2_p.exists():
    ref_acc = float(json.loads(colar_2_p.read_text())["answer_accuracy"])
    ref_name = "full_p2a_colar_c5_cp6_s0"
else:
    ref_acc = 0.1423
    ref_name = "fallback_0.1423"

others = {
    "route_ap_r5": "outputs/m2_local_colar_gen_r5_s0/metrics_gsm8k.json",
    "route_a_lam0.02": "outputs/m2_res_colar_gen_r5_lam0.02_s0/metrics_gsm8k.json",
    "route_a_lam0.1": "outputs/m2_res_colar_gen_r5_lam0.1_s0/metrics_gsm8k.json",
    "route_a_lam0.5": "outputs/m2_res_colar_gen_r5_lam0.5_s0/metrics_gsm8k.json",
}
other_accs = {}
for k, p in others.items():
    fp = Path(p)
    if fp.exists():
        other_accs[k] = float(json.loads(fp.read_text())["answer_accuracy"])

margin = rb_acc - ref_acc
best_other_name = max(other_accs, key=other_accs.get) if other_accs else None
best_other_acc = other_accs[best_other_name] if best_other_name else 0.0

print(f"[gate] Route B s0 Test Ans = {rb_acc*100:.2f}% | Ref ({ref_name}) = {ref_acc*100:.2f}% | Margin = {margin*100:+.2f} pts")
if other_accs:
    summary = ", ".join(f"{k}={v*100:.2f}%" for k, v in other_accs.items())
    print(f"[gate] Other M2 s0 Test Ans: {summary}")

if margin < 0.08:
    print(f"[gate] FAIL: Route B margin ({margin*100:+.2f} pts) < +8.00 pts over {ref_name}. Aborting.")
    sys.exit(1)
if other_accs and rb_acc < best_other_acc:
    print(f"[gate] FAIL: Route B ({rb_acc*100:.2f}%) < {best_other_name} ({best_other_acc*100:.2f}%). Aborting.")
    sys.exit(1)
print("[gate] PASS: Route B won M2 s0 and cleared >= +8.00 pts. Launching Stage 1.")
PY

echo "================================================================="
echo " M2 Route B Stage 1 Confirmation (compute_aware 12/4, seed=${SEED})"
echo " Node: $(hostname) | GPU: V100 FP16 | Out: ${CODEC_OUT}"
echo "================================================================="

python -m dlm.train.train_llm_codec \
  --model-name "$MODEL" \
  --R 5 \
  --chunk-strategy compute_aware \
  --c-expr 12 \
  --c-res 4 \
  --d-z 256 \
  --epochs 3 \
  --batch-size 256 \
  --micro-batch-size 4 \
  --lr 1e-4 \
  --gate-threshold 0.95 \
  --seed "${SEED}" \
  --out-dir "$CODEC_OUT"

echo "================================================================="
echo " Completed M2 Route B Stage 1 (compute_aware b12_4, seed=${SEED})"
echo "================================================================="
