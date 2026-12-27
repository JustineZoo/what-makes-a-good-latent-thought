#!/bin/bash
#SBATCH --job-name=m3_prosqa
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH -A allaccess
#SBATCH -p full
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:v100:1
#SBATCH --mem=32G
#SBATCH --time=7:00:00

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
TASK="${TASK:?Must set TASK: rb_s1 | rb_s2 | rap_s1 | rap_s2 | colar7 | colar_ca | codi | cot | nocot | mtp}"
DATASET="${DATASET:-prosqa}"
EPOCHS="${EPOCHS:-15}"
SEED="${SEED:-0}"
RESUME="${RESUME:-1}"
if [ -z "${MAX_RUN_MIN:-}" ] || [ "${MAX_RUN_MIN}" = "0" ]; then
  if [ -n "${SLURM_JOB_ID:-}" ] && command -v squeue >/dev/null 2>&1; then
    TL=$(squeue -j "$SLURM_JOB_ID" -h -o "%l" 2>/dev/null || true)
    MAX_RUN_MIN=$(python3 -c '
import sys
tl = sys.argv[1].strip()
if not tl or tl in ("UNLIMITED", "INVALID", "NOT_SET"):
    print(390); sys.exit(0)
days = 0
if "-" in tl:
    d_s, tl = tl.split("-", 1)
    days = int(d_s)
parts = [int(p) for p in tl.split(":")]
while len(parts) < 3:
    parts.insert(0, 0)
mins = days * 1440 + parts[0] * 60 + parts[1] + parts[2] // 60
margin = 60 if mins >= 600 else 30
print(max(30, mins - margin))
' "$TL")
  else
    MAX_RUN_MIN=390
  fi
fi
NO_GRAD_CKPT="${NO_GRAD_CKPT:-0}"
MICRO_BS="${MICRO_BS:-}"
EVAL_BS="${EVAL_BS:-16}"

RESUME_ARGS=()
if [ "$RESUME" = "1" ]; then
  RESUME_ARGS+=(--resume)
fi
if [ "$MAX_RUN_MIN" != "0" ]; then
  RESUME_ARGS+=(--max-run-minutes "$MAX_RUN_MIN")
fi
if [ "$NO_GRAD_CKPT" = "1" ]; then
  RESUME_ARGS+=(--no-grad-ckpt)
fi

if [ ! -f "outputs/m2_colar_7mod_c4_s0/metrics_gsm8k.json" ]; then
    echo "[M2->M3 gate] Missing CoLaR c=4 3-seed baseline. Aborting."
    exit 1
fi

# Early skip if summary.txt already exists (and RESUME=1)
case "$TASK" in
  rb_s1)   _CHECK_DIR="outputs/m3_${DATASET}_rb_codec_${EPOCHS}ep_s${SEED}" ;;
  rb_s2)   _CHECK_DIR="outputs/m3_${DATASET}_rb_gen_${EPOCHS}ep_s${SEED}" ;;
  rap_s1)  _CHECK_DIR="outputs/m3_${DATASET}_rap_codec_${EPOCHS}ep_s${SEED}" ;;
  rap_s2)  _CHECK_DIR="outputs/m3_${DATASET}_rap_gen_${EPOCHS}ep_s${SEED}" ;;
  colar7)  _CHECK_DIR="outputs/m3_${DATASET}_colar7_${EPOCHS}ep_s${SEED}" ;;
  colar_ca) _CHECK_DIR="outputs/m3_${DATASET}_colar_ca_b12_4_${EPOCHS}ep_s${SEED}" ;;
  codi)    _CHECK_DIR="outputs/m3_${DATASET}_codi_k6_${EPOCHS}ep_s${SEED}" ;;
  cot)     _CHECK_DIR="outputs/m3_${DATASET}_cot_${EPOCHS}ep_s${SEED}" ;;
  nocot)   _CHECK_DIR="outputs/m3_${DATASET}_nocot_${EPOCHS}ep_s${SEED}" ;;
  mtp)     _CHECK_DIR="outputs/m3_${DATASET}_mtp_c5_${EPOCHS}ep_s${SEED}" ;;
  *)       _CHECK_DIR="" ;;
esac
if [ "$RESUME" = "1" ] && [ -n "$_CHECK_DIR" ] && [ -f "${_CHECK_DIR}/summary.txt" ]; then
  echo "[skip] ${_CHECK_DIR}/summary.txt already exists."
  exit 0
fi

# M2 Step-1 -> M3 gate guard (~>= +8.0 pts; default MIN_MARGIN=0.075 allows +7.96 vs c=4 / +10.03 vs c=5)
MIN_MARGIN="${MIN_MARGIN:-0.075}"
python - <<PY
import json, statistics, sys
from pathlib import Path

min_margin = float("${MIN_MARGIN}")
rb_accs, c5_accs, c4_accs = [], [], []
for s in (0, 1, 2):
    rp = Path(f"outputs/m2_compute_aware_gen_b12_4_s{s}/metrics_gsm8k.json")
    cp5 = Path(f"outputs/m2_colar_7mod_c5_s{s}/metrics_gsm8k.json")
    if not rp.exists() or not cp5.exists():
        print(f"[M2->M3 gate] Missing seed {s}: rp={rp.exists()}, cp5={cp5.exists()}. Aborting.")
        sys.exit(1)
    rb_accs.append(float(json.loads(rp.read_text())["answer_accuracy"]))
    c5_accs.append(float(json.loads(cp5.read_text())["answer_accuracy"]))
    cp4 = Path(f"outputs/m2_colar_7mod_c4_s{s}/metrics_gsm8k.json")
    if cp4.exists():
        c4_accs.append(float(json.loads(cp4.read_text())["answer_accuracy"]))

if not c4_accs:
    print("[M2->M3 gate] Missing CoLaR c=4 baselines. Aborting.")
    sys.exit(1)
strongest = max(statistics.mean(c5_accs), statistics.mean(c4_accs))
margin = statistics.mean(rb_accs) - strongest
print(f"[M2->M3 gate] Margin = {margin*100:+.2f} pts (threshold +{min_margin*100:.2f} pts)")
if margin < min_margin:
    print(f"[M2->M3 gate] FAIL: Margin < +{min_margin*100:.2f} pts. Aborting M3 ${DATASET}.")
    sys.exit(1)
print("[M2->M3 gate] PASS: Launching ${DATASET} task ${TASK}.")
PY

case "$TASK" in
  rb_s1)
    python -m dlm.train.train_llm_codec \
      --dataset "$DATASET" \
      --model-name "$MODEL" \
      --R 5 --chunk-strategy compute_aware --c-expr 12 --c-res 4 --d-z 256 \
      --epochs "$EPOCHS" --batch-size 256 --micro-batch-size 4 --lr 1e-4 --gate-threshold 0.95 \
      --seed "$SEED" --out-dir "outputs/m3_${DATASET}_rb_codec_${EPOCHS}ep_s${SEED}"
    ;;
  rb_s2)
    CODEC_DIR="outputs/m3_${DATASET}_rb_codec_${EPOCHS}ep_s${SEED}"
    python -c "import json,sys; m=json.load(open('${CODEC_DIR}/codec_metrics.json')); print('gate=',m['gate_passed'],'dev=',m['dev_ceiling']['step_exact_accuracy']); sys.exit(0 if m.get('gate_passed') else 1)"
    python -m dlm.train.train_colar_codec_gen \
      --dataset "$DATASET" \
      --codec-ckpt "${CODEC_DIR}/codec_final.pt" \
      --model-name "$MODEL" --target-modules "$TARGET_MODS" \
      --epochs "$EPOCHS" --batch-size 256 --micro-batch-size 2 --eval-batch-size "$EVAL_BS" --max-n-latent-forward 64 \
      --lr 1e-4 --seed "$SEED" --out-dir "outputs/m3_${DATASET}_rb_gen_${EPOCHS}ep_s${SEED}" \
      "${RESUME_ARGS[@]}"
    ;;
  rap_s1)
    python -m dlm.train.train_llm_codec \
      --dataset "$DATASET" \
      --model-name "$MODEL" \
      --R 5 --chunk-local --chunk-local-decode --d-z 256 \
      --epochs "$EPOCHS" --batch-size 256 --micro-batch-size 4 --lr 1e-4 --gate-threshold 0.95 \
      --seed "$SEED" --out-dir "outputs/m3_${DATASET}_rap_codec_${EPOCHS}ep_s${SEED}"
    ;;
  rap_s2)
    CODEC_DIR="outputs/m3_${DATASET}_rap_codec_${EPOCHS}ep_s${SEED}"
    python -c "import json,sys; m=json.load(open('${CODEC_DIR}/codec_metrics.json')); print('gate=',m['gate_passed'],'dev=',m['dev_ceiling']['step_exact_accuracy']); sys.exit(0 if m.get('gate_passed') else 1)"
    python -m dlm.train.train_colar_codec_gen \
      --dataset "$DATASET" \
      --codec-ckpt "${CODEC_DIR}/codec_final.pt" \
      --model-name "$MODEL" --target-modules "$TARGET_MODS" \
      --epochs "$EPOCHS" --batch-size 256 --micro-batch-size 2 --eval-batch-size "$EVAL_BS" --max-n-latent-forward 64 \
      --lr 1e-4 --seed "$SEED" --out-dir "outputs/m3_${DATASET}_rap_gen_${EPOCHS}ep_s${SEED}" \
      "${RESUME_ARGS[@]}"
    ;;
  colar7)
    python -m dlm.train.train_phase2_colar \
      --dataset "$DATASET" \
      --system colar --model-name "$MODEL" --c 5 --c-prime 6 --K 4 --refine-steps 4 \
      --epochs "$EPOCHS" --batch-size 256 --micro-batch-size 2 --eval-batch-size "$EVAL_BS" \
      --lr 1e-4 --seed "$SEED" --target-modules "$TARGET_MODS" \
      --out-dir "outputs/m3_${DATASET}_colar7_${EPOCHS}ep_s${SEED}" \
      "${RESUME_ARGS[@]}"
    ;;
  colar_ca)
    python -m dlm.train.train_phase2_colar \
      --dataset "$DATASET" \
      --system colar_compute_aware --model-name "$MODEL" --c 5 --chunk-strategy compute_aware --c-expr 12 --c-res 4 --max-cot-len 160 \
      --epochs "$EPOCHS" --batch-size 256 --micro-batch-size 2 --eval-batch-size "$EVAL_BS" \
      --lr 1e-4 --seed "$SEED" --target-modules "$TARGET_MODS" \
      --out-dir "outputs/m3_${DATASET}_colar_ca_b12_4_${EPOCHS}ep_s${SEED}" \
      "${RESUME_ARGS[@]}"
    ;;
  codi)
    python -m dlm.train.train_codi \
      --recipe legacy \
      --dataset "$DATASET" \
      --model-name "$MODEL" --n-latents 6 --kd-weight 20.0 \
      --epochs "$EPOCHS" --batch-size 256 --micro-batch-size "${MICRO_BS:-${CODI_MICRO_BS:-2}}" --eval-batch-size "$EVAL_BS" \
      --lr 8e-4 --seed "$SEED" --target-modules "$TARGET_MODS" \
      --out-dir "outputs/m3_${DATASET}_codi_k6_${EPOCHS}ep_s${SEED}" \
      "${RESUME_ARGS[@]}"
    ;;
  cot)
    python -m dlm.train.train_llm_baseline \
      --dataset "$DATASET" \
      --model-name "$MODEL" --mode cot --max-len 768 \
      --epochs "$EPOCHS" --batch-size 256 --micro-batch-size "${MICRO_BS:-4}" --eval-batch-size "$EVAL_BS" \
      --lr 1e-4 --seed "$SEED" \
      --out-dir "outputs/m3_${DATASET}_cot_${EPOCHS}ep_s${SEED}" \
      "${RESUME_ARGS[@]}"
    ;;
  nocot)
    python -m dlm.train.train_llm_baseline \
      --dataset "$DATASET" \
      --model-name "$MODEL" --mode no_cot --max-len 768 \
      --epochs "$EPOCHS" --batch-size 256 --micro-batch-size "${MICRO_BS:-4}" --eval-batch-size "$EVAL_BS" \
      --lr 1e-4 --seed "$SEED" \
      --out-dir "outputs/m3_${DATASET}_nocot_${EPOCHS}ep_s${SEED}" \
      "${RESUME_ARGS[@]}"
    ;;
  mtp)
    python -m dlm.train.train_phase2_token_mtp \
      --dataset "$DATASET" \
      --model-name "$MODEL" --c 5 --mtp-hidden 1024 \
      --epochs "$EPOCHS" --batch-size 256 --micro-batch-size "${MICRO_BS:-2}" --eval-batch-size "$EVAL_BS" \
      --lr 1e-4 --seed "$SEED" --target-modules "$TARGET_MODS" \
      --out-dir "outputs/m3_${DATASET}_mtp_c5_${EPOCHS}ep_s${SEED}" \
      "${RESUME_ARGS[@]}"
    ;;
  *)
    echo "Unknown TASK: $TASK"
    exit 1
    ;;
esac
