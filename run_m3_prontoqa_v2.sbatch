#!/bin/bash
#SBATCH --job-name=m3_pronto_v2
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
#SBATCH --time=08:00:00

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
TARGET_MODS="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"
TASK="${TASK:?Must set TASK: rb_s1 | rb_s2 | rap_s1 | rap_s2 | colar7 | colar_ca | codi | cot | nocot | mtp}"
OUT_PREFIX="${OUT_PREFIX:-m3_prontoqa_v2}"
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
    print(450); sys.exit(0)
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
    MAX_RUN_MIN=450
  fi
fi
MICRO_BS="${MICRO_BS:-}"
EVAL_BS="${EVAL_BS:-16}"

RESUME_ARGS=()
if [ "$RESUME" = "1" ]; then
  RESUME_ARGS+=(--resume)
fi
if [ "$MAX_RUN_MIN" != "0" ]; then
  RESUME_ARGS+=(--max-run-minutes "$MAX_RUN_MIN")
fi

# Belt-and-suspenders guard: require verified disjoint ProntoQA-NL audit PASS
python - <<'PY'
import json, sys
from pathlib import Path
p = Path("outputs/prontoqa_shortcut_audit.json")
if not p.exists():
    print("[guard] Missing outputs/prontoqa_shortcut_audit.json. Aborting.")
    sys.exit(1)
d = json.loads(p.read_text())
sd = d.get("split_disjointness", {})
if not d.get("shortcut_free") or not sd.get("disjoint_ok"):
    print(f"[guard] ProntoQA audit did not PASS: shortcut_free={d.get('shortcut_free')}, disjoint={sd}")
    sys.exit(1)
print(f"[guard] ProntoQA clean audit PASS (train_unique={sd['unique_counts']['train']}/{sd['counts']['train']}, overlaps={sd['overlaps']})")
PY

case "$TASK" in
  rb_s1)   _OUT_DIR="outputs/${OUT_PREFIX}_rb_codec_${EPOCHS}ep_s${SEED}" ;;
  rb_s2)   _OUT_DIR="outputs/${OUT_PREFIX}_rb_gen_${EPOCHS}ep_s${SEED}" ;;
  rap_s1)  _OUT_DIR="outputs/${OUT_PREFIX}_rap_codec_${EPOCHS}ep_s${SEED}" ;;
  rap_s2)  _OUT_DIR="outputs/${OUT_PREFIX}_rap_gen_${EPOCHS}ep_s${SEED}" ;;
  colar7)  _OUT_DIR="outputs/${OUT_PREFIX}_colar7_${EPOCHS}ep_s${SEED}" ;;
  colar_ca) _OUT_DIR="outputs/${OUT_PREFIX}_colar_ca_b12_4_${EPOCHS}ep_s${SEED}" ;;
  codi)    _OUT_DIR="outputs/${OUT_PREFIX}_codi_k6_${EPOCHS}ep_s${SEED}" ;;
  cot)     _OUT_DIR="outputs/${OUT_PREFIX}_cot_${EPOCHS}ep_s${SEED}" ;;
  nocot)   _OUT_DIR="outputs/${OUT_PREFIX}_nocot_${EPOCHS}ep_s${SEED}" ;;
  mtp)     _OUT_DIR="outputs/${OUT_PREFIX}_mtp_c5_${EPOCHS}ep_s${SEED}" ;;
  *)       echo "Unknown TASK: $TASK"; exit 1 ;;
esac

if [ "$RESUME" = "1" ] && [ -f "${_OUT_DIR}/summary.txt" ]; then
  echo "[skip] ${_OUT_DIR}/summary.txt already exists."
  exit 0
fi

echo "=== [m3_prontoqa_v2] TASK=${TASK} SEED=${SEED} EPOCHS=${EPOCHS} OUT=${_OUT_DIR} NODE=$(hostname) ==="

case "$TASK" in
  rb_s1)
    python -m dlm.train.train_llm_codec \
      --dataset prontoqa \
      --model-name "$MODEL" \
      --R 5 --chunk-strategy compute_aware --c-expr 12 --c-res 4 --d-z 256 \
      --epochs "$EPOCHS" --batch-size 256 --micro-batch-size 4 --lr 1e-4 --gate-threshold 0.95 \
      --seed "$SEED" --out-dir "$_OUT_DIR"
    ;;
  rb_s2)
    CODEC_DIR="outputs/${OUT_PREFIX}_rb_codec_${EPOCHS}ep_s${SEED}"
    python -c "import json,sys; m=json.load(open('${CODEC_DIR}/codec_metrics.json')); print('gate=',m['gate_passed'],'dev=',m['dev_ceiling']['step_exact_accuracy']); sys.exit(0 if m.get('gate_passed') else 1)"
    python -m dlm.train.train_colar_codec_gen \
      --dataset prontoqa \
      --codec-ckpt "${CODEC_DIR}/codec_final.pt" \
      --model-name "$MODEL" --target-modules "$TARGET_MODS" \
      --epochs "$EPOCHS" --batch-size 256 --micro-batch-size 2 --eval-batch-size "$EVAL_BS" --max-n-latent-forward 64 \
      --lr 1e-4 --seed "$SEED" --out-dir "$_OUT_DIR" \
      "${RESUME_ARGS[@]}"
    ;;
  rap_s1)
    python -m dlm.train.train_llm_codec \
      --dataset prontoqa \
      --model-name "$MODEL" \
      --R 5 --chunk-local --chunk-local-decode --d-z 256 \
      --epochs "$EPOCHS" --batch-size 256 --micro-batch-size 4 --lr 1e-4 --gate-threshold 0.95 \
      --seed "$SEED" --out-dir "$_OUT_DIR"
    ;;
  rap_s2)
    CODEC_DIR="outputs/${OUT_PREFIX}_rap_codec_${EPOCHS}ep_s${SEED}"
    python -c "import json,sys; m=json.load(open('${CODEC_DIR}/codec_metrics.json')); print('gate=',m['gate_passed'],'dev=',m['dev_ceiling']['step_exact_accuracy']); sys.exit(0 if m.get('gate_passed') else 1)"
    python -m dlm.train.train_colar_codec_gen \
      --dataset prontoqa \
      --codec-ckpt "${CODEC_DIR}/codec_final.pt" \
      --model-name "$MODEL" --target-modules "$TARGET_MODS" \
      --epochs "$EPOCHS" --batch-size 256 --micro-batch-size 2 --eval-batch-size "$EVAL_BS" --max-n-latent-forward 64 \
      --lr 1e-4 --seed "$SEED" --out-dir "$_OUT_DIR" \
      "${RESUME_ARGS[@]}"
    ;;
  colar7)
    python -m dlm.train.train_phase2_colar \
      --dataset prontoqa \
      --system colar --model-name "$MODEL" --c 5 --c-prime 6 --K 4 --refine-steps 4 \
      --epochs "$EPOCHS" --batch-size 256 --micro-batch-size 2 --eval-batch-size "$EVAL_BS" \
      --lr 1e-4 --seed "$SEED" --target-modules "$TARGET_MODS" \
      --out-dir "$_OUT_DIR" \
      "${RESUME_ARGS[@]}"
    ;;
  colar_ca)
    python -m dlm.train.train_phase2_colar \
      --dataset prontoqa \
      --system colar_compute_aware --model-name "$MODEL" --c 5 --chunk-strategy compute_aware --c-expr 12 --c-res 4 --max-cot-len 160 \
      --epochs "$EPOCHS" --batch-size 256 --micro-batch-size 2 --eval-batch-size "$EVAL_BS" \
      --lr 1e-4 --seed "$SEED" --target-modules "$TARGET_MODS" \
      --out-dir "$_OUT_DIR" \
      "${RESUME_ARGS[@]}"
    ;;
  codi)
    python -m dlm.train.train_codi \
      --recipe legacy \
      --dataset prontoqa \
      --model-name "$MODEL" --n-latents 6 --kd-weight 20.0 \
      --epochs "$EPOCHS" --batch-size 256 --micro-batch-size "${MICRO_BS:-2}" --eval-batch-size "$EVAL_BS" \
      --lr 8e-4 --seed "$SEED" --target-modules "$TARGET_MODS" \
      --out-dir "$_OUT_DIR" \
      "${RESUME_ARGS[@]}"
    ;;
  cot)
    python -m dlm.train.train_llm_baseline \
      --dataset prontoqa \
      --model-name "$MODEL" --mode cot --max-len 768 \
      --epochs "$EPOCHS" --batch-size 256 --micro-batch-size "${MICRO_BS:-4}" --eval-batch-size "$EVAL_BS" \
      --lr 1e-4 --seed "$SEED" \
      --out-dir "$_OUT_DIR" \
      "${RESUME_ARGS[@]}"
    ;;
  nocot)
    python -m dlm.train.train_llm_baseline \
      --dataset prontoqa \
      --model-name "$MODEL" --mode no_cot --max-len 768 \
      --epochs "$EPOCHS" --batch-size 256 --micro-batch-size "${MICRO_BS:-4}" --eval-batch-size "$EVAL_BS" \
      --lr 1e-4 --seed "$SEED" \
      --out-dir "$_OUT_DIR" \
      "${RESUME_ARGS[@]}"
    ;;
  mtp)
    python -m dlm.train.train_phase2_token_mtp \
      --dataset prontoqa \
      --model-name "$MODEL" --c 5 --mtp-hidden 1024 \
      --epochs "$EPOCHS" --batch-size 256 --micro-batch-size "${MICRO_BS:-2}" --eval-batch-size "$EVAL_BS" \
      --lr 1e-4 --seed "$SEED" --target-modules "$TARGET_MODS" \
      --out-dir "$_OUT_DIR" \
      "${RESUME_ARGS[@]}"
    ;;
esac
