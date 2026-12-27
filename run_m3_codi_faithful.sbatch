#!/bin/bash
#SBATCH --job-name=m3_codi_f
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH -A allaccess
#SBATCH -p full
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=32G
#SBATCH --time=14:00:00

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
DATASET="${DATASET:?Must set DATASET: gsm8k | prosqa | prontoqa}"
EPOCHS="${EPOCHS:-10}"
SEED="${SEED:-0}"
MICRO_BS="${MICRO_BS:-8}"
EVAL_BS="${EVAL_BS:-32}"
NO_GRAD_CKPT="${NO_GRAD_CKPT:-1}"
RESUME="${RESUME:-1}"
if [ -z "${MAX_RUN_MIN:-}" ] || [ "${MAX_RUN_MIN}" = "0" ]; then
  # Derive safe budget from SLURM walltime (30-60 min margin) when MAX_RUN_MIN is unset/0
  if [ -n "${SLURM_JOB_ID:-}" ] && command -v squeue >/dev/null 2>&1; then
    TL=$(squeue -j "$SLURM_JOB_ID" -h -o "%l" 2>/dev/null || true)
    MAX_RUN_MIN=$(python3 -c '
import sys
tl = sys.argv[1].strip()
if not tl or tl in ("UNLIMITED", "INVALID", "NOT_SET"):
    print(780); sys.exit(0)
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
    MAX_RUN_MIN=780
  fi
fi
OUT_DIR="${OUT_DIR:-outputs/m3_${DATASET}_codi_faithful_k6_${EPOCHS}ep_s${SEED}}"

if [ "$DATASET" = "prontoqa" ]; then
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
fi

if [ "$RESUME" = "1" ] && [ -f "${OUT_DIR}/summary.txt" ]; then
  echo "[M3-CODI-faithful] ${OUT_DIR}/summary.txt already exists; skipping slice cleanly."
  exit 0
fi

EXTRA_ARGS=()
if [ "$RESUME" = "1" ]; then
  EXTRA_ARGS+=(--resume)
fi
if [ "$MAX_RUN_MIN" != "0" ]; then
  EXTRA_ARGS+=(--max-run-minutes "$MAX_RUN_MIN")
fi
if [ "$NO_GRAD_CKPT" = "1" ]; then
  EXTRA_ARGS+=(--no-grad-ckpt)
fi

python -m dlm.train.train_codi \
  --recipe faithful \
  --dataset "$DATASET" \
  --model-name "$MODEL" \
  --n-latents 6 \
  --kd-weight 20.0 \
  --epochs "$EPOCHS" \
  --micro-batch-size "$MICRO_BS" \
  --eval-batch-size "$EVAL_BS" \
  --lr 8e-4 \
  --seed "$SEED" \
  --target-modules "$TARGET_MODS" \
  --out-dir "$OUT_DIR" \
  "${EXTRA_ARGS[@]}"
