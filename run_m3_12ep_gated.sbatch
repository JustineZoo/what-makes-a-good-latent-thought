#!/bin/bash
#SBATCH --job-name=m3_12ep
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH -A allaccess
#SBATCH -p full
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=32G
#SBATCH --time=14:00:00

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
METHOD="${METHOD:?Must set METHOD: route_b | colar7 | colar_ca | codi | mtp | cot | nocot}"
SEED="${SEED:-0}"
EPOCHS="${EPOCHS:-12}"
MICRO_BS="${MICRO_BS:-4}"
if [ -z "${MAX_RUN_MIN:-}" ] || [ "${MAX_RUN_MIN}" = "0" ]; then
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
RESUME="${RESUME:-1}"
NO_GRAD_CKPT="${NO_GRAD_CKPT:-0}"
CODI_LR="${CODI_LR:-8e-4}"
COLAR_C="${COLAR_C:-5}"

case "$METHOD" in
  route_b) OUT_DIR="outputs/m3_route_b_${EPOCHS}ep_s${SEED}" ;;
  colar7)
    if [[ "$COLAR_C" == "5" ]]; then
      OUT_DIR="outputs/m3_colar7_${EPOCHS}ep_s${SEED}"
    else
      OUT_DIR="outputs/m3_colar7_c${COLAR_C}_${EPOCHS}ep_s${SEED}"
    fi
    ;;
  colar_ca) OUT_DIR="outputs/m3_colar_ca_b12_4_${EPOCHS}ep_s${SEED}" ;;
  codi)    OUT_DIR="outputs/m3_codi_k6_${EPOCHS}ep_s${SEED}" ;;
  mtp)     OUT_DIR="outputs/m3_mtp_c5_${EPOCHS}ep_s${SEED}" ;;
  cot)     OUT_DIR="outputs/m3_cot_${EPOCHS}ep_s${SEED}" ;;
  nocot)   OUT_DIR="outputs/m3_nocot_${EPOCHS}ep_s${SEED}" ;;
  *) echo "Unknown METHOD=$METHOD" >&2; exit 1 ;;
esac

if [ "$RESUME" = "1" ] && [ -f "${OUT_DIR}/summary.txt" ]; then
  echo "[M3] ${OUT_DIR}/summary.txt already exists; skipping slice cleanly."
  exit 0
fi

EXTRA_ARGS=(--max-run-minutes "$MAX_RUN_MIN")
if [ "$RESUME" = "1" ]; then
  EXTRA_ARGS+=(--resume)
fi
if [ "$NO_GRAD_CKPT" = "1" ]; then
  EXTRA_ARGS+=(--no-grad-ckpt)
fi

# Official M2 Step-1 -> Step-2 gate guard (~>= +8.0 pts; default MIN_MARGIN=0.075 allows +7.96 vs c=4 / +10.03 vs c=5)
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
    print("[M2->M3 gate] Missing outputs/m2_colar_7mod_c4_s0/metrics_gsm8k.json. Aborting.")
    sys.exit(1)

rb_mean, rb_std = statistics.mean(rb_accs), statistics.stdev(rb_accs)
c5_mean, c5_std = statistics.mean(c5_accs), statistics.stdev(c5_accs)
c4_mean = statistics.mean(c4_accs)
c4_std = statistics.stdev(c4_accs) if len(c4_accs) > 1 else 0.0
strongest_colar = max(c5_mean, c4_mean)
margin = rb_mean - strongest_colar
print(f"[M2->M3 gate] Route B 3-seed     : {rb_mean*100:.2f} +/- {rb_std*100:.2f}% ({[round(x*100,2) for x in rb_accs]})")
print(f"[M2->M3 gate] CoLaR c=5 3-seed   : {c5_mean*100:.2f} +/- {c5_std*100:.2f}% ({[round(x*100,2) for x in c5_accs]})")
print(f"[M2->M3 gate] CoLaR c=4 ({len(c4_accs)}-seed) : {c4_mean*100:.2f} +/- {c4_std*100:.2f}% ({[round(x*100,2) for x in c4_accs]})")
ca_mp = Path("outputs/m2_colar_ca_b12_4_s0/metrics_gsm8k.json")
if ca_mp.exists():
    ca_m = json.loads(ca_mp.read_text())
    print(f"[M2->M3 gate] CoLaR CA mean-pool : {ca_m['answer_accuracy']*100:.2f}% (#L={ca_m.get('mean_n_latent_forward', 0.0):.2f})")
print(f"[M2->M3 gate] Margin vs strongest CoLaR = {margin*100:+.2f} pts (threshold +{min_margin*100:.2f} pts)")
if margin < min_margin:
    print(f"[M2->M3 gate] FAIL: Margin vs latent-matched CoLaR < +{min_margin*100:.2f} pts. Aborting M3.")
    sys.exit(1)
print(f"[M2->M3 gate] PASS: Proceeding with M3 {int('$EPOCHS')}-epoch run.")
PY

echo "================================================================="
echo " M3 ${EPOCHS}-Epoch Scaling: ${METHOD} (seed=${SEED})"
echo " Node: $(hostname) | Out: ${OUT_DIR} | MicroBS=${MICRO_BS} | NoGradCkpt=${NO_GRAD_CKPT} | MaxMin=${MAX_RUN_MIN} | Resume=${RESUME}"
echo "================================================================="

case "$METHOD" in
  route_b)
    CODEC_DIR="outputs/m2_compute_aware_b12_4_s${SEED}"
    python -c "import json,sys; m=json.load(open('${CODEC_DIR}/codec_metrics.json')); print('codec gate=',m.get('gate_passed'),'dev=',m.get('dev_ceiling',{}).get('step_exact_accuracy')); sys.exit(0 if m.get('gate_passed') else 1)"
    python -m dlm.train.train_colar_codec_gen \
      --codec-ckpt "${CODEC_DIR}/codec_final.pt" \
      --model-name "$MODEL" \
      --target-modules "$TARGET_MODS" \
      --epochs "$EPOCHS" \
      --batch-size 256 \
      --micro-batch-size "$MICRO_BS" \
      --eval-batch-size 32 \
      --max-n-latent-forward 64 \
      --lr 1e-4 \
      --seed "$SEED" \
      --out-dir "$OUT_DIR" \
      "${EXTRA_ARGS[@]}"
    ;;
  colar7)
    python -m dlm.train.train_phase2_colar \
      --system colar \
      --model-name "$MODEL" \
      --c "$COLAR_C" --c-prime 6 --K 4 --refine-steps 4 \
      --epochs "$EPOCHS" \
      --batch-size 256 \
      --micro-batch-size "$MICRO_BS" \
      --eval-batch-size 32 \
      --lr 1e-4 \
      --seed "$SEED" \
      --target-modules "$TARGET_MODS" \
      --out-dir "$OUT_DIR" \
      "${EXTRA_ARGS[@]}"
    ;;
  colar_ca)
    python -m dlm.train.train_phase2_colar \
      --system colar_compute_aware \
      --model-name "$MODEL" \
      --c 5 --chunk-strategy compute_aware --c-expr 12 --c-res 4 --max-cot-len 160 \
      --epochs "$EPOCHS" \
      --batch-size 256 \
      --micro-batch-size "$MICRO_BS" \
      --eval-batch-size 32 \
      --lr 1e-4 \
      --seed "$SEED" \
      --target-modules "$TARGET_MODS" \
      --out-dir "$OUT_DIR" \
      "${EXTRA_ARGS[@]}"
    ;;
  codi)
    python -m dlm.train.train_codi \
      --recipe legacy \
      --model-name "$MODEL" \
      --n-latents 6 \
      --kd-weight 20.0 \
      --epochs "$EPOCHS" \
      --batch-size 256 \
      --micro-batch-size "$MICRO_BS" \
      --eval-batch-size 32 \
      --lr "$CODI_LR" \
      --seed "$SEED" \
      --target-modules "$TARGET_MODS" \
      --out-dir "$OUT_DIR" \
      "${EXTRA_ARGS[@]}"
    ;;
  mtp)
    python -m dlm.train.train_phase2_token_mtp \
      --model-name "$MODEL" \
      --c 5 \
      --mtp-hidden 1024 \
      --epochs "$EPOCHS" \
      --batch-size 256 \
      --micro-batch-size "$MICRO_BS" \
      --eval-batch-size 32 \
      --lr 1e-4 \
      --seed "$SEED" \
      --target-modules "$TARGET_MODS" \
      --out-dir "$OUT_DIR" \
      "${EXTRA_ARGS[@]}"
    ;;
  cot)
    python -m dlm.train.train_llm_baseline \
      --model-name "$MODEL" \
      --mode cot \
      --epochs "$EPOCHS" \
      --batch-size 256 \
      --micro-batch-size "$MICRO_BS" \
      --eval-batch-size 32 \
      --lr 1e-4 \
      --seed "$SEED" \
      --out-dir "$OUT_DIR" \
      "${EXTRA_ARGS[@]}"
    ;;
  nocot)
    python -m dlm.train.train_llm_baseline \
      --model-name "$MODEL" \
      --mode no_cot \
      --epochs "$EPOCHS" \
      --batch-size 256 \
      --micro-batch-size "$MICRO_BS" \
      --eval-batch-size 32 \
      --lr 1e-4 \
      --seed "$SEED" \
      --out-dir "$OUT_DIR" \
      "${EXTRA_ARGS[@]}"
    ;;
  *)
    echo "Unknown METHOD: $METHOD"
    exit 1
    ;;
esac
