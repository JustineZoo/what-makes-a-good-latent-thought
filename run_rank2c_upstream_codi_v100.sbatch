#!/bin/bash
#SBATCH --job-name=r2c_up_pq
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
#SBATCH --time=06:00:00

set -euo pipefail
module load cuda/12.6
source ~/.venvs/dlm/bin/activate
REPO_DIR="$HOME/what-makes-a-good-latent-thought"
cd "$REPO_DIR"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export WANDB_DISABLED=true

SCRATCH_ROOT="/mnt/beegfs/bulk/mirror/jsz45/gt_audit_tmp"
EXP_TAG="${EXP_TAG:-step2c_upstream_10ep_lr8e4_s0}"
EPOCHS="${EPOCHS:-10}"
LR="${LR:-8e-4}"
KD_FACTOR="${KD_FACTOR:-20}"
SEED="${SEED:-0}"
MICRO_BS="${MICRO_BS:-4}"
GRAD_ACCUM="${GRAD_ACCUM:-32}"
WARMUP_STEPS="${WARMUP_STEPS:-21}"

OUT_SCRATCH="${SCRATCH_ROOT}/${EXP_TAG}"
OUT_DIAG="${REPO_DIR}/outputs/rank2_prontoqa_codi_diag_20261227/${EXP_TAG}"
mkdir -p "$OUT_SCRATCH" "$OUT_DIAG" /tmp/gt_audit

# Unpack pinned zhenyi4/codi commit 2c23146 strictly into /tmp/gt_audit/codi (offline-safe)
rm -rf /tmp/gt_audit/codi
tar -xzf /mnt/beegfs/bulk/mirror/jsz45/cache/huggingface/hub/codi_2c23146.tar.gz -C /tmp/gt_audit
ACTUAL_SHA=$(git -C /tmp/gt_audit/codi rev-parse HEAD)
echo "[r2c] zhenyi4/codi commit=$ACTUAL_SHA | EXP_TAG=$EXP_TAG | ep=$EPOCHS lr=$LR kd=$KD_FACTOR seed=$SEED eff_bs=$((MICRO_BS*GRAD_ACCUM))"
test "$ACTUAL_SHA" = "2c2314662c63e9f482ebc46614ffe9af17a241e5"

python3 -m scripts.rank2c_upstream_codi_launcher \
  --codi-repo /tmp/gt_audit/codi \
  --train-json "$REPO_DIR/data/prontoqa/prontoqa_train.json" \
  --loss-log-jsonl "$OUT_DIAG/train_log.jsonl" \
  --cast-trainable-fp32 \
  -- \
  --output_dir "$OUT_SCRATCH" \
  --expt_name "$EXP_TAG" \
  --logging_steps 10 \
  --model_name_or_path /mnt/beegfs/bulk/mirror/jsz45/colar/models/llms/Llama-3.2-1B-Instruct \
  --data_name prontoqa \
  --seed "$SEED" \
  --model_max_length 512 \
  --per_device_train_batch_size "$MICRO_BS" \
  --gradient_accumulation_steps "$GRAD_ACCUM" \
  --fp16 \
  --bf16 False \
  --num_train_epochs "$EPOCHS" \
  --learning_rate "$LR" \
  --max_grad_norm 2.0 \
  --use_lora True \
  --lora_r 128 --lora_alpha 32 --lora_init \
  --save_strategy no \
  --save_total_limit 1 \
  --weight_decay 0.1 \
  --warmup_steps "$WARMUP_STEPS" \
  --lr_scheduler_type cosine \
  --do_train \
  --report_to none \
  --num_latent 6 \
  --logging_strategy steps \
  --use_prj True \
  --prj_dim 2048 \
  --prj_dropout 0.0 \
  --distill_loss_div_std True \
  --exp_mode False \
  --remove_eos True \
  --distill_loss_factor "$KD_FACTOR" \
  --print_ref_model_stats True

CKPT_BIN=$(find "$OUT_SCRATCH" -name "pytorch_model.bin" | head -n 1)
echo "[r2c] Found trained checkpoint: $CKPT_BIN"
if [ -n "$CKPT_BIN" ]; then
  python3 -m scripts.rank2b_eval_dilgren_prontoqa_codi \
    --ckpt "$CKPT_BIN" \
    --ours-test "$REPO_DIR/data/prontoqa/prontoqa_test.json" \
    --dilgren-test /mnt/beegfs/bulk/mirror/jsz45/cache/huggingface/hub/dilgren_llama32_1b_prontoqa_codi/dilgren_prontoqa_test.json \
    --out-dir "$OUT_DIAG" \
    --batch-size 16
fi
