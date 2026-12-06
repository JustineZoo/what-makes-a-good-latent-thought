#!/bin/bash
#SBATCH --job-name=m2_colar7_c5
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH -A allaccess
#SBATCH -p full
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:v100:1
#SBATCH --mem=32G
#SBATCH --time=18:00:00
#SBATCH --array=0-2%3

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
SEED="${SLURM_ARRAY_TASK_ID}"
OUT="outputs/m2_colar_7mod_c5_s${SEED}"

echo "================================================================="
echo " M2 Matched CoLaR c=5 Reference (7-module LoRA, seed=${SEED})"
echo " Node: $(hostname) | Targets: ${TARGET_MODS} | Out: ${OUT}"
echo "================================================================="

python -m dlm.train.train_phase2_colar \
  --system colar \
  --model-name "$MODEL" \
  --c 5 \
  --c-prime 6 \
  --K 4 \
  --refine-steps 4 \
  --epochs 3 \
  --batch-size 256 \
  --micro-batch-size 4 \
  --eval-batch-size 32 \
  --lr 1e-4 \
  --seed "${SEED}" \
  --target-modules "${TARGET_MODS}" \
  --out-dir "${OUT}"

python - <<PY
import json
from pathlib import Path
import torch
from dlm.data.gsm8k_aug import load_gsm8k_aug_splits
from dlm.eval.eval_phase2_suite import benchmark_bs1_latency
from dlm.train.train_phase2_colar import build_colar_model

out_dir = Path("${OUT}")
ckpt = torch.load(out_dir / "colar_final.pt", map_location="cpu", weights_only=False)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device.type == "cuda" else torch.float32)

mods = [m.strip() for m in "${TARGET_MODS}".split(",") if m.strip()]
model = build_colar_model(
    model_name="$MODEL",
    system="colar",
    c=5,
    c_prime=6,
    K=4,
    refine_steps=4,
    lora_r=128,
    lora_alpha=32,
    base_dtype=dtype,
    device=device,
    gradient_checkpointing=False,
    target_modules=mods,
)
model.load_state_dict(ckpt["state_dict"], strict=False)
splits = load_gsm8k_aug_splits(mode="cot", seed=${SEED})
eff = benchmark_bs1_latency(model, splits["test"][:200], is_mtp=False)
(out_dir / "efficiency_gsm8k.json").write_text(json.dumps(eff, indent=2))
print(f"[efficiency bs=1, n=200] {eff}")
PY

echo "================================================================="
echo " Completed M2 Matched CoLaR c=5 (7-module LoRA, seed=${SEED})"
echo "================================================================="
