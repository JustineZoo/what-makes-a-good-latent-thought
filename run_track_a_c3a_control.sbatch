#!/bin/bash
#SBATCH --job-name=ta_c3a_ctrl
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH -A allaccess
#SBATCH -p full
#SBATCH --gres=gpu:v100:1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --array=0-5

set -e
module load cuda/12.6
source ~/.venvs/dlm/bin/activate
cd $HOME/what-makes-a-good-latent-thought
mkdir -p logs outputs

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_DISABLE_NATIVE_JIT=1
export PYTHONUNBUFFERED=1

ID=$SLURM_ARRAY_TASK_ID
SEED=$(( ID % 3 ))
CTRL=$(( ID / 3 ))

if [ "$CTRL" -eq 0 ]; then
  KIND="ar_bighead"
  EXTRA="--head-hidden 6 --head-depth 5"
else
  KIND="ar_2pass"
  EXTRA="--two-pass"
fi

OUT="outputs/gen_${KIND}_bbh_r32_25k_s${SEED}.pt"

if [ ! -f "$OUT" ]; then
  python -m dlm.train.train_generator \
    --ae outputs/ae_bbh_r32_k8.pt --gen ar $EXTRA \
    --task bbh_shuffled_objects --task-n 5 --task-max-depth 8 --answer-mode trace \
    --depths 1 2 4 8 --steps 25000 --batch-size 128 --lr 3e-4 --seed "$SEED" --out "$OUT"
fi

python -c "
import numpy as np
from dlm.eval.accuracy import load_generator, eval_concept_generator, _task_from_meta
gen, ae, _, meta = load_generator(\"$OUT\", device=\"cuda\")
task = _task_from_meta(meta)
n_params = meta.get(\"n_params\", sum(p.numel() for p in gen.parameters()))
lines = [f\"=== Track A C3a Control: $KIND (BBH R32K8, 25k, seed=$SEED, params={n_params/1e6:.2f}M) ===\"]
for d in [1, 2, 4, 8]:
    rec = [eval_concept_generator(gen, ae, task, depths=[d], n_per_depth=2048, seed=s, device=\"cuda\")[d]*100 for s in [12345,12346,12347]]
    line = f\"Depth {d}: {np.mean(rec):6.2f}% +/- {np.std(rec):4.2f}%\"
    print(line); lines.append(line)
open(\"outputs/ta_${KIND}_bbh_r32_25k_s${SEED}.txt\", \"w\").write(\"\n\".join(lines) + \"\n\")
"
