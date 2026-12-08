#!/bin/bash
#SBATCH --job-name=m1_colar_r1
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH -A allaccess
#SBATCH -p full
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=32G
#SBATCH --time=20:00:00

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
CODEC_CKPT="outputs/local_codec_r1_s0/codec_final.pt"
CODEC_METRICS="outputs/local_codec_r1_s0/codec_metrics.json"
GEN_OUT="outputs/local_colar_gen_r1_s0"

if [ ! -f "$CODEC_CKPT" ]; then
  echo "Error: Codec checkpoint $CODEC_CKPT not found!"
  exit 1
fi

python -c "
import json, sys
m = json.load(open('$CODEC_METRICS'))
print('Codec gate_passed =', m.get('gate_passed'), 'dev_step =', m['dev_ceiling']['step_exact_accuracy'])
if not m.get('gate_passed', False):
    print('Error: Codec reconstruction gate (<0.95) failed! Aborting Stage 2.')
    sys.exit(1)
"

echo "================================================================="
echo " M1 Stage 2: CoLaR-Recipe Generator targeting Chunk-Local R=1 Codec"
echo " Codec: ${CODEC_CKPT} | Node: $(hostname) | Out: ${GEN_OUT}"
echo "================================================================="

python -m dlm.train.train_colar_codec_gen \
  --codec-ckpt "$CODEC_CKPT" \
  --model-name "$MODEL" \
  --epochs 3 \
  --batch-size 256 \
  --micro-batch-size 4 \
  --eval-batch-size 32 \
  --max-n-latent-forward 160 \
  --lr 1e-4 \
  --seed 0 \
  --out-dir "$GEN_OUT"

echo "================================================================="
echo " Completed M1 Stage 2: CoLaR-Recipe Generator (Chunk-Local R=1)"
echo "================================================================="
