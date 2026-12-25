#!/bin/bash
#SBATCH --job-name=causal_audit
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH -A allaccess
#SBATCH -p full
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=48G
#SBATCH --time=04:00:00

set -euo pipefail

module load cuda/12.6
source ~/.venvs/dlm/bin/activate
cd "$HOME/what-makes-a-good-latent-thought"
mkdir -p logs outputs/causal_audit

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

MODEL="/mnt/beegfs/bulk/mirror/jsz45/colar/models/llms/Llama-3.2-1B-Instruct"
OUT_DIR="outputs/causal_audit"

TASK="${1:-all}"

echo "================================================================="
echo " Causal Structure & Counterfactual Audit (s0, task=$TASK)"
echo " JobID=${SLURM_JOB_ID:-local} | Node=$(hostname)"
echo " GPU=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -n 1)"
echo "================================================================="

run_step() {
  local mode="$1"
  local mkey="$2"
  shift 2
  echo ""
  echo ">>> [$(date -u +%Y-%m-%dT%H:%M:%SZ)] mode=$mode model=$mkey extra=$*"
  python -m scripts.causal_latent_eval \
    --mode "$mode" \
    --model "$mkey" \
    --model-name "$MODEL" \
    --out-dir "$OUT_DIR" \
    --require-bf16 \
    "$@"
}

case "$TASK" in
  gsm8k_cache)
    for m in gsm8k_route_b gsm8k_cot gsm8k_codi gsm8k_colar_ca gsm8k_colar_c5; do
      run_step cache "$m"
      run_step smoke "$m" --n 16
    done
    ;;
  prosqa_cache)
    for m in prosqa_route_b prosqa_codi prosqa_colar_ca; do
      run_step cache "$m" --skip-val-means
      run_step smoke "$m" --n 16
    done
    ;;
  rq12_route_b)
    run_step rq12 gsm8k_route_b --post-proj-check-n 100
    ;;
  rq12_cot)
    run_step rq12 gsm8k_cot
    ;;
  rq12_codi)
    run_step rq12 gsm8k_codi
    ;;
  rq12_colar_ca)
    run_step rq12 gsm8k_colar_ca
    ;;
  rq12_colar_c5)
    run_step rq12 gsm8k_colar_c5
    ;;
  rq12_latents_a)
    run_step rq12 gsm8k_route_b --post-proj-check-n 100
    run_step semantic gsm8k_route_b
    run_step rq12 gsm8k_codi
    ;;
  rq12_latents_b)
    run_step rq12 gsm8k_colar_ca
    run_step semantic gsm8k_colar_ca
    run_step rq12 gsm8k_colar_c5
    ;;
  semantic_all)
    run_step semantic gsm8k_route_b
    run_step semantic gsm8k_colar_ca
    ;;
  earlystop_gsm8k)
    for m in gsm8k_codi gsm8k_colar_ca gsm8k_route_b; do
      run_step earlystop_rq3 "$m"
    done
    ;;
  earlystop_prosqa)
    for m in prosqa_codi prosqa_colar_ca prosqa_route_b; do
      run_step earlystop_rq3 "$m" --n-stochastic 16 --latent-temp 1.0 --answer-temp 0.7 --eval-seed 1000
    done
    ;;
  analyze)
    python -m scripts.analyze_causal_audit --audit-dir "$OUT_DIR"
    ;;
  *)
    echo "Unknown TASK=$TASK" >&2
    exit 2
    ;;
esac

echo "=== COMPLETED TASK=$TASK at $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
