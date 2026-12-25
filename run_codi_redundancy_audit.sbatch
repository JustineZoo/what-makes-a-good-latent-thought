#!/bin/bash
#SBATCH --job-name=codi_red_step2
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
#SBATCH --time=02:00:00

set -euo pipefail

module load cuda/12.6
source ~/.venvs/dlm/bin/activate
cd "$HOME/what-makes-a-good-latent-thought"
mkdir -p logs outputs/causal_audit/redundancy_step2

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

MODEL="/mnt/beegfs/bulk/mirror/jsz45/colar/models/llms/Llama-3.2-1B-Instruct"
OUT_DIR="outputs/causal_audit/redundancy_step2"
TASK="${1:-smoke_gate}"

echo "================================================================="
echo " Step 2 Multi-Slot Redundancy & Static-Bias Audit (TASK=$TASK)"
echo " JobID=${SLURM_JOB_ID:-local} | Node=$(hostname)"
echo " GPU=$(nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader | head -n 1)"
echo "================================================================="

run_audit() {
  local mode="$1"
  local ds="$2"
  shift 2
  echo ""
  echo ">>> [$(date -u +%Y-%m-%dT%H:%M:%SZ)] mode=$mode dataset=$ds args=$*"
  python -m scripts.codi_redundancy_audit \
    --mode "$mode" \
    --dataset "$ds" \
    --model-name "$MODEL" \
    --out-dir "$OUT_DIR" \
    --dtype bfloat16 \
    --require-bf16 \
    --require-full-a100 \
    --resume \
    "$@"
}

case "$TASK" in
  smoke_s0_gsm8k)
    run_audit stats_cache gsm8k --models route_b codi colar_ca colar_c5 --seeds 0
    run_audit smoke gsm8k --models route_b codi --seeds 0 --n-smoke 16 --smoke-rq1-n 100
    run_audit smoke gsm8k --models colar_ca colar_c5 --seeds 0 --n-smoke 16
    ;;

  smoke_s0_prosqa)
    run_audit stats_cache prosqa --models route_b codi colar_ca --seeds 0
    run_audit smoke prosqa --models route_b codi colar_ca --seeds 0 --n-smoke 16
    ;;

  rq1_and_s0_vardec)
    # Re-run GSM8K s0 smoke with fixed tuple lookup for RQ1 cross-check (n=100)
    # + fast CPU/GPU var_decomp for all 7 s0 models (incl. Route B post_codec_in_proj view).
    run_audit smoke gsm8k --models route_b codi --seeds 0 --n-smoke 16 --smoke-rq1-n 100
    run_audit var_decomp gsm8k --models route_b codi colar_ca colar_c5 --seeds 0
    run_audit var_decomp prosqa --models route_b codi colar_ca --seeds 0
    ;;

  s0_all_slot)
    run_audit all_slot gsm8k --models codi route_b colar_ca colar_c5 --seeds 0
    run_audit all_slot prosqa --models codi route_b colar_ca --seeds 0
    ;;

  s12_cache_smoke_all_slot_gsm8k)
    run_audit stats_cache gsm8k --models codi route_b colar_ca colar_c5 --seeds 1 2
    run_audit smoke gsm8k --models codi route_b colar_ca colar_c5 --seeds 1 2 --n-smoke 16
    run_audit var_decomp gsm8k --models codi route_b colar_ca colar_c5 --seeds 1 2
    run_audit all_slot gsm8k --models codi route_b colar_ca colar_c5 --seeds 1 2
    ;;

  s12_cache_smoke_all_slot_prosqa)
    run_audit stats_cache prosqa --models codi route_b colar_ca --seeds 1 2
    run_audit smoke prosqa --models codi route_b colar_ca --seeds 1 2 --n-smoke 16
    run_audit var_decomp prosqa --models codi route_b colar_ca --seeds 1 2
    run_audit all_slot prosqa --models codi route_b colar_ca --seeds 1 2
    ;;

  batch_verify_all)
    run_audit batch_verify gsm8k --models codi route_b colar_ca colar_c5 --seeds 0 --n-smoke 8
    run_audit batch_verify prosqa --models codi route_b colar_ca --seeds 0 --n-smoke 8
    ;;

  m_of_t_one)
    # Strict bs=1 BF16 deterministic m_of_t for a single (dataset, model, s0).
    run_audit m_of_t "${2:?dataset required}" --models "${3:?model required}" --seeds 0
    ;;

  m_of_t_gsm8k)
    run_audit m_of_t gsm8k --models codi route_b colar_ca colar_c5 --seeds 0
    ;;

  m_of_t_prosqa)
    run_audit m_of_t prosqa --models codi route_b colar_ca --seeds 0
    ;;

  smoke_gate)
    # Mandatory Step 3 smoke + stats_cache on s0 for all 7 model-dataset pairs
    # + s0 RQ1 cross-check on n=100 for GSM8K Route B and CODI.
    run_audit stats_cache gsm8k --models route_b codi colar_ca colar_c5 --seeds 0
    run_audit stats_cache prosqa --models route_b codi colar_ca --seeds 0
    run_audit smoke gsm8k --models route_b codi --seeds 0 --n-smoke 16 --smoke-rq1-n 100
    run_audit smoke gsm8k --models colar_ca colar_c5 --seeds 0 --n-smoke 16
    run_audit smoke prosqa --models route_b codi colar_ca --seeds 0 --n-smoke 16
    ;;

  smoke_s12)
    run_audit stats_cache gsm8k --models route_b codi colar_ca colar_c5 --seeds 1 2
    run_audit stats_cache prosqa --models route_b codi colar_ca --seeds 1 2
    run_audit smoke gsm8k --models route_b codi colar_ca colar_c5 --seeds 1 2 --n-smoke 16
    run_audit smoke prosqa --models route_b codi colar_ca --seeds 1 2 --n-smoke 16
    ;;

  job_a_main)
    # Job A: remaining stats_cache (resume skips completed) -> var_decomp -> all_slot (s0..s2 + vc on s0)
    run_audit stats_cache gsm8k --models route_b codi colar_ca colar_c5 --seeds 0 1 2
    run_audit stats_cache prosqa --models route_b codi colar_ca --seeds 0 1 2
    run_audit var_decomp gsm8k --models route_b codi colar_ca colar_c5 --seeds 0 1 2
    run_audit var_decomp prosqa --models route_b codi colar_ca --seeds 0 1 2
    run_audit all_slot gsm8k --models codi route_b colar_ca colar_c5 --seeds 0 1 2
    run_audit all_slot prosqa --models codi route_b colar_ca --seeds 0 1 2
    ;;

  job_b_m_of_t)
    # Job B: dual-semantics cumulative m-of-T curves (s0, GSM8K-Aug + ProsQA)
    run_audit m_of_t gsm8k --models codi route_b colar_ca colar_c5 --seeds 0
    run_audit m_of_t prosqa --models codi route_b colar_ca --seeds 0
    ;;

  *)
    echo "Unknown TASK=$TASK" >&2
    exit 2
    ;;
esac

echo "=== COMPLETED TASK=$TASK at $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
