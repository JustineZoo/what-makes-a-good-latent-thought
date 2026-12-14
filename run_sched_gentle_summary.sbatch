#!/bin/bash
#SBATCH --job-name=sched_gentle_sum
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH -A allaccess
#SBATCH -p full
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00

set -e
source ~/.venvs/dlm/bin/activate
cd $HOME/what-makes-a-good-latent-thought

python -m scripts.eval_route_b_sched_gentle_summary \
  --baseline-dir outputs/m3_route_b_10ep_s0 \
  --baseline-diag outputs/m3_route_b_10ep_s0_gatekeeper_diag.json \
  --ref-sw25-json outputs/route_b_sched_stop_s0.json \
  --sw10-json outputs/route_b_sched_ss035_sw10_s0.json \
  --sw13-json outputs/route_b_sched_ss035_sw13_s0.json \
  --out-json outputs/route_b_sched_gentle_s0.json \
  --out-txt outputs/route_b_sched_gentle_s0.txt
