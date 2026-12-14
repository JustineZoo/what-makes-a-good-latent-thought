#!/bin/bash
#SBATCH --job-name=nl_clause_pd_sum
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

python -m scripts.eval_nl_clause_pd_summary \
  --s1-dir outputs/nl_clause_pd_s1_s0 \
  --s2-dir outputs/nl_clause_pd_s2_s0 \
  --baseline-dir outputs/colar_c5_nl_s0 \
  --out-json outputs/nl_clause_pd_s0.json \
  --out-txt outputs/nl_clause_pd_s0.txt
