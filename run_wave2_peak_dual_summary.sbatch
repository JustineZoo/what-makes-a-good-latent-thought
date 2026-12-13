#!/bin/bash
#SBATCH --job-name=pd_summary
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

python -m scripts.eval_peak_dual_summary \
  --aug-s1 outputs/peak_dual_s1_aug_s0 \
  --aug-s2 outputs/peak_dual_s2_aug_s0 \
  --nl-s1 outputs/peak_dual_s1_nl_s0 \
  --nl-s2 outputs/peak_dual_s2_nl_s0 \
  --out-json outputs/peak_dual_mode_s0.json \
  --out-txt outputs/peak_dual_mode_s0.txt
