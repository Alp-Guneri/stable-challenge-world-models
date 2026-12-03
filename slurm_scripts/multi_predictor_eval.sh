#!/bin/bash

#SBATCH --job-name=mp_eval
#SBATCH --output=/cs/data/people/svangaru/stable-challenge-world-models/slurm_logs/%x_%j.out
#SBATCH --error=/cs/data/people/svangaru/stable-challenge-world-models/slurm_logs/%x_%j.err
#SBATCH --partition=compute
#SBATCH --cpus-per-task=6
#SBATCH --mem=16G
#SBATCH --time=2:00:00

# CPU evaluation for the multi-predictor campaign:
#   sbatch slurm_scripts/multi_predictor_eval.sh screen M3   # export, check and screen one run's checkpoints
#   sbatch slurm_scripts/multi_predictor_eval.sh finish      # anchors, blends, confirmation of final checkpoints
# multi_predictor_submit.sh queues these after the matching training jobs.

echo "===== multi-predictor $*: job ${SLURM_JOB_ID} on $(hostname), started $(date)   MP_SMOKE: ${MP_SMOKE:-0} ====="
set -euo pipefail
REPO=/cs/data/people/svangaru/stable-challenge-world-models
cd "$REPO"
unset LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR=/cs/data/people/svangaru/tmp
mkdir -p "$TMPDIR"

.venv/bin/python -u experiments/physics_informed/multi_predictor_campaign.py "$@"
echo "Finished: $(date)"
