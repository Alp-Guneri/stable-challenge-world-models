#!/bin/bash

#SBATCH --job-name=mp_train
#SBATCH --output=/cs/data/people/svangaru/stable-challenge-world-models/slurm_logs/%x_%A_%a.out
#SBATCH --error=/cs/data/people/svangaru/stable-challenge-world-models/slurm_logs/%x_%A_%a.err
#SBATCH --partition=gpus
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=10:00:00

# One array task per run: 0 R8, 1 F5, 2 X8, 3 M1, 4 M2, 5 M3, 6 M4 (the order of RUN_IDS below).
# Submit through slurm_scripts/multi_predictor_submit.sh, which also queues the CPU screening and final jobs.
# A resubmitted task resumes from its latest milestone or recovery checkpoint (saved every 2,048 updates).

RUN_IDS=(R8 F5 X8 M1 M2 M3 M4)
NAME=${RUN_IDS[$SLURM_ARRAY_TASK_ID]}

echo "===== ${NAME}: job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} on $(hostname), started $(date) ====="
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-<unset>}   MP_SMOKE: ${MP_SMOKE:-0}"
nvidia-smi -L 2>/dev/null

set -euo pipefail
REPO=/cs/data/people/svangaru/stable-challenge-world-models
cd "$REPO"
unset LD_LIBRARY_PATH      # use .venv's own CUDA libraries
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR=/cs/data/people/svangaru/tmp
mkdir -p "$TMPDIR"

# DataLoader workers = cpus-per-task minus 2 (main process + headroom), as in example_train.sh.
.venv/bin/python -u experiments/physics_informed/multi_predictor_campaign.py train "$NAME" \
    --workers $(( ${SLURM_CPUS_PER_TASK:-4} - 2 ))

echo "Finished ${NAME}: $(date)"
