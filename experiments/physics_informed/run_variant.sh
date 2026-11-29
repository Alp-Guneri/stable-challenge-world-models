#!/bin/bash
set -euo pipefail
unset LD_LIBRARY_PATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
run_dir=corpus/experiments/campaign-stages23
case "$1" in A*|D*) run_dir=corpus/experiments/campaign-stages45;; esac
log="$run_dir/logs/$1-${SLURM_JOB_ID:-local}-$BASHPID-gpu.csv"
device=${CUDA_VISIBLE_DEVICES:-0}
nvidia-smi -i "$device" --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv -l 5 > "$log" 2>/dev/null &
sampler=$!
trap 'kill "$sampler" 2>/dev/null || true' EXIT
case "$1" in
  A1|A2|A3) while [ ! -s "$run_dir/velocity-targets.npz" ]; do sleep 2; done;;
esac
.venv/bin/python -u experiments/physics_informed/ablation_train.py "$@"
