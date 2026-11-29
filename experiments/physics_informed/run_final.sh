#!/usr/bin/env bash
set -euo pipefail
unset LD_LIBRARY_PATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
dry_run=false
if [[ ${1:-} == --dry-run ]]; then
  dry_run=true
  shift
fi
candidate=$1
workers=$2
seed=${3:-0}
stage=${4:-"$(pwd)/corpus/experiments/campaign-stage6-final"}
command=(.venv/bin/python -u experiments/ablations/train.py --candidate "$candidate" --name "$candidate"
  --encoder cnn --predictor mlp --seeds 1 --first-seed "$seed" --loss ref_nce8x --steps 24576
  --batch-size 128 --workers "$workers" --precision 32-true --disable-tf32 --val-frac 0.1 --skip-eval
  --milestones 4096 8192 16384 24576 --results-root "$stage/training")
if "$dry_run"; then
  printf '%q ' "${command[@]}"
  printf '\n'
  exit
fi
echo "$(date -Is) $candidate on $(hostname -s), GPU ${CUDA_VISIBLE_DEVICES:-0}"
taskset -cp $$
nvidia-smi -i "${CUDA_VISIBLE_DEVICES:-0}" --query-gpu=name,memory.total,memory.used --format=csv
exec "${command[@]}"
