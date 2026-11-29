#!/usr/bin/env bash
set -euo pipefail
unset LD_LIBRARY_PATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
run=$1
gpu_log=$2
shift 2

device=${CUDA_VISIBLE_DEVICES:?Slurm GPU binding required}
echo "Allocated GPU on $(hostname -s), index $device"
nvidia-smi -i "$device" --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv
apps=$(nvidia-smi -i "$device" --query-compute-apps=pid --format=csv,noheader)
if [[ -n "$apps" ]]; then
    echo "GPU has active CUDA processes. Waiting for a free card."
    exit 75
fi
echo "GPU idle check passed"
nvidia-smi -i "$device" --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv -l 5 > "$gpu_log" &
sampler=$!
trap 'kill "$sampler" 2>/dev/null || true' EXIT
trainer=(
    .venv/bin/python -u experiments/ablations/train.py
    --encoder cnn --predictor mlp --batch-size 128 --steps 24576 --workers 6
    --precision 32-true --disable-tf32 --val-frac 0.1 --skip-eval
    --milestones 4096 8192 16384 24576 --results-root "$run"
)
"${trainer[@]}" "$@"
