#!/usr/bin/env bash
set -eu
script_discript_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
r="$PWD/corpus/experiments/20261120-cnn-ablations"
run_dir="$PWD/corpus/experiments/20261120-cnn-ablations"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
while [[ ! -f "$run_dir/reference.exit" ]]; do sleep 20; done
if [[ $(<"$run_dir/reference.exit") != 0 ]]; then
    echo "Reference failed; leaving the local GPU available for recovery."
    exit 1
fi
for batch in 128 256 512; do
    printf '%s starting LeWM batch %s memory probe\n' "$(date -Is)" "$batch"
    if .venv/bin/python "$script_dir/lewm_batch_memory.py" --corpus corpus --val-frac 0.1 \
        --dim 96 --dim-head 24 --patch 8 --enc-depth 6 --enc-mlp 384 \
        --pred-depth 6 --pred-mlp 384 --proj-hidden 384 --lamb 0.1 \
        --steps 40 --workers 4 --batch-size "$batch" --out "$run_dir/lewm_batch${batch}_probe.onnx" \
        > "$run_dir/lewm_batch$batch.log" 2>&1; then
        printf 'passed\n' > "$run_dir/lewm_batch$batch.result"
    else
        printf 'failed\n' > "$run_dir/lewm_batch$batch.result"
        if rg -qi 'out of memory' "$run_dir/lewm_batch$batch.log"; then
            printf 'Batch %s hit GPU memory capacity.\n' "$batch"
            break
        fi
        exit 1
    fi
done
