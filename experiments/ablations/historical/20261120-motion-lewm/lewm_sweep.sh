#!/usr/bin/env bash
set -u
script_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
r="$PWD/corpus/experiments/20261120-motion-lewm"
slot="$1"
case "$slot" in
  reference-s1) batches=(128) ;;
  motion-s1) batches=(512 256) ;;
  *) exit 2 ;;
esac
while [[ ! -f "$r/$slot.exit" ]]; do sleep 15; done
if [[ $(<"$r/$slot.exit") != 0 ]]; then
  printf '%s failed; Slurm slot remains available for recovery.\n' "$slot"
  exit 1
fi
export PYTHONPATH="$PWD"
failed=0
for batch in "${batches[@]}"; do
  steps=$((1024000 / batch))
  printf '%s starting batch %s with %s steps\n' "$(date -Is)" "$batch" "$steps"
  if ! bash "$script_dir/../train.sh" 20261120-motion-lewm "lewm-b$batch" \
      srun --jobid="${WM_LEWM_JOB_ID:-217636}" --exact --nodes=1 --ntasks=1 --cpus-per-task=4 --gres=gpu:geforce_gtx_2080_ti:1 \
      .venv/bin/python "$script_dir/../20261120-cnn-ablations/lewm_batch_memory.py" \
      --corpus corpus --val-frac 0.1 --dim 96 --dim-head 24 --patch 8 --enc-depth 6 --enc-mlp 384 \
      --pred-depth 6 --pred-mlp 384 --proj-hidden 384 --lamb 0.1 \
      --steps "$steps" --workers 3 --batch-size "$batch" --precision 16-mixed --seed 0 \
      --out "$r/lewm-b$batch.onnx"; then
    printf 'LeWM batch %s failed.\n' "$batch"
    failed=1
  fi
done
exit "$failed"
