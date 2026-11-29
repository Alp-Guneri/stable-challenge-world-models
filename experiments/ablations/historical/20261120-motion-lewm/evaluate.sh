#!/usr/bin/env bash
set -eu
script_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
r="$PWD/corpus/experiments/20261120-motion-lewm"
previous="$r/../20261120-cnn-ablations"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONPATH="$PWD"
cpu_script() {
    nice -n 8 .venv/bin/python -c '
import os, runpy, sys
if hasattr(os, "sched_getaffinity"):
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4])
import evaluate
evaluate.ort.get_available_providers = lambda: [evaluate.CPU]
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
' "$@"
}
wait_for_run() {
    local run="$1"
    while [[ ! -f "$r/$run.exit" ]]; do sleep 25; done
    [[ $(<"$r/$run.exit") == 0 ]]
}
check_models() {
    for model in "$@"; do
        cpu_script test_submission.py "$model" > "${model%.onnx}.validation.log" 2>&1
    done
}
case "$1" in
    seed1)
        wait_for_run reference-s1
        wait_for_run motion-s1
        models=("$r/reference-s1.onnx" "$r/motion-s1.onnx")
        check_models "${models[@]}"
        cpu_script "$script_dir/../action_diagnostic.py" "${models[@]}" --out "$r/seed1-actions.json"
        cpu_script proxy_eval.py "${models[@]}" --floor floor.onnx --reference ref_holdout.onnx --out "$r/seed1-proxy.json"
        ;;
    strong)
        for step in 10000 20000 30000; do
            checkpoint="$r/strong-motion-snapshots/strong_s$step.onnx"
            while [[ ! -s "$checkpoint" ]]; do
                if [[ -f "$r/strong-motion.exit" ]]; then
                    printf 'Strong motion checkpoint %s is missing.\n' "$step"
                    exit 1
                fi
                sleep 30
            done
            cpu_script "$script_dir/../action_diagnostic.py" "${WM_STRONG_SNAPSHOTS:-/tmp/strong2_snapshots}/strong_s$step.onnx" "$checkpoint" \
                --out "$r/strong-$step-actions.json"
        done
        wait_for_run strong-motion
        check_models "$r/strong-motion.onnx"
        cpu_script "$script_dir/../action_diagnostic.py" strong.onnx "$r/strong-motion.onnx" --out "$r/strong-actions.json"
        cpu_script proxy_eval.py strong.onnx "$r/strong-motion.onnx" "$previous/motion.onnx" "$r/motion-s1.onnx" \
            --floor floor.onnx --reference ref_holdout.onnx --out "$r/strong-proxy.json"
        ;;
    lewm)
        models=()
        partial=0
        for batch in 128 256 512; do
            if wait_for_run "lewm-b$batch"; then
                models+=("$r/lewm-b$batch.onnx")
            else
                printf 'Batch %s did not complete.\n' "$batch"
                partial=1
            fi
        done
        if (( ${#models[@]} == 0 )); then exit 1; fi
        check_models "${models[@]}"
        cpu_script "$script_dir/../action_diagnostic.py" "${models[@]}" --out "$r/lewm-actions.json"
        cpu_script proxy_eval.py "${models[@]}" lewm_long.onnx \
            --floor floor.onnx --reference ref_holdout.onnx --out "$r/lewm-proxy.json"
        exit "$partial"
        ;;
    *) exit 2 ;;
esac
