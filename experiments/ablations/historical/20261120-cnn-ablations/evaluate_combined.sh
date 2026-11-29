#!/usr/bin/env bash
set -eu
script_discript_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
r="$PWD/corpus/experiments/20261120-cnn-ablations"
run_dir="$PWD/corpus/experiments/20261120-cnn-ablations"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONPATH="$PWD"
cpu_script() {
    .venv/bin/python -c 'import evaluate, runpy, sys; evaluate.ort.get_available_providers = lambda: [evaluate.CPU]; sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name="__main__")' "$@"
}
while [[ ! -s "$run_dir/combined_s12000.onnx" ]]; do
    if [[ -f "$run_dir/combined.exit" && $(<"$run_dir/combined.exit") != 0 ]]; then exit 1; fi
    sleep 20
done
cpu_script "$script_dir/../action_diagnostic.py" --basename-keys "$run_dir/reference_s12000.onnx" "$run_dir/combined_s12000.onnx" --out "$run_dir/combined-s12000-actions.json"
while [[ ! -f "$run_dir/combined.exit" ]]; do sleep 15; done
[[ $(<"$run_dir/combined.exit") == 0 ]]
cpu_script test_submission.py "$run_dir/combined.onnx" > "$run_dir/combined.validation.log" 2>&1
cpu_script "$script_dir/../action_diagnostic.py" --basename-keys "$run_dir/reference.onnx" "$run_dir/combined.onnx" --out "$run_dir/combined-actions.json"
cpu_script proxy_eval.py "$run_dir/combined.onnx" --floor floor.onnx --reference ref_holdout.onnx --out "$run_dir/combined-proxy.json"
