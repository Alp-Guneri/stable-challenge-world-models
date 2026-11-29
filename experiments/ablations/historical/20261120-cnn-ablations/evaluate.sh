#!/usr/bin/env bash
set -eu
script_discript_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
r="$PWD/corpus/experiments/20261120-cnn-ablations"
run_dir="$PWD/corpus/experiments/20261120-cnn-ablations"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONPATH="$PWD"
cpu_script() {
    .venv/bin/python -c 'import evaluate, runpy, sys; evaluate.ort.get_available_providers = lambda: [evaluate.CPU]; sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name="__main__")' "$@"
}
train_runs=(reference actions motion)
for stage in _s6000 _s12000 final; do
    models=()
    for name in "${train_runs[@]}"; do
        suffix="$stage"
        if [[ "$stage" == final ]]; then suffix=; fi
        models+=("$run_dir/$name$suffix.onnx")
    done
    while true; do
        ready=true
        for index in "${!models[@]}"; do
            name="${train_runs[$index]}"
            if [[ -f "$run_dir/$name.exit" && $(<"$run_dir/$name.exit") != 0 ]]; then
                printf 'Training failed for %s.\n' "$name"
                exit 1
            fi
            if [[ ! -s "${models[$index]}" ]]; then ready=false; fi
            if [[ "$stage" == final && ! -f "$run_dir/$name.exit" ]]; then ready=false; fi
        done
        if "$ready"; then break; fi
        sleep 30
    done
    printf '\n%s scoring %s\n' "$(date -Is)" "$stage"
    if [[ "$stage" == final ]]; then
        for model in "${models[@]}"; do
            cpu_script test_submission.py "$model" > "${model%.onnx}.validation.log" 2>&1
        done
        cpu_script "$script_dir/../action_diagnostic.py" --basename-keys "${models[@]}" strong.onnx ref_holdout.onnx --out "$run_dir/final-actions.json"
        cpu_script proxy_eval.py "${models[@]}" strong.onnx "${WM_STRONG_SNAPSHOTS:-/tmp/strong2_snapshots}/strong_s30000.onnx" --floor floor.onnx --reference ref_holdout.onnx --out "$run_dir/final-proxy.json"
    else
        cpu_script "$script_dir/../action_diagnostic.py" --basename-keys "${models[@]}" --out "$run_dir/${stage#_}-actions.json"
    fi
    printf '%s scored %s\n' "$(date -Is)" "$stage"
done
