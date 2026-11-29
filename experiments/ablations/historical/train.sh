#!/usr/bin/env bash
set -u
script_dirun_dir="$PWD/corpus/experiments/$1"
run_name="$2"
shift 2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
mkdir -p "$run_dir"
exec >"$run_dir/$run_name.log" 2>&1
printf 'Started %s on %s\n' "$(date -Is)" "$(hostname)"
printf '%q ' "$@"
printf '\n'
"$@"
status=$?
printf 'Finished %s with status %s\n' "$(date -Is)" "$status"
printf '%s\n' "$status" > "$run_dir/$run_name.exit"
exit "$status"
