#!/bin/bash
# Queue the multi-predictor campaign: one GPU training task per run, a CPU screening job after each, and one
# final CPU job (anchors, blends, confirmation) after all of them.
#
#   bash slurm_scripts/multi_predictor_submit.sh                # all seven runs: R8 F5 X8 M1 M2 M3 M4
#   bash slurm_scripts/multi_predictor_submit.sh M2 M4          # a subset (also how to resubmit unfinished runs)
#   MP_SMOKE=1 bash slurm_scripts/multi_predictor_submit.sh     # 64-update end-to-end test into *_smoke/
#
# Extra sbatch options for the GPU tasks, e.g. a GPU type: GPU_OPTS="--gres=gpu:nvidia_l40:1" bash ...
# Run `python experiments/physics_informed/multi_predictor_campaign.py prepare` once first.

set -euo pipefail
REPO=/cs/data/people/svangaru/stable-challenge-world-models
cd "$REPO"
mkdir -p slurm_logs

if [[ ! -f corpus/experiments/multi_predictor/prepared.json ]]; then
  echo "Run: .venv/bin/python experiments/physics_informed/multi_predictor_campaign.py prepare" >&2
  exit 1
fi

ALL=(R8 F5 X8 M1 M2 M3 M4)
REQUESTED=("$@")
[[ ${#REQUESTED[@]} -eq 0 ]] && REQUESTED=("${ALL[@]}")
INDICES=()
for name in "${REQUESTED[@]}"; do
  found=
  for i in "${!ALL[@]}"; do [[ ${ALL[$i]} == "$name" ]] && INDICES+=("$i") && found=1; done
  [[ -n $found ]] || { echo "Unknown run id: $name (choose from ${ALL[*]})" >&2; exit 1; }
done
ARRAY=$(IFS=,; echo "${INDICES[*]}")

export MP_SMOKE=${MP_SMOKE:-0}
TIME_OPTS=()
[[ $MP_SMOKE == 1 ]] && TIME_OPTS=(--time=0:30:00)

# shellcheck disable=SC2086
TRAIN=$(sbatch --parsable --export=ALL --array="$ARRAY" "${TIME_OPTS[@]}" ${GPU_OPTS:-} \
        slurm_scripts/multi_predictor_train.sh)
echo "training array ${TRAIN}: ${REQUESTED[*]}"

SCREENS=()
for i in "${INDICES[@]}"; do
  job=$(sbatch --parsable --export=ALL --dependency="afterok:${TRAIN}_${i}" --job-name="mp_screen_${ALL[$i]}" \
        slurm_scripts/multi_predictor_eval.sh screen "${ALL[$i]}")
  SCREENS+=("$job")
  echo "screening ${ALL[$i]}: job ${job} (after ${TRAIN}_${i} succeeds)"
done

DEPENDS=$(IFS=:; echo "${SCREENS[*]}")
FINISH=$(sbatch --parsable --export=ALL --dependency="afterany:${TRAIN}:${DEPENDS}" --job-name=mp_finish \
         slurm_scripts/multi_predictor_eval.sh finish)
echo "final evaluation: job ${FINISH} (after all of the above)"
