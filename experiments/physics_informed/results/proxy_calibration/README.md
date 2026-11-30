# Local proxy calibration

The [findings report](report/findings.html) compares nine reported official scores with
the fixed campaign screening protocol. [Candidate rankings](report/candidate_rankings.csv)
include the F2 continuation checkpoints. The [frozen selection](report/frozen_selection.json)
records the proxy, weights, anchors, finalist artifact hashes and confirmation rule.

The [score mapping](report/official_mapping.csv) identifies the local ONNX files and
run configurations associated with each reported result. An official file digest
was unavailable. The historical full-corpus reference saw screening episodes
during training and is included only as a contamination sensitivity analysis.

## Reproduce

Run from the repository root with the existing virtual environment, campaign data
and artifacts installed. See the [campaign protocol](../../REFERENCE.md) for corpus
preparation and episode splits. The nine score labels, design families, fixed
weights and continuation checkpoints are in [the configuration](../../configs/proxy_calibration.json).

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
run=corpus/experiments/proxy_calibration
.venv/bin/python experiments/physics_informed/evaluate_stage.py ref_long ref_long.onnx \
  --split screen --output-root "$run/standardized"
.venv/bin/python experiments/physics_informed/proxy_runs.py --dispatch
# Wait for every job listed in $run/screen_jobs.json to finish.
.venv/bin/python experiments/physics_informed/proxy_calibration.py screen
# Freeze the selection before dispatching confirmation.
.venv/bin/python experiments/physics_informed/proxy_runs.py --dispatch-confirm
# Wait for every job listed in $run/confirm_jobs.json to finish.
.venv/bin/python experiments/physics_informed/proxy_calibration.py confirm
.venv/bin/python experiments/physics_informed/proxy_report.py
```

For a single screening rerun, use `proxy_runs.py --diagnose MODEL_ID ONNX_PATH`
to compute additional diagnostics or `--standardize MODEL_ID ONNX_PATH` to
compute campaign metrics. Use `proxy_calibration.py correlate` to regenerate
the exploratory associations from the existing feature matrix. Use a fresh
analysis workspace for a changed selection protocol because the saved
selection is immutable for this experiment.

The [inventory](report/inventory.csv) includes artifact checksums, campaign
evaluation paths, duplicate hashes and confirmation eligibility. The remaining
archived comparisons are in the original campaign families. The historical
multi-weight sweep has reports but no readable local artifacts for exact rescreening.

Raw per-window latent distance distributions are under
`corpus/experiments/proxy_calibration/diagnostics/screen/*/distances.npz`.
The columns of each horizon array are target cosine, target distance divided
by square root of latent dimension, unit-vector distance, pooled retrieval
margin and hard retrieval margin. Per-window confirmation hit arrays and
physical squared errors are in `standardized/confirm/*/details.npz` under the
same run directory. These generated arrays and ONNX artifacts stay outside the
report directory. All other tables link from the findings report.

## Numerical calibration

The [numerical findings report](report/numerical/findings.html) addresses point
estimates and prediction intervals. It uses the same nine checkpoint mappings and
prioritizes the seven recent held-out pairs. The prescription for candidate
metrics, shrinkage penalties, windows and bootstrap draws is in
[the numerical configuration](../../configs/numerical_calibration.json).

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
run=corpus/experiments/proxy_calibration/numerical
.venv/bin/python experiments/physics_informed/evaluate_stage.py \
  organizer_reference example_submission/model.onnx --split screen --output-root "$run"
.venv/bin/python experiments/physics_informed/numerical_measurement.py
# Wait for the CPU jobs listed in $run/measurement_jobs.json.
.venv/bin/python experiments/physics_informed/numerical_calibration.py
.venv/bin/python experiments/physics_informed/numerical_report.py
```

To run one bootstrap job without Slurm, use
`numerical_measurement.py --run ID ONNX_PATH SCREEN_EVALUATION_DIRECTORY`,
with matching paths from the inventory CSV. The raw bootstrap arrays stay
under `$run/measurement`. The window expansion reuses the full inspected
holdout and does not count as a new independent official evaluation. All
numeric estimates use the seven recent official pairs as the final fit population.
