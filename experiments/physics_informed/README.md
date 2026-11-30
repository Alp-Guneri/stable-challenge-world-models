# Physics-informed world models

This campaign asks whether dynamics and motion supervision improve physical forecasting without sacrificing retrieval or action sensitivity. The reference stacked-frame CNN and residual MLP provide a common comparison. The [configuration aliases](configs/experiment_aliases.csv) map descriptive names to the original IDs used by checkpoints and trainers.

| Research question | Protocol and source | Results |
|---|---|---|
| Can the evaluator measure both latent quality and physical forecasting? | [Reference controls and evaluation protocol](REFERENCE.md), [exact episode lists](configs/episode_split.json), [evaluation](evaluate_stage.py) | [Reference controls](results/reference_controls/report/summary.md) |
| Which dynamics predictor works best for a fixed representation? | [Frozen predictor protocol](STAGES23.md), [implementations](variants.py), [cache reader](frozen_data.py) | [Frozen predictors](results/frozen_predictors/report/summary.md) |
| Does framewise encoding and signed temporal fusion help? | [Fusion protocol](STAGES23.md), [encoder variants](variants.py) | [Temporal fusion](results/temporal_fusion/report/summary.md) |
| Does signed velocity supervision improve rollouts? | [Warm-start protocol](STAGES45.md), [training](ablation_train.py), [velocity labels](prepare45.py) | [Velocity supervision](results/velocity_supervision/report/summary.md) |
| Do the two environments benefit from different dynamics? | [Routing protocol](STAGES45.md), [FiLM and experts](warm_variants.py) | [Environment conditioning](results/environment_conditioning/report/summary.md) |
| Which components work with end-to-end InfoNCE ×8 training? | [Candidate definitions and losses](final_candidates.py), [shared ablation trainer](../ablations/train.py) | [Joint training](results/joint_training/report/summary.md) |
| Do action encoding and velocity supervision replicate or combine? | [Stage 7 screening](stage7_screen.py), [seed and factorial comparisons](stage7_report.py) | [Combinations and replication](results/component_combinations/report/summary.md) |
| Which adaptive FiLM mechanism is most promising? | [Predictor variants](film_variants.py) | [Adaptive FiLM](results/adaptive_film/report/summary.md) |
| What external scores are available? | [Screening and confirmation rules](REFERENCE.md) | [Confirmation status and official scores](results/confirmation/report/summary.md) |

## Common setup

1. Install the locked environment with `uv sync --locked` and obtain `corpus/train.npz` as described in [CHALLENGE.md](../../CHALLENGE.md).
2. Generate the [centroids and wall masks](../data_analysis/README.md#physical-dynamics-and-action-timing). Then run `uv run --locked experiments/physics_informed/shared.py` from the repository root to regenerate the windows and verify the exact published screen and confirmation lists.
3. Generate `floor.onnx`, `ref_holdout.onnx`, and the 24k reference bootstrap ONNX using the [root training commands](../../README.md) and the [historical workflow](../ablations/historical/README.md). The original cache source is `corpus/experiments/20261120-cnn-ablations/reference.onnx`.
4. Follow the [reference protocol](REFERENCE.md) to screen both anchors and build the frozen development cache. The frozen-cache verification report records the source ONNX hash. For A-series, D-series, and any scratch run with velocity supervision, run `uv run --locked experiments/physics_informed/prepare45.py` after the cache is ready.

The model fit uses IDs 0–2998, the probes use separate development fit and validation episodes, and the 333 remaining episodes partition into 167 screening and 166 confirmation episodes. Historic full-holdout analyses predate this partition. All campaign selection uses the screening subset.

## Scratch runs and screening

Run commands from the repository root. The runner works directly inside a single-GPU allocation or on a local CUDA GPU. Its dry run prints the exact command without starting training.

```bash
family=corpus/experiments/campaign-stage7
bash experiments/physics_informed/run_final.sh --dry-run G2 6 1 "$family"
bash experiments/physics_informed/run_final.sh G2 6 1 "$family"
# Start the watcher on a CPU node, ideally before training starts.
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -u experiments/physics_informed/stage7_screen.py
```

For Stage 6 pass IDs F1–F5, seed 0, and `corpus/experiments/campaign-stage6-final`, then run `final_screen.py`. [Stage 6 launches](results/joint_training/report/launch-manifest.json) and [Stage 7 launches](results/component_combinations/report/launch-manifest.json) record the exact parallel job commands. Stage 7 seeds are in [stage7_config.py](stage7_config.py). For the scratch controls run the shared trainer with `--loss ref_nce8x` at seeds 0 and 1, and a seed-1 run with `--loss ref`. Keep the 24,576-update nominal schedule and the same milestones. The [control dispatcher](stage6.py) and [runner](run_stage6.sh) contain the original names and flags. The older seed-0 original loss control used a nominal 32,768-update cosine schedule, which affects early comparisons.

The Slurm orchestration and telemetry scripts retain the original host names, job IDs, and partition settings. Use the single-run commands with current allocations or adapt the slot and partition settings before running the archival dispatchers. The [launch manifests](results/component_combinations/report/launch-manifest.json) record historical allocation IDs. Older commands may use a local `experiments/campaign/` alias. In a fresh checkout, use the tracked `experiments/physics_informed/` path.

## Modeling and metric limits

F1 supervises 25 single-step predictions and exports only the five challenge horizons. Signed velocity is a training target. FiLM consumes a fixed scene identity inferred from the latest permitted RGB frame. G5 additionally sees the current latent, G6 modulates both MLP hidden layers, and G7 uses the current five-action block. F5 uses environment-independent temporal convolutions over the action block.

Checkpoint metrics by environment, horizon, and wall clearance are retained in the report directories. Physical errors use sprite tracking and learned readouts. Paired episode intervals quantify screening-set uncertainty for fixed checkpoints. Seed replications measure sensitivity to training randomness separately. GPU type and some warm-start histories differ across comparisons.

Published reports and metadata sit under `results/<research_family>/report/`. Generated datasets, raw decoder arrays, frozen caches, optimizer states, ONNX exports and Slurm logs stay under their recorded local paths, chiefly `corpus/experiments/`. SHA-256 values in the screen metadata identify the scored exports. The [original analysis](../../README.md#historical-proxy-results) retains its own proxy calibration.
