# Persistent spatial dynamics, transition objectives and longer schedules

The X and L family preserves the original run IDs and reuses the same training split and reference ×8 objective. X variants train for 24,576 updates. L1–L4 start from scratch with the stated model and a 100,000-update cosine schedule. L1 completed, while L2–L4 were deliberately suspended. The exact boundaries and resume commands are in the [suspension record](../round_z/suspension_report.md).

See the [experiment inventory](../../../world_model_experiment_inventory.md#9-x-breakthroughs-and-l-extended-training) for the model lineage and the [checkpoint reevaluation](../checkpoint_reevaluation/report/checkpoint_evaluation_report.md) for completed and intermediate metrics. The [X7 completion note](x7_recovery_status.md) records the final X-series results. The original [campaign snapshot](findings.md) was captured while the evaluation was incomplete and remains archived.

## Reproduce

Use the repository root, installed dependencies, and [artifact layout](../../../ARTIFACTS.md). A local command can run inside a fresh GPU allocation. The historical supervisor references the original Slurm allocations.

```bash
.venv/bin/python experiments/physics_informed/breakthrough_campaign.py --help
.venv/bin/python experiments/physics_informed/breakthrough_campaign.py validate X4
.venv/bin/python experiments/physics_informed/breakthrough_campaign.py train X4 --workers 3
.venv/bin/python experiments/physics_informed/breakthrough_campaign.py screen X4 --step 24576
.venv/bin/python experiments/physics_informed/breakthrough_campaign.py confirm X4 --step 24576
```

X3's saved local-loss scale and X8's saved corruption statistics are in the [exact metadata bundle](../../provenance/breakthrough_campaign.json). The runner's X8 validation also checks paired error arrays generated from the development checkpoint. Regenerate those arrays with [the corruption calibration script](../../breakthrough_corruption.py) when reproducing its validation. The source commands and fixed loss weights are in [the trainer](../../breakthrough_campaign.py) and [the shared models and objectives](../../breakthrough_models.py).

The [archived evaluation ledgers](../checkpoint_reevaluation/report/checkpoint_metrics.csv) preserve ordinary held-out scores and later metrics. Raw arrays, full optimizer-state checkpoints and ONNX exports remain at their recorded archive paths.
