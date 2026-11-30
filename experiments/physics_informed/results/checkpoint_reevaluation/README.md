# Complete checkpoint reevaluation

[Full Markdown analysis](report/checkpoint_evaluation_report.md) · [Sortable HTML](report/checkpoint_evaluation_report.html) · [Checkpoint metrics](report/checkpoint_metrics.csv)

This evaluation uses the frozen official-score equations from the official score analysis. It uses the original 167 screening and 166 confirmation episodes, with four windows per episode. The local runtime checker is executed on CPU. The only fitted weights in this analysis are the existing diagnostic probe models. Model inference always uses the restored or archived ONNX weights.

## Reproduce the inventory and evaluation

From the repository root, run the following with the challenge corpus and checkpoint archives mounted. Add one `--extra-root PATH` for each additional challenge-weight archive. Existing arrays are keyed by the window and artifact identities. Complete stages are skipped. Before retrying a failed stage, archive that checkpoint's `a_failure.json` or `b_failure.json` so that the worker can retry.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 WM_ORT_THREADS=2
env -u LD_LIBRARY_PATH .venv/bin/python experiments/physics_informed/checkpoint_inventory.py
env -u LD_LIBRARY_PATH .venv/bin/python experiments/physics_informed/checkpoint_evaluate.py a
env -u LD_LIBRARY_PATH .venv/bin/python experiments/physics_informed/checkpoint_evaluate.py b
env -u LD_LIBRARY_PATH .venv/bin/python experiments/physics_informed/checkpoint_evaluate.py teacher
env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES= .venv/bin/python experiments/physics_informed/checkpoint_verify_master.py
env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES= .venv/bin/python experiments/physics_informed/checkpoint_report.py --check
```

Use `--device cuda` with a free CUDA allocation to run exported inference faster. Multiple workers can run the same stage concurrently. Per-checkpoint file locks prevent repeated work. Use `--checkpoint` with a checkpoint ID or model name to restrict a worker to a diagnostic sample.

The evaluator reuses matching official master results and deduplicates encoded outputs by the live encoder graph fingerprint. Native-only checkpoints are exported to the evaluation work directory and compared with native output before evaluation. Teacher forcing uses verified native prediction transitions or isolated ONNX transitions. Graphs that cannot support equivalent teacher forcing have blank values and a recorded reason.

Large ONNX exports, raw encoder, forecast and teacher outputs, readouts and runtime logs live under `corpus/experiments/checkpoint_reevaluation/`. The historical stable-pretraining checkpoints live under `~/.cache/stable-pretraining/runs/`. The inventory records absolute paths and SHA-256 digests. Original assets are retained in place.

[Master metric definitions](../master_metrics/report/metric_dictionary.md) · [Official-score calibration](../official_score_prediction/report/analysis_report.md)
