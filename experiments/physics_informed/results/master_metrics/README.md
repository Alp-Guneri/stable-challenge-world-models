# Master world-model evaluation dataset

[Open the interactive report](report/evaluation_report.html) or [read the Markdown summary](report/summary.md).

The official input consists of the nine historical and fourteen later scores recorded in master_inventory.py. The 23 model-to-file bindings are verified against immutable local SHA-256 digests in the checkpoint manifest. Earlier score records are preserved. The evaluator's upload log is unavailable, so independent verification from an evaluator-issued digest remains open.

## Reproduction

Run these commands from the repository root. The Slurm jobs can run on CPU in parallel. The inventory order determines index 0 through 22.

```bash
.venv/bin/python experiments/physics_informed/master_inventory.py
.venv/bin/python experiments/physics_informed/master_extract.py --targets
# Repeat these commands for each manifest index, with limited CPU concurrency.
env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python experiments/physics_informed/master_extract.py 0
env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python experiments/physics_informed/master_compute.py 0
OPENBLAS_NUM_THREADS=1 .venv/bin/python experiments/physics_informed/master_legacy_teacher.py
OPENBLAS_NUM_THREADS=1 .venv/bin/python experiments/physics_informed/master_report.py
```

The work directory is corpus/experiments/master_metrics. Each model's raw cache contains exported latents, original window indices, action perturbation predictions, probe predictions, teacher-forced predictions when validated, and sampled representation pairs. Targets, raw inference and training weights stay outside Git. Keep the evaluation window manifest and the archived checkpoints at the paths recorded in the checkpoint manifest.

Teacher forcing is an internal diagnostic. Standard prediction metrics across all 23 models use the exported ONNX. See [definitions and limitations](report/metric_dictionary.md) for normalization, fitting splits, displacement units, and uncertainty.
