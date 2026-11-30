# Reproduce the world model investigation

The [master index](../README.md#research-guide), [experiment inventory](world_model_experiment_inventory.md) and family READMEs cover the research questions, original IDs, equations, run commands, limitations and results. Original result tables and figures remain under each research family. The older [HTML notebook](findings.html) is an archival narrative. Later campaigns and the official-score ledger supersede its snapshot where they contain newer evidence.

## Environment and corpus

Use Python 3.11 and the [project lockfile](../uv.lock). From the repository root:

```bash
uv sync --locked
uv sync --locked --extra motion
```

The second command installs the pinned headless OpenCV package required for Y7 and Round Z image correspondences. The Linux lock uses CUDA 13 PyTorch wheels. Use CUDA 13-compatible compute resources for GPU training. For evaluation on CPU, set `CUDA_VISIBLE_DEVICES=` and use [the CPU evaluator wrapper](ablations/run_ort.py) for commands that auto-select an ONNX provider. Multiple historical campaign supervisors use Brown Slurm nodes and job IDs; the individual experiment commands run inside a GPU allocation on a different cluster.

Obtain the organizer training corpus through the [challenge instructions](../CHALLENGE.md). Install the local training data with its organizer episode order under `corpus/`. Train using the [fixed episode split](physics_informed/configs/episode_split.json) and regenerate the [reference probes and window cache](state_diagnostics/README.md). The repository also preserves the [window identity table](state_diagnostics/results/representation_probes/report/windows.csv.gz). Model training uses the first 2,999 episodes in the standardized campaign. Probe validation lies within those development episodes. Screening has 167 episodes and confirmation has 166.

## Artifact layout

The original working tree was `/cs/local/nbu/people/ashah264/stable-challenge-world-models`. Paths recorded in historical tables are provenance. For a different checkout, map that prefix to your repository root when restoring matching archive files. On Brown SSH, that root is reachable through `ssh.cs.brown.edu` with authorized university access.

| Artifact | Historical location relative to the working tree | Identity and recovery |
| --- | --- | --- |
| Organizer training corpus, external evaluation data | `train.zip`, `corpus/`, `eval_data/` | Obtain through the challenge. Dataset and split requirements are in [CHALLENGE.md](../CHALLENGE.md) and the reference protocol. |
| Early reference, floor, Strong and LeWM exports | Root historical `*.onnx` and `corpus/experiments/20261120-*` | Historical parameters and matching result IDs are in the [inventory](world_model_experiment_inventory.md). Reproduce an export using the linked recipe or load the archive with its digest. |
| Campaign model weights and optimizer state | `corpus/experiments/<family>/training/<original ID>/<preset>/seed*/step_*/training.ckpt`; warm/frozen runs use `training.pt` | [All checkpoint files and aliases](physics_informed/results/checkpoint_reevaluation/report/checkpoint_inventory.csv), [W1 hashes](physics_informed/results/w1/report/checkpoint_manifest.csv), [official artifact hashes](physics_informed/results/master_metrics/report/checkpoint_manifest.csv). |
| Earlier training artifacts retained only by local stable-pretraining | `~/.cache/stable-pretraining/runs/` | Canonical paths and recoverability are in the inventory. Some source weights no longer resolve. |
| Exports copied for organizer evaluation | `corpus/experiments/submission_exports/` | [Download planning record and SHA-256](physics_informed/results/round_y/submission_log_2026-11-29.md). Use the official ledger for scored identities. |
| Frozen latents, probe predictions, calibration arrays and motion shards | `corpus/experiments/campaign-stage1/frozen/`, `corpus/experiments/state-diagnostics/`, `corpus/experiments/checkpoint_reevaluation/`, `corpus/experiments/master_metrics/raw/`, `corpus/experiments/round_y/motion/` | Reconstruct using the family cache, readout and motion commands. Hashes, fixed windows and scores are committed separately. |
| Full training, scheduler and Slurm logs | `corpus/experiments/*/logs/`, `slurm_logs/` and per-run `metrics.csv` | Key progress and telemetry survive in aggregated reports, alongside the [exact configuration and status archives](physics_informed/provenance/). |
| Local validation assets and temporary checkpoints | `corpus/experiments/*/validation/` and `smoke/` | Validation code, small status files and available comparisons are published. Temporary model files remain in the archive. |

Use the SHA-256 column in the checkpoint manifest to verify a copied model. If a collaborator lacks archive access, each experiment recipe provides reconstruction steps where the training configuration survived. New runs can differ numerically with hardware, runtime versions and legacy checkpoint RNG limitations. Some early runs survive only in aggregate/per-seed reports. No exact re-export is implied for missing weights, or where the organizer did not provide an upload digest.

## Verify the published research

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python experiments/physics_informed/test_protocol.py
.venv/bin/python experiments/physics_informed/breakthrough_campaign.py --help
.venv/bin/python experiments/physics_informed/w1_campaign.py --help
```

Use the family READMEs for full training, cache and evaluation commands. Artifact paths shown inline in the Markdown inventory name the original external archive. Derived figures, Markdown/PDF/HTML reports, compact provenance and result tables are stored in Git. Raw datasets, caches, checkpoints and newly trained ONNX models stay external. The pre-existing organizer example model remains tracked.
