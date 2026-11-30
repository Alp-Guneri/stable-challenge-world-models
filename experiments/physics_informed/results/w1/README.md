# W1 corruption-robust single-step world model

[Full Markdown analysis](report/w1_findings.md) · [Experiment configuration](../../configs/w1.json)

The experiment uses the ordinary checkpoint evaluation pipeline and immutable fixed-window manifest. Training checkpoints, ONNX exports, forecasts and reports are addressed by step and SHA-256. Their paths are recorded in the generated milestone and checkpoint CSVs. World-model training uses the shared ablation trainer.

## Reproduce from the repository root

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
env -u LD_LIBRARY_PATH .venv/bin/python experiments/physics_informed/w1_validate.py
env -u LD_LIBRARY_PATH .venv/bin/python experiments/physics_informed/w1_campaign.py validate-resume
tmux new-session -d -s w1 'env -u LD_LIBRARY_PATH OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -u experiments/physics_informed/w1_campaign.py supervise --node braves'
```

The supervisor keeps one training process, evaluates checkpoints in CPU subprocesses and resumes a failed trainer from the latest complete milestone or 512-update recovery checkpoint. It stores output under `corpus/experiments/w1`. GPU microbenchmarks are synthetic and save no trained checkpoints. For a specific checkpoint, rerun evaluation idempotently with the command below.

```bash
env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python experiments/physics_informed/w1_campaign.py evaluate 24576
.venv/bin/python experiments/physics_informed/w1_campaign.py report
```
