# Frozen structured dynamics diagnosis

[Markdown findings](findings.md) · [Graphical HTML findings](findings.html) · [Checkpoint mapping](checkpoint_mapping.json)

Run from the repository root with the existing virtual environment and corpus.
F5 is the final Stage 6 checkpoint and S1–S3 are the final hybrid campaign
checkpoints. The experiment reads their existing checkpoint and ONNX files.
Intervention outputs remain offline arrays under
`corpus/experiments/structured_diagnostics/`.

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
for model in F5 S1 S2 S3; do
  CUDA_VISIBLE_DEVICES= .venv/bin/python experiments/physics_informed/diagnose_structured.py "$model"
  CUDA_VISIBLE_DEVICES= .venv/bin/python experiments/physics_informed/analyze_structured_failure.py "$model"
done
for model in S1 S2 S3; do
  .venv/bin/python experiments/physics_informed/structured_gradient_diagnostics.py "$model" --device cuda
done
CUDA_VISIBLE_DEVICES= .venv/bin/python experiments/physics_informed/report_structured_failure.py
```

Each model's inference and scoring commands can run on a separate CPU worker.
Scoring requires that model's inference output. The independent gradient
command can also run with `--device cpu`. The reference MLP probes are
diagnostic readouts fitted only on development data. Model parameters, buffers
and original optimizer states are kept intact. Future encoded inputs in
oracle and teacher-forced modes are isolated from the exported models.
