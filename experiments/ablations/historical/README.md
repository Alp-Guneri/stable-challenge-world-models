# Early CNN, motion-head and LeWM evaluations

These scripts capture the original two November 20 workflows. The common trainer wrapper records the exact command and exit status. Run from the checkout root with `.venv` and the organizer corpus installed.

```bash
bash experiments/ablations/historical/train.sh 20261120-cnn-ablations reference \
  .venv/bin/python example_train.py --corpus corpus --val-frac 0.1 --steps 24000 \
  --precision 16-mixed --seed 0 --workers 4 \
  --out corpus/experiments/20261120-cnn-ablations/reference.onnx
```

The root [research overview](../../../README.md) has the matched reference, action-head, motion-head, Strong and LeWM training arguments. The two evaluator directories preserve the early action-diagnostic output key conventions. The LeWM sweep accepts `WM_LEWM_JOB_ID` for a current compatible Slurm allocation. For historical Strong snapshot comparisons, set `WM_STRONG_SNAPSHOTS` to the baseline snapshot directory, regenerating it with `train_strong.py --snapshot-every 10000 --snapshot-dir <directory>` if needed. The evaluator scripts wait for their required run markers and artifacts. The original artifact locations are under `corpus/experiments/20261120-cnn-ablations` and `corpus/experiments/20261120-motion-lewm`.

- [Early reference, action and motion variants](../results/20261120-cnn-ablations/report/)
- [Strong, seed-1 reference and LeWM batches](../results/20261120-motion-lewm/report/)
