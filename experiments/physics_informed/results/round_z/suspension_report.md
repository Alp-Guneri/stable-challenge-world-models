# Extended training suspension

| Model | Status | Update | Screening % | Scheduler LR | GPU | Slurm step | RNG |
| --- | --- | --- | --- | --- | --- | --- | --- |
| L1 | completed | 100000 | 79.97 | 0 | RTX 2080 Ti | 245508_1 | Absent in archived trainer |
| L3 | suspended | 94208 | 81.77 | 8.254642e-06 | L40 | 247779.4 | Absent in archived trainer |
| L4 | suspended | 88064 | 83.14 | 3.4742618e-05 | RTX 2080 Ti | 245508_3.37 | Absent in archived trainer |
| L2 | suspended | 90112 | 82.01 | 2.3931036e-05 | RTX 2080 Ti | 245508_2.39 | Absent in archived trainer |
| Y1 | suspended | 45056 | 83.83 | 0.0005773483 | L40 | 247779.25 | cuda, numpy, python, torch |

The legacy trainers had no on-demand save hook. Each unfinished process was frozen at the next atomic recovery publication and its training step was released after checkpoint verification. The manifest records the exact committed optimizer update, scheduler, SHA-256 and resume command. The sampler regenerates the stream from its seed and skips recorded consumed windows. The DataLoader prefetch queue is unavailable. L1–L4 were launched before global RNG capture was added, so exact stochastic replay cannot be guaranteed.

## L1

Checkpoint `/cs/local/nbu/people/ashah264/stable-challenge-world-models/corpus/experiments/breakthrough_campaign/training/L1/cnn-mlp-ref_nce8x/seed0/step_100000/training.ckpt`.

## L3

Checkpoint `/cs/local/nbu/people/ashah264/stable-challenge-world-models/corpus/experiments/breakthrough_campaign/training/L3/cnn-mlp-ref_nce8x/seed0/step_94208/training.ckpt`.

From the repository root inside a suitable GPU allocation:

```bash
env -u LD_LIBRARY_PATH OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /cs/local/nbu/people/ashah264/stable-challenge-world-models/.venv/bin/python -u experiments/ablations/train.py --encoder cnn --predictor mlp --candidate T4 --name L3 --steps 100000 --milestones 4096 8192 16384 24576 32768 49152 65536 81920 100000 --loss ref_nce8x --seeds 1 --workers 3 --val-frac .1 --batch-size 128 --precision 32-true --disable-tf32 --recovery-interval 2048 --results-root /cs/local/nbu/people/ashah264/stable-challenge-world-models/corpus/experiments/breakthrough_campaign/training --skip-eval --resume-checkpoint /cs/local/nbu/people/ashah264/stable-challenge-world-models/corpus/experiments/breakthrough_campaign/training/L3/cnn-mlp-ref_nce8x/seed0/step_94208/training.ckpt
```

## L4

Checkpoint `/cs/local/nbu/people/ashah264/stable-challenge-world-models/corpus/experiments/breakthrough_campaign/training/L4/cnn-mlp-ref_nce8x/seed0/step_88064/training.ckpt`.

From the repository root inside a suitable GPU allocation:

```bash
env -u LD_LIBRARY_PATH OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /cs/local/nbu/people/ashah264/stable-challenge-world-models/.venv/bin/python -u experiments/ablations/train.py --encoder cnn --predictor mlp --candidate T1 --name L4 --steps 100000 --milestones 4096 8192 16384 24576 32768 49152 65536 81920 100000 --loss ref_nce8x --seeds 1 --workers 3 --val-frac .1 --batch-size 128 --precision 32-true --disable-tf32 --recovery-interval 2048 --results-root /cs/local/nbu/people/ashah264/stable-challenge-world-models/corpus/experiments/breakthrough_campaign/training --skip-eval --resume-checkpoint /cs/local/nbu/people/ashah264/stable-challenge-world-models/corpus/experiments/breakthrough_campaign/training/L4/cnn-mlp-ref_nce8x/seed0/step_88064/training.ckpt
```

## L2

Checkpoint `/cs/local/nbu/people/ashah264/stable-challenge-world-models/corpus/experiments/breakthrough_campaign/training/L2/cnn-mlp-ref_nce8x/seed0/step_90112/training.ckpt`.

From the repository root inside a suitable GPU allocation:

```bash
env -u LD_LIBRARY_PATH OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /cs/local/nbu/people/ashah264/stable-challenge-world-models/.venv/bin/python -u experiments/ablations/train.py --encoder cnn --predictor mlp --candidate T5 --name L2 --steps 100000 --milestones 4096 8192 16384 24576 32768 49152 65536 81920 100000 --loss ref_nce8x --seeds 1 --workers 3 --val-frac .1 --batch-size 128 --precision 32-true --disable-tf32 --recovery-interval 2048 --results-root /cs/local/nbu/people/ashah264/stable-challenge-world-models/corpus/experiments/breakthrough_campaign/training --skip-eval --resume-checkpoint /cs/local/nbu/people/ashah264/stable-challenge-world-models/corpus/experiments/breakthrough_campaign/training/L2/cnn-mlp-ref_nce8x/seed0/step_90112/training.ckpt
```

## Y1

Checkpoint `/cs/local/nbu/people/ashah264/stable-challenge-world-models/corpus/experiments/round_y/training/Y1/cnn-mlp-ref_nce8x/seed0/step_45056/training.ckpt`.

From the repository root inside a suitable GPU allocation:

```bash
env -u LD_LIBRARY_PATH OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /cs/local/nbu/people/ashah264/stable-challenge-world-models/.venv/bin/python -u experiments/ablations/train.py --encoder cnn --predictor mlp --candidate X4 --name Y1 --steps 100000 --milestones 4096 8192 16384 24576 32768 49152 65536 81920 100000 --loss ref_nce8x --seeds 1 --workers 3 --val-frac .1 --batch-size 128 --precision 32-true --disable-tf32 --recovery-interval 2048 --results-root /cs/local/nbu/people/ashah264/stable-challenge-world-models/corpus/experiments/round_y/training --skip-eval --resume-checkpoint /cs/local/nbu/people/ashah264/stable-challenge-world-models/corpus/experiments/round_y/training/Y1/cnn-mlp-ref_nce8x/seed0/step_45056/training.ckpt
```
