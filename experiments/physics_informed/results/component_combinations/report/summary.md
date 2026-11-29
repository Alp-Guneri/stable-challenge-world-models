# Stage 7 world model screening

**28 of 28 checkpoints screened.** The confirmation episodes remain reserved.

All candidates use the Stage 6 reference CNN, 256-dimensional latent, InfoNCE ×8 and the same 24,576-update training schedule. The screening set contains 167 episodes. Position and displacement use 2D RMSE in pixels. Velocity RMSE uses pixels per environment step.

G2 and G3 reuse the F5 and F2 code paths and change the training seed to 1. G5 adds a nonlinear generator that sees the current latent and scene, G6 modulates both 512-wide hidden layers, and G7 adds a generator that sees the current raw action block and scene. All three retain F4's input modulation and reproduce F4 at initialization. G7's generator conditions on scene identity. F5 uses temporal convolutions over each action block independently of scene identity. Relative to F4, predictor parameters increase by 25,152 for G5, 4,096 for G6 and 17,280 for G7.

## Ranked results

| Updates | Pooled rank | Candidate | Seed | Blend ↑ | Retrieval ↑ | Motion R² ↑ | Latent NMSE ↓ | Action rank ↑ | Green displacement ↓ | Red displacement ↓ |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 1 | G4 | 1 | 0.9982 | 78.47% | 0.9510 | 0.0962 | 81.98% | 6.342 | 3.435 |
| 4,096 | 2 | G5 | 0 | 0.9948 | 78.05% | 0.9502 | 0.0945 | 82.13% | 6.840 | 3.382 |
| 4,096 | 3 | G2 | 1 | 0.9941 | 77.72% | 0.9519 | 0.0949 | 81.92% | 6.567 | 3.586 |
| 4,096 | 4 | G1 | 0 | 0.9941 | 77.84% | 0.9510 | 0.0930 | 82.04% | 6.686 | 3.246 |
| 4,096 | 5 | G7 | 0 | 0.9863 | 76.86% | 0.9497 | 0.0959 | 81.92% | 6.585 | 2.937 |
| 4,096 | 6 | G6 | 0 | 0.9849 | 77.10% | 0.9461 | 0.0949 | 81.68% | 6.719 | 3.715 |
| 4,096 | 7 | G3 | 1 | 0.9847 | 76.89% | 0.9475 | 0.1082 | 81.11% | 6.753 | 3.510 |
| 8,192 | 1 | G4 | 1 | 1.0151 | 80.87% | 0.9521 | 0.0879 | 83.59% | 6.592 | 3.209 |
| 8,192 | 2 | G2 | 1 | 1.0118 | 80.24% | 0.9531 | 0.0908 | 83.95% | 6.476 | 3.246 |
| 8,192 | 3 | G5 | 0 | 1.0103 | 80.15% | 0.9520 | 0.0911 | 82.57% | 6.365 | 3.333 |
| 8,192 | 4 | G7 | 0 | 1.0096 | 80.12% | 0.9514 | 0.0809 | 83.50% | 6.357 | 2.957 |
| 8,192 | 5 | G1 | 0 | 1.0054 | 79.10% | 0.9544 | 0.0836 | 83.62% | 6.385 | 2.821 |
| 8,192 | 6 | G6 | 0 | 1.0034 | 79.55% | 0.9486 | 0.0847 | 83.02% | 6.420 | 3.189 |
| 8,192 | 7 | G3 | 1 | 0.9996 | 78.95% | 0.9488 | 0.1001 | 82.78% | 6.736 | 3.360 |
| 16,384 | 1 | G1 | 0 | 1.0334 | 83.38% | 0.9539 | 0.0704 | 84.76% | 6.003 | 2.379 |
| 16,384 | 2 | G5 | 0 | 1.0301 | 83.32% | 0.9505 | 0.0740 | 84.25% | 6.130 | 2.536 |
| 16,384 | 3 | G2 | 1 | 1.0281 | 82.40% | 0.9553 | 0.0715 | 84.46% | 6.077 | 2.292 |
| 16,384 | 4 | G4 | 1 | 1.0250 | 82.31% | 0.9524 | 0.0706 | 84.37% | 6.127 | 2.632 |
| 16,384 | 5 | G7 | 0 | 1.0245 | 82.99% | 0.9465 | 0.0675 | 84.55% | 6.150 | 2.469 |
| 16,384 | 6 | G6 | 0 | 1.0245 | 82.93% | 0.9469 | 0.0666 | 83.98% | 6.172 | 2.563 |
| 16,384 | 7 | G3 | 1 | 1.0194 | 81.65% | 0.9510 | 0.0793 | 83.38% | 6.276 | 2.701 |
| 24,576 | 1 | G5 | 0 | 1.0372 | 84.46% | 0.9498 | 0.0690 | 84.28% | 5.918 | 2.221 |
| 24,576 | 2 | G2 | 1 | 1.0356 | 83.56% | 0.9550 | 0.0665 | 84.49% | 5.836 | 2.073 |
| 24,576 | 3 | G4 | 1 | 1.0350 | 83.95% | 0.9512 | 0.0655 | 84.55% | 5.918 | 2.277 |
| 24,576 | 4 | G1 | 0 | 1.0341 | 83.32% | 0.9551 | 0.0666 | 84.82% | 5.777 | 2.108 |
| 24,576 | 5 | G7 | 0 | 1.0296 | 83.83% | 0.9458 | 0.0628 | 84.34% | 5.929 | 2.293 |
| 24,576 | 6 | G6 | 0 | 1.0293 | 83.83% | 0.9455 | 0.0619 | 84.10% | 5.900 | 2.124 |
| 24,576 | 7 | G3 | 1 | 1.0291 | 82.87% | 0.9528 | 0.0721 | 83.47% | 6.009 | 2.107 |

## Replication and combined objectives

Latest seed-matched four-way comparison at **24,576 updates**.

| Seed | Metric | ×8 control | Velocity | Action encoder | Combined | Combined minus velocity | Combined minus action |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | Pooled blend | 1.0323 | 1.0368 | 1.0359 | 1.0341 | -0.0027 | -0.0018 |
| 0 | Green displacement (px) | 6.0067 | 5.8993 | 5.8825 | 5.7774 | -0.1220 | -0.1052 |
| 1 | Pooled blend | 1.0325 | 1.0291 | 1.0356 | 1.0350 | +0.0059 | -0.0006 |
| 1 | Green displacement (px) | 6.0187 | 6.0094 | 5.8364 | 5.9179 | -0.0915 | +0.0815 |

The factorial CSV reports the difference between the combined effect and the sum of the individual effects within each seed. Check agreement across both seeds before interpreting complementarity.

## FiLM against F4

| Updates | Candidate | Pooled blend Δ | Green displacement Δ (px) | Red displacement Δ (px) |
|---:|---|---:|---:|---:|
| 4,096 | G5 | +0.0079 | +0.128 | -0.968 |
| 4,096 | G7 | -0.0005 | -0.127 | -1.413 |
| 4,096 | G6 | -0.0019 | +0.006 | -0.635 |
| 8,192 | G5 | -0.0000 | -0.223 | +0.534 |
| 8,192 | G7 | -0.0007 | -0.232 | +0.158 |
| 8,192 | G6 | -0.0069 | -0.168 | +0.390 |
| 16,384 | G5 | +0.0035 | -0.073 | +0.122 |
| 16,384 | G7 | -0.0021 | -0.053 | +0.055 |
| 16,384 | G6 | -0.0021 | -0.030 | +0.149 |
| 24,576 | G5 | +0.0116 | -0.107 | +0.128 |
| 24,576 | G7 | +0.0040 | -0.095 | +0.201 |
| 24,576 | G6 | +0.0037 | -0.124 | +0.031 |

The physical metric intervals resample 10,000 matched screening episodes with replacement within each evaluation cohort. They quantify episode-level evaluation uncertainty for these checkpoints. The seed comparisons measure variability across the two trained seeds, with GPU model differences for some candidate-control pairs. G5–G7 each have one seed. Intervals are unadjusted.

### Final green displacement differences

| Candidate | Comparison | Δ RMSE (px) | Paired 95% interval (px) |
|---|---|---:|---:|
| G1 | F2 | -0.122 | -0.320 to +0.072 |
| G1 | F5 | -0.105 | -0.259 to +0.055 |
| G1 | nce8_s0 | -0.229 | -0.393 to -0.068 |
| G2 | F5 | -0.046 | -0.212 to +0.128 |
| G2 | nce8_s1 | -0.182 | -0.384 to +0.008 |
| G3 | F2 | +0.110 | -0.086 to +0.299 |
| G3 | nce8_s1 | -0.009 | -0.203 to +0.175 |
| G4 | G2 | +0.082 | -0.088 to +0.240 |
| G4 | G3 | -0.092 | -0.253 to +0.073 |
| G4 | nce8_s1 | -0.101 | -0.275 to +0.078 |
| G5 | F4 | -0.107 | -0.280 to +0.079 |
| G5 | nce8_s0 | -0.089 | -0.258 to +0.077 |
| G6 | F4 | -0.124 | -0.297 to +0.037 |
| G6 | nce8_s0 | -0.107 | -0.279 to +0.067 |
| G7 | F4 | -0.095 | -0.265 to +0.074 |
| G7 | nce8_s0 | -0.078 | -0.264 to +0.102 |

## Confirmation and submission

- Velocity supervision changed the blend by +0.0045 and -0.0034 for seeds 0 and 1. Green displacement changed by -0.107 and -0.009 px.
- Action encoding changed the blend by +0.0036 and +0.0031 for seeds 0 and 1. Green displacement changed by -0.124 and -0.182 px.
- Combined model changed the blend by +0.0017 and +0.0025 for seeds 0 and 1. Green displacement changed by -0.229 and -0.101 px.

Across the two seeds, the combined model fell short of an individual change on at least one selection metric.

Advance Action encoding, Combined model to confirmation alongside the matched InfoNCE ×8 control. These configurations improved both screening point estimates in both seeds.
G5 also cleared both FiLM screening comparisons and has one training seed.
Select the official submission after comparing the shortlisted checkpoints on the reserved episodes.


## Checkpoints and compute

| Candidate | Configuration | GPU | Updates/s | Mean GPU utilization | Peak VRAM | Train minutes | Predictor parameters | ONNX |
|---|---|---|---:|---:|---:|---:|---:|---:|
| G1 | Velocity supervision + temporal action encoder | gpu1902 | 6.331 | 24.4% | 1.07 GiB | 65.1 | 616448 | 6.04 MiB |
| G2 | Temporal action encoder (F5 replication) | gpu2301 | 8.662 | 14.9% | 1.38 GiB | 47.8 | 616448 | 6.04 MiB |
| G3 | Velocity supervision (F2 replication) | gpu1904 | 6.863 | 25.7% | 1.06 GiB | 61.2 | 530688 | 5.70 MiB |
| G4 | Velocity supervision + temporal action encoder | gpu1901 | 6.205 | 24.3% | 1.07 GiB | 67.0 | 616448 | 6.04 MiB |
| G5 | State-dependent FiLM | gpu2002 | 6.16 | 23.4% | 1.06 GiB | 69.8 | 556864 | 5.82 MiB |
| G6 | Multi-layer environment FiLM | gpu2003 | 6.112 | 23.5% | 1.07 GiB | 66.4 | 535808 | 5.73 MiB |
| G7 | Environment-and-action-dependent FiLM | braves | 10.74 | 34.6% | 1.15 GiB | 39.3 | 548992 | 5.79 MiB |

- [Full campaign ranking](all-candidate-ranks.csv)
- [Combination and replication horizons](horizons.csv)
- [Adaptive FiLM horizons](../../adaptive_film/report/horizons.csv)
- [Combination and replication deltas](comparison.csv)
- [Adaptive FiLM comparison deltas](../../adaptive_film/report/comparison.csv)
- [Combination and replication intervals](paired-intervals.csv)
- [Adaptive FiLM intervals](../../adaptive_film/report/paired-intervals.csv)
- [Factorial and seed comparisons](seed-comparison.csv)
- [GPU telemetry](utilization.json)
- [Checkpoint status](screen-status.json)
- [Launch commands and allocations](launch-manifest.json)
