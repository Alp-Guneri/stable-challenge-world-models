# Dynamics prediction with a frozen reference encoder

P0–P5 use the same cached development latents and matched episode sampling. The residual MLP remained the physical forecasting control. The earlier 24k reference is a separate benchmark with a different optimization history.

[Historical discussion](findings.md) · [Ranking](summary.csv) · [Per-run metrics](per_run.csv) · [Horizon metrics](horizons.csv) · [Rollout plot](rollouts.png) · [Training and evaluation commands](../../../STAGES23.md)
