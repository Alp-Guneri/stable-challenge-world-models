# Adaptive FiLM

G5 uses environment and current latent, G6 modulates both predictor hidden layers by environment, and G7 uses environment and the upcoming five-action block. All three share F4's original residual MLP and reproduce its outputs at initialization. G7's generator is scene-dependent. F5's action encoder uses scene-independent temporal convolutions.

G5 led the Stage 7 screening blend at 1.0372. Compared with F4, it reduced mean green displacement by 0.107 px and increased red displacement by 0.128 px. Its paired green interval includes zero. Each FiLM variant uses one training seed.

[Combined Stage 7 report](../../component_combinations/report/summary.md) · [Ranked metrics](summary.csv) · [Horizon metrics](horizons.csv) · [Matched deltas](comparison.csv) · [Paired intervals](paired-intervals.csv) · [Implementation](../../../film_variants.py)
