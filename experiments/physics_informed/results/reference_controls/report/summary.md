# Reference controls and standardized screening

The matched seed-0 stacked CNN reference ran to 32,768 updates. The exact episode partition, metric definitions, frozen-cache verification and commands are in the [reference protocol](../../../REFERENCE.md).

The seed-1 InfoNCE ×8 control gained 0.0248 pooled blend and 4.97 pp retrieval relative to InfoNCE ×1 at 24,576 updates. Its green-maze displacement error rose by 0.239 px. The matched seed-0 comparison uses an older reference with a longer cosine schedule.

- [Reference and historical diagnostics summary](summary.csv) · [Environment and horizon scores](horizons.csv)
- [Scratch loss controls](contrastive-controls.csv) · [Control horizons](contrastive-control-horizons.csv) · [Matched comparisons](contrastive-control-comparison.csv)
- [Training and export configurations](run-configurations.json) · [Screening provenance](screen-run-metadata.json) · [Frozen cache audit](cache-verified.json)
