# Frozen world-model diagnostics

The reference CNN recovers green-maze velocity about as accurately as the three sampled positions. The per-frame ViT localizes the sprite most accurately. Its current embedding gives little velocity information to either probe, but its three frame embeddings together give the best all-path green velocity result.

## Comparison

All entries use held-out episodes. Position and five-step displacement are 2D RMSE in pixels, velocity is 2D RMSE in pixels per environment step. The position and displacement columns use the nonlinear probe. Values for reference models average seed metrics. The ViT history row probes the three embeddings from the same LeWM checkpoint.

| Representation | Environment | Position | Instant velocity, ridge | Instant velocity, MLP | Velocity R², MLP | Direct five-step displacement |
|---|---|---:|---:|---:|---:|---:|
| Three positions | Red | <0.01 | 0.867 | 0.857 | 0.678 | 1.489 |
| Reference CNN | Red | 1.262 | 0.941 | 0.889 | 0.655 | 1.122 |
| Strong CNN | Red | 1.002 | 0.901 | 0.882 | 0.661 | 1.221 |
| Per-frame ViT, current | Red | 0.641 | 1.472 | 1.469 | 0.056 | 0.877 |
| Per-frame ViT, history | Red | 0.776 | 0.907 | 0.878 | 0.662 | 0.958 |
| Reference + motion head | Red | 1.216 | 0.935 | 0.892 | 0.651 | 1.145 |
| Strong + motion head | Red | 1.033 | 0.906 | 0.898 | 0.648 | 1.238 |
| Three positions + privileged inputs | Red | — | — | — | — | 1.472 |
| Three positions | Green | <0.01 | 0.661 | 0.620 | 0.802 | 3.065 |
| Reference CNN | Green | 0.883 | 0.626 | 0.622 | 0.800 | 3.065 |
| Strong CNN | Green | 0.978 | 0.640 | 0.638 | 0.789 | 3.214 |
| Per-frame ViT, current | Green | 0.310 | 1.385 | 1.384 | 0.012 | 5.586 |
| Per-frame ViT, history | Green | 0.320 | 0.635 | 0.597 | 0.815 | 2.934 |
| Reference + motion head | Green | 0.801 | 0.627 | 0.624 | 0.799 | 3.056 |
| Strong + motion head | Green | 0.977 | 0.618 | 0.617 | 0.803 | 3.140 |
| Three positions + privileged inputs | Green | — | — | — | — | 1.024 |

The green finite difference over the last five steps gives 0.745 RMSE on all paths and 0.560 on wall-clear velocity segments. On the 183 clear segments, the nonlinear probes give 0.547 for three positions, 0.570 for ViT history, 0.600 for reference, 0.628 for Strong, and 1.558 for ViT current. The ViT history advantage over three positions on all paths is 0.023 [0.007, 0.038] px/step. On clear segments the three-position probe leads by 0.023 [0.0001, 0.045]. These are paired episode-bootstrap intervals. The position baseline is one estimator of available motion. The reversal merits checking sensitivity to walls and tracking quality before attributing the all-path improvement to a particular image cue.

In green, the earlier and recent average velocity probes for ViT history reach 0.091 and 0.089 px/step. Reference reaches 0.157 and 0.160. Across these representations the previous green action has mean-axis R² near zero. The privileged displacement diagnostic supplies the measured one-frame velocity and previous command together. Its improvement measures the value of these extra observations under this protocol. The previous, larger-data position and privileged MLPs score 2.891 and 0.903 px on the same 740 windows. Probe budget matters when interpreting small differences.

## Rollouts and architectural decisions

| Within-environment retrieval | Environment | +5 | +10 | +15 | +20 | +25 |
|---|---|---:|---:|---:|---:|---:|
| Reference CNN | Red | 97.0% | 91.3% | 83.4% | 80.7% | 79.6% |
| Strong CNN | Red | 98.5% | 93.9% | 88.0% | 85.5% | 85.0% |
| Per-frame ViT | Red | 68.2% | 58.8% | 48.1% | 46.6% | 40.9% |
| Reference CNN | Green | 80.8% | 69.1% | 62.2% | 49.9% | 46.2% |
| Strong CNN | Green | 74.1% | 70.0% | 65.0% | 51.1% | 45.1% |
| Per-frame ViT | Green | 7.7% | 4.1% | 3.4% | 4.9% | 5.1% |

The per-frame ViT's own predictor reads all three embeddings. On green paths it predicts five-step displacement with 3.113 px RMSE, measured by differencing decoded positions. The direct probe on the same history and actions reaches 2.934. Its +5 predicted absolute position error of 3.110 px is comparable to the reference CNN's 3.208 despite their large retrieval gap. A single-frame target can represent two similar-looking configurations moving in different directions, and retrieval is sensitive to latent features beyond position. Both effects are plausible. These measurements cannot isolate their relative contributions.

For reference, the same frozen position probe gives 0.894 px at +25 when shown the encoded real green future and 8.042 px when shown the rollout. The corresponding velocity errors are 0.604 and 0.938 px/step. Future prediction and uncertainty account for much of the long-horizon error. The current encoder already makes most of the position-baseline velocity signal accessible. Failed probes establish limits of these readouts.

The stacked-frame and Space-Time checkpoints were unavailable. In the earlier matched three-seed 32,768-step suite, pooled retrieval was 47.0% for stacked-frame and 69.1% for Space-Time, with stacked-frame seeds ranging from 33.6% to 72.9%. This supports investigating Space-Time's seed stability. Their relative velocity decodability is unmeasured. [Earlier encoder suite](../ablations/results/encoder/report/summary.md)

1. Test a hybrid that preserves per-frame spatial features, then fuses the three embeddings with their signed temporal differences before the action-conditioned predictor. Make the real future target use the same temporal fusion. Compare with a matched stacked CNN using the same loss, predictor, budget and seeds. Score position, velocity, retrieval and displacement together.
2. Test a training-only signed velocity head on the fused latent. Use sampled five-step average velocity as the directly observable target and ablate the one-step proxy separately. The existing head supervises an unsigned spatial distribution of image changes. It improved Strong's green velocity RMSE by 0.021 [0.006, 0.037] px/step in one seed, while the two reference seeds showed no reliable improvement. Check green clear paths and red rollouts before advancing a variant.
3. Compare a replacement action-conditioned predictor on a frozen fused representation with the existing rollout. Track the gap between decoded observed and predicted future position by horizon. This isolates predictor changes while holding the encoded information fixed.

## Protocol and reproduction

Seven local ONNX exports were frozen. Reference and reference + motion head use 24k steps, D=256, seeds 0 and 1, batch 128, a residual MLP and the reference retrieval/latent MSE/VCReg objective. Strong and Strong + motion head use 40k, D=512, seed 0, explicit differences/coordinates, a wider MLP and later-horizon weighting. The added head has weight 0.25. LeWM-long uses 40k, D=96 per frame, seed 0, 8×8 patches, a six-layer per-frame ViT and six-layer action-conditioned transformer, MSE + SIGReg, batch 128. Learning rates, losses, predictors, widths, and available seeds differ across families. Only the two reference auxiliary-head pairs and the Strong auxiliary-head pair are within-family controls.

Episode IDs 0–2665 fit the probes, 2666–2998 select hyperparameters, and 2999–3331 form the test set. The world models had reserved these final 333 episodes. There are 21,328 fit, 2,664 validation and 1,332 test windows. Eight windows per episode were sampled for fit and validation, and four for test using the repository's seed-0 proxy windows. All six observation times use their own trailing triplet at offsets −10, −5, 0. Only the starting triplet and the permitted action prefix enter each rollout. Real future triplets supply the evaluation targets. Encoder-only graphs contain only a frames input, and their output was checked against each full export's z0.

Physical labels reuse the tracked sprite centroid, x right and y down. The five state targets are position, last and earlier five-step mean velocity, one-step velocity proxy and previous raw action. Absolute action units are undocumented. State wall-clear means the t−1 to t segment passes the prior image-based 4 px red or 3 px green margin. Future rows require clearance from t−1 to the endpoint. The clear flag on an average velocity row concerns the current segment only. All-path fits are used for both masks. Paths remaining clear through +20 or +25 are too sparse for inference, with at most two windows per environment at each of those horizons.

Each environment and input representation has its own training-set standardization, two-axis ridge validation per target and a two-hidden-layer 96-unit SiLU residual MLP on top of the fitted linear prediction. Five standardized state targets share its trunk with validation-selected stopping per target. Direct displacement uses a separate matched probe and the five future raw actions. The only privileged input is in the explicitly marked direct comparison. Reported R² averages x and y R² equally. Reported 2D RMSE is the square root of mean squared Euclidean error. The 2,000-draw paired bootstrap resamples episodes; it conditions on the available checkpoints and fitted probes. Seed means average scores, not predictions.

Retrieval uses the existing cosine top-1 implementation. Each query can retrieve itself or any window from another episode. The mixed pool has 1,329 eligible candidates, red 589, green 737. Both pools use identical similarities. Wall-clear scores filter queries and retain all candidates. NMSE is reported with the repo's one-row roll, in mixed and same-environment pools. That roll frequently selects another window in the same episode. An additional within-environment denominator always selects a different episode.

Run from the repository root with its Python environment and the exports listed in [config.json](config.json). The early training commands and model paths are described in the [root README](../../README.md) and [historical workflows](../ablations/historical/README.md). Run the [centroid and collision-mask pipeline](../data_analysis/README.md#physical-dynamics-and-action-timing) first to reproduce the campaign's physical labels.

```bash
d=experiments/state_diagnostics
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
.venv/bin/python "$d/data.py"
for m in reference_s0 reference_s1 strong perframe motion_s0 motion_s1 strong_motion; do
  .venv/bin/python "$d/extract.py" "$m"
  .venv/bin/python "$d/probe.py" "$m"
done
for m in positions privileged perframe_context; do .venv/bin/python "$d/probe.py" "$m"; done
.venv/bin/python "$d/report.py"
```

[Configuration](config.json) · [Consolidated comparison](results/representation_probes/report/comparison.csv) · [Per-axis metrics for every target, probe, split of paths and horizon](results/representation_probes/report/physical.csv) · [Retrieval and NMSE](results/representation_probes/report/retrieval.csv) · [Paired intervals](results/representation_probes/report/paired_intervals.csv) · [Matched displacement](results/representation_probes/report/decoded_displacement.csv) · [Previous baseline on the same windows](results/representation_probes/report/previous_displacement_matched.csv) · [Probe plot](results/representation_probes/report/state_probes.png) · [Horizon plot](results/representation_probes/report/horizons.png)

The published report includes checkpoint hashes, validation selections, metrics and the exact window manifest. The commands also regenerate held-out target arrays and raw per-model predictions in the local results directory. Prediction arrays are indexed by environment, task, method, target and horizon in test-manifest order within environment. To reproduce the optional previous-baseline comparison, retain the previous five-step prediction CSV in its original corpus experiment folder.
