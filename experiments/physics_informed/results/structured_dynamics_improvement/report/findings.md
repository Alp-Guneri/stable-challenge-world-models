# Structured dynamics improvement

T1’s stronger position term yielded 2.60 px at +5 and 6.17 px at +25. Archived S3 yielded 4.14 px at +5 and 7.92 px at +25 with the same probe protocol. T1 preserved full-latent encoded position (0.178 px versus 0.186 px), while its position component alone decoded at 0.631 px versus 0.317 px for S3.

T2 reached 84.88% retrieval and 1.560 px position-only encoded RMSE. S3 reached 84.67% and 0.317 px.

The pooled +25 autoregressive minus teacher-forced position gap was 3.95 px for S3 and 3.47 px for T3. Teacher-forced +25 error was 3.96 px and 3.97 px, respectively.

Direct prediction alone (T5) yielded 5.64 px at +5 and 7.95 px at +25. T4 and T6, which share the balanced and mixed objectives, yielded 7.47 and 13.84 px at +25.

T4’s +25 position error was 7.47 px, compared with 6.71 px for balance alone and 7.43 px for mixed rollout alone.

T4 and T6 reached 85.51% and 84.19% retrieval. The best retrieval among the new runs was T4 at 85.51%. The best green displacement was T1 at 5.77 px.

Against E6 direct, T4 differed by +0.42 percentage points in screening retrieval (paired episode bootstrap 95% CI -0.75 to +1.68).

T1’s paired displacement changes against S3 were -0.99 px (95% CI -1.19 to -0.80) in green maze and -0.83 px (95% CI -1.04 to -0.62) in red wall.

On the previously inspected additional episodes, T1 led the evaluated new models at 85.30% retrieval. F5 reached 83.40% and E6 direct reached 84.79%.

F5’s best known official score is 1.139752. The best new screening estimate is 1.1436 (approximate 95% prediction interval 1.074–1.212). The fit uses seven official models and carries extra transfer uncertainty for structured architectures.

Preserve F5’s official result and the remaining submission. The campaign provides insufficient evidence of a reproducible retrieval improvement over E6 alongside F5-level physical forecasting.


## Final screening

| Model | Updates | Top-1 | Official estimate [95% PI] | Encoded pos. | +5 pos. | +25 pos. | Velocity RMSE | Green disp. | Red disp. | ONNX MiB | Training min. |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T4 | 24576 | 85.51% | 1.1436 [1.074, 1.212]* | 0.612 | 2.634 | 6.260 | 1.531 | 5.794 | 2.908 | 6.06 | 49.0 |
| T5 | 24576 | 85.45% | 1.1427 [1.073, 1.212]* | 0.175 | 4.027 | 6.873 | 1.161 | 7.251 | 2.454 | 6.06 | 63.5 |
| T1 | 24576 | 85.12% | 1.1382 [1.068, 1.207]* | 0.178 | 2.353 | 5.888 | 1.048 | 5.770 | 1.674 | 6.06 | 66.6 |
| E6_direct | — | 85.09% | 1.1378 [1.067, 1.208]* | 0.677 | 2.503 | 5.915 | 0.849 | 5.776 | 1.742 | 17.92 | — |
| T3 | 24576 | 84.94% | 1.1357 [1.064, 1.206]* | 0.174 | 3.230 | 6.687 | 3.836 | 6.611 | 2.191 | 6.06 | 80.2 |
| T2 | 24576 | 84.88% | 1.1349 [1.065, 1.204]* | 0.397 | 2.502 | 6.141 | 1.067 | 5.900 | 2.048 | 6.06 | 67.0 |
| S2 | 24576 | 84.73% | 1.1329 [1.062, 1.203]* | 0.727 | 11.485 | 14.823 | 5.343 | 16.088 | 8.978 | 5.93 | 56.1 |
| S3 | 24576 | 84.67% | 1.1320 [1.061, 1.201]* | 0.186 | 3.346 | 6.742 | 2.474 | 6.760 | 2.504 | 6.06 | 43.2 |
| T6 | 24576 | 84.19% | 1.1254 [1.056, 1.194] | 0.694 | 4.014 | 7.236 | 2.125 | 7.189 | 3.344 | 6.06 | 63.2 |
| F5 | 24576 | 84.16% | 1.1250 [1.054, 1.196] | 1.016 | 2.629 | 6.173 | 0.859 | 5.883 | 2.075 | 6.04 | 49.7 |
| S1 | 24576 | 83.95% | 1.1221 [1.051, 1.192] | 0.882 | 8.469 | 13.200 | 1.345 | 14.145 | 5.928 | 5.59 | 65.5 |

All physical metrics in the main table use the standardized full-latent MLP readout. The second table uses a development-fitted position-only ridge readout per model and environment, reused for encoded targets and predicted latents. Position and displacement are in pixels. Velocity is in pixels per environment step. Displacement and encoded-position columns average the five horizon-specific 2D RMSEs.

Official estimates use the frozen weakly anchored retrieval calibration. Its seven-model leave-one-out RMSE was 0.02273. The intervals describe proxy-to-official prediction uncertainty. An asterisk marks retrieval outside the calibration range.

All six runs use seed 0, batch 128 and the original S3 FP32 schedule. Mixed-rollout runs share encoded targets, the action transform and the first transition, and perform four additional predictor transitions per update.

The additional episodes were examined previously. Offline oracle and teacher-forced results are diagnostic and have no official-score estimates.

The legacy F5 screening bundle stores physical error arrays but lacks retrieval hit flags. We reconstructed the hit flags from its archived rollout and reproduced every recorded horizon rate before pairing. Bootstrap comparisons keep the retrieval candidate pools fixed.

A sustained two-minute sample measured T6 6.75 updates/s on gpu2301, T1 6.24 updates/s on gpu2003, T2 6.28 updates/s on gpu1901, T3 5.31 updates/s on gpu1902, T5 6.63 updates/s on gpu1904, T4 8.62 updates/s on braves. Full traces record sampled GPU utilization, VRAM and inter-batch waiting.

## Structured position readout

| Model | Encoded (mean) | Autoregressive +5 | Autoregressive +25 | Teacher-forced +25 | Position repaired +25 | Motion repaired +25 | Update cosine | Update norm ratio |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| T4 | 3.087 | 4.226 | 7.473 | 4.170 | 4.255 | 6.145 | 0.754 | 0.935 |
| T5 | 0.278 | 5.642 | 7.954 | 5.749 | 6.722 | 6.564 | 0.475 | 1.355 |
| T1 | 0.631 | 2.603 | 6.173 | 2.644 | 2.565 | 4.370 | 0.755 | 0.934 |
| T3 | 0.248 | 3.700 | 7.431 | 3.966 | 4.070 | 6.208 | 0.623 | 1.147 |
| T2 | 1.560 | 3.167 | 6.710 | 3.242 | 3.345 | 4.916 | 0.770 | 0.927 |
| S3 | 0.317 | 4.137 | 7.916 | 3.964 | 4.312 | 6.327 | 0.634 | 1.112 |
| T6 | 4.589 | 11.680 | 13.843 | 12.822 | 13.382 | 13.062 | 0.612 | 1.071 |

## Proposed follow-up experiments

| Proposed experiment | Hypothesis | Evidence |
|:---|:---|:---|
| Replicate the dedicated position term across seeds | Test whether position-transition gains reproduce while retaining retrieval and position encoding. | T1 reduced +5/+25 position-only forecasting error to 2.60/6.17 px. S3 gave 4.14/7.92 px. |
| Test a smaller dedicated position coefficient or stop-gradient on its target, one change at a time | Keep the predictor’s direct position gradient while limiting changes to the encoded position component. | T1 preserved full-latent position accuracy yet increased position-only encoded RMSE to 0.63 px. Balanced T4 reached 3.09 px on the same readout. |
| Isolate the incoming-state repair signal in the green maze | Test whether targeted training on motion or position corruption lowers rollout drift while preserving single-transition accuracy. | For T1, +25 position error was 6.17 px autoregressively and 2.64 px with whole-state teacher forcing. The per-environment incoming-position and incoming-motion results show where the remaining gap arises. |

## Figures

![Retrieval learning curves](retrieval_learning.png)

![Displacement by horizon and environment](physical_horizons.png)

![Rollout interventions](teacher_forcing.png)

![Weighted position-head gradients](position_head_gradients.png)

![Training loss curves](loss_curves.png)

## Data and reproduction

[Milestone results](summary.csv) · [Horizon and environment metrics](horizons.csv) · [Paired comparisons](model_paired_comparisons.csv) · [Matched S3 milestones](matched_milestone_differences.csv) · [Additional episodes](additional_episodes.csv) · [Throughput](training_progress.csv) · [Commands](../README.md)
