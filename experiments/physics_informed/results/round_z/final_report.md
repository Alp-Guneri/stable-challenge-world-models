# Round Z final report

November 29, 2026

All four runs reached **24,576 optimizer updates**, completed screening at all four milestones, and completed confirmation, motion diagnostics, and ONNX validation. Each model trained from scratch at seed 0 with batch size 128 and FP32. Screening used 167 episodes and 668 windows. Confirmation used 166 separate held-out episodes that had been inspected in earlier work.

**Z1 leads Round Z on both splits and reached 86.99% on confirmation, the highest confirmation point estimate among the controls listed below. Y8 still leads screening at 86.98%. Neither 89.60% nor 90% was reached by a Round Z checkpoint.**

## Final results

Retrieval is pooled cross-episode Top-1 averaged across five forecast horizons. Green and red displacement values are MLP RMSE in pixels, averaged over horizons, with screening first and confirmation second. The velocity column is pooled screening MLP RMSE in pixels per environment step. Ridge results are reported separately in [horizons.csv](horizons.csv).

| Model | Screening | Confirmation | Green displacement, px | Red displacement, px | Velocity | Estimated official | ONNX MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Z1 · Causal correction** | **86.38%** | **86.99%** | 10.13 / 9.80 | 3.18 / 3.35 | 0.961 | 1.156 | 6.90 |
| Z2 · Static and dynamic maps | 85.87% | 86.69% | 10.12 / 10.28 | 2.98 / 3.16 | 0.969 | 1.148 | 3.49 |
| Z3 · Spatial warping | 84.94% | 85.63% | **8.75 / 9.13** | 3.88 / 3.94 | **0.958** | 1.136 | 3.56 |
| Z4 · 16×16 spatial state | 84.85% | 85.27% | 10.66 / 11.34 | 6.08 / 6.00 | 1.046 | 1.134 | 9.04 |
| Y7 · Matched control | 86.02% | 86.05% | 9.87 / 10.24 | 2.83 / 2.88 | 0.992 | 1.151 | 5.55 |
| X3 · Spatial control | 86.38% | 86.69% | 13.61 / 13.75 | 3.03 / 3.19 | 1.036 | 1.156 | 5.55 |
| X4 · Structured hard-negative control | 86.65% | 85.12% | 6.10 / 6.24 | 1.37 / 2.06 | 1.681 | 1.159 | 6.06 |
| Y8 · Structured causal correction | **86.98%** | 86.39% | 5.88 / 6.03 | 1.59 / 1.95 | 1.571 | 1.164 | 7.39 |
| F5 · Temporal action encoder | 84.16% | 83.40% | 5.88 / 6.04 | 2.08 / 2.34 | 0.859 | 1.125 | 6.04 |

The estimated official score uses the frozen screening formula. All four Z estimates extrapolate past the calibration range, and transfer to these spatial variants is uncertain. Z1’s approximate 95% predictive interval is **1.085–1.224**. The report uses F5’s recorded official **1.139752** as a reference and has no official Round Z scores.

## What the experiments established

**Z1’s correction carries a large share of the trained model’s retrieval performance.** With the correction disabled at inference, the same Z1 checkpoint scored 76.08% on screening and 75.57% on confirmation. With correction enabled it scored 86.38% and 86.99%. At +20 and +25, confirmation retrieval was 78.24% with correction and 62.73% without. This is a readout ablation of a jointly trained model. Against separately trained Y7, the gain was only **+0.36 pp on screening** (95% interval −0.69 to +1.35) and **+0.93 pp on confirmation** (−0.06 to +1.99). Green displacement improved by 0.44 px on confirmation but worsened by 0.25 px on screening. Red displacement worsened on both splits.

**Z2 learned useful static and dynamic specialization.** On confirmation, encoded temporal MSE averaged 0.00110 in the static branch and 0.154 in the dynamic branch. The dynamic branch decoded position much better in both environments, while both branches decoded environment identity at 100% in the fixed probe. This indicates that the architecture separated temporal variation while retaining environment information in both branches. Z2 was close to Y7 on both splits and used **3.49 MiB versus 5.55 MiB**. Its confirmation gain over Y7 was +0.63 pp (−0.27 to +1.57), and displacement was slightly worse in both environments on both splits.

**Z3 genuinely used spatial transport and produced a reproducible environment trade-off.** The mean predicted backward offset was about 0.73 grid cells. Transport-induced changes and residual updates had similar RMS magnitudes (0.135 and 0.125 on confirmation). Against Y7 on confirmation, green displacement improved by **1.11 px** (95% interval −1.52 to −0.69 for Z3 minus Y7), and red displacement worsened by **1.06 px** (+0.80 to +1.33). Screening showed the same trade-off. Retrieval fell 1.08 pp on screening and 0.42 pp on confirmation. The learned sampling offsets should be interpreted in latent grid units.

**Z4’s higher resolution did not improve this configuration.** At 16×16, confirmation retrieval was 85.27% and red displacement nearly doubled from 2.88 to 6.00 px versus Y7. The confirmation red-wall position probe on the exported embedding worsened from 2.49 to 24.78 px, despite a much smaller change inside the spatial map (0.94 to 1.40 px). The combination of a denser map and a flattened readout also increased ONNX size and estimated CPU time. The tested change combined grid resolution, receptive field relative to the scene, and readout capacity.

## Cost and reproducibility

| Model | Training parameters | Training time | Updates/s | Estimated CPU inference |
| --- | ---: | ---: | ---: | ---: |
| Z1 | 1,593,878 | 66.9 min | 6.13 | 44.3 s |
| Z2 | 1,227,286 | 49.8 min | 8.23 | 30.5 s |
| Z3 | 1,242,824 | 84.9 min | 4.83 | 33.5 s |
| Z4 | 2,681,030 | 77.7 min | 5.27 | 89.2 s |

Training ran on different GPUs, so these timings measure deployment conditions for each run. All four final exports passed the local checker. The episode intervals measure evaluation-set variability, with one training seed per variant. The supervisor dispatched some redundant evaluation jobs near final checkpoint publication. Reported results use one final artifact per model.

## Next research decision

Z1 is the strongest **Round Z** candidate for official testing. Its confirmation improvement over Y8 is only **+0.60 pp** (95% interval −0.57 to +1.78), and Y8 leads screening and has lower displacement error on both splits. This round provides insufficient evidence to prefer Z1 over Y8 for official performance. Replicate Z1 with a second seed before treating its confirmation lead as an architectural gain. Retain Z2 as the compact spatial baseline. Z3’s replicated green-maze gain supports testing transport that can adapt to the environment. Deprioritize the current Z4 design.

[Graphical report](findings.html) · [Milestone scores](milestones.csv) · [Paired episode intervals](paired_intervals.csv) · [Architecture diagnostics](architecture_diagnostics.csv) · [Reproduction](README.md) · [Extended run checkpoints](suspension_report.md)
