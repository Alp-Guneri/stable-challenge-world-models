# Round Y status report

November 29, 2026, 9:30 p.m. EST

**Y2–Y8 have finished training and evaluation.** All seven have final scores on both splits. Y7’s motion diagnostics and visualizations are also complete. Y1 and the four original 100,000-update runs were still advancing at the time of this report.

## Final results at 24,576 updates

Retrieval is pooled cross-episode Top-1 averaged over the five forecast horizons. Displacement is screening MLP RMSE in pixels, averaged over those horizons within each environment. Lower displacement error is better.

| Model | Change | Screening | Confirmation | Green displacement | Red displacement |
| --- | --- | ---: | ---: | ---: | ---: |
| **Y8** | X4 + causal correction | **86.98%** | **86.39%** | 5.88 | 1.59 |
| Y5 | 32 hard negatives, 4× | 86.80% | 85.39% | 5.78 | 1.38 |
| Y2 | X3 + hard negatives | 86.68% | 86.05% | 15.34 | 4.58 |
| Y6 | 32 hard negatives, 8× | 86.50% | 85.60% | 5.96 | 1.60 |
| Y7 | X3 + spatial and embedding motion supervision | 86.02% | 86.05% | 9.87 | 2.83 |
| Y4 | 16 hard negatives, 8× | 86.02% | 85.63% | 12.18 | 1.65 |
| Y3 | X4 + targeted corruption | 85.15% | 85.12% | 5.80 | 1.68 |
| X3 | Spatial control with local prediction MSE | 86.38% | **86.69%** | 13.61 | 3.03 |
| X4 | Structured control with 16 hard negatives, 4× | 86.65% | 85.12% | 6.10 | 1.37 |

- **Y8 leads Round Y on both splits.** Against X4, it gains 0.33 percentage points on screening (95% paired episode interval −0.51 to +1.20) and 1.27 points on confirmation (+0.09 to +2.44). Archived X3 still leads confirmation by 0.30 points, with the paired interval for Y8 minus X3 spanning −1.45 to +0.84.
- **Y7 improves spatial forecasting.** Relative to X3, green-maze displacement error fell from 13.61 to 9.87 px on screening and from 13.75 to 10.24 px on confirmation. The matched ridge probes improved for position and velocity in both the internal spatial state and the exported embedding. Retrieval was 0.36 and 0.63 points lower on the two splits, with both paired intervals spanning zero.
- **The hard-negative sweep has no clear winner across splits.** Y5 had the highest screening retrieval among the weight/count variants, but its advantage over X4 was only 0.15 points and the interval spans zero. Y2’s small screening gain over X3 came with worse displacement errors in both environments and a lower confirmation score. Y3’s corruption reduced green screening displacement error from 6.10 to 5.80 px against X4 while screening retrieval fell 1.50 points and confirmation retrieval tied.

## Remaining training

| Model | Live updates out of 100,000 | Latest scored screening |
| --- | ---: | ---: |
| Y1 · Extended X4 | 32,974 | 84.82% at 24,576 |
| L1 · F5 | 91,957 | 79.64% at 81,920 |
| L2 · T5 | 79,552 | 82.10% at 65,536 |
| L3 · T4 | 83,963 | 81.86% at 81,920 |
| L4 · T1 | 77,940 | 83.14% at 65,536 |

The persistent supervisor is handling the remaining milestone and confirmation evaluations. The completed Round Y models have yet to reach 89.60% or 90% screening retrieval. Y8’s frozen estimate is 1.164, with a 95% predictive interval of 1.094–1.233. This is an extrapolation from seven calibration models. The recorded official best is F5 at 1.139752 and the remaining submission is unused.

[Full findings](findings.md) · [HTML report](findings.html) · [Paired intervals](paired_intervals.csv) · [Y7 confirmation motion maps](y7_motion_confirm.png)
