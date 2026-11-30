# Round Z findings

4/4 Round Z final screening checkpoints evaluated. The table shows the latest scored checkpoint per model. Physical errors average horizon-specific MLP RMSEs. The milestone CSV contains the frozen seven-model calibration intervals and extrapolation flags. The new spatial variants carry additional transfer uncertainty. Confirmation episodes have been inspected previously. Z1 leads scored Round Z finals at 86.38%. 0 reached 89.60% and 0 reached 90%.

| Model | Updates | Screen % | Confirmation % | Estimated official | Green MLP displacement (px) | Red MLP displacement (px) | MLP velocity RMSE | ONNX MiB | Exported float parameters | Train min |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Y8 | 24576 | 86.976 | 86.3855 | 1.1638 | 5.8819 | 1.5876 | 1.5708 | 7.3884 | 1905816 | — |
| X4 | 24576 | 86.6467 | 85.1205 | 1.1592 | 6.1037 | 1.366 | 1.6808 | 6.0582 | 1561832 | — |
| X3 | 24576 | 86.3772 | 86.6867 | 1.1555 | 13.6066 | 3.0271 | 1.0357 | 5.5466 | 1428064 | — |
| Z1 | 24576 | 86.3772 | 86.988 | 1.1555 | 10.1287 | 3.1774 | 0.9607 | 6.9001 | 1780272 | 66.8591 |
| Y7 | 24576 | 86.018 | 86.0542 | 1.1506 | 9.8749 | 2.8255 | 0.9919 | 5.5466 | 1428064 | — |
| Z2 | 24576 | 85.8683 | 86.6867 | 1.1485 | 10.1166 | 2.983 | 0.9693 | 3.494 | 889392 | 49.7528 |
| Z3 | 24576 | 84.9401 | 85.6325 | 1.1357 | 8.7464 | 3.8821 | 0.9576 | 3.5552 | 905058 | 84.8681 |
| Z4 | 24576 | 84.8503 | 85.2711 | 1.1345 | 10.6636 | 6.0808 | 1.0456 | 9.0365 | 2343520 | 77.6621 |
| F5 | 24576 | 84.1617 | 83.4036 | 1.125 | 5.8825 | 2.0754 | 0.8594 | 6.0421 | 1572640 | — |

## Architecture diagnostics

| Variant | Mechanism | Measured at final screening |
| --- | --- | --- |
| Z1 | Causal correction | Late correction RMS 0.0784; latent MSE change -0.00359 |
| Z2 | Copied static map | Encoded temporal MSE 0.00105 static, 0.153 dynamic |
| Z3 | Backward spatial transport | Mean offset 0.73 cells; transport RMS 0.133, residual RMS 0.123 |
| Z4 | 16×16 map | 1786 MiB peak tensor allocation; 5.27 updates/s |

## Final comparisons against Y7

| Model | Split | Retrieval Δ (pp) | 95% paired interval (pp) | Late retrieval Δ (pp) | Green MLP displacement Δ (px) | Red MLP displacement Δ (px) |
| --- | --- | --- | --- | --- | --- | --- |
| Z1 | screen | +0.36 | -0.69 to +1.35 | +0.07 | +0.25 | +0.35 |
| Z2 | screen | -0.15 | -1.23 to +0.87 | -0.15 | +0.24 | +0.16 |
| Z3 | screen | -1.08 | -2.25 to +0.03 | -1.87 | -1.13 | +1.06 |
| Z4 | screen | -1.17 | -2.25 to -0.12 | -2.77 | +0.79 | +3.26 |
| Z1 | confirm | +0.93 | -0.06 to +1.99 | +1.58 | -0.44 | +0.47 |
| Z2 | confirm | +0.63 | -0.27 to +1.57 | +1.96 | +0.04 | +0.28 |
| Z3 | confirm | -0.42 | -1.33 to +0.54 | +0.30 | -1.11 | +1.06 |
| Z4 | confirm | -0.78 | -1.87 to +0.39 | -1.96 | +1.10 | +3.13 |

![Learning curves](learning_curves.png)

![Horizon comparisons](horizons.png)

[Reproduction](README.md) · [Suspensions](suspension_report.md) · [Milestones](milestones.csv) · [Paired intervals](paired_intervals.csv)
