# Round Y findings

7/8 Round Y final screening evaluations available. The table shows each model’s latest scored milestone. Physical errors use the MLP probe and average horizon-specific RMSEs. Ridge results are in the horizon CSV. The frozen calibration uses seven official models, and its predictive intervals and extrapolation flags are in the milestone CSV. The confirmation episodes are held out from training and have been inspected in previous research. The highest scored Round Y final checkpoint so far is Y8 at 86.98%. 0 Round Y final checkpoints meet 89.60%, and 0 meet 90%.

| Model | Updates | Screen % | Confirmation % | Estimated score | Green displacement (px) | Red displacement (px) | Velocity RMSE | Action rank % | ONNX MiB | Train min |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Y8 | 24576 | 86.976 | 86.3855 | 1.1638 | 5.8819 | 1.5876 | 1.5708 | 86.018 | 7.3884 | 65.0373 |
| Y5 | 24576 | 86.7964 | 85.3916 | 1.1613 | 5.7839 | 1.3811 | 1.6113 | 85.2096 | 6.0582 | 76.4993 |
| Y2 | 24576 | 86.6766 | 86.0542 | 1.1597 | 15.3377 | 4.5808 | 1.0361 | 85.1796 | 5.5466 | 78.5108 |
| X4 | 24576 | 86.6467 | 85.1205 | 1.1592 | 6.1037 | 1.366 | 1.6808 | 86.2874 | 6.0582 | — |
| Y6 | 24576 | 86.497 | 85.6024 | 1.1572 | 5.9564 | 1.6043 | 1.428 | 85.8982 | 6.0582 | 79.1637 |
| X3 | 24576 | 86.3772 | 86.6867 | 1.1555 | 13.6066 | 3.0271 | 1.0357 | 85.479 | 5.5466 | — |
| Y4 | 24576 | 86.018 | 85.6325 | 1.1506 | 12.1753 | 1.6515 | 2.1142 | 85.4192 | 6.0582 | 74.7527 |
| Y7 | 24576 | 86.018 | 86.0542 | 1.1506 | 9.8749 | 2.8255 | 0.9919 | 85.7485 | 5.5466 | 75.1984 |
| X6 | 24576 | 85.6587 | 84.6084 | 1.1456 | 5.8489 | 3.2548 | 1.0976 | 85.5389 | 7.3884 | — |
| T4 | 24576 | 85.509 | — | 1.1436 | 5.7938 | 2.9082 | 1.5312 | 85.0299 | 6.0582 | — |
| T5 | 24576 | 85.4491 | — | 1.1427 | 7.2509 | 2.4539 | 1.1608 | 85.4192 | 6.0577 | — |
| X8 | 24576 | 85.2395 | — | 1.1399 | 6.0679 | 1.5696 | 0.9245 | 85.0898 | 6.0582 | — |
| Y3 | 24576 | 85.1497 | 85.1205 | 1.1386 | 5.8019 | 1.6804 | 1.1685 | 85.2395 | 6.0582 | 53.5332 |
| T1 | 24576 | 85.1198 | 85.3012 | 1.1382 | 5.7696 | 1.674 | 1.0478 | 85.2096 | 6.0582 | — |
| Y1 | 32768 | 84.521 | — | 1.13 | 106.4109 | 1.6407 | 7.054 | 85.3892 | 6.0582 | 87.7146 |
| F5 | 24576 | 84.1617 | 83.4036 | 1.125 | 5.8825 | 2.0754 | 0.8594 | 85.0299 | 6.0421 | — |
| L4 | 81920 | 83.2635 | — | 1.1126 | 6.5692 | 3.1141 | 1.0983 | 84.3413 | 6.0582 | 241.3379 |
| L3 | 81920 | 81.8563 | — | 1.0933 | 6.5885 | 3.6952 | 1.1296 | 83.5329 | 6.0582 | 220.0035 |
| L2 | 81920 | 81.8263 | — | 1.0928 | 7.2807 | 3.5459 | 1.3167 | 82.8443 | 6.0577 | 236.3368 |
| L1 | 100000 | 79.9701 | 79.8193 | 1.0673 | 6.5537 | 2.113 | 0.9078 | 82.3353 | 6.0421 | 251.4448 |

## Final comparisons

| Variant | Control | Split | Retrieval delta (pp) | Late retrieval delta (pp) | Green displacement delta (px) | Red displacement delta (px) |
| --- | --- | --- | --- | --- | --- | --- |
| Y2 | X3 | screen | 0.299 | -0.15 | 1.731 | 1.554 |
| Y2 | X3 | confirm | -0.633 | -1.657 | 1.51 | 1.593 |
| Y3 | X4 | screen | -1.497 | -3.219 | -0.302 | 0.314 |
| Y3 | X4 | confirm | 0.0 | -0.226 | -0.272 | -0.085 |
| Y3 | X8 | screen | -0.09 | -0.898 | -0.266 | 0.111 |
| Y4 | X4 | screen | -0.629 | -1.123 | 6.072 | 0.285 |
| Y4 | X4 | confirm | 0.512 | 0.979 | 5.774 | -0.039 |
| Y5 | X4 | screen | 0.15 | -0.299 | -0.32 | 0.015 |
| Y5 | X4 | confirm | 0.271 | -0.452 | -0.346 | -0.206 |
| Y6 | X4 | screen | -0.15 | -0.749 | -0.147 | 0.238 |
| Y6 | X4 | confirm | 0.482 | 0.226 | -0.102 | -0.116 |
| Y7 | X3 | screen | -0.359 | -0.599 | -3.732 | -0.202 |
| Y7 | X3 | confirm | -0.633 | -1.581 | -3.509 | -0.312 |
| Y8 | X4 | screen | 0.329 | 0.823 | -0.222 | 0.222 |
| Y8 | X4 | confirm | 1.265 | 1.28 | -0.216 | -0.113 |
| Y8 | X6 | screen | 1.317 | 1.497 | 0.033 | -1.667 |
| Y8 | X6 | confirm | 1.777 | 2.786 | 0.059 | -1.613 |

![extended curves](extended_curves.png)

![y1 x4](y1_x4.png)

![y2 x3](y2_x3.png)

![y3 controls](y3_controls.png)

![hard negative ablation](hard_negative_ablation.png)

![y7 x3](y7_x3.png)

![y8 controls](y8_controls.png)

![horizons](horizons.png)

![optimization curves](optimization_curves.png)

![y7 motion screen](y7_motion_screen.png)

![y7 motion confirm](y7_motion_confirm.png)

![y7 training target audit](y7_training_target_audit.png)

[Milestones](milestones.csv) · [Horizons](horizons.csv) · [Paired intervals](paired_intervals.csv) · [Reproduction](README.md)
