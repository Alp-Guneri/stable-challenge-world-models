# Stages 2 and 3 screening results

Retain the stacked CNN and reference residual MLP. The existing 24k reference remains the strongest tested physical forecasting benchmark. Initial screening took about 18 minutes and all controlled evaluations finished in about 26 minutes. The results use one training seed and the fixed 167 screening episodes. All exports passed the format, independence and action-prefix checks. The confirmation subset remains reserved.

## Stage 2 at 4,096 predictor updates

| Predictor | Green displacement RMSE | Δ from P0 | Red displacement RMSE | Pooled top-1 | Blend |
|---|---:|---:|---:|---:|---:|
| P0 residual MLP | 6.93 | — | 6.83 | 74.6% | 0.970 |
| P2 previous action block | 6.95 | +0.02 | 6.92 | 75.4% | 0.976 |
| P1 temporal action encoder | 7.42 | +0.49 | 5.38 | 75.4% | 0.974 |
| P3 dense single-step MLP | 7.48 | +0.55 | 6.41 | 72.6% | 0.960 |
| P5 causal Transformer | 7.66 | +0.73 | 4.61 | 69.0% | 0.914 |
| P4 direct multi-horizon MLP | 8.34 | +1.41 | 4.58 | 58.9% | 0.841 |
| R24 existing benchmark | 5.79 | | 2.20 | 79.3% | 1.011 |

At 8,192, P0 led P2 on green displacement (6.365 versus 6.522 px), green velocity (0.969 versus 1.033 px/step), and red displacement (3.098 versus 3.249 px). P2 retained a small edge in pooled retrieval and blend. Its green displacement difference was +0.158 px [−0.006, +0.316] with a paired episode-bootstrap 95% interval.

## Stage 3 at 4,096 end-to-end updates

| Encoder | Green displacement RMSE | Δ from E0 | Red displacement RMSE | Pooled top-1 | Blend |
|---|---:|---:|---:|---:|---:|
| E0 stacked CNN | 6.80 | — | 3.66 | 69.0% | 0.936 |
| E2 shared CNN + signed differences | 9.25 | +2.46 | 5.85 | 74.3% | 0.975 |
| E1 shared CNN + concatenation | 9.97 | +3.17 | 16.87 | 70.2% | 0.940 |
| E4 shared ViT + signed differences | 15.45 | +8.65 | 171.45 | 35.5% | 0.497 |
| E3 shared ViT + concatenation | 51.34 | +44.54 | 67.75 | 18.1% | 0.288 |

E2 reduced mean green displacement by 0.72 px relative to E1 [0.14, 1.31]. E4 improved on E3 in green while showing much larger red position drift. Very large errors came from unconstrained decoded positions from predicted latents. At 8,192, E2 decoded the observed green future more accurately than E0 (position 0.454 versus 0.775 px, velocity 0.581 versus 0.614 px/step). Its green rollout displacement remained worse (10.137 versus 6.389 px, +3.749 px [3.358, 4.158]), even as retrieval and blend led.

## Runtime and recovery

Frozen predictors trained in 39–211 seconds at 19–105 updates/s and 235–282 MiB peak PyTorch allocation. Encoder ablations took 214–370 seconds at 11–19 updates/s and 847–1,876 MiB. Available GPU samples were around 8–12% for frozen predictors and 60–91% for fusion encoders. Screening after process startup took 17–79 seconds per candidate on CPU.

The original gpu2003 training step was canceled externally after the 16,350 progress line, before publishing a 16,384 checkpoint. Recovery restored the verified 8,192 weights, optimizers and scheduler and regenerated the original remaining sampled window stream. The first recovery was replaced to preserve Lightning’s nominal epoch length after restoring its counters. The separate CPU milestone worker continues monitoring the reference to 32,768. Shared-filesystem metadata delays also triggered duplicate ablation launches. Those attempts were stopped or skipped, and the dispatcher now waits for publication.

All table errors average the five horizons. Use the horizon CSV for environment and wall-clear results, including encoded and predicted position and velocity. The ranked CSVs include NMSE, motion R², action ranking and per-run hardware details. The training tree contains each checkpoint, optimizer state, config, metrics and ONNX export.
