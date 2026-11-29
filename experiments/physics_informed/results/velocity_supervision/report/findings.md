# Stages 4 and 5 screening

Keep the reference stacked CNN, residual MLP and original objective for Stage 6. All seven initial configurations and six follow-ups were screened. The shared A0/D0 control was trained once at each seed and matched budget. Initial screening completed in about 15 minutes, and all CPU screens completed in about 24 minutes from the request.

All errors below are 2D displacement RMSE in pixels, averaged over +5, +10, +15, +20 and +25 on all paths. The blend uses the Stage 1 anchors. Every run started from the verified 8,192-update checkpoint available at launch. The later 16,384-update checkpoint was preserved and verified separately.

## Stage 4 at 4,096 additional updates, seed 0

| Variant | Green rank | Blend rank | Green displacement | Red displacement | Blend |
|---|---:|---:|---:|---:|---:|
| A1 · Five-step mean velocity | 1 | 4 | 6.315 | 3.163 | 0.98320 |
| A2 · One-frame velocity | 2 | 2 | 6.351 | 3.133 | 0.98362 |
| A3 · Encoder-only mean velocity | 3 | 1 | 6.353 | 3.152 | 0.98495 |
| A0 · Shared control | 4 | 3 | 6.386 | 3.107 | 0.98325 |

A1 improved green displacement by 0.070 px at the first screen and 0.087 px at the 8,192-update follow-up. The 4,096-update seed 1 repeat improved by 0.136 px. Its blend changes remained small. A2 and A3 did not produce a clear initial green displacement gain. An improvement confined to the state probe was insufficient under the selection rule.

## Stage 5 at 4,096 additional updates, seed 0

| Variant | Green rank | Blend rank | Green displacement | Red displacement | Blend |
|---|---:|---:|---:|---:|---:|
| D3 · Two dynamics experts | 1 | 2 | 6.321 | 3.113 | 0.98494 |
| D0 · Shared control | 2 | 3 | 6.386 | 3.107 | 0.98325 |
| D2 · FiLM | 3 | 1 | 6.398 | 2.994 | 0.98891 |
| D1 · Environment embedding | 4 | 4 | 6.436 | 3.417 | 0.98154 |

D3's green displacement gain increased to 0.264 px at 8,192 updates, and its seed 1 repeat improved by 0.294 px at 4,096. At 8,192 its red displacement was 3.401 px versus 2.724 for D0, a 25% increase. At +25 the green error went from 8.56 px to 8.09, while red went from 3.34 to 4.42. D3 adds 530,688 predictor parameters, so the test leaves specialization and capacity coupled. D2 raised blend at the initial screen with green displacement effectively tied.

## Verification and limitations

The RGB rule classified 195,710 development observations and all 668 screening windows correctly. D1, D2 and D3 passed initialization parity checks in both environments. Each of the 13 exports passed ONNX graph, input, determinism, batch independence, action-prefix causality and file-size checks. Sizes span 5.70–7.75 MiB. The A heads are stored for training continuation and are outside the inference graph. Confirmation remains reserved. The recommendation uses a review-only filename, and the Stage 6 dispatcher still requires a separate release.

The original reference Slurm step was stopped after the 16,384 checkpoint passed format and causality verification. A separate step later resumed from 16,384 and occupied gpu2003. The idle L40 ran the D3 seed 1 repeat. A duplicate local launch replaced that run's fine-grained training CSV before being stopped. Its configuration and 18 progress rows were recovered from the completed L40 checkpoint metadata and stdout. The original L40 checkpoint, optimizer state, ONNX and evaluation remain intact. New runs publish their config and metric files atomically after training.

Ranked CSVs and matched horizon tables carry all requested metrics, including motion R², action ranking, NMSE and encoded and predicted state errors. The paired bootstrap file covers both environments and supported wall-clear rows. Confidence intervals resample episodes and do not represent variance across training seeds.

At 8,192 updates, the paired 95% green displacement error difference was −0.119 to −0.050 px for A1 and −0.441 to −0.092 px for D3. Their blend gains were 0.00327 and 0.00031. The algorithm retained A0/D0. Follow-up jobs ran from 16 to 32 updates/s overall, with peak PyTorch allocation of 828–884 MiB and measured utilization of 18–99%. CPU screening after model and process startup took 30–47 seconds per checkpoint.
