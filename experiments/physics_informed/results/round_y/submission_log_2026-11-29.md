# Official evaluation submission log

Prepared 2026-11-29 22:38 EST. All 15 exports are seed 0 at 24,576 optimizer updates. Their SHA-256 hashes match the artifacts used for screening, and all 15 have a passing local submission record.

The order below records the requested upload priority. Status is planned until an upload is confirmed. Official submission IDs and scores are pending.

| Priority | Model | Screening retrieval | Description | Download file | Size (MiB) | Status |
| ---: | --- | ---: | --- | --- | ---: | --- |
| 1 | Y8 | 86.98% | Structured dynamics + hard negatives + causal correction | `Y8_structured_hard_negatives_causal_correction_seed0_24576.onnx` | 7.39 | Planned |
| 2 | X4 | 86.65% | T1 + hard-negative InfoNCE | `X4_structured_hard_negative_infonce_seed0_24576.onnx` | 6.06 | Planned |
| 3 | X3 | 86.38% | Spatial CNN dynamics + local spatial MSE | `X3_spatial_cnn_local_prediction_mse_seed0_24576.onnx` | 5.55 | Planned |
| 4 | Y7 | 86.02% | X3 + spatial and embedding motion supervision | `Y7_spatial_cnn_spatial_and_embedding_motion_supervision_seed0_24576.onnx` | 5.55 | Planned |
| 5 | T1 | 85.12% | Structured latent + dedicated position prediction loss | `T1_structured_dedicated_position_loss_seed0_24576.onnx` | 6.06 | Planned |
| 6 | T4 | 85.51% | Structured latent + component-balanced loss + mixed rollout | `T4_structured_balanced_loss_mixed_rollout_seed0_24576.onnx` | 6.06 | Planned |
| 7 | Y2 | 86.68% | X3 + hard-negative InfoNCE | `Y2_spatial_cnn_local_mse_hard_negatives_seed0_24576.onnx` | 5.55 | Planned |
| 8 | X6 | 85.66% | T1 + causal multi-horizon correction | `X6_structured_causal_multihorizon_correction_seed0_24576.onnx` | 7.39 | Planned |
| 9 | X1 | 85.06% | Action-conditioned spatial CNN dynamics | `X1_action_conditioned_spatial_cnn_seed0_24576.onnx` | 5.55 | Planned |
| 10 | T5 | 85.45% | Structured latent + direct position prediction | `T5_structured_direct_position_prediction_seed0_24576.onnx` | 6.06 | Planned |
| 11 | S3 | 84.67% | Original structured latent + state-dependent FiLM | `S3_structured_state_dependent_film_seed0_24576.onnx` | 6.06 | Planned |
| 12 | T2 | 84.88% | S3 + component-balanced prediction MSE | `T2_structured_component_balanced_mse_seed0_24576.onnx` | 6.06 | Planned |
| 13 | T3 | 84.94% | S3 + mixed-rollout training with 50% teacher forcing | `T3_structured_mixed_rollout_teacher_forcing_50pct_seed0_24576.onnx` | 6.06 | Planned |
| 14 | X8 | 85.24% | T1 + targeted position and velocity corruption during training | `X8_structured_position_velocity_corruption_seed0_24576.onnx` | 6.06 | Planned |
| 15 | Y5 | 86.80% | Structured dynamics + 32 hard negatives weighted 4× | `Y5_structured_hard_negatives_32_weight4x_seed0_24576.onnx` | 6.06 | Planned |

## Artifact provenance

- **Y8** · `402a27708010416be67b6a8a07b47146aa1bbb4791a36ea594d7ac60eaaad4be` · `corpus/experiments/round_y/training/Y8/cnn-mlp-ref_nce8x/seed0/step_24576/model.onnx`
- **X4** · `94d7c590f4fb40c337b8ae1bed717fd50947ed165532ec89f48630ea24723a01` · `corpus/experiments/breakthrough_campaign/training/X4/cnn-mlp-ref_nce8x/seed0/step_24576/model.onnx`
- **X3** · `84c2a4b9945ee4e0305023ddac6772a4561ea16f7d401969dad016fce8aec982` · `corpus/experiments/breakthrough_campaign/training/X3/cnn-mlp-ref_nce8x/seed0/step_24576/model.onnx`
- **Y7** · `9900fabef648582e283f433db56bb388cec18c0374cc2bb34e9e01ddcfe3cbae` · `corpus/experiments/round_y/training/Y7/cnn-mlp-ref_nce8x/seed0/step_24576/model.onnx`
- **T1** · `3ca6dced1937df113c293504b56aa5d7df7bda930718f146d645e6cfbd1538b2` · `corpus/experiments/structured_dynamics_improvement/training/T1/cnn-mlp-ref_nce8x/seed0/step_24576/model.onnx`
- **T4** · `173b1f12cefc817f0b8658e8375e9a73d6ad465fa7d4303816a63ac846da79ab` · `corpus/experiments/structured_dynamics_improvement/training/T4/cnn-mlp-ref_nce8x/seed0/step_24576/model.onnx`
- **Y2** · `6500a57bd20ee5747ab0ddce2c8635967100047cabf2495a127fe8d798ecbac5` · `corpus/experiments/round_y/training/Y2/cnn-mlp-ref_nce8x/seed0/step_24576/model.onnx`
- **X6** · `87984ef9f78299e1bad620ec11e473cdc7144bfb2b3c2875e915a62a1c241771` · `corpus/experiments/breakthrough_campaign/training/X6/cnn-mlp-ref_nce8x/seed0/step_24576/model.onnx`
- **X1** · `44867c285539a55576df925d5aab4a8b9d222659c925def41554b5925b262a9a` · `corpus/experiments/breakthrough_campaign/training/X1/cnn-mlp-ref_nce8x/seed0/step_24576/model.onnx`
- **T5** · `0061705b10835c64f4aaab2ff6b7cd2faa643d60873ba8dac3e3e879ee7acefe` · `corpus/experiments/structured_dynamics_improvement/training/T5/cnn-mlp-ref_nce8x/seed0/step_24576/model.onnx`
- **S3** · `9baa5994274eab88cce0e831f6580776df9def9f4e72ab6aedca492972aa0290` · `corpus/experiments/hybrid_structured/training/S3/cnn-mlp-ref_nce8x/seed0/step_24576/model.onnx`
- **T2** · `2ec4106b59a0f0a18391227b8713a3b34a75378ca8aae6ac2507459cb6abced8` · `corpus/experiments/structured_dynamics_improvement/training/T2/cnn-mlp-ref_nce8x/seed0/step_24576/model.onnx`
- **T3** · `fae1ecdb285359bb50a2587153ec2ff011f8576224fb200cd02a30b690fcbbfd` · `corpus/experiments/structured_dynamics_improvement/training/T3/cnn-mlp-ref_nce8x/seed0/step_24576/model.onnx`
- **X8** · `22a447684752ec8375b504bc1c705ec59e64c2ed269493ce3e6ddefbb9f0c6bd` · `corpus/experiments/breakthrough_campaign/training/X8/cnn-mlp-ref_nce8x/seed0/step_24576/model.onnx`
- **Y5** · `c0fb305a8624a49d3ecfebc9be33666b9416dbe5990fdc9529b1d971dea5f9f3` · `corpus/experiments/round_y/training/Y5/cnn-mlp-ref_nce8x/seed0/step_24576/model.onnx`
