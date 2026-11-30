# W1 corruption-robust single-step world model

8 of 8 requested milestones have complete, CPU-checked evaluations. The latest saved telemetry reports 24,576 updates at 4.85 updates/s. Peak allocated VRAM reached 3,554 MiB. The trainer recorded 84.4 minutes on NVIDIA GeForce RTX 5060 Ti.

## Architecture and objective

The F1/reference stacked-frame CNN encodes each input triplet to 256 dimensions. A shared 258→512→512→256 residual MLP takes 25 single-action steps. At each step, two causal Conv1d layers process the current action and the preceding four available actions. A validity channel separates padding from a real zero action. A zero-initialized 160→512 projection produces the FiLM scale and shift. The residual is added to the original latent with scale 1/5. The ONNX output contains horizon zero and the five fifth-step latents.

The dense objective uses 25 × MSE and 8 × InfoNCE with temperature 0.1 over all 25 future times. The existing global and temporal VCReg terms use encoded steps 0, 5, 10, 15, 20 and 25. For the recovery loss, draw an incoming index from 1–24 and a uniform strength per window. The detached prediction-minus-encoding error perturbs the actual incoming encoding. The auxiliary transition uses the same causal history and predicts the next encoded target. Its MSE and InfoNCE contribute at weight 0.5. Auxiliary InfoNCE uses one sampled next target per batch item, so negative candidates may come from different sampled horizons. World-model weights and encoder outputs remain differentiable through the ordinary rollout and the recovery source and target.

## Training and protocol

Seed 0, 128 examples per update and FP32 with TF32 disabled. The two reference AdamW optimizers use 0.001 peak learning rate, 0.0001 weight decay and a 24,576-update cosine schedule. RTX 5060 Ti on braves won the synthetic full-batch FP32 benchmark at 6.26 updates/s, compared with 5.77 on gpu1904. Training used the original 2,999 episodes. The same fixed 668 screening and 664 confirmation windows and existing probe fits were used for each milestone and control.

Teacher forcing restarts at each five-action boundary from the encoded incoming observation, preserving the causal action history within the original rollout. The five internal single-action updates then run autoregressively from that boundary.

The live encoder computed every metric on the exact checkpoint ONNX artifact. Speed and velocity are prediction-trained MLP probe errors in pixels per environment step. Displacement uses the encoded-trained probe and is measured in pixels. RMSE averages the five horizon RMSEs, with equal weights across the two splits in the pooled table. Effective rank, leading component share and the fraction of features below 0.01 standard deviation describe encoded future latents.

The frozen score and speed relationships retain their original coefficients. The official score calibration range is 0.6921–0.7789 for the encoded temporal variance ratio. Its retrospective family-balanced error was 0.0496 RMSE. An extrapolated estimate provides no independent evidence of improvement over an official control.

The four-update resume test recovered update 2 and matched model tensors at update 4 to maximum absolute difference 1.49e-08, with matching optimizer moments, scheduler state and CUDA RNG.

## Milestone and control comparisons

### Equal-weight split means

| Model | Updates | Encoded temporal ratio | Frozen estimate | Speed RMSE | Speed diagnostic | Velocity RMSE | Teacher NMSE | Rollout NMSE | Displacement RMSE | Retrieval | Extrapolation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F1 | 24576 | 0.696439 | 1.11811 | 0.540139 | 1.23458 | 0.778155 | 0.054538 | 0.100247 | 5.02322 | 81.16% | in range |
| P3 | 4096 | 0.68724 | 1.15019 | 0.507772 | 1.36668 | 0.71377 | 0.0886816 | 0.15536 | 7.03966 | 72.81% | below range |
| F5 | 24576 | 0.702077 | 1.09845 | 0.575937 | 1.08847 | 0.82795 | 0.0422563 | 0.0932546 | 4.68379 | 83.80% | in range |
| X8 | 24576 | 0.701765 | 1.09954 | 0.57417 | 1.09568 | 0.822883 | 0.0262355 | 0.070769 | 4.74948 | 85.10% | in range |
| W1 | 2048 | 0.525642 | 1.71375 | 0.64639 | 0.800918 | 0.934946 | 0.0854911 | 0.17156 | 6.40359 | 71.63% | below range |
| W1 | 4096 | 0.586325 | 1.50212 | 0.631963 | 0.859799 | 0.901731 | 0.0717405 | 0.149911 | 5.71351 | 77.04% | below range |
| W1 | 8192 | 0.638216 | 1.32116 | 0.617226 | 0.919949 | 0.886141 | 0.0617602 | 0.132627 | 5.45585 | 79.62% | below range |
| W1 | 12288 | 0.665412 | 1.22632 | 0.612509 | 0.939204 | 0.874179 | 0.0574551 | 0.126422 | 5.29218 | 79.91% | below range |
| W1 | 16384 | 0.68749 | 1.14932 | 0.617046 | 0.920685 | 0.878186 | 0.0542699 | 0.122857 | 5.30483 | 80.75% | below range |
| W1 | 20480 | 0.694993 | 1.12316 | 0.608551 | 0.955357 | 0.886261 | 0.0530866 | 0.123518 | 5.24306 | 80.51% | in range |
| W1 | 22528 | 0.696345 | 1.11844 | 0.611834 | 0.941957 | 0.881471 | 0.0527834 | 0.123077 | 5.19917 | 80.30% | in range |
| W1 | 24576 | 0.697035 | 1.11603 | 0.611718 | 0.942429 | 0.881243 | 0.0526419 | 0.122645 | 5.20515 | 80.44% | in range |

### Screening

| Model | Updates | Encoded temporal ratio | Frozen estimate | Speed RMSE | Speed diagnostic | Velocity RMSE | Teacher NMSE | Rollout NMSE | Displacement RMSE | Retrieval |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F1 | 24576 | 0.686901 | 1.15137 | 0.538835 | 1.2399 | 0.772912 | 0.0563573 | 0.0956849 | 4.94934 | 81.53% |
| P3 | 4096 | 0.679159 | 1.17837 | 0.507616 | 1.36732 | 0.709533 | 0.0895132 | 0.149675 | 7.03168 | 72.54% |
| F5 | 24576 | 0.693834 | 1.1272 | 0.577788 | 1.08092 | 0.825895 | 0.0431768 | 0.0908151 | 4.60524 | 84.19% |
| X8 | 24576 | 0.694857 | 1.12363 | 0.580664 | 1.06918 | 0.823855 | 0.0268973 | 0.0666301 | 4.64903 | 85.24% |
| W1 | 2048 | 0.517938 | 1.74062 | 0.651631 | 0.779524 | 0.936544 | 0.0841995 | 0.163733 | 6.26991 | 72.69% |
| W1 | 4096 | 0.575657 | 1.53933 | 0.629024 | 0.871795 | 0.892371 | 0.0713409 | 0.146207 | 5.62676 | 77.51% |
| W1 | 8192 | 0.626072 | 1.36351 | 0.615986 | 0.925013 | 0.880532 | 0.0620757 | 0.130311 | 5.51246 | 80.03% |
| W1 | 12288 | 0.653856 | 1.26662 | 0.611973 | 0.941391 | 0.87268 | 0.0577967 | 0.1245 | 5.27025 | 79.76% |
| W1 | 16384 | 0.674978 | 1.19296 | 0.615055 | 0.928811 | 0.874652 | 0.0548683 | 0.120804 | 5.30855 | 80.39% |
| W1 | 20480 | 0.682737 | 1.16589 | 0.606923 | 0.962002 | 0.885277 | 0.0538971 | 0.120819 | 5.2342 | 80.39% |
| W1 | 22528 | 0.684272 | 1.16054 | 0.611759 | 0.942265 | 0.884627 | 0.0536021 | 0.119782 | 5.18236 | 80.36% |
| W1 | 24576 | 0.68494 | 1.15821 | 0.611436 | 0.943581 | 0.884425 | 0.0534523 | 0.119548 | 5.21756 | 80.42% |

### Confirmation

| Model | Updates | Encoded temporal ratio | Frozen estimate | Speed RMSE | Speed diagnostic | Velocity RMSE | Teacher NMSE | Rollout NMSE | Displacement RMSE | Retrieval |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F1 | 24576 | 0.705976 | 1.08485 | 0.541444 | 1.22925 | 0.783398 | 0.0527187 | 0.104809 | 5.09709 | 80.78% |
| P3 | 4096 | 0.695321 | 1.12201 | 0.507929 | 1.36604 | 0.718007 | 0.08785 | 0.161045 | 7.04764 | 73.07% |
| F5 | 24576 | 0.710321 | 1.0697 | 0.574087 | 1.09602 | 0.830005 | 0.0413359 | 0.0956941 | 4.76233 | 83.40% |
| X8 | 24576 | 0.708674 | 1.07544 | 0.567676 | 1.12219 | 0.821911 | 0.0255736 | 0.0749079 | 4.84993 | 84.97% |
| W1 | 2048 | 0.533346 | 1.68689 | 0.641148 | 0.822312 | 0.933349 | 0.0867827 | 0.179387 | 6.53728 | 70.57% |
| W1 | 4096 | 0.596994 | 1.46492 | 0.634902 | 0.847804 | 0.911091 | 0.0721401 | 0.153615 | 5.80027 | 76.57% |
| W1 | 8192 | 0.650361 | 1.2788 | 0.618467 | 0.914885 | 0.891751 | 0.0614446 | 0.134943 | 5.39924 | 79.22% |
| W1 | 12288 | 0.676968 | 1.18601 | 0.613045 | 0.937016 | 0.875678 | 0.0571136 | 0.128344 | 5.31412 | 80.06% |
| W1 | 16384 | 0.700003 | 1.10568 | 0.619037 | 0.91256 | 0.88172 | 0.0536715 | 0.12491 | 5.30111 | 81.11% |
| W1 | 20480 | 0.707248 | 1.08042 | 0.610179 | 0.948712 | 0.887245 | 0.0522761 | 0.126216 | 5.25192 | 80.63% |
| W1 | 22528 | 0.708418 | 1.07633 | 0.61191 | 0.941648 | 0.878316 | 0.0519647 | 0.126372 | 5.21599 | 80.24% |
| W1 | 24576 | 0.70913 | 1.07385 | 0.612 | 0.941278 | 0.878061 | 0.0518314 | 0.125742 | 5.19273 | 80.45% |

### Representation geometry

#### Screen

| Model | Updates | Effective rank | Feature variance | Leading PC share | Collapsed fraction |
| --- | --- | --- | --- | --- | --- |
| F1 | 24576 | 93.4698 | 0.894104 | 0.0244916 | 0 |
| P3 | 4096 | 89.2917 | 0.90106 | 0.0227074 | 0 |
| F5 | 24576 | 91.7174 | 0.879435 | 0.0223555 | 0 |
| X8 | 24576 | 81.7716 | 0.740267 | 0.0262256 | 0 |
| W1 | 2048 | 50.0436 | 0.653863 | 0.039688 | 0 |
| W1 | 4096 | 66.9976 | 0.801226 | 0.0300339 | 0 |
| W1 | 8192 | 83.6342 | 0.884386 | 0.0247535 | 0 |
| W1 | 12288 | 91.1337 | 0.918535 | 0.0248294 | 0 |
| W1 | 16384 | 95.4995 | 0.874357 | 0.0234971 | 0 |
| W1 | 20480 | 97.7547 | 0.896849 | 0.0227403 | 0 |
| W1 | 22528 | 98.2397 | 0.900787 | 0.0225124 | 0 |
| W1 | 24576 | 98.2205 | 0.909726 | 0.022345 | 0 |

#### Confirm

| Model | Updates | Effective rank | Feature variance | Leading PC share | Collapsed fraction |
| --- | --- | --- | --- | --- | --- |
| F1 | 24576 | 93.1153 | 0.912593 | 0.0261285 | 0 |
| P3 | 4096 | 89.3693 | 0.906761 | 0.0254619 | 0 |
| F5 | 24576 | 91.3608 | 0.891648 | 0.0262334 | 0 |
| X8 | 24576 | 81.6056 | 0.748492 | 0.0285613 | 0 |
| W1 | 2048 | 50.3128 | 0.652536 | 0.0417883 | 0 |
| W1 | 4096 | 67.1689 | 0.80842 | 0.0336842 | 0 |
| W1 | 8192 | 83.3609 | 0.894989 | 0.0273701 | 0 |
| W1 | 12288 | 90.5344 | 0.938293 | 0.0263688 | 0 |
| W1 | 16384 | 95.1879 | 0.893004 | 0.0269711 | 0 |
| W1 | 20480 | 97.5418 | 0.914762 | 0.0260249 | 0 |
| W1 | 22528 | 97.9688 | 0.919847 | 0.0258417 | 0 |
| W1 | 24576 | 97.9901 | 0.92834 | 0.0258023 | 0 |

![W1 held-out milestone comparisons](milestones.png)

![W1 ordinary and recovery losses with learning rate](training.png)

## Verified candidates

Candidate selection uses the worst split for retrieval, velocity and speed. The final checkpoint is included as the training endpoint. Temporal-variance score does not enter selection.

- **12,288 updates**. Lowest worst-split velocity RMSE. Retrieval 79.76% screening and 80.06% confirmation. Speed RMSE 0.6125, velocity RMSE 0.8742, displacement RMSE 5.292.
- **20,480 updates**. Lowest worst-split speed RMSE. Retrieval 80.39% screening and 80.63% confirmation. Speed RMSE 0.6086, velocity RMSE 0.8863, displacement RMSE 5.243.
- **24,576 updates**. Best split-floor retrieval. Final training checkpoint. Retrieval 80.42% screening and 80.45% confirmation. Speed RMSE 0.6117, velocity RMSE 0.8812, displacement RMSE 5.205.

| updates | native_path | native_sha256 | onnx_path | onnx_sha256 | onnx_mib | cpu_seconds | checker_eligible |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2048 | /cs/local/nbu/people/ashah264/stable-challenge-world-models/corpus/experiments/w1/training/W1/cnn-mlp-ref_nce8x/seed0/step_02048/training.ckpt | 163b52d6f3199e3e372b4e23c95a6e6455be7b3f54bc7d19b9b343bec75a677a | /cs/local/nbu/people/ashah264/stable-challenge-world-models/corpus/experiments/w1/training/W1/cnn-mlp-ref_nce8x/seed0/step_02048/model.onnx | a9e5e01f72673e1db80134dd85990aa670c10d88ca12489c362523f9839d34f2 | 6.15546 | 17.6552 | True |
| 4096 | /cs/local/nbu/people/ashah264/stable-challenge-world-models/corpus/experiments/w1/training/W1/cnn-mlp-ref_nce8x/seed0/step_04096/training.ckpt | 2153c284b23f070be9560b55f74e5d72bb57061446c938e8075af2cd21aa4129 | /cs/local/nbu/people/ashah264/stable-challenge-world-models/corpus/experiments/w1/training/W1/cnn-mlp-ref_nce8x/seed0/step_04096/model.onnx | 4436efdd161a984188865fc7702f0a62f5a180a6aebacfb3684e38c296bb0aff | 6.15546 | 16.3959 | True |
| 8192 | /cs/local/nbu/people/ashah264/stable-challenge-world-models/corpus/experiments/w1/training/W1/cnn-mlp-ref_nce8x/seed0/step_08192/training.ckpt | 2947523b2ed4a4ab5bd54bca788b30286d228261c284bf20254b7631a9e40778 | /cs/local/nbu/people/ashah264/stable-challenge-world-models/corpus/experiments/w1/training/W1/cnn-mlp-ref_nce8x/seed0/step_08192/model.onnx | bd8007caadeada9134b94e3b3c5fe133d3e97f5ba5e211ee7d91f6d1b5f13947 | 6.15546 | 13.3989 | True |
| 12288 | /cs/local/nbu/people/ashah264/stable-challenge-world-models/corpus/experiments/w1/training/W1/cnn-mlp-ref_nce8x/seed0/step_12288/training.ckpt | 6c11e535bc216163fcc209d139aabb13c690209fc420cc28b8e540f5a50aaedf | /cs/local/nbu/people/ashah264/stable-challenge-world-models/corpus/experiments/w1/training/W1/cnn-mlp-ref_nce8x/seed0/step_12288/model.onnx | 6fcb08829e42312fd10c8b439eaa579d74a9a8068ba5f36acb06546b686f5a79 | 6.15546 | 12.834 | True |
| 16384 | /cs/local/nbu/people/ashah264/stable-challenge-world-models/corpus/experiments/w1/training/W1/cnn-mlp-ref_nce8x/seed0/step_16384/training.ckpt | cab639e46b261926bc4b8ad5d9277906f03578f1f0bb99be8574c1d244897afb | /cs/local/nbu/people/ashah264/stable-challenge-world-models/corpus/experiments/w1/training/W1/cnn-mlp-ref_nce8x/seed0/step_16384/model.onnx | fa4703c0d04ed388beebb86068c4e94597365e074a8cae0acedf1809de17b99a | 6.15546 | 13.5276 | True |
| 20480 | /cs/local/nbu/people/ashah264/stable-challenge-world-models/corpus/experiments/w1/training/W1/cnn-mlp-ref_nce8x/seed0/step_20480/training.ckpt | 6cba4ebab03a3a750069f1970b6eec4cd6f71c6f0e39953ec76c8db01a6cbadf | /cs/local/nbu/people/ashah264/stable-challenge-world-models/corpus/experiments/w1/training/W1/cnn-mlp-ref_nce8x/seed0/step_20480/model.onnx | fb5f089efb67b883a3a49fa27d6a9dd318be914235caed7456d6ef71defb7eac | 6.15546 | 15.388 | True |
| 22528 | /cs/local/nbu/people/ashah264/stable-challenge-world-models/corpus/experiments/w1/training/W1/cnn-mlp-ref_nce8x/seed0/step_22528/training.ckpt | f85b09c002dbc2f05753cc8dcfc8eb636f976eb2931a0fb852f367317ff1bd6b | /cs/local/nbu/people/ashah264/stable-challenge-world-models/corpus/experiments/w1/training/W1/cnn-mlp-ref_nce8x/seed0/step_22528/model.onnx | 9ecb4263ca321c5a6448db6ebbb9d2345206521931d42ee64f86492f54764bc9 | 6.15546 | 12.8487 | True |
| 24576 | /cs/local/nbu/people/ashah264/stable-challenge-world-models/corpus/experiments/w1/training/W1/cnn-mlp-ref_nce8x/seed0/step_24576/training.ckpt | f83ae67750c9c4c2d56c88e895230ca749bbec68fea3edd77b494af9a8827a8d | /cs/local/nbu/people/ashah264/stable-challenge-world-models/corpus/experiments/w1/training/W1/cnn-mlp-ref_nce8x/seed0/step_24576/model.onnx | ac1bd024af46dcab67df3bff7a121ac884c8d680824a1f096e19c0a94fa3bb41 | 6.15546 | 11.8568 | True |

Each saved milestone export passed deterministic replay, batch-neighbor independence, native parity, action-prefix causality, CPU inference and ONNX size validation. Estimated CPU seconds are local single-thread measurements scaled to the full challenge workload. Official results for F5 and X8 remain 1.139752 and 1.140348.

## Reproduction and artifacts

[Configuration](../../../configs/w1.json) · [Commands](../README.md) · [Milestone metrics](milestone_metrics.csv) · [Control comparison](control_comparison.csv) · [Verified candidates](verified_candidates.csv) · [Checkpoint hashes](checkpoint_manifest.csv)
