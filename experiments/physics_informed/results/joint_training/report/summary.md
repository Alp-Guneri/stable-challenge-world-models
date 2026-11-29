# Stage 6 world model screening results

**November 28, 2026 · Final screening**

**InfoNCE ×8 improved retrieval and the blended score at every saved budget in the matched seed-1 experiment.** At 24,576 updates it raised the blend by **0.0248** and pooled retrieval by **4.97 percentage points**. Green-maze displacement error increased by **0.239 px**, so the retrieval gain came with a measurable forecasting trade-off.

**F2 leads on blend and +25 green displacement. F5 leads on retrieval, action ranking and mean displacement in both environments.** Their blend gains over the seed-0 InfoNCE ×8 control were **0.0044** and **0.0036**, respectively. Both paired intervals for mean green displacement include zero. **All 20 candidate checkpoints passed ONNX verification and screening.** The confirmation episodes remain reserved. [Matched control results](../../reference_controls/report/contrastive-control-comparison.csv) · [Candidate results by horizon](comparison.csv)

## Increasing InfoNCE from 1 to 8

The seed-1 pair uses the same reference stacked CNN, residual MLP, 256-dimensional latent, episode sampler, batch size of 128, FP32 and 24,576-update cosine schedule. Both models trained from scratch on episodes 0–2998. The two seed-1 runs used RTX 2080 Ti GPUs. In this pair, the only loss change was the InfoNCE coefficient.

| Seed 1 · 24,576 updates | Reference | InfoNCE ×8 | Difference |
|---|---:|---:|---:|
| Pooled 50/50 blend ↑ | 1.0077 | **1.0325** | +0.0248 |
| Pooled retrieval top-1 ↑ | 78.74% | **83.71%** | +4.97 pp |
| Pooled action top-1 out of 8 ↑ | 82.19% | **84.40%** | +2.22 pp |
| Pooled normalized latent MSE ↓ | **0.0652** | 0.0738 | +0.0086 |
| Pooled motion R² ↑ | **0.9599** | 0.9502 | −0.0097 |
| Green within-environment retrieval ↑ | 69.25% | **76.18%** | +6.94 pp |
| Green displacement RMSE ↓ | **5.780 px** | 6.019 px | +0.239 px |
| Red displacement RMSE ↓ | 2.208 px | **2.182 px** | −0.026 px |

The paired 95% episode-bootstrap interval for the green displacement change was **+0.028 to +0.462 px**. The seed-0 InfoNCE ×8 run also reached a blend of **1.0323**, close to seed 1’s **1.0325**. Its comparison with the seed-0 reference at update 24,576 is exploratory because that reference used a **32,768-update cosine schedule** and was resumed from checkpoints. The earlier reported sweep scores use the historical proxy calibration. [Stage 6 control curves and metrics](../../reference_controls/report/contrastive-controls.csv)

## Architecture candidates against the seed-0 control

The control and F-series all start from scratch with InfoNCE ×8 and the same 24,576-update schedule. Each row below uses its final screened checkpoint.

| Model | Change | Pooled blend ↑ | Pooled top-1 ↑ | Action top-1 ↑ | Green displacement ↓ | Red displacement ↓ | ONNX |
|---|---|---:|---:|---:|---:|---:|---:|
| InfoNCE ×8 control | Reference CNN and residual MLP | 1.0323 | 83.80% | 84.31% | 6.007 px | 2.267 px | 5.70 MiB |
| F1 | Recurrent predictor trained on 25 single-action transitions | 1.0109 | 81.56% | 83.68% | 6.328 px | 2.206 px | 5.76 MiB |
| F2 | Training-only signed velocity head | **1.0368** | 83.71% | 84.10% | 5.899 px | 2.171 px | 5.70 MiB |
| F3 | Signed velocity supervision and environment FiLM | 1.0285 | 83.11% | 84.70% | 5.896 px | 2.149 px | 5.71 MiB |
| F4 | Environment FiLM | 1.0255 | 82.63% | 84.49% | 6.024 px | 2.093 px | 5.71 MiB |
| F5 | Temporal action encoder conditions the residual MLP | 1.0359 | **84.16%** | **85.03%** | **5.883 px** | **2.075 px** | 6.04 MiB |

- **F2 had the best +25 green forecast**, at **7.662 vs. 8.065 px** for the control. Its mean green displacement changed by −0.107 px (95% paired interval −0.290 to +0.077). The velocity head raised pooled motion R² from **0.9493 to 0.9553**, while the decoded green velocity error was nearly tied at 0.814 vs. 0.811 px/step.
- **F5 improved red displacement by 0.191 px** (95% paired interval −0.385 to −0.002). Its green change was −0.124 px (−0.297 to +0.045). Pooled normalized latent MSE fell from **0.0719 to 0.0654**. Pooled decoded velocity improved from 0.866 to 0.859 px/step, while green decoded velocity went from 0.811 to 0.816 px/step.
- **F3’s green gain appeared mainly in the longer rollouts.** At +25, its error was **7.801 px**. Its five-horizon mean improved by 0.110 px (−0.288 to +0.077), and its pooled blend was lower than the control’s.
- **F4’s clearest change was in red.** Its mean displacement improved by 0.174 px (−0.305 to −0.049), while the average green change was +0.018 px. Its pooled retrieval and blend were lower than the control’s.

| Green displacement RMSE | +5 | +10 | +15 | +20 | +25 |
|---|---:|---:|---:|---:|---:|
| InfoNCE ×8 control | 3.197 | 5.033 | 6.341 | 7.397 | 8.065 |
| F1 | 3.330 | 5.204 | 6.715 | 7.827 | 8.567 |
| F2 | 3.313 | 5.096 | 6.321 | **7.104** | **7.662** |
| F3 | 3.203 | 5.040 | 6.282 | 7.157 | 7.801 |
| F4 | 3.187 | 5.099 | 6.395 | 7.402 | 8.038 |
| F5 | **3.162** | **4.882** | **6.219** | 7.263 | 7.887 |

On the smaller +5 wall-clear subsets, F5 scored **3.669 px in green** and **1.394 px in red**, compared with 3.788 and 1.438 px for the control. [Per-horizon and wall-clear results](horizons.csv)

## F1 across training budgets

| Updates | Green displacement vs. matched control | Red displacement vs. matched control | Blend vs. matched control |
|---:|---:|---:|---:|
| 4,096 | 6.826 vs. 6.704 px | 5.323 vs. 3.708 px | 0.9897 vs. 0.9783 |
| 8,192 | 6.582 vs. 6.668 px | 3.009 vs. 3.565 px | 0.9998 vs. 0.9993 |
| 16,384 | 6.525 vs. 6.252 px | 2.779 vs. 2.780 px | 1.0031 vs. 1.0261 |
| 24,576 | 6.328 vs. 6.007 px | 2.206 vs. 2.267 px | 1.0109 vs. 1.0323 |

At 8,192 updates, red displacement improved by 0.555 px (95% paired interval −0.897 to −0.203). At 24,576, the red improvement shrank to 0.061 px (−0.259 to +0.135). The final green forecast had **0.322 px higher displacement RMSE** (+0.094 to +0.538) and **0.041 px/step higher velocity RMSE** (+0.019 to +0.064). Red velocity RMSE improved by 0.085 px/step (−0.123 to −0.049). The final pooled blend was 0.0215 below the matched control.

F1 encodes 26 frame triplets per training window and averages MSE and InfoNCE over 25 single-step predictions. Both VCReg terms use the original six time points. The ONNX graph returns the original five forecast horizons. F1 averaged 3.4 updates/s on its RTX 2080 Ti, roughly half the rate of the block predictors on that GPU type.

## Candidate recommendation

Carry **F2 and F5** forward for confirmation alongside the matched InfoNCE ×8 control. F2 has the best pooled blend and the lowest green displacement error at +25. F5 has the highest retrieval and action ranking, with lower mean green and red displacement than the control. Their pooled blends differ by less than 0.001 and each candidate has a single training seed.

## Execution

| Candidate | GPU | Training time | Training parameters | Final ONNX |
|---|---|---:|---:|---:|
| F1 | gpu1902 · RTX 2080 Ti | 121.0 min | 1,482,784 | 5.76 MiB |
| F2 | gpu1904 · RTX 2080 Ti | 60.0 min | 1,520,034 | 5.70 MiB |
| F3 | braves · RTX 5060 Ti | 38.2 min | 1,521,058 | 5.71 MiB |
| F4 | gpu2301 · L40 | 48.5 min | 1,487,904 | 5.71 MiB |
| F5 | gpu2301 · L40 | 49.7 min | 1,572,640 | 6.04 MiB |

Training parameter counts include the auxiliary velocity head for F2 and F3. Their ONNX graphs omit it. During the 122-second utilization sample, the L40 sustained 24.2 updates/s across F4, F5 and the seed-0 control at 56% mean GPU utilization and 4.14 GiB peak VRAM. The control fell from about 9.5 to 7.4 updates/s after sharing began. F4 and F5 each used two pinned CPU cores and one data-loader worker. The screening watcher canceled one duplicate F3 evaluation after the original succeeded. [Utilization and throughput](utilization.json) · [Launch manifest and checkpoint locations](launch-manifest.json)

## Screening protocol and files

The screening set contains **167 episodes and 668 windows**, with 372 green windows and 296 red. Summary scores average the five horizons from +5 to +25. Position and displacement are 2D RMSE in pixels, and the velocity diagnostic uses the one-step proxy in pixels per environment step. The velocity training heads use the signed mean over five steps. All-path comparisons are primary. Only +5 has enough wall-clear windows for separate red and green comparisons, with 44 and 29 windows respectively.

Intervals above use 10,000 paired bootstrap draws of whole screening episodes with seed 61427, separately within each environment. Each draw computes RMSE per horizon and averages those five values. The intervals are unadjusted for multiple comparisons and capture screening-episode variability for the saved checkpoints. The architecture candidates each have one trained seed. **The 166 confirmation episodes remain reserved.** The screened ONNX files passed the challenge checker for batch independence, action-prefix causality and the 20 MiB limit. [Evaluation protocol](../../../REFERENCE.md) · [Checkpoint and screening status](screen-status.json)

- [F-series aggregate metrics](summary.csv)
- [F-series raw horizon metrics, including wall-clear rows](horizons.csv)
- [F-series comparisons against matched controls](comparison.csv)
- [Stage 6 InfoNCE control comparisons](../../reference_controls/report/contrastive-control-comparison.csv)
- [Candidate definitions](../../../final_candidates.py)
