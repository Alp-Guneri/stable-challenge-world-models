# Why S3 encodes position better than it forecasts it

## Findings

The position code is highly decodable in actual future observations. At +25, the **same position-only ridge** reads encoded targets at **0.33 px** pooled RMSE and model predictions at **7.92 px**. It uses only development episodes for fitting and validation. The earlier ~0.33 px versus 7.74 px figures average the two environment RMSEs. See the [identical-probe replay](same_position_probe.csv).

Replacing future motion at the position head alone changes +25 pooled position RMSE from **7.92** to **7.68 px**. Allowing the corrected motion and its positional consequences to propagate gives **5.86 px**. Correcting only incoming motion gives **6.33 px**. Feeding current motion to the position head gives **9.27 px**. The environment-specific intervals below show which changes are distinguishable on these episodes. The edits change the head's input distribution and do not prove how a retrained position head would behave.

The explicit motion input has a nonzero local Jacobian. Mean raw Jacobian norms are **0.227** for its 16 inputs and **0.889** for the 512 trunk features. The corresponding response norms for independent one-SD perturbations by feature are **0.191** and **0.416**. These are aggregate local sensitivities and depend on feature correlations and the choice of perturbation scale.

Teacher forcing gives **3.96 px** at +25, compared with **7.92 px** autoregressively. The first transition is the same in both runs. Its error is the short-horizon modeling floor for this experiment. The later difference estimates the benefit of restoring the encoded state at each boundary. It does not decompose RMSE additively or describe achievable deployment performance.

**Green maze:** Incoming motion repair lowers +25 position RMSE from 8.74 to 6.02 px. Repairing the future motion in the head and stored state lowers it to 5.11 px. The head-only edit gives a smaller gain, 8.74 to 8.34 px, consistent with a larger effect through repeated transitions than through the explicit head input alone. Repairing incoming position also gives 5.11 px. Repairing p and v together gives 4.64 px, close to whole-state teacher forcing at 4.68 px.

**Red wall:** Incoming motion repair changes +25 RMSE from 6.74 to 6.69 px, with an interval crossing zero. Repairing incoming position lowers it to 3.03 px, close to whole-state teacher forcing at 2.81 px. The residual and environment input repairs give little improvement with this readout in either environment. Current-motion substitution worsens predictions, especially in green. The head uses the input, but it is neither the only route for motion effects nor the dominant source of red-wall drift.

The position block has low absolute MSE but its scaled error is more consequential than that number suggests. For S3 the position-update cosine is about 0.63, compared with about 0.86 for both motion and residual updates. The mean position update norm is about 1.11× the target norm. Direction error and rollout drift are better supported explanations than simply too-small updates. Interpreting the learned motion vector as physical velocity would be unwarranted.

## Oracle and teacher-forced results

S3 position-only ridge RMSE in pixels. The last column is the paired 95% interval for the change from A0 at +25. Negative deltas favor the intervention. All five horizons are in environment steps.

| Environment | Intervention | +5 | +10 | +15 | +20 | +25 | Δ +25 interval |
| --- | --- | --- | --- | --- | --- | --- | --- |
| red_wall | A0 | 2.937 | 3.989 | 5.13 | 5.877 | 6.739 | — |
| red_wall | A1 | 2.827 | 3.902 | 5.123 | 5.885 | 6.77 | [-0.06, +0.12] |
| red_wall | A2 | 2.827 | 3.805 | 4.924 | 5.755 | 6.689 | [-0.21, +0.11] |
| red_wall | A3 | 2.937 | 3.979 | 5.08 | 5.841 | 6.694 | [-0.15, +0.06] |
| red_wall | A4 | 4.426 | 5.271 | 5.813 | 6.628 | 7.05 | [-0.07, +0.66] |
| red_wall | B1 | 2.937 | 2.975 | 3.099 | 2.986 | 2.814 | [-4.77, -3.12] |
| red_wall | B2_p | 2.937 | 2.942 | 3.119 | 2.939 | 3.031 | [-4.55, -2.90] |
| red_wall | B2_e | 2.937 | 3.989 | 5.13 | 5.876 | 6.738 | [-0.01, +0.01] |
| red_wall | B2_r | 2.937 | 4.016 | 5.09 | 5.985 | 6.697 | [-0.32, +0.22] |
| red_wall | B2_pv | 2.937 | 2.949 | 3.076 | 2.919 | 3.005 | [-4.58, -2.92] |
| green_maze | A0 | 4.886 | 6.587 | 7.571 | 8.265 | 8.74 | — |
| green_maze | A1 | 4.035 | 5.43 | 6.534 | 7.541 | 8.342 | [-0.69, -0.09] |
| green_maze | A2 | 4.035 | 4.74 | 4.789 | 4.992 | 5.106 | [-4.30, -2.94] |
| green_maze | A3 | 4.886 | 5.306 | 5.47 | 5.757 | 6.02 | [-3.23, -2.17] |
| green_maze | A4 | 8.343 | 8.911 | 9.628 | 10.19 | 10.71 | [+1.63, +2.36] |
| green_maze | B1 | 4.886 | 4.606 | 4.524 | 4.66 | 4.68 | [-4.77, -3.30] |
| green_maze | B2_p | 4.886 | 5.023 | 4.956 | 5.158 | 5.106 | [-4.26, -2.95] |
| green_maze | B2_e | 4.886 | 6.587 | 7.572 | 8.264 | 8.741 | [-0.01, +0.01] |
| green_maze | B2_r | 4.886 | 6.476 | 7.602 | 8.334 | 8.78 | [-0.37, +0.46] |
| green_maze | B2_pv | 4.886 | 4.704 | 4.5 | 4.63 | 4.639 | [-4.79, -3.37] |

A1 and A4 are local edits at every horizon on the *ordinary* history. They hold h, p, the emitted motion, environment and residual fixed. A2 propagates edited p and v. A3 and B2-v are exactly the same incoming-motion intervention. B1 replaces all four incoming blocks, whereas the other B2 modes replace only the named inputs. A2’s stored-motion error partly measures an encoded target readout rather than a motion forecast.

![Oracle comparisons](oracle.png)

![Teacher-forced comparisons](teacher_forcing.png)

### Full-latent control readout

| Model | Environment | Mode | Horizon | Top-1 | Position | Velocity | Displacement |
| --- | --- | --- | --- | --- | --- | --- | --- |
| F5 | red_wall | A0 | 5 | 0.9966 | 1.538 | 0.8969 | 1.479 |
| F5 | red_wall | A0 | 25 | 0.8784 | 2.611 | 0.9534 | 2.598 |
| F5 | green_maze | A0 | 5 | 0.8952 | 3.244 | 0.7364 | 3.162 |
| F5 | green_maze | A0 | 25 | 0.6532 | 7.937 | 0.8722 | 7.887 |
| F5 | red_wall | B1 | 5 | 0.9966 | 1.538 | 0.8969 | 1.479 |
| F5 | red_wall | B1 | 25 | 0.9324 | 1.524 | 0.9231 | 1.707 |
| F5 | green_maze | B1 | 5 | 0.8952 | 3.244 | 0.7364 | 3.162 |
| F5 | green_maze | B1 | 25 | 0.914 | 3.352 | 0.7519 | 3.499 |
| S1 | red_wall | A0 | 5 | 0.9932 | 4.06 | 0.9587 | 3.901 |
| S1 | red_wall | A0 | 25 | 0.8851 | 7.548 | 1.181 | 7.523 |
| S1 | green_maze | A0 | 5 | 0.9113 | 10.76 | 1.385 | 10.76 |
| S1 | green_maze | A0 | 25 | 0.6452 | 16.36 | 1.603 | 16.38 |
| S1 | red_wall | B1 | 5 | 0.9932 | 4.06 | 0.9587 | 3.901 |
| S1 | red_wall | B1 | 25 | 0.9324 | 3.981 | 0.9845 | 4.252 |
| S1 | green_maze | B1 | 5 | 0.9113 | 10.76 | 1.385 | 10.76 |
| S1 | green_maze | B1 | 25 | 0.9194 | 10.22 | 1.284 | 10.23 |
| S2 | red_wall | A0 | 5 | 0.9966 | 5.683 | 1.188 | 5.723 |
| S2 | red_wall | A0 | 25 | 0.9054 | 12.02 | 2.034 | 12.03 |
| S2 | green_maze | A0 | 5 | 0.9194 | 14.53 | 5.958 | 14.52 |
| S2 | green_maze | A0 | 25 | 0.6398 | 16.72 | 7.413 | 16.71 |
| S2 | red_wall | B1 | 5 | 0.9966 | 5.683 | 1.188 | 5.723 |
| S2 | red_wall | B1 | 25 | 0.9662 | 5.84 | 1.192 | 5.983 |
| S2 | green_maze | B1 | 5 | 0.9194 | 14.53 | 5.958 | 14.52 |
| S2 | green_maze | B1 | 25 | 0.9086 | 14.04 | 5.984 | 14.03 |
| S3 | red_wall | A0 | 5 | 0.9966 | 1.529 | 1.058 | 1.533 |
| S3 | red_wall | A0 | 25 | 0.9189 | 3.341 | 1.49 | 3.349 |
| S3 | green_maze | A0 | 5 | 0.9032 | 4.272 | 2.834 | 4.257 |
| S3 | green_maze | A0 | 25 | 0.6452 | 8.529 | 3.235 | 8.53 |
| S3 | red_wall | B1 | 5 | 0.9966 | 1.529 | 1.058 | 1.533 |
| S3 | red_wall | B1 | 25 | 0.9595 | 1.536 | 1.053 | 1.546 |
| S3 | green_maze | B1 | 5 | 0.9032 | 4.272 | 2.834 | 4.257 |
| S3 | green_maze | B1 | 25 | 0.9274 | 4.219 | 2.778 | 4.228 |

The [intervention table](interventions.csv) also includes ridge and MLP errors for all horizons and valid wall strata. Wall-clear uses the archived path mask. The last-block near-wall proxy uses observed centroids and geometry from the existing clearance pipeline. It does not identify individual physical collisions. Rows with fewer than 20 windows or 10 episodes are suppressed. [Paired intervals](paired_intervals.csv) resample whole episodes on all paths and hold candidate pools fixed. Horizon 0 denotes the mean of the five horizon-specific RMSE differences. These intervals are exploratory across multiple interventions.

The early green oracle effect is also present on the available wall-clear paths: at +5, A1 changes 4.73 to 3.80 px on 29 windows, versus 4.94 to 4.05 px on 339 last-block near-wall windows. This comparison is descriptive. The small wall-clear sample limits claims about how contact changes the effect, and the two path definitions are different.

## Representation and objective

| Block | Flat MSE share | Predicted norm share | MSE per feature | Other-episode NMSE | Hard-negative cosine margin |
| --- | --- | --- | --- | --- | --- |
| p | 0.005849 | 0.009276 | 0.005853 | 0.02395 | 0.0002151 |
| v | 0.06432 | 0.06354 | 0.05634 | 0.03629 | 0.01616 |
| e | 5.364e-05 | 0.00645 | 2.777e-05 | 0.0005931 | 8.158e-05 |
| r | 0.9298 | 0.9207 | 0.07507 | 0.04034 | 0.1546 |

The residual has the largest pooled per-feature, normalized, and aggregate MSE. Among the dynamic blocks, motion has the largest per-feature error in green, while the residual leads there by other-episode NMSE. These latent measures differ from the position probe's physical error. The normalization uses target pairs offset by four windows (one episode); within-scene rows pair within each scene, and pooled rows include both environments. Near-constant environment blocks can make within-scene normalized errors unstable. Raw errors and variance are included for interpretation.

S3 retrieval using only the residual is **83.95%**, versus **84.67%** for all features and **64.55%** with the residual removed. These are readout edits on fixed predictions. They differ from B2-r, which changes the actual predictor input. Position, velocity, recent five-step displacement and environment identity probes are applied identically to each actual and predicted latent. Trajectory displacement uses the difference between decoded future and current position. Folder outputs retain per-environment, per-horizon raw errors, cosine and update magnitude, covariance rank, variance and classification accuracy.

![MSE share](loss_allocation.png)

The contrastive table decomposes the **cosine logits** using the original full-vector norms. Positive, average other-episode negative and strongest other-episode negative are reported separately. The pieces sum to the original cosine score. InfoNCE itself is a coupled log-softmax with temperature 0.1 and has no additive component decomposition. The archived screening negatives characterize geometry; the gradient diagnostics use the actual batch-128 training objective.

### Weighted loss gradients on S3

| Parameter group | mse_p | mse_v | mse_r | infonce | branch_balance | total |
| --- | --- | --- | --- | --- | --- | --- |
| position_heatmap_projection | 0.0006212 | 0.006476 | 0.004592 | 0.02631 | 0.002245 | 0.03165 |
| motion_encoder | 6.376e-05 | 0.0007418 | 0.001269 | 0.01044 | 0.0002425 | 0.01202 |
| environment_encoder | 8.999e-06 | 0.0001168 | 0.0006473 | 0.001434 | 3.857e-05 | 0.001835 |
| residual_encoder | 1.065e-05 | 9.046e-05 | 0.001514 | 0.00259 | 3.04e-05 | 0.003979 |
| trunk | 2.076e-05 | 0.000278 | 0.001916 | 0.003674 | 9.021e-05 | 0.004479 |
| position_head | 0.0001498 | 0.0003914 | 0.003102 | 0.007956 | 0.0001469 | 0.009193 |
| motion_head | 9.769e-05 | 0.001648 | 0.003167 | 0.01148 | 0.0005333 | 0.01305 |
| residual_head | 2.028e-05 | 0.0004039 | 0.004027 | 0.004102 | 0.0001304 | 0.006124 |
| action_encoder | 2.468e-05 | 0.0003046 | 0.00389 | 0.004215 | 9.869e-05 | 0.006483 |
| state_film | 6.329e-05 | 0.0007205 | 0.00524 | 0.01128 | 0.0002355 | 0.01344 |

Values are mean L2 divided by the square root of parameter count, measured on four seeded development batches. The full [gradient table](gradient_norms.csv) gives raw L2, and [gradient cosine](gradient_cosines.csv) reports within-batch agreement and conflict. Zero entries can mean the term is disconnected or inactive. The physical branches receive gradients, including through InfoNCE and other branches through the rollout. The smaller dedicated position signal is different from a vanishing total position-head gradient.

On the position head, mean gradient RMS from residual MSE is about 21× that of position MSE. Position-versus-residual MSE gradient cosine on the position head averages about +0.24 across the sampled batches. The evidence points to unequal signal magnitude and imperfect alignment, with no clear systematic opposition in that example.

The checkpoint objective uses 25× flat latent MSE and 8× InfoNCE. Reference global and centered temporal VCReg operate only on v and r. Position uses bounded-coordinate standard deviation floors of 0.10 globally and 0.025 temporally. The environment uses mean consistency and an across-window spread floor, with no temporal VCReg. The additional position/motion loss is their mean per-feature MSE. Position and environment hinges were inactive on these four S3 batches. The nearly static environment code is low rank and retains scene identity; low variation there is expected. The probe results and update metrics give no reason to increase the variance floors merely to increase feature magnitude. Some float32 ridge-only component removal fits reported ill-conditioning for small alpha candidates. Treat those ablation readouts as secondary to the canonical probe and the matched position-only intervention comparisons.

## Prioritized follow-up experiments

| Priority | Modification | Hypothesis | Evidence |
| --- | --- | --- | --- |
| 1 | Isolate position updates from the global latent objective. Compare the current head with a direct position-transition head trained on encoded p targets. | An accurate position code can still have a poorly learned transition. | S3 position-only +25 RMSE is 7.92 px. Residual MSE sends 20.7× the position-MSE gradient RMS into the position head through the recurrent graph. |
| 2 | Compare standard autoregression with scheduled mixtures of encoded and predicted current states, retaining the full rollout loss. | Reduce drift from errors in the state supplied to later transitions. | Whole-state teacher forcing changes +25 position-only RMSE from 7.92 to 3.96 px. |
| 3 | Use dimension- and scale-balanced prediction terms with a dedicated position loss. Evaluate p and v with physical probes alongside retrieval. | Increase forecasting pressure on small physical subspaces. | The residual contributes 93.0% of flat MSE and 92.1% of the squared predicted norm. |
| 4 | Keep explicit predicted-motion conditioning as a controlled ablation. Compare it with current-motion and hidden-only conditioning. | Test whether the motion pathway is useful once the position dynamics are better supervised. | Head-only oracle motion moves +25 RMSE from 7.92 to 7.68 px. Current-motion substitution gives 9.27 px. |

These are proposed training experiments. The frozen diagnostic campaign performed no world-model updates or submissions.

## Reproducibility and data

The same 167 screening episodes, 668 windows and 665 pooled retrieval candidates per query were used. The archived ordinary Top-1 and physical probe baselines were verified before interpreting edits. Frozen estimates appear only for ordinary predictions in [checkpoint mapping and replay](checkpoint_mapping.json). Training and ONNX SHA-256 digests and configurations are recorded there. All forward variants were cached once per checkpoint, and the gradient jobs checked every parameter and buffer against its pre-diagnostic value.

- [interventions](interventions.csv)
- [paired intervals](paired_intervals.csv)
- [component probes](component_probes.csv)
- [component scales](component_scales.csv)
- [contrastive geometry](contrastive_geometry.csv)
- [position sensitivity](position_sensitivity.csv)
- [intervention component error](intervention_component_error.csv)
- [gradient norms](gradient_norms.csv)
- [gradient cosines](gradient_cosines.csv)
- [development losses](development_losses.csv)
- [S1 vs F5](S1_vs_F5.csv)
- [S2 vs F5](S2_vs_F5.csv)
- [S3 vs F5](S3_vs_F5.csv)
- [temporal episode variance](temporal_episode_variance.csv)

[Reproduction commands](README.md)
