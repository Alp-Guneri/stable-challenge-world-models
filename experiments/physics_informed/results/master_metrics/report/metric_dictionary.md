# Master metrics dictionary

## Protocol and keys

The ONNX SHA-256 identifies the local artifact. The manifest separates local byte verification from evidence linking the score label to an upload. Official submission IDs are unnecessary.

Inference uses the fixed 167-episode screening split (668 windows) and 166-episode confirmation split (664 windows), four windows per episode, three RGB observations at t−10, t−5 and t, and five blocks of five actions. Development fit and validation episodes are disjoint from both evaluated splits. Ref Long was trained on every public episode, including all evaluation episodes. Development probe episodes overlap world-model training. The confirmation episodes have been inspected in earlier work.

Detailed rows are keyed by model, split, environment, horizon, category, metric, representation, probe fit and probe type. The wide CSV columns join these dimensions with double underscores. Horizon 0 or “mean” is the equal-weight average of the five horizon estimates, except for trajectory metrics, late retrieval, and slopes. Physical RMSEs are computed per horizon before averaging. Blank fields indicate missing or undefined values. Accuracy and variance fractions use 0–1 units. Uncertainty uses 400 within-environment episode bootstrap draws with fixed seed, fixed candidates and fixed window order. Intervals are provided for horizon-specific Top-1 retrieval, raw MSE and vector physical RMSE and are conditional on the model and evaluation protocol.

## Representation

Compute separately on matching encoded targets and forecasts at each horizon. C is centered sample covariance with denominator N−1. Eigenvalues are clipped at zero for roundoff. pᵢ is eigenvalue i divided by the sum of eigenvalues.

| Metric | Formula and units | Direction |
| --- | --- | --- |
| mean_latent_norm, std_latent_norm | Mean and sample standard deviation of L2 latent norm, in latent units | Diagnostic |
| mean_feature_variance | Mean diagonal of C, squared latent units | Diagnostic |
| min_feature_sd | Smallest diagonal SD, latent units | Diagnostic |
| collapsed_feature_fraction | Fraction of diagonal SDs below 0.01 | Lower |
| effective_rank | exp(−Σ pᵢ ln pᵢ) | Diagnostic |
| normalized_effective_rank | Effective rank divided by latent dimension | Diagnostic |
| participation_ratio | (Σ eigenvalues)² / Σ eigenvalues² | Diagnostic |
| normalized_participation_ratio | Participation ratio divided by latent dimension | Diagnostic |
| leading_variance_fraction, top10_variance_fraction | Leading or first ten pᵢ summed | Diagnostic |
| offdiag_covariance_rms | RMS upper off-diagonal covariance, squared latent units | Diagnostic |
| offdiag_correlation_rms | RMS upper off-diagonal covariance divided by SD products. Zero-variance terms contribute zero and collapse is counted separately | Diagnostic |
| temporal_feature_variance | Mean variance over flattened states after subtracting each window’s own five-horizon mean | Diagnostic |
| temporal_variance_ratio | Temporal feature variance divided by total variance of the same flattened states | Diagnostic |
| temporal_effective_rank | Effective rank of covariance after temporal centering | Diagnostic |
| within_trajectory_cosine | Mean cosine of the ten unordered horizon pairs within each window | Diagnostic |
| cross_trajectory_cosine | Mean cosine across fixed sampled pairs from different episodes | Diagnostic |
| alignment | Mean squared L2 distance between forecast and matching target, summed across features | Lower |
| uniformity | ln(mean exp(−2‖u−v‖²)) for normalized states and the fixed sampled pairs | Lower means more spread |
| latent_position_distance_spearman, latent_velocity_distance_spearman | Spearman between Euclidean unit-latent distance and physical position or instantaneous velocity distance | Higher |

Pair metrics use up to 4,096 unordered pairs without replacement from different episodes. Window indices are fixed across models, representations and horizons within a given split and environment. Within-trajectory cosine uses all within-window pairs. Physical distances across environments in the pooled rows use common image coordinates and may reflect environment separation.

## Physical information

Position is the observed sprite centroid in pixels. Instantaneous velocity is the centroid difference over one environment step, in pixels per step. Displacement is cumulative position change from the initial observation. Motion is five-step position change from the previous horizon boundary, in pixels.

Encoded-fit position and velocity use the established per-environment Readouts procedure on current latents from all fixed development fit and validation windows. The procedure standardizes on fitting data, selects ridge regularization on validation, and fits the residual MLP with validation-selected stopping per target pair. Predicted-fit uses the first fixed window per development episode and trains one shared readout across five prediction horizons. Both families use the encoded-fit initial position as the displacement origin. Teacher forcing is a separate native diagnostic, with no learned change to world-model weights.

| Metric | Formula and units | Direction |
| --- | --- | --- |
| position_rmse, velocity_rmse, displacement_rmse, motion_rmse | Square root of mean squared Euclidean error in the target units above | Lower |
| position_r2, velocity_r2, displacement_r2, motion_r2 | Mean of per-axis 1−SSE/SST. Undefined if a component has zero variance | Higher |
| speed_rmse | RMSE of scalar speed in pixels per step | Lower |
| motion_direction_cosine | Mean cosine of decoded and actual five-step movement. Stationary targets are excluded. Zero predicted motion contributes zero | Higher |
| environment_accuracy | Accuracy of argmax of the two environment scores. Ridge and MLP regress to one-hot labels, with one fit window per episode, or all five rollouts of that window for predicted-fit | Higher |
| static_geometry_rmse | Linear ridge with alpha 1 predicts 8×8×3 background pooled from the temporal median of every fourth observed episode frame. RGB values are in [0,1]. Encoded-fit uses the first windows; predicted-fit uses five rollouts of those windows | Lower |

The geometry target can retain stationary sprites and blur thin walls. The two scene templates can account for much of the signal. The historical image-difference motion readout is reported separately from centroid-based five-step motion.

## Predictive and action metrics

| Metric | Formula and units | Direction |
| --- | --- | --- |
| raw_prediction_mse | Mean squared error across windows and features, squared latent units | Lower |
| historical_rolled_target_nmse | Raw MSE divided by MSE against encoded targets rolled by one row within the reported group, matching the previous evaluator | Lower |
| target_variance_nmse | Raw MSE divided by mean centered target variance with denominator N | Lower |
| prediction_cosine | Mean cosine to matching encoded target | Higher |
| action_ranking_top1, action_ranking_mrr | Correct-action cosine rank against seven fixed same-environment cross-episode action sequences. Ties count against the recorded sequence. MRR is mean reciprocal rank | Higher |
| shuffled_action_retrieval | Mean pooled Top-1 under the seven cross-episode replacement action sequences | Diagnostic |
| reordered_action_retrieval | Pooled Top-1 after applying fixed action order 2,0,4,1,3 inside each block | Diagnostic |
| action_sensitivity_gap | Correct-action Top-1 minus mean shuffled-action Top-1 | Higher indicates more separation |
| latent_update_magnitude_ratio | Mean adjacent-horizon forecast update norm divided by mean encoded update norm. First interval starts at the initial encoded state | Closer to 1 |
| latent_update_cosine | Mean cosine between forecast and encoded adjacent-horizon update vectors | Higher |
| historical_motion_r2 | Historical image-difference motion ridge R². Fits one episode window per horizon and omits invalid labels | Higher |
| teacher_forced_mse, teacher_forced_target_variance_nmse | Error from a single transition given the true incoming encoded latent or spatial state. Prefix networks retain original start and causal prefix. The native free rollout and first transition must match the ONNX elementwise with relative tolerance 0.004 and absolute tolerance 0.001, and the first teacher-forced prediction must also match the first ONNX forecast | Lower |
| *_growth_per_step | OLS slope over the five horizon-specific estimates versus horizon in steps. Applies to both NMSE definitions and decoded position, velocity and displacement RMSE | Lower |

## Retrieval

| Metric | Formula | Direction |
| --- | --- | --- |
| cross_episode_top1, cross_episode_top5, cross_episode_top10 | Fraction of targets at cosine rank ≤ 1, 5 or 10. Pool contains the matching target and targets from all other episodes. Environment grouping restricts queries only | Higher |
| within_environment_top1, within_environment_top5, within_environment_top10 | Same, with targets restricted to the query environment | Higher |
| cross_episode_mrr, within_environment_mrr | Mean reciprocal rank in the named pool | Higher |
| cross_episode_positive_margin, within_environment_positive_margin | Matching target cosine minus highest valid negative cosine, averaged over queries. Ties use original target order for rank | Higher |
| cross_episode_candidate_count, within_environment_candidate_count | Number of targets including the positive. Within-environment count for pooled queries is query weighted | Diagnostic |
| late_cross_episode_top1, late_within_environment_top1 | Mean of Top-1 at +20 and +25 | Higher |

The original pool has 665 candidates on screening and 661 on confirmation. CPU latency is the median of eight warmed batch-64 ONNX calls, up to four CPU threads, excluding preprocessing. The manifest identifies the host because hardware and co-tenancy can differ. Float initializer elements include exported duplicate constants when present. Unique training parameter counts are separate.

The archive audit uses an absolute tolerance of 0.00003 for retrieval and action rates and 0.025 in native units for the other compared metrics. When the archive retained per-query retrieval hits and matching episode, scene and wall-mask arrays, the audit reports changed hit counts by horizon and recomputed cosine margins for those queries. These diagnostics are separate from the archive scores.
