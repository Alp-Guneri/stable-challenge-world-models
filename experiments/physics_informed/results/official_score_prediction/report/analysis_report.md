# Official score prediction

ols:identity:enc_temporal_ratio is the provisional estimator, with family-balanced LOFO RMSE 0.0496, pooled LOFO RMSE 0.0472, and worst-family RMSE 0.0706. The fold mean and old retrieval formula reached 0.1661 and 0.1975 respectively on the same family-balanced metric.

## Dataset audit

Twenty-two held-out models contribute one score each, with 8 conventional vector, 8 structured vector, and 6 persistent spatial CNN models. Reference Long appears only in the 23-model sensitivity dataset because it trained on both local evaluation splits. Hashes were checked against the exact locally identified exports. Official score labels come from the supplied records. All primary features equally average screening and confirmation. Archived sensitivity substitutes only matching screening metrics and keeps newly computed columns for unavailable archived measures.

## Methods and limitations

For LOMO, inner folds leave one model out. For LOFO, inner folds alternate the two training families, so each inner fit sees one family. For LOLO, inner folds leave one of the remaining lineages out. Every fit estimates median imputation, constant filtering, and scaling on its own training slice. Fixed specifications retain their predeclared terms. The broad selector searches only pooled horizon summaries, keeps at most one feature per category, filters redundancy at absolute Spearman 0.85 and repeats selection inside every inner fold. Ridge uses SSE + alpha times squared coefficient norm. Lasso and elastic net use the scikit-learn objectives after standardization. Isotonic orientation and clipping endpoints come from the training slice. OOS R² compares with the corresponding fold mean, and ties get half credit in the pairwise metric.

Metric associations are exploratory. The focal list was already informed by this dataset. Neither nested validation nor the predeclared broad search makes this a prospective test. Comparing estimator classes on the same outer predictions creates selection optimism.

## Research questions

### 1. Best individual metric

The largest full-dataset absolute Spearman association was pooled__h25__latent_velocity_distance_spearman__predicted (+0.909). Among the predeclared linear single metrics, ols:identity:enc_temporal_ratio had the lowest family-balanced LOFO RMSE (0.0496). The broad correlation winner was found after searching the entire dataset.

### 2. Within-family relationships

Prediction-trained speed RMSE has Spearman -0.98, -0.57 and -1.00 in conventional, structured and spatial models, respectively; velocity RMSE has -0.81, -0.64 and -0.94. Teacher-forced NMSE is negative within all three families but pooled Spearman is +0.37. Speed gives 88.1% family-balanced within-family ordering versus 56.0% for the provisional numerical estimator, but its numerical RMSE is worse (0.0858). Family means provide only three points and within-family samples range from six to eight.

### 3. Multiple metrics

The best fixed two-term and three-term family-balanced errors were 0.0634 and 0.1121, against 0.0496 for the best fixed single. The best adaptive procedure reached 0.1079.

### 4. Restricted nonlinear models

The best restricted nonlinear specification, ols:quadratic:pred_temporal_ratio, reached 0.0637 family-balanced LOFO RMSE. Its change against the raw linear fit on the same term was mean +0.0111, screen +0.0659, confirm -0.0015. Repeated splits are robustness checks on the same 22 official scores. These results cannot establish a prospective nonlinear advantage.

### 5. Unseen architecture families

The lowest observed family-balanced LOFO error was 0.0496 for ols:identity:enc_temporal_ratio. The best predeclared affine specification was ols:identity:enc_temporal_ratio at 0.0496. The provisional decision applies the predeclared simplicity margin among affine specifications and compares with the mean baseline.

### 6. Unseen lineages

The best observed pooled LOLO RMSE was 0.0669 for ols:identity:enc_temporal_ratio. Among fixed affine specifications, ols:identity:enc_temporal_ratio reached 0.0669. Under equal family weighting, ols:identity:displacement_rmse led at 0.0661. LOLO can retain other lineages from the same architecture family.

### 7. Resolution at small score gaps

For the provisional estimator, within-family LOFO ranking was around 0.02, 33% on 9 pairs, around 0.05, 80% on 10 pairs, around 0.10, 78% on 9 pairs. The near band is ±25% of the named score gap. The CSV also gives at-least thresholds. Within-family rankings avoid rewarding simple family separation. Pairs reuse the same models, and some bins have few or zero pairs. These observed fractions do not establish the ability to distinguish future models.

### 8. Why retrieval failed

Pooled retrieval ranks conventional vector models well in this sample (ρ +0.90), with different relationships in structured (ρ -0.55) and spatial CNN models (ρ -0.09). The old formula compresses official predictions when families occupy similar retrieval ranges. Its signed family biases appear in the family table.

### 9. Provisional estimator

The frozen provisional equation is S = 3.546888078 -3.487421932 × enc_temporal_ratio. Input ranges, preprocessing and exact coefficients are in candidate_estimators.json. The median, 80th and 90th percentiles of absolute LOFO errors were 0.0366, 0.0518 and 0.0670.  The input is the ratio of mean feature variance after subtracting each window's five-horizon encoded-target mean to mean feature variance before temporal centering. Pooled ratios from screening and confirmation are averaged. The full-fit input range is 0.6921–0.7789. In LOFO, 50% of the held-out models fall outside their fold's training range. Applying the frozen equation separately to the two splits changes estimates by a median 0.0426 and maximum 0.0686. This is local split sensitivity. The held-out residuals and delete-one refits capture different sources of error. They do not provide a calibrated interval for unseen architectures.

### 10. Prospective evidence

For prospective testing, aim for roughly 15–20 new official artifacts across at least three new families, with several models per family and overlapping official-score ranges. This is a design target, not a power guarantee. Freeze the equation and evaluation protocol first. Compare with the fold-mean and old retrieval controls, inspect each family's errors and report within-family accuracy for the intended score gaps.

## Held-out predictions and redundancy

![Actual versus leave-one-family-out predictions](actual_vs_oof.png)

*Actual versus leave-one-family-out predictions*

![Prediction residuals by model and family](residuals_by_model.png)

*Prediction residuals by model and family*

![Exploratory rank correlation clusters](metric_clusters.png)

*Exploratory rank correlation clusters*

## Predeclared metric keys

| Alias | Definition key | Readout / target |
| --- | --- | --- |
| pred_temporal_ratio | pooled__mean__temporal_variance_ratio__predicted | Predicted temporal variance ratio |
| enc_temporal_ratio | pooled__mean__temporal_variance_ratio__encoded | Encoded temporal variance ratio |
| pred_temporal_rank | pooled__mean__temporal_effective_rank__predicted | Predicted temporal effective rank |
| speed_rmse | pooled__mean__speed_rmse__predicted__predicted_fit__mlp | Prediction-trained MLP speed RMSE |
| velocity_rmse | pooled__mean__velocity_rmse__predicted__predicted_fit__mlp | Prediction-trained MLP velocity RMSE |
| teacher_nmse | pooled__mean__teacher_forced_target_variance_nmse | Teacher-forced target-variance NMSE |
| autoregressive_nmse | pooled__mean__target_variance_nmse | Autoregressive target-variance NMSE |
| historical_nmse | pooled__mean__historical_rolled_target_nmse | Historical rolled-target NMSE |
| displacement_rmse | pooled__mean__displacement_rmse__predicted__encoded_fit__mlp | Encoded-trained MLP forecast displacement RMSE |
| retrieval | pooled__mean__cross_episode_top1 | Pooled retrieval Top-1 |

## Strongest exploratory correlations

| feature | pearson | spearman | kendall | within_family_rank_correlation | between_family_mean_spearman | delete_one_spearman_min | delete_one_spearman_max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| pooled__h25__latent_velocity_distance_spearman__predicted | 0.9299 | 0.9085 | 0.7749 | 0.7576 | 1.0 | 0.8948 | 0.9299 |
| red_wall__mean__within_trajectory_cosine__predicted | 0.9263 | 0.8995 | 0.7056 | 0.342 | 1.0 | 0.8883 | 0.9182 |
| red_wall__mean__within_trajectory_cosine__encoded | 0.914 | 0.8984 | 0.7143 | 0.4147 | 1.0 | 0.8831 | 0.9169 |
| red_wall__h15__uniformity__encoded | 0.9089 | 0.8837 | 0.7316 | 0.2537 | 1.0 | 0.8662 | 0.9195 |
| pooled__mean__temporal_variance_ratio__predicted | -0.9205 | -0.8792 | -0.671 | -0.2329 | -1.0 | -0.8987 | -0.861 |
| red_wall__h20__uniformity__encoded | 0.9062 | 0.8792 | 0.7229 | 0.3541 | 1.0 | 0.861 | 0.9273 |
| pooled__mean__temporal_variance_ratio__encoded | -0.9174 | -0.8769 | -0.671 | -0.2052 | -1.0 | -0.8909 | -0.8623 |
| red_wall__mean__temporal_variance_ratio__encoded | -0.9148 | -0.8769 | -0.6623 | -0.2312 | -1.0 | -0.8961 | -0.8623 |
| red_wall__mean__temporal_variance_ratio__predicted | -0.9215 | -0.8769 | -0.671 | -0.2242 | -1.0 | -0.8961 | -0.8584 |
| red_wall__h25__cross_episode_positive_margin | -0.9161 | -0.8746 | -0.6883 | -0.226 | -1.0 | -0.8935 | -0.8623 |
| red_wall__h25__within_environment_positive_margin | -0.9147 | -0.8746 | -0.6883 | -0.226 | -1.0 | -0.8935 | -0.8623 |
| red_wall__mean__uniformity__encoded | 0.9032 | 0.8713 | 0.697 | 0.2329 | 1.0 | 0.8519 | 0.9052 |

## Focal correlations and family separation

| measure | pearson | spearman | kendall | screen_spearman | confirm_spearman | between_family_mean_spearman | within_family_rank_correlation | within_conventional_vector_spearman | within_structured_vector_spearman | within_persistent_spatial_cnn_spearman |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Predicted temporal variance ratio | -0.9205 | -0.8792 | -0.671 | -0.8848 | -0.8701 | -1.0 | -0.2329 | 0.0 | -0.8333 | 0.2571 |
| Encoded temporal variance ratio | -0.9174 | -0.8769 | -0.671 | -0.8667 | -0.8871 | -1.0 | -0.2052 | 0.0 | -0.7143 | 0.2 |
| Predicted temporal effective rank | -0.8415 | -0.7933 | -0.5844 | -0.7899 | -0.8058 | -0.5 | -0.4632 | -0.6905 | -0.6905 | 0.1429 |
| Prediction-trained MLP speed RMSE | -0.892 | -0.8001 | -0.6883 | -0.7651 | -0.8024 | -0.5 | -0.8355 | -0.9762 | -0.5714 | -1.0 |
| Prediction-trained MLP velocity RMSE | -0.8813 | -0.7866 | -0.6623 | -0.7708 | -0.7651 | -0.5 | -0.7853 | -0.8095 | -0.6429 | -0.9429 |
| Teacher-forced target-variance NMSE | 0.5228 | 0.3698 | 0.1602 | 0.3631 | 0.3698 | 0.5 | -0.8216 | -0.9048 | -0.9048 | -0.6 |
| Autoregressive target-variance NMSE | 0.4528 | 0.5246 | 0.3247 | 0.5697 | 0.4783 | 1.0 | -0.7645 | -0.8095 | -0.7143 | -0.7714 |
| Historical rolled-target NMSE | 0.5732 | 0.5776 | 0.368 | 0.5923 | 0.5833 | 1.0 | -0.6312 | -0.6905 | -0.5952 | -0.6 |
| Encoded-trained MLP forecast displacement RMSE | -0.8718 | -0.6725 | -0.5325 | -0.6612 | -0.6635 | -1.0 | -0.4476 | -0.5476 | 0.0238 | -0.9429 |
| Pooled retrieval Top-1 | -0.5165 | -0.6217 | -0.4199 | -0.5479 | -0.6226 | -1.0 | 0.1065 | 0.9048 | -0.5476 | -0.0857 |

## Within-family rankings

| family | best_focal_measure | focal_ρ | highest_exploratory_abs_ρ_feature | exploratory_ρ |
| --- | --- | --- | --- | --- |
| conventional_vector | Prediction-trained MLP speed RMSE | -0.9762 | pooled__h20__offdiag_covariance_rms__predicted | 0.9762 |
| structured_vector | Teacher-forced target-variance NMSE | -0.9048 | red_wall__h05__latent_update_cosine | 0.9762 |
| persistent_spatial_cnn | Prediction-trained MLP speed RMSE | -1.0 | pooled__h05__speed_rmse__predicted__encoded_fit__ridge | -1.0 |

## Architecture family means and frozen retrieval bias

| family | models | mean_official | mean_retrieval | signed_error |
| --- | --- | --- | --- | --- |
| conventional_vector | 8 | 1.1023 | 0.8317 | 0.009 |
| persistent_spatial_cnn | 6 | 0.8447 | 0.8615 | 0.3076 |
| structured_vector | 8 | 1.027 | 0.8554 | 0.117 |

## Predictor comparison

| estimator | rmse | family_balanced_rmse | worst_family_rmse | mae | family_balanced_ranking_accuracy |
| --- | --- | --- | --- | --- | --- |
| ols:identity:enc_temporal_ratio | 0.0472 | 0.0496 | 0.0706 | 0.0392 | 0.5603 |
| ols:identity:pred_temporal_ratio | 0.0499 | 0.0526 | 0.0763 | 0.0413 | 0.5738 |
| ols:identity:pred_temporal_ratio+teacher_nmse | 0.0629 | 0.0634 | 0.0791 | 0.0525 | 0.5381 |
| ols:quadratic:pred_temporal_ratio | 0.0595 | 0.0637 | 0.0982 | 0.0431 | 0.596 |
| ols:identity:pred_temporal_ratio+autoregressive_nmse | 0.0818 | 0.081 | 0.1161 | 0.0578 | 0.5381 |
| isotonic:identity:pred_temporal_ratio | 0.0776 | 0.0843 | 0.138 | 0.0536 | 0.6607 |
| ols:identity:speed_rmse | 0.0877 | 0.0858 | 0.1035 | 0.0754 | 0.881 |
| ols:log:speed_rmse | 0.0903 | 0.0887 | 0.1051 | 0.0778 | 0.881 |
| isotonic:identity:enc_temporal_ratio | 0.0853 | 0.0923 | 0.1489 | 0.0604 | 0.5833 |
| ols:identity:velocity_rmse | 0.0953 | 0.0942 | 0.109 | 0.0827 | 0.8468 |
| ols:log:velocity_rmse | 0.0982 | 0.0974 | 0.1109 | 0.0857 | 0.8468 |
| ols:identity:pred_temporal_rank | 0.1025 | 0.1037 | 0.1162 | 0.09 | 0.6437 |
| ols:identity:speed_rmse+autoregressive_nmse | 0.108 | 0.1057 | 0.1398 | 0.0941 | 0.881 |
| nested_focal_all | 0.1103 | 0.1079 | 0.1373 | 0.0953 | 0.681 |
| nested_focal_linear | 0.1103 | 0.1079 | 0.1373 | 0.0953 | 0.681 |
| ols:identity:enc_temporal_ratio+velocity_rmse | 0.1106 | 0.1079 | 0.1492 | 0.0954 | 0.6794 |
| ols:identity:pred_temporal_ratio+velocity_rmse | 0.111 | 0.1084 | 0.1395 | 0.0983 | 0.6452 |
| isotonic:identity:velocity_rmse | 0.1065 | 0.1095 | 0.138 | 0.091 | 0.7262 |
| ols:identity:enc_temporal_ratio+speed_rmse+autoregressive_nmse | 0.1151 | 0.1121 | 0.1416 | 0.1029 | 0.7373 |
| ols:quadratic:enc_temporal_ratio | 0.1043 | 0.1133 | 0.1855 | 0.0748 | 0.5825 |
| isotonic:identity:pred_temporal_rank | 0.1126 | 0.1164 | 0.1519 | 0.1007 | 0.6607 |
| ols:identity:pred_temporal_ratio+velocity_rmse+teacher_nmse | 0.1192 | 0.1185 | 0.137 | 0.1009 | 0.6381 |
| ols:quadratic:pred_temporal_rank | 0.1185 | 0.1221 | 0.1564 | 0.107 | 0.6659 |
| ols:quadratic:retrieval | 0.1426 | 0.1451 | 0.1703 | 0.1215 | 0.7135 |
| isotonic:identity:retrieval | 0.1463 | 0.1504 | 0.1905 | 0.1214 | 0.5647 |
| nested_broad_elastic_1 | 0.1432 | 0.1524 | 0.2305 | 0.1206 | 0.4905 |
| ols:quadratic:autoregressive_nmse | 0.1444 | 0.1529 | 0.2259 | 0.1184 | 0.2452 |
| nested_broad_lasso_1 | 0.1469 | 0.1554 | 0.2293 | 0.1256 | 0.5238 |
| nested_broad_elastic_2 | 0.147 | 0.1568 | 0.2397 | 0.1224 | 0.4429 |
| nested_broad_ridge_1 | 0.1481 | 0.1569 | 0.2322 | 0.1264 | 0.4905 |
| nested_broad_elastic_3 | 0.1479 | 0.1577 | 0.2409 | 0.1235 | 0.4667 |
| ols:identity:retrieval | 0.152 | 0.1578 | 0.2112 | 0.1154 | 0.4516 |
| nested_broad_ridge_2 | 0.1527 | 0.1632 | 0.2513 | 0.1266 | 0.477 |
| nested_broad_lasso_2 | 0.1529 | 0.1635 | 0.2516 | 0.1268 | 0.4651 |
| broad_ols_2 | 0.1532 | 0.1638 | 0.2521 | 0.127 | 0.4651 |
| mean | 0.1591 | 0.1661 | 0.2293 | 0.1313 | 0.5 |
| broad_ols_1 | 0.1577 | 0.1673 | 0.25 | 0.1342 | 0.4905 |
| ols:log:historical_nmse | 0.1649 | 0.174 | 0.2533 | 0.1343 | 0.423 |
| nested_broad_lasso_3 | 0.1713 | 0.1842 | 0.2902 | 0.1393 | 0.4992 |
| ols:identity:historical_nmse | 0.1772 | 0.1844 | 0.2503 | 0.1424 | 0.423 |
| nested_broad_ridge_3 | 0.1718 | 0.1847 | 0.2915 | 0.1392 | 0.5095 |
| ols:log:displacement_rmse | 0.1723 | 0.1854 | 0.2932 | 0.141 | 0.427 |
| broad_ols_3 | 0.1726 | 0.1855 | 0.2924 | 0.1403 | 0.5111 |
| ols:log:autoregressive_nmse | 0.1787 | 0.1872 | 0.2627 | 0.1468 | 0.4095 |
| isotonic:identity:teacher_nmse | 0.1815 | 0.1945 | 0.3027 | 0.1501 | 0.369 |
| ols:identity:displacement_rmse | 0.1816 | 0.1962 | 0.3149 | 0.1445 | 0.427 |
| frozen_retrieval | 0.1833 | 0.1975 | 0.314 | 0.1356 | 0.5484 |
| ols:identity:autoregressive_nmse | 0.1917 | 0.1978 | 0.2559 | 0.1549 | 0.4095 |
| isotonic:identity:autoregressive_nmse | 0.1857 | 0.198 | 0.3021 | 0.1489 | 0.4722 |
| ols:quadratic:teacher_nmse | 0.2036 | 0.2165 | 0.3262 | 0.1591 | 0.4944 |
| ols:identity:velocity_rmse+teacher_nmse | 0.2085 | 0.2238 | 0.3508 | 0.167 | 0.7817 |
| ols:identity:teacher_nmse | 0.2173 | 0.2288 | 0.3299 | 0.1833 | 0.3159 |
| ols:log:teacher_nmse | 0.2272 | 0.2438 | 0.3814 | 0.1852 | 0.3159 |
| ols:quadratic:velocity_rmse | 0.4979 | 0.5487 | 0.9409 | 0.3099 | 0.8468 |

## Shortlist across validation protocols

| estimator | protocol | rmse | family_balanced_rmse | worst_family_rmse | mae | oos_r2 | pairwise_accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| frozen_retrieval | lofo | 0.1833 | 0.1975 | 0.314 | 0.1356 | -0.3264 | 0.29 |
| mean | lofo | 0.1591 | 0.1661 | 0.2293 | 0.1313 | 0.0 | 0.2186 |
| nested_focal_all | lofo | 0.1103 | 0.1079 | 0.1373 | 0.0953 | 0.5194 | 0.7922 |
| ols:identity:enc_temporal_ratio | lofo | 0.0472 | 0.0496 | 0.0706 | 0.0392 | 0.9121 | 0.8398 |
| ols:identity:enc_temporal_ratio+speed_rmse+autoregressive_nmse | lofo | 0.1151 | 0.1121 | 0.1416 | 0.1029 | 0.4767 | 0.7403 |
| ols:identity:pred_temporal_ratio+teacher_nmse | lofo | 0.0629 | 0.0634 | 0.0791 | 0.0525 | 0.844 | 0.8442 |
| ols:identity:retrieval | lofo | 0.152 | 0.1578 | 0.2112 | 0.1154 | 0.0875 | 0.5541 |
| ols:identity:speed_rmse | lofo | 0.0877 | 0.0858 | 0.1035 | 0.0754 | 0.6961 | 0.7706 |
| ols:quadratic:pred_temporal_ratio | lofo | 0.0595 | 0.0637 | 0.0982 | 0.0431 | 0.8601 | 0.8398 |
| frozen_retrieval | lolo | 0.1833 | 0.1975 | 0.314 | 0.1356 | -0.891 | 0.29 |
| mean | lolo | 0.1333 | 0.14 | 0.1995 | 0.1077 | 0.0 | 0.1494 |
| nested_focal_all | lolo | 0.0951 | 0.0979 | 0.1241 | 0.0868 | 0.4905 | 0.7056 |
| ols:identity:enc_temporal_ratio | lolo | 0.0669 | 0.0719 | 0.1131 | 0.0533 | 0.7482 | 0.8225 |
| ols:identity:enc_temporal_ratio+speed_rmse+autoregressive_nmse | lolo | 0.0937 | 0.0964 | 0.1219 | 0.0767 | 0.5055 | 0.7532 |
| ols:identity:pred_temporal_ratio+teacher_nmse | lolo | 0.0718 | 0.0776 | 0.1243 | 0.0568 | 0.7095 | 0.8312 |
| ols:identity:retrieval | lolo | 0.1384 | 0.1407 | 0.164 | 0.107 | -0.0778 | 0.5887 |
| ols:identity:speed_rmse | lolo | 0.0724 | 0.0717 | 0.0864 | 0.0633 | 0.705 | 0.8052 |
| ols:quadratic:pred_temporal_ratio | lolo | 0.0725 | 0.0783 | 0.1254 | 0.0577 | 0.7039 | 0.8182 |
| frozen_retrieval | lomo | 0.1833 | 0.1975 | 0.314 | 0.1356 | -1.225 | 0.29 |
| mean | lomo | 0.1229 | 0.1287 | 0.1809 | 0.1006 | 0.0 | 0.0 |
| nested_focal_all | lomo | 0.0464 | 0.0461 | 0.0572 | 0.0362 | 0.8575 | 0.7576 |
| ols:identity:enc_temporal_ratio | lomo | 0.0525 | 0.0555 | 0.0811 | 0.0431 | 0.8171 | 0.8225 |
| ols:identity:enc_temporal_ratio+speed_rmse+autoregressive_nmse | lomo | 0.0636 | 0.0642 | 0.0791 | 0.049 | 0.7323 | 0.8009 |
| ols:identity:pred_temporal_ratio+teacher_nmse | lomo | 0.0526 | 0.0556 | 0.0814 | 0.0443 | 0.8166 | 0.8139 |
| ols:identity:retrieval | lomo | 0.1264 | 0.1278 | 0.1529 | 0.0936 | -0.0582 | 0.6623 |
| ols:identity:speed_rmse | lomo | 0.0585 | 0.0573 | 0.0696 | 0.0509 | 0.7737 | 0.8355 |
| ols:quadratic:pred_temporal_ratio | lomo | 0.0524 | 0.0553 | 0.0807 | 0.044 | 0.8183 | 0.8095 |

## Per-family held-out performance

| estimator | conventional_vector_rmse | conventional_vector_ranking_accuracy | structured_vector_rmse | structured_vector_ranking_accuracy | persistent_spatial_cnn_rmse | persistent_spatial_cnn_ranking_accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| ols:identity:enc_temporal_ratio | 0.032 | 0.4643 | 0.0369 | 0.75 | 0.0706 | 0.4667 |
| ols:identity:pred_temporal_ratio+teacher_nmse | 0.0326 | 0.4643 | 0.0791 | 0.75 | 0.0688 | 0.4 |
| ols:quadratic:pred_temporal_ratio | 0.031 | 0.4643 | 0.0395 | 0.8571 | 0.0982 | 0.4667 |
| ols:identity:speed_rmse | 0.0877 | 0.9643 | 0.1035 | 0.6786 | 0.0606 | 1.0 |
| nested_focal_all | 0.1013 | 0.8571 | 0.1373 | 0.7857 | 0.0763 | 0.4 |
| ols:identity:enc_temporal_ratio+speed_rmse+autoregressive_nmse | 0.1121 | 0.9286 | 0.1416 | 0.75 | 0.0715 | 0.5333 |
| ols:identity:retrieval | 0.1407 | 0.1071 | 0.1015 | 0.7143 | 0.2112 | 0.5333 |
| mean | 0.1613 | 0.5 | 0.0648 | 0.5 | 0.2293 | 0.5 |
| frozen_retrieval | 0.036 | 0.8929 | 0.1309 | 0.2857 | 0.314 | 0.4667 |

## Split and checkpoint sensitivity

| dataset | estimator | family_balanced_rmse | worst_family_rmse | rmse |
| --- | --- | --- | --- | --- |
| confirm | frozen_retrieval | 0.197 | 0.3147 | 0.1825 |
| confirm | mean | 0.1661 | 0.2293 | 0.1591 |
| confirm | nested_focal_all | 0.1182 | 0.1489 | 0.115 |
| confirm | ols:identity:enc_temporal_ratio | 0.0509 | 0.073 | 0.0484 |
| confirm | ols:identity:enc_temporal_ratio+speed_rmse+autoregressive_nmse | 0.1094 | 0.1317 | 0.1123 |
| confirm | ols:identity:pred_temporal_ratio+teacher_nmse | 0.0636 | 0.0757 | 0.0623 |
| confirm | ols:identity:retrieval | 0.1431 | 0.2028 | 0.1364 |
| confirm | ols:identity:speed_rmse | 0.103 | 0.1115 | 0.103 |
| confirm | ols:quadratic:pred_temporal_ratio | 0.049 | 0.0685 | 0.0469 |
| mean | frozen_retrieval | 0.1975 | 0.314 | 0.1833 |
| mean | mean | 0.1661 | 0.2293 | 0.1591 |
| mean | nested_focal_all | 0.1079 | 0.1373 | 0.1103 |
| mean | ols:identity:enc_temporal_ratio | 0.0496 | 0.0706 | 0.0472 |
| mean | ols:identity:enc_temporal_ratio+speed_rmse+autoregressive_nmse | 0.1121 | 0.1416 | 0.1151 |
| mean | ols:identity:pred_temporal_ratio+teacher_nmse | 0.0634 | 0.0791 | 0.0629 |
| mean | ols:identity:retrieval | 0.1578 | 0.2112 | 0.152 |
| mean | ols:identity:speed_rmse | 0.0858 | 0.1035 | 0.0877 |
| mean | ols:quadratic:pred_temporal_ratio | 0.0637 | 0.0982 | 0.0595 |
| mean_with_ref_long | frozen_retrieval | 0.1977 | 0.314 | 0.1796 |
| mean_with_ref_long | mean | 0.1658 | 0.2308 | 0.1586 |
| mean_with_ref_long | nested_focal_all | 0.1123 | 0.138 | 0.1091 |
| mean_with_ref_long | ols:identity:enc_temporal_ratio | 0.0492 | 0.0707 | 0.0462 |
| mean_with_ref_long | ols:identity:enc_temporal_ratio+speed_rmse+autoregressive_nmse | 0.0967 | 0.1089 | 0.099 |
| mean_with_ref_long | ols:identity:pred_temporal_ratio+teacher_nmse | 0.0532 | 0.0687 | 0.0508 |
| mean_with_ref_long | ols:identity:retrieval | 0.1569 | 0.2155 | 0.1499 |
| mean_with_ref_long | ols:identity:speed_rmse | 0.0817 | 0.0968 | 0.0834 |
| mean_with_ref_long | ols:quadratic:pred_temporal_ratio | 0.0613 | 0.0946 | 0.0564 |
| screen | frozen_retrieval | 0.1982 | 0.3134 | 0.1842 |
| screen | mean | 0.1661 | 0.2293 | 0.1591 |
| screen | nested_focal_all | 0.1126 | 0.1476 | 0.1089 |
| screen | ols:identity:enc_temporal_ratio | 0.049 | 0.069 | 0.0468 |
| screen | ols:identity:enc_temporal_ratio+speed_rmse+autoregressive_nmse | 0.1012 | 0.1291 | 0.1033 |
| screen | ols:identity:pred_temporal_ratio+teacher_nmse | 0.0667 | 0.0853 | 0.0663 |
| screen | ols:identity:retrieval | 0.1554 | 0.2174 | 0.1484 |
| screen | ols:identity:speed_rmse | 0.0793 | 0.0943 | 0.0813 |
| screen | ols:quadratic:pred_temporal_ratio | 0.1211 | 0.202 | 0.1109 |
| screen_archived | frozen_retrieval | 0.1982 | 0.3134 | 0.1842 |
| screen_archived | mean | 0.1661 | 0.2293 | 0.1591 |
| screen_archived | nested_focal_all | 0.1126 | 0.1476 | 0.1089 |
| screen_archived | ols:identity:enc_temporal_ratio | 0.049 | 0.069 | 0.0468 |
| screen_archived | ols:identity:enc_temporal_ratio+speed_rmse+autoregressive_nmse | 0.1012 | 0.1291 | 0.1033 |
| screen_archived | ols:identity:pred_temporal_ratio+teacher_nmse | 0.0667 | 0.0853 | 0.0663 |
| screen_archived | ols:identity:retrieval | 0.1553 | 0.2173 | 0.1484 |
| screen_archived | ols:identity:speed_rmse | 0.0793 | 0.0943 | 0.0813 |
| screen_archived | ols:quadratic:pred_temporal_ratio | 0.1211 | 0.202 | 0.1109 |

## Original-unit equations

| Role | Estimator | Equation |
| --- | --- | --- |
| Provisional | ols:identity:enc_temporal_ratio | S = 3.546888078 -3.487421932 × enc_temporal_ratio |
| speed_ranking_diagnostic | ols:identity:speed_rmse | S = 3.439150037 -4.081487678 × speed_rmse |
| fixed_single | ols:identity:enc_temporal_ratio | S = 3.546888078 -3.487421932 × enc_temporal_ratio |
| fixed_pair | ols:identity:pred_temporal_ratio+teacher_nmse | S = 3.324347017 -3.196480524 × pred_temporal_ratio -0.6072813541 × teacher_nmse |
| fixed_triple | ols:identity:enc_temporal_ratio+speed_rmse+autoregressive_nmse | S = 3.678091449 -2.309940895 × enc_temporal_ratio -1.636430732 × speed_rmse -0.1545160154 × autoregressive_nmse |
| adaptive | nested_focal_all | S = 3.546888078 -3.487421932 × enc_temporal_ratio |
| restricted_nonlinear | ols:quadratic:pred_temporal_ratio | S = 9.347448323 -19.99115574 × pred_temporal_ratio +11.63338861 × pred_temporal_ratio² |

## Coefficient and selection stability

| estimator | feature | selection_frequency | positive | negative | zero | original_min | original_median | original_max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| frozen_retrieval | pooled__mean__cross_episode_top1 | 1.0 | 3 | 0 | 0 | 1.3776 | 1.3776 | 1.3776 |
| nested_focal_all | pooled__mean__teacher_forced_target_variance_nmse | 0.3333 | 0 | 1 | 0 | -4.0629 | -4.0629 | -4.0629 |
| nested_focal_all | pooled__mean__temporal_variance_ratio__predicted | 0.6667 | 1 | 1 | 0 | -3.4145 | -1.4918 | 0.4308 |
| nested_focal_all | pooled__mean__velocity_rmse__predicted__predicted_fit__mlp | 0.6667 | 0 | 2 | 0 | -5.0169 | -3.8553 | -2.6936 |
| ols:identity:enc_temporal_ratio | pooled__mean__temporal_variance_ratio__encoded | 1.0 | 0 | 3 | 0 | -3.5415 | -3.3953 | -3.3756 |
| ols:identity:enc_temporal_ratio+speed_rmse+autoregressive_nmse | pooled__mean__speed_rmse__predicted__predicted_fit__mlp | 1.0 | 0 | 3 | 0 | -5.437 | -4.3604 | -0.3669 |
| ols:identity:enc_temporal_ratio+speed_rmse+autoregressive_nmse | pooled__mean__target_variance_nmse | 1.0 | 1 | 2 | 0 | -3.5239 | -0.5781 | 0.3329 |
| ols:identity:enc_temporal_ratio+speed_rmse+autoregressive_nmse | pooled__mean__temporal_variance_ratio__encoded | 1.0 | 1 | 2 | 0 | -3.4147 | -1.2552 | 0.8313 |
| ols:identity:pred_temporal_ratio+teacher_nmse | pooled__mean__teacher_forced_target_variance_nmse | 1.0 | 0 | 3 | 0 | -3.7764 | -0.6193 | -0.232 |
| ols:identity:pred_temporal_ratio+teacher_nmse | pooled__mean__temporal_variance_ratio__predicted | 1.0 | 0 | 3 | 0 | -4.2632 | -3.1725 | -2.9501 |
| ols:identity:retrieval | pooled__mean__cross_episode_top1 | 1.0 | 0 | 3 | 0 | -7.4334 | -4.9402 | -1.0995 |
| ols:identity:speed_rmse | pooled__mean__speed_rmse__predicted__predicted_fit__mlp | 1.0 | 0 | 3 | 0 | -5.0235 | -3.3923 | -3.2352 |
| ols:quadratic:pred_temporal_ratio | pooled__mean__temporal_variance_ratio__predicted | 1.0 | 0 | 3 | 0 | -36.9161 | -33.8834 | -25.1738 |
| ols:quadratic:pred_temporal_ratio | pooled__mean__temporal_variance_ratio__predicted | 1.0 | 3 | 0 | 0 | 15.1392 | 21.1658 | 23.8104 |

## Largest delete-one refit shifts

| estimator | omitted_model | max_abs_change | mean_abs_change | omitted_prediction_change | refit_spec | refit_coefficients |
| --- | --- | --- | --- | --- | --- | --- |
| ols:identity:enc_temporal_ratio | Y2 | 0.0172 | 0.0067 | 0.016 | ols:identity:enc_temporal_ratio | [-3.2448947630504317] |
| ols:identity:enc_temporal_ratio | X1 | 0.0143 | 0.0055 | 0.0121 | ols:identity:enc_temporal_ratio | [-3.2960213911214935] |
| ols:identity:enc_temporal_ratio | Y7 | 0.014 | 0.0055 | -0.0133 | ols:identity:enc_temporal_ratio | [-3.68605811319946] |
| ols:identity:enc_temporal_ratio | Z1 | 0.0118 | 0.0046 | -0.0116 | ols:identity:enc_temporal_ratio | [-3.657046307120297] |

## Score gap ranking accuracy

| protocol | estimator | scope | gap | band | pairs | accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| lofo | frozen_retrieval | all_pairs | 0.02 | near | 14 | 0.6429 |
| lofo | frozen_retrieval | all_pairs | 0.05 | near | 19 | 0.4211 |
| lofo | frozen_retrieval | all_pairs | 0.1 | near | 42 | 0.119 |
| lofo | frozen_retrieval | within_family | 0.02 | near | 9 | 0.6667 |
| lofo | frozen_retrieval | within_family | 0.05 | near | 10 | 0.7 |
| lofo | frozen_retrieval | within_family | 0.1 | near | 9 | 0.2222 |
| lofo | ols:identity:enc_temporal_ratio | all_pairs | 0.02 | near | 14 | 0.4286 |
| lofo | ols:identity:enc_temporal_ratio | all_pairs | 0.05 | near | 19 | 0.8947 |
| lofo | ols:identity:enc_temporal_ratio | all_pairs | 0.1 | near | 42 | 0.9524 |
| lofo | ols:identity:enc_temporal_ratio | within_family | 0.02 | near | 9 | 0.3333 |
| lofo | ols:identity:enc_temporal_ratio | within_family | 0.05 | near | 10 | 0.8 |
| lofo | ols:identity:enc_temporal_ratio | within_family | 0.1 | near | 9 | 0.7778 |
| lofo | ols:identity:speed_rmse | all_pairs | 0.02 | near | 14 | 0.7143 |
| lofo | ols:identity:speed_rmse | all_pairs | 0.05 | near | 19 | 0.6316 |
| lofo | ols:identity:speed_rmse | all_pairs | 0.1 | near | 42 | 0.5476 |
| lofo | ols:identity:speed_rmse | within_family | 0.02 | near | 9 | 0.7778 |
| lofo | ols:identity:speed_rmse | within_family | 0.05 | near | 10 | 0.9 |
| lofo | ols:identity:speed_rmse | within_family | 0.1 | near | 9 | 0.8889 |

## Worst held-out errors

| model | family | actual | prediction | residual | extrapolation |
| --- | --- | --- | --- | --- | --- |
| Y2 | persistent_spatial_cnn | 0.7509 | 0.8559 | 0.105 | True |
| X1 | persistent_spatial_cnn | 0.7785 | 0.8785 | 0.1 | True |
| Y7 | persistent_spatial_cnn | 0.9183 | 0.8506 | -0.0677 | True |
| Y5 | structured_vector | 0.9992 | 1.0598 | 0.0606 | False |
| Z1 | persistent_spatial_cnn | 0.8937 | 0.8417 | -0.052 | True |

## Lineage assignments

| family | lineage | model |
| --- | --- | --- |
| conventional_vector | reference_action_encoder | F5, G1 |
| conventional_vector | reference_environment_film | G5, G6, F3 |
| conventional_vector | reference_velocity | reference_nce8, F2 |
| conventional_vector | strong_cnn | strong |
| persistent_spatial_cnn | spatial_motion_supervision | Y7, Z2, Z1 |
| persistent_spatial_cnn | spatial_prediction_mse | X3, X1, Y2 |
| structured_vector | structured_position_loss | X8, T1, X4, Y5, Y8, X6 |
| structured_vector | structured_transition_siblings | T5, T4 |

## Analysis artifacts

- [metric_correlations.csv](metric_correlations.csv)
- [metric_redundancy.csv](metric_redundancy.csv)
- [metric_redundancy_matrix.npz](metric_redundancy_matrix.npz)
- [validation_results.csv](validation_results.csv)
- [out_of_fold_predictions.csv](out_of_fold_predictions.csv)
- [fold_feature_selections.csv](fold_feature_selections.csv)
- [coefficient_stability.csv](coefficient_stability.csv)
- [family_assignments.csv](family_assignments.csv)
- [lineage_assignments.csv](lineage_assignments.csv)
- [candidate_estimators.json](candidate_estimators.json)
- [ranking_by_score_gap.csv](ranking_by_score_gap.csv)
- [delete_one_influence.csv](delete_one_influence.csv)
- [archived_screen_replacements.csv](archived_screen_replacements.csv)
- [Master metric dictionary](../../master_metrics/report/metric_dictionary.md)
