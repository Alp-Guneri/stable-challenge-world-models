# Official score prediction

ols:identity:enc_temporal_ratio is the provisional estimator, with family-balanced LOFO RMSE 0.0496, pooled LOFO RMSE 0.0472, and worst-family RMSE 0.0706. The fold mean and old retrieval formula reached 0.1661 and 0.1975 respectively on the same family-balanced metric.

Twenty-two held-out models contribute one score each, with 8 conventional vector, 8 structured vector, and 6 persistent spatial CNN models. Reference Long appears only in the 23-model sensitivity dataset because it trained on both local evaluation splits. Hashes were checked against the exact locally identified exports. Official score labels come from the supplied records. All primary features equally average screening and confirmation. Archived sensitivity substitutes only matching screening metrics and keeps newly computed columns for unavailable archived measures.

Metric associations are exploratory. The focal list was already informed by this dataset. Neither nested validation nor the predeclared broad search makes this a prospective test. Comparing estimator classes on the same outer predictions creates selection optimism.

## 1. Best individual metric

The largest full-dataset absolute Spearman association was pooled__h25__latent_velocity_distance_spearman__predicted (+0.909). Among the predeclared linear single metrics, ols:identity:enc_temporal_ratio had the lowest family-balanced LOFO RMSE (0.0496). The broad correlation winner was found after searching the entire dataset.

## 2. Within-family relationships

Prediction-trained speed RMSE has Spearman -0.98, -0.57 and -1.00 in conventional, structured and spatial models, respectively; velocity RMSE has -0.81, -0.64 and -0.94. Teacher-forced NMSE is negative within all three families but pooled Spearman is +0.37. Speed gives 88.1% family-balanced within-family ordering versus 56.0% for the provisional numerical estimator, but its numerical RMSE is worse (0.0858). Family means provide only three points and within-family samples range from six to eight.

## 3. Multiple metrics

The best fixed two-term and three-term family-balanced errors were 0.0634 and 0.1121, against 0.0496 for the best fixed single. The best adaptive procedure reached 0.1079.

## 4. Restricted nonlinear models

The best restricted nonlinear specification, ols:quadratic:pred_temporal_ratio, reached 0.0637 family-balanced LOFO RMSE. Its change against the raw linear fit on the same term was mean +0.0111, screen +0.0659, confirm -0.0015. Repeated splits are robustness checks on the same 22 official scores. These results cannot establish a prospective nonlinear advantage.

## 5. Unseen architecture families

The lowest observed family-balanced LOFO error was 0.0496 for ols:identity:enc_temporal_ratio. The best predeclared affine specification was ols:identity:enc_temporal_ratio at 0.0496. The provisional decision applies the predeclared simplicity margin among affine specifications and compares with the mean baseline.

## 6. Unseen lineages

The best observed pooled LOLO RMSE was 0.0669 for ols:identity:enc_temporal_ratio. Among fixed affine specifications, ols:identity:enc_temporal_ratio reached 0.0669. Under equal family weighting, ols:identity:displacement_rmse led at 0.0661. LOLO can retain other lineages from the same architecture family.

## 7. Resolution at small score gaps

For the provisional estimator, within-family LOFO ranking was around 0.02, 33% on 9 pairs, around 0.05, 80% on 10 pairs, around 0.10, 78% on 9 pairs. The near band is ±25% of the named score gap. The CSV also gives at-least thresholds. Within-family rankings avoid rewarding simple family separation. Pairs reuse the same models, and some bins have few or zero pairs. These observed fractions do not establish the ability to distinguish future models.

## 8. Why retrieval failed

Pooled retrieval ranks conventional vector models well in this sample (ρ +0.90), with different relationships in structured (ρ -0.55) and spatial CNN models (ρ -0.09). The old formula compresses official predictions when families occupy similar retrieval ranges. Its signed family biases appear in the family table.

## 9. Provisional estimator

The frozen provisional equation is S = 3.546888078 -3.487421932 × enc_temporal_ratio. Input ranges, preprocessing and exact coefficients are in candidate_estimators.json. The median, 80th and 90th percentiles of absolute LOFO errors were 0.0366, 0.0518 and 0.0670.  The input is the ratio of mean feature variance after subtracting each window's five-horizon encoded-target mean to mean feature variance before temporal centering. Pooled ratios from screening and confirmation are averaged. The full-fit input range is 0.6921–0.7789. In LOFO, 50% of the held-out models fall outside their fold's training range. Applying the frozen equation separately to the two splits changes estimates by a median 0.0426 and maximum 0.0686. This is local split sensitivity. The held-out residuals and delete-one refits capture different sources of error. They do not provide a calibrated interval for unseen architectures.

## 10. Prospective evidence

For prospective testing, aim for roughly 15–20 new official artifacts across at least three new families, with several models per family and overlapping official-score ranges. This is a design target, not a power guarantee. Freeze the equation and evaluation protocol first. Compare with the fold-mean and old retrieval controls, inspect each family's errors and report within-family accuracy for the intended score gaps.

## Model comparison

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

## Gap resolution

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

[Full report](analysis_report.md) · [Frozen equations](candidate_estimators.json) · [Validation CSV](validation_results.csv)
