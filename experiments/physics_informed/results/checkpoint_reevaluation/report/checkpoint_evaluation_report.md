# Complete checkpoint reevaluation

The scan found 873 candidate files and 360 initial distinct records. Exact recovered-graph deduplication merged 23 more rows. The inventory has 337 unique records, with 337 complete encoder evaluations and 337 complete supporting evaluations. The scope includes all 23 official controls. X8 scored 1.140348 officially and F5 scored 1.139752.

Ranking A uses equal-weight pooled screening and confirmation encoded temporal variance ratios. Each ratio is computed over all five future target embeddings after subtracting each window's temporal mean. The frozen equation is 3.546888078 − 3.487421932 × ratio. The speed diagnostic is 3.439150037 − 4.081487678 × prediction-trained MLP speed RMSE. Separate rankings preserve the distinction between the two equations. The screening and confirmation sets have 668 and 664 fixed windows. Training episodes supply all probe fitting and validation windows. Physical RMSE values average the five horizon-level pooled RMSE values on each split. Displacement uses the encoded-fit MLP on the forecast and current embedding. +25 geometry is reported for both encoded and predicted unit latents.

Existing official metrics were matched using exported artifact SHA-256 and the fixed window manifest. Legacy Torch weights were loaded only for inference export and conformance tests. Exact ONNX graph identity ignores generated node names and follows live tensor dependencies. Full-corpus and unknown coverage are kept out of the primary ranking. Historical report rows without a verified weight match are listed as report-only records and can include repeated references to the same run. Unavailable metrics remain blank. Independent recomputation on F5, X8, Y7 reproduced the cached supporting metrics with maximum absolute difference 3.8e-06.

The calibration interval 0.6921–0.7789 maps to a maximum in-range estimate of 1.1332. Consequently, every estimate above X8's 1.140348 or F5's 1.139752 is an extrapolation. Retrospective family-balanced LOFO RMSE was 0.0496, pooled LOFO RMSE 0.0472, and LOLO RMSE 0.0669. Median and 90th-percentile absolute LOFO errors were 0.0366 and 0.0670. Within-family speed ranking accuracy was 88.1%. These empirical errors describe the earlier validation sample. Selecting the maximum among many checkpoints increases selection optimism.

The held-out median screening-to-confirmation score difference is 0.0503; the largest is 0.1292.

The unrestricted top 15 use the frozen point estimate alone. The checked shortlist interleaves architecture families, prefers in-range scores, keeps one checkpoint per run, and initially limits selections to two per lineage. It reserves one spot for the best in-range speed readout. A shortlist diagnostic screen excludes checkpoints before 4,096 updates, retrieval below 75% on either split, or pooled displacement RMSE above 15 px. These are pragmatic shortlisting choices after examining the evaluation flaws. All scores and errors remain in the unrestricted tables. An exact export must pass the CPU checker, the 20 MiB limit, the local single-thread runtime projection and a batch-neighbor perturbation test. The official runtime remains hardware-dependent. CPU timing is measured only for tested exports.

Teacher forcing has no validated equivalent for 14 checkpoints in this inventory. The availability table records the adapter or parity issue. These missing values do not affect either frozen score equation.

The highest held-out raw estimate is associated with lewm_batch256_probe. Its screening temporal-variance ratio is 0.000043. Its screening environment means explain 100.0% of pooled variance, its leading principal component explains 100.0%, and 1.0% of features have standard deviation below 0.01. The static and spectral diagnostics distinguish a weak or static representation from a robust forecasting model.

## Research findings

### 1. How many unique checkpoints are available?

The deduplicated inventory has 337 records. The tables show evaluation completeness and exclusions.

### 2. Which checkpoint has the highest estimated score?

lewm_batch256_probe at 40 updates has the highest held-out point estimate, 3.5467 (below range). Its encoded temporal ratio is 0.000043 and its held-out retrieval is 0.29%. The highest unevaluated in-range estimate is 1.1320 for G1 at 16384 updates.

### 3. Which checkpoints decode speed and velocity best?

P3 at 4096 updates leads on speed at 0.5078. P3 at 4096 updates leads on velocity at 0.7138.

### 4. Is there evidence of a meaningful improvement over X8 or F5?

161 unevaluated held-out estimates exceed X8 and all of them extrapolate. The evidence is insufficient to identify a checkpoint likely to beat X8 or F5. Good physical readouts can coexist with weaker retrieval, as the speed leadership of the short frozen-encoder P3 run illustrates.

### 5. Which families perform best under the new metrics?

Conventional vector models lead the in-range estimates and the speed readouts. Structured vector models supply the strongest competitive physical forecasts. Persistent spatial CNNs deliver some of the strongest retrieval but much lower in-range score estimates. Search depth differs by family, and the lowest temporal ratios are concentrated in weak or early runs.

### 6. Did retrieval overlook models favored by the new metric?

Z1 at 24576 updates leads retrieval at 86.68% with a frozen score rank of 319. The run table shows other reversals. These are disagreements between local measures.

### 7. Did extended training improve the newly selected metrics?

From 24,576 updates to the final or suspended checkpoint, the changes were L1 (-0.152 estimate, +0.006 speed RMSE, -2.39 retrieval points), L2 (-0.122 estimate, +0.005 speed RMSE, -2.16 retrieval points), L3 (-0.060 estimate, -0.001 speed RMSE, -2.69 retrieval points), L4 (-0.121 estimate, +0.003 speed RMSE, -0.99 retrieval points), Y1 (-0.059 estimate, +0.003 speed RMSE, -1.16 retrieval points). Learning-rate schedule length and training duration changed together.

### 8. Which intermediate checkpoints are most useful?

The shortlist includes L2 at 16,384 updates, F5 at 16,384, Y3 at 16,384, and X8 at 22,528. The raw score peaks of all five extended runs occur at 4,096 updates, outside calibration. Use the later checked milestones for prospective tests.

### 9. Which predictions extrapolate?

171 ranked held-out checkpoints lie outside the calibration interval. The warning table shows encoded effective rank, leading-component variance, and collapsed-feature fraction. Low temporal variation can come from stable features or feature collapse.

### 10. Which models should receive prospective evaluation?

15 exports passed local checks for the diversity-aware shortlist. F1 at 24,576 updates tests whether accurate short-timescale velocity carries over to the official tasks. It estimates 1.1181 with 0.5401 speed RMSE and 81.16% retrieval. Y3 at 16,384 updates tests a structured corruption model with physical forecasts close to X8 and smaller split disagreement. It estimates 1.1080 with 0.5787 speed RMSE and 84.86% retrieval. F5 at 16,384 updates tests the estimator along the same training trajectory as an official control. It estimates 1.1295 with 0.5788 speed RMSE and 82.63% retrieval. Use a spatial shortlist model to test calibration transfer. Keep X8 and F5 as measured controls.

## Learning curves and split consistency

![Provisional score versus optimizer updates](score_training_updates.png)

![Prediction-trained MLP speed RMSE versus optimizer updates](speed_training_updates.png)

![Retrieval versus the provisional estimate](retrieval_vs_score.png)

![Screening versus confirmation estimates](split_agreement.png)

## Inventory coverage

| campaign | checkpoints | stage_a | stage_b | official |
| --- | --- | --- | --- | --- |
| 20261120-cnn-ablations | 14 | 14 | 14 | 0 |
| 20261120-motion-lewm | 13 | 13 | 13 | 0 |
| breakthrough_campaign | 77 | 77 | 77 | 5 |
| campaign-f2-continuation | 4 | 4 | 4 | 0 |
| campaign-stage1 | 5 | 5 | 5 | 0 |
| campaign-stage6 | 12 | 12 | 12 | 1 |
| campaign-stage6-final | 20 | 20 | 20 | 3 |
| campaign-stage7 | 28 | 28 | 28 | 3 |
| campaign-stages23 | 13 | 13 | 13 | 0 |
| campaign-stages45 | 13 | 13 | 13 | 0 |
| historical_exports | 10 | 10 | 10 | 2 |
| historical_training_cache | 5 | 5 | 5 | 0 |
| hybrid_structured | 32 | 32 | 32 | 0 |
| round_y | 41 | 41 | 41 | 4 |
| round_z | 20 | 20 | 20 | 2 |
| structured_dynamics_improvement | 30 | 30 | 30 | 3 |

## Training-data coverage

| coverage | checkpoints | encoder_evaluated | fully_evaluated |
| --- | --- | --- | --- |
| held_out_both | 328 | 328 | 328 |
| partially_contaminated | 0 | 0 | 0 |
| full_corpus | 3 | 3 | 3 |
| unknown | 6 | 6 | 6 |

## Control checkpoints

| checkpoint_id | model | seed | updates | architecture_family | official_score | estimated_official_score | extrapolation | coverage | speed_rmse | velocity_rmse | teacher_nmse | autoregressive_nmse | displacement_rmse | retrieval | predicted_temporal_variance_ratio | h25_encoded_velocity_distance | h25_predicted_velocity_distance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 6338a10580b32e204459 | X8 | 0 | 24576 | structured_vector | 1.14035 | 1.09954 | in range | held_out_both | 0.57417 | 0.822883 | 0.0262355 | 0.070769 | 4.74948 | 0.851047 | 0.690399 | 0.094777 | 0.0893735 |
| de18cdc2d50d9747712f | F5 | 0 | 24576 | conventional_vector | 1.13975 | 1.09845 | in range | held_out_both | 0.575937 | 0.82795 | 0.0422563 | 0.0932546 | 4.68379 | 0.837976 | 0.687014 | 0.0943391 | 0.0851594 |
| 988b6800c96d42f36432 | G5 | 0 | 24576 | conventional_vector | 1.13416 | 1.11133 | in range | held_out_both | 0.579079 | 0.829615 | 0.0439475 | 0.0968872 | 4.74896 | 0.841734 | 0.685507 | 0.0794265 | 0.076272 |
| 2f14113c0a52f4690a42 | G6 | 0 | 24576 | conventional_vector | 1.13118 | 1.09736 | in range | held_out_both | 0.579397 | 0.830712 | 0.0400111 | 0.0901424 | 4.71967 | 0.836028 | 0.689912 | 0.0965348 | 0.0960718 |
| edee4ad388e1baa2effb | F3 | 0 | 24576 | conventional_vector | 1.12884 | 1.119 | in range | held_out_both | 0.582483 | 0.835758 | 0.0442324 | 0.0940059 | 4.71859 | 0.834545 | 0.681569 | 0.089575 | 0.0805674 |
| de7ff8ee55cc9e7d207d | reference_nce8 | 0 | 24576 | conventional_vector | 1.12292 | 1.11946 | in range | held_out_both | 0.580543 | 0.828501 | 0.0460572 | 0.102666 | 4.76584 | 0.836029 | 0.681062 | 0.0889484 | 0.0660984 |
| e3a6ec3987efa8675b32 | F2 | 0 | 24576 | conventional_vector | 1.1088 | 1.13307 | in range | held_out_both | 0.584573 | 0.834543 | 0.0507344 | 0.104289 | 4.77911 | 0.833022 | 0.676633 | 0.0926611 | 0.078388 |
| eb79a93ae7f73fd162a8 | ref_long | 0 | 24000 | conventional_vector | 1.09121 | 1.09909 | in range | full_corpus | 0.574188 | 0.813009 | 0.0273883 | 0.0387506 | 4.15179 | 0.856321 | 0.691531 | 0.0953399 | 0.0809667 |
| 221e8c840a6d64244c65 | T5 | 0 | 24576 | structured_vector | 1.08617 | 1.0524 | in range | held_out_both | 0.572228 | 0.818434 | 0.0395126 | 0.0854353 | 5.74794 | 0.849234 | 0.701249 | 0.108317 | 0.0902465 |
| cfc4f895cd634b58322a | G1 | 0 | 24576 | conventional_vector | 1.07018 | 1.10041 | in range | held_out_both | 0.588029 | 0.840148 | 0.0464611 | 0.0977368 | 4.69828 | 0.831828 | 0.685917 | 0.0812689 | 0.0690877 |
| 78419d089f67764cf702 | T1 | 0 | 24576 | structured_vector | 1.03035 | 1.0466 | in range | held_out_both | 0.577434 | 0.824008 | 0.0398212 | 0.0866026 | 4.54524 | 0.852255 | 0.702491 | 0.0884978 | 0.0657292 |
| 53a66e1d5600f9818172 | X4 | 0 | 24576 | structured_vector | 1.01459 | 1.05455 | in range | held_out_both | 0.571384 | 0.818585 | 0.0398652 | 0.0841669 | 4.74567 | 0.858836 | 0.701416 | 0.0670546 | 0.0712519 |
| 98582c476db5026fcbf3 | Y5 | 0 | 24576 | structured_vector | 0.999177 | 1.05998 | in range | held_out_both | 0.567636 | 0.810731 | 0.0402475 | 0.0844476 | 4.48796 | 0.86094 | 0.698755 | 0.0672507 | 0.0655508 |
| 45c84e811d1a8f775006 | T4 | 0 | 24576 | structured_vector | 0.991006 | 0.944404 | in range | held_out_both | 0.590798 | 0.843637 | 0.0734759 | 0.156679 | 4.79127 | 0.852999 | 0.721956 | 0.06404 | 0.0588652 |
| ce07d36339dd41468d3f | Y8 | 0 | 24576 | structured_vector | 0.988016 | 0.974255 | in range | held_out_both | 0.590278 | 0.843858 | 0.0602427 | 0.0895959 | 4.594 | 0.866808 | 0.728026 | 0.0630379 | 0.0507584 |
| 41e238e7ef8f9d06f9b1 | strong | 0 | 40000 | conventional_vector | 0.982441 | 1.03617 | in range | held_out_both | 0.592429 | 0.849877 | 0.0539946 | 0.109127 | 4.82349 | 0.802121 | 0.712032 | 0.0942602 | 0.0710973 |
| 792227a0fb32bddb163f | X6 | 0 | 24576 | structured_vector | 0.9664 | 0.967621 | in range | held_out_both | 0.60136 | 0.861931 | 0.0570581 | 0.0880993 | 4.9629 | 0.851336 | 0.728734 | 0.0710996 | 0.0524777 |
| ff7ffd1767dc6b35d0ea | Y7 | 0 | 24576 | persistent_spatial_cnn | 0.91829 | 0.842267 | in range | held_out_both | 0.623241 | 0.892745 | 0.0171366 | 0.0636754 | 7.73354 | 0.860361 | 0.773036 | 0.0361884 | 0.0267313 |
| 59e9dc77d4ae8ed49952 | Z2 | 0 | 24576 | persistent_spatial_cnn | 0.906408 | 0.863481 | in range | held_out_both | 0.623713 | 0.900836 | 0.0165378 | 0.0621576 | 7.87312 | 0.862775 | 0.76832 | 0.0358559 | 0.0186257 |
| 93a6b57ed34ab1e89b0b | Z1 | 0 | 24576 | persistent_spatial_cnn | 0.893708 | 0.833117 | in range | held_out_both | 0.636528 | 0.908996 | 0.0177701 | 0.0567083 | 7.73983 | 0.866826 | 0.776503 | 0.0391656 | 0.0372207 |
| 7dbdd459dab8eb36e3b3 | X3 | 0 | 24576 | persistent_spatial_cnn | 0.820606 | 0.830446 | above range | held_out_both | 0.642254 | 0.914121 | 0.0156367 | 0.0638337 | 10.4031 | 0.86532 | 0.775482 | 0.0296654 | 0.0197952 |
| c459d24b7bbf9c755119 | X1 | 0 | 24576 | persistent_spatial_cnn | 0.778523 | 0.871082 | in range | held_out_both | 0.642871 | 0.913141 | 0.0185914 | 0.0662129 | 10.6791 | 0.849998 | 0.76582 | 0.0141551 | 0.0180963 |
| c06d7ead06ec0791c910 | Y2 | 0 | 24576 | persistent_spatial_cnn | 0.750919 | 0.847791 | in range | held_out_both | 0.645936 | 0.925175 | 0.0194682 | 0.0712755 | 11.822 | 0.863654 | 0.772134 | 0.0337584 | 0.0132956 |

## Held-out estimated-score leaderboard

| rank | checkpoint_id | model | seed | updates | architecture_family | encoded_temporal_variance_ratio | estimated_official_score | screen_estimated_official_score | confirm_estimated_official_score | split_score_gap | extrapolation | official_score | retrieval | coverage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | fd9d36c5cae5c1eaf239 | lewm_batch256_probe | 0 | 40 | conventional_vector | 4.32177e-05 | 3.54674 | 3.54674 | 3.54674 | 4.58374e-06 | below range | — | 0.00285333 | held_out_both |
| 2 | a4d7f739ccb0ee9245e4 | lewm_batch128_probe | 0 | 40 | conventional_vector | 4.89747e-05 | 3.54672 | 3.54672 | 3.54671 | 7.32875e-06 | below range | — | 0.00270363 | held_out_both |
| 3 | 6b901b1dc331d529ec76 | lewm_2080_batch512_probe | 0 | 40 | conventional_vector | 8.4523e-05 | 3.54659 | 3.5466 | 3.54659 | 6.7174e-06 | below range | — | 0.00315363 | held_out_both |
| 4 | c660f71b944dcc2ce7b9 | X2 | 0 | 16384 | persistent_spatial_cnn | 0.000222694 | 3.54611 | 3.54607 | 3.54616 | 9.06635e-05 | below range | — | 0.0252209 | held_out_both |
| 5 | f9dbea64146cdbcfc892 | X2 | 0 | 22528 | persistent_spatial_cnn | 0.000547652 | 3.54498 | 3.54498 | 3.54498 | 3.19455e-06 | below range | — | 0.0459473 | held_out_both |
| 6 | 3f96084775cfb0a92eea | X2 | 0 | 24576 | persistent_spatial_cnn | 0.000552698 | 3.54496 | 3.54496 | 3.54496 | 6.58871e-06 | below range | — | 0.0466985 | held_out_both |
| 7 | abd07d695fed5f95a668 | X2 | 0 | 8192 | persistent_spatial_cnn | 0.00346383 | 3.53481 | 3.5353 | 3.53431 | 0.000993116 | below range | — | 0.00961511 | held_out_both |
| 8 | 0a596c459b41887c0c35 | lewm_c3 | 0 | 10000 | conventional_vector | 0.214932 | 2.79733 | 2.79028 | 2.80438 | 0.0141019 | below range | — | 0.0114133 | held_out_both |
| 9 | 52c40f3e4993e9654e38 | lewm-b128 | 0 | 8000 | conventional_vector | 0.235233 | 2.72653 | 2.7849 | 2.66817 | 0.11673 | below range | — | 0.226563 | held_out_both |
| 10 | 63b46738a56a357cfc65 | lewm-b256 | 0 | 4000 | conventional_vector | 0.235582 | 2.72531 | 2.77918 | 2.67144 | 0.107743 | below range | — | 0.169947 | held_out_both |
| 11 | 5798a02dd52bb3292f11 | lewm_b | 0 | 10000 | conventional_vector | 0.348615 | 2.33112 | 2.37219 | 2.29006 | 0.0821283 | below range | — | 0.298497 | held_out_both |
| 12 | 7cb58fec503e9ed03730 | lewm-b512 | 0 | 2000 | conventional_vector | 0.368851 | 2.26055 | 2.32514 | 2.19595 | 0.129188 | below range | — | 0.0418747 | held_out_both |
| 13 | 3113e9aacd40d587516a | lewm_a | 0 | 10000 | conventional_vector | 0.399317 | 2.1543 | 2.1566 | 2.152 | 0.004595 | below range | — | 0.0441409 | held_out_both |
| 14 | 5ffe4bf02772a66f25e5 | lewm_long | 0 | 40000 | conventional_vector | 0.420896 | 2.07905 | 2.12358 | 2.03451 | 0.0890653 | below range | — | 0.355861 | held_out_both |
| 15 | e9739a807ecd63e61433 | T3 | 0 | 4096 | structured_vector | 0.51265 | 1.75906 | 1.78049 | 1.73763 | 0.04286 | below range | — | 0.757207 | held_out_both |
| 16 | eab9dfac5207219f2590 | E1 | 0 | 4096 | conventional_vector | 0.515038 | 1.75073 | 1.7924 | 1.70907 | 0.0833247 | below range | — | 0.693068 | held_out_both |
| 17 | 80917150afd1dd33d35e | L2 | 0 | 4096 | structured_vector | 0.549351 | 1.63107 | 1.65858 | 1.60356 | 0.0550199 | below range | — | 0.75015 | held_out_both |
| 18 | 4474ad2512de98c3d262 | ref_s1 | 1 | 4096 | conventional_vector | 0.55553 | 1.60952 | 1.63941 | 1.57964 | 0.0597706 | below range | — | 0.684501 | held_out_both |
| 19 | 90b7f8e86d77743c398b | G3 | 1 | 4096 | conventional_vector | 0.560757 | 1.59129 | 1.61882 | 1.56377 | 0.0550509 | below range | — | 0.767262 | held_out_both |
| 20 | 700682cb1235fe105b9a | X8 | 0 | 4096 | structured_vector | 0.561173 | 1.58984 | 1.62139 | 1.5583 | 0.0630892 | below range | — | 0.76335 | held_out_both |
| 21 | 5134f9ce23d1a9c613c7 | E2 | 0 | 4096 | conventional_vector | 0.561565 | 1.58847 | 1.58507 | 1.59188 | 0.00680425 | below range | — | 0.731195 | held_out_both |
| 22 | a3298d0c51074a5d53aa | L1 | 0 | 4096 | conventional_vector | 0.563481 | 1.58179 | 1.60135 | 1.56224 | 0.0391127 | below range | — | 0.766816 | held_out_both |
| 23 | 006d13d9f369aeba3c56 | G2 | 1 | 4096 | conventional_vector | 0.563832 | 1.58057 | 1.61427 | 1.54687 | 0.0674047 | below range | — | 0.777177 | held_out_both |
| 24 | bb68987f84c569795420 | H4 | 0 | 4096 | conventional_vector | 0.565064 | 1.57627 | 1.60927 | 1.54328 | 0.0659914 | below range | — | 0.780145 | held_out_both |
| 25 | 40fcc4e38806ccd96e00 | G4 | 1 | 4096 | conventional_vector | 0.566309 | 1.57193 | 1.60041 | 1.54345 | 0.0569611 | below range | — | 0.781672 | held_out_both |
| 26 | dc9bd77f3aa5de186711 | reference_campaign | 0 | 4096 | conventional_vector | 0.567154 | 1.56898 | 1.59839 | 1.53958 | 0.0588056 | below range | — | 0.690543 | held_out_both |
| 27 | c9317b4a590f205978c7 | E3 | 0 | 4096 | conventional_vector | 0.568436 | 1.56451 | 1.57544 | 1.55358 | 0.0218693 | below range | — | 0.174004 | held_out_both |
| 28 | 15574ba7577fc0e57f94 | F3 | 0 | 4096 | conventional_vector | 0.568769 | 1.56335 | 1.58664 | 1.54006 | 0.0465814 | below range | — | 0.771164 | held_out_both |
| 29 | 41c2a69f17c90eaca402 | G5 | 0 | 4096 | conventional_vector | 0.569472 | 1.5609 | 1.58507 | 1.53673 | 0.0483429 | below range | — | 0.776413 | held_out_both |
| 30 | 9da8a06741c46e741ea3 | H1 | 0 | 4096 | conventional_vector | 0.569845 | 1.5596 | 1.59789 | 1.52131 | 0.0765769 | below range | — | 0.762606 | held_out_both |
| 31 | 48b3f8b9268829db1a0c | F2 | 0 | 4096 | conventional_vector | 0.569871 | 1.55951 | 1.58979 | 1.52923 | 0.0605586 | below range | — | 0.764528 | held_out_both |
| 32 | cad9e30120010ba194b0 | X5 | 0 | 4096 | conventional_vector | 0.570782 | 1.55633 | 1.58651 | 1.52615 | 0.0603636 | below range | — | 0.769812 | held_out_both |
| 33 | feb9094d7a3efb3774e5 | F1 | 0 | 4096 | conventional_vector | 0.571189 | 1.55491 | 1.59241 | 1.51741 | 0.075001 | below range | — | 0.7567 | held_out_both |
| 34 | c784f5eb3296590a419b | H3 | 0 | 4096 | conventional_vector | 0.572974 | 1.54869 | 1.57838 | 1.51899 | 0.0593899 | below range | — | 0.769356 | held_out_both |
| 35 | 476fe490ddd46cd7d5dc | G1 | 0 | 4096 | conventional_vector | 0.573116 | 1.54819 | 1.58758 | 1.5088 | 0.0787769 | below range | — | 0.77416 | held_out_both |
| 36 | e2b0d7f78480887db396 | F5 | 0 | 4096 | conventional_vector | 0.573949 | 1.54529 | 1.5776 | 1.51298 | 0.0646175 | below range | — | 0.765918 | held_out_both |
| 37 | 6f6d377e7159a31c549f | G6 | 0 | 4096 | conventional_vector | 0.575015 | 1.54157 | 1.57824 | 1.5049 | 0.0733338 | below range | — | 0.764997 | held_out_both |
| 38 | a8aaa0347c44bbb58d97 | nce8_s0 | 0 | 4096 | conventional_vector | 0.575642 | 1.53938 | 1.56705 | 1.51171 | 0.0553338 | below range | — | 0.756891 | held_out_both |
| 39 | 279b6cf9294a143852ac | H2 | 0 | 4096 | conventional_vector | 0.575798 | 1.53884 | 1.57087 | 1.5068 | 0.0640727 | below range | — | 0.771909 | held_out_both |
| 40 | fd890bdcd5cea8fce963 | F4 | 0 | 4096 | conventional_vector | 0.57642 | 1.53667 | 1.56506 | 1.50827 | 0.0567928 | below range | — | 0.765891 | held_out_both |
| 41 | c472a530244d38dc0511 | nce8_s1 | 1 | 4096 | conventional_vector | 0.576815 | 1.53529 | 1.5628 | 1.50778 | 0.0550188 | below range | — | 0.772069 | held_out_both |
| 42 | 9217342328e5708c77ab | reference | 0 | 6000 | conventional_vector | 0.577434 | 1.53313 | 1.56124 | 1.50502 | 0.0562181 | below range | — | 0.675359 | held_out_both |
| 43 | 72157edc8f6b9d069fb4 | X7 | 0 | 4096 | structured_vector | 0.57942 | 1.52621 | 1.56447 | 1.48794 | 0.0765373 | below range | — | 0.776734 | held_out_both |
| 44 | 0715602b5cc6cf14893d | Y6 | 0 | 4096 | structured_vector | 0.57959 | 1.52561 | 1.55352 | 1.49771 | 0.0558095 | below range | — | 0.762893 | held_out_both |
| 45 | 2b6ac2cbbb92c1c189c1 | X4 | 0 | 4096 | structured_vector | 0.580161 | 1.52362 | 1.56005 | 1.4872 | 0.0728514 | below range | — | 0.773721 | held_out_both |
| 46 | 7677187e1ec8c1281f8d | L4 | 0 | 4096 | structured_vector | 0.580178 | 1.52356 | 1.55798 | 1.48914 | 0.0688462 | below range | — | 0.760034 | held_out_both |
| 47 | 313e7322daef15c13875 | S1 | 0 | 4096 | structured_vector | 0.580443 | 1.52264 | 1.55056 | 1.49472 | 0.0558387 | below range | — | 0.760954 | held_out_both |
| 48 | ce821d26fa7e84dc6239 | G7 | 0 | 4096 | conventional_vector | 0.580811 | 1.52135 | 1.55562 | 1.48709 | 0.0685304 | below range | — | 0.768769 | held_out_both |
| 49 | 4d4894ed2a404def7a81 | T5 | 0 | 4096 | structured_vector | 0.581763 | 1.51803 | 1.5434 | 1.49267 | 0.0507364 | below range | — | 0.767266 | held_out_both |
| 50 | cf83a44458773e900b11 | Y5 | 0 | 4096 | structured_vector | 0.582007 | 1.51718 | 1.54557 | 1.4888 | 0.0567631 | below range | — | 0.765605 | held_out_both |
| 51 | 9370a2db854d61d3b949 | Y1 | 0 | 4096 | structured_vector | 0.582589 | 1.51515 | 1.54372 | 1.48659 | 0.0571295 | below range | — | 0.77478 | held_out_both |
| 52 | d8eb0ea81014f27c813b | T1 | 0 | 4096 | structured_vector | 0.587208 | 1.49905 | 1.52952 | 1.46857 | 0.0609441 | below range | — | 0.766204 | held_out_both |
| 53 | c84da6d4ce3ef783163a | S3 | 0 | 4096 | structured_vector | 0.587618 | 1.49762 | 1.53278 | 1.46245 | 0.070324 | below range | — | 0.765302 | held_out_both |
| 54 | a95b19f240f0a05edcef | S2 | 0 | 4096 | structured_vector | 0.588449 | 1.49472 | 1.52835 | 1.46108 | 0.0672712 | below range | — | 0.756295 | held_out_both |
| 55 | ef7887b93c0f376ee63b | H5 | 0 | 4096 | conventional_vector | 0.590321 | 1.48819 | 1.51901 | 1.45737 | 0.0616395 | below range | — | 0.773253 | held_out_both |
| 56 | 6f98cb930d409da4c229 | Y3 | 0 | 4096 | structured_vector | 0.592288 | 1.48133 | 1.50785 | 1.4548 | 0.0530505 | below range | — | 0.776719 | held_out_both |
| 57 | 396f6559344eee1f7e27 | motion-s1 | 1 | 6000 | conventional_vector | 0.595443 | 1.47033 | 1.5047 | 1.43595 | 0.0687522 | below range | — | 0.712159 | held_out_both |
| 58 | a8e2d6ce208fb4933601 | Y4 | 0 | 4096 | structured_vector | 0.597569 | 1.46291 | 1.4962 | 1.42963 | 0.0665717 | below range | — | 0.769513 | held_out_both |
| 59 | 8f690b1ac87dabfd231b | E2 | 0 | 8192 | conventional_vector | 0.597765 | 1.46223 | 1.46429 | 1.46017 | 0.0041228 | below range | — | 0.760344 | held_out_both |
| 60 | 7740a530902015387c9d | actions | 0 | 6000 | conventional_vector | 0.600376 | 1.45312 | 1.48467 | 1.42157 | 0.0630999 | below range | — | 0.733187 | held_out_both |
| 61 | 20296cf6b8efdbccbf38 | reference-s1 | 1 | 6000 | conventional_vector | 0.600634 | 1.45222 | 1.48885 | 1.4156 | 0.0732444 | below range | — | 0.724766 | held_out_both |
| 62 | a02e5c89b0e9d03f47d4 | Y8 | 0 | 4096 | structured_vector | 0.605951 | 1.43368 | 1.46703 | 1.40034 | 0.0666901 | below range | — | 0.785267 | held_out_both |
| 63 | 1f1379656c11d39f17f6 | X6 | 0 | 4096 | structured_vector | 0.606213 | 1.43277 | 1.46075 | 1.40478 | 0.0559689 | below range | — | 0.764837 | held_out_both |
| 64 | b532433021762d5d04a1 | T3 | 0 | 8192 | structured_vector | 0.607291 | 1.42901 | 1.4577 | 1.40032 | 0.0573839 | below range | — | 0.801948 | held_out_both |
| 65 | c2ba68cb049ecf348bb0 | motion | 0 | 6000 | conventional_vector | 0.608155 | 1.42599 | 1.45523 | 1.39676 | 0.0584688 | below range | — | 0.732717 | held_out_both |
| 66 | 53368b32e49d65c88c7a | E4 | 0 | 4096 | conventional_vector | 0.614741 | 1.40303 | 1.38783 | 1.41822 | 0.0303876 | below range | — | 0.34411 | held_out_both |
| 67 | 356a6fd1895a3ef45d7b | H4 | 0 | 8192 | conventional_vector | 0.616235 | 1.39782 | 1.4288 | 1.36684 | 0.0619592 | below range | — | 0.808711 | held_out_both |
| 68 | 54ae8d6f35f37cba17d2 | ref_holdout | 0 | 6000 | conventional_vector | 0.616236 | 1.39781 | 1.41979 | 1.37583 | 0.0439626 | below range | — | 0.772664 | held_out_both |
| 69 | f6b0ee8aced1e305230b | L1 | 0 | 8192 | conventional_vector | 0.623237 | 1.3734 | 1.39837 | 1.34843 | 0.0499415 | below range | — | 0.788878 | held_out_both |
| 70 | 2019d9da56414fc4f241 | ref_s1 | 1 | 8192 | conventional_vector | 0.623643 | 1.37198 | 1.40472 | 1.33924 | 0.0654773 | below range | — | 0.746705 | held_out_both |
| 71 | 44a1898339d6a3c18b6b | G3 | 1 | 8192 | conventional_vector | 0.626074 | 1.3635 | 1.38423 | 1.34277 | 0.0414589 | below range | — | 0.791144 | held_out_both |
| 72 | 04d380e14f49c03a4d72 | F2 | 0 | 8192 | conventional_vector | 0.626734 | 1.3612 | 1.38879 | 1.33362 | 0.0551726 | below range | — | 0.78435 | held_out_both |
| 73 | e0e44f871b3335aa3ea6 | X8 | 0 | 8192 | structured_vector | 0.627712 | 1.35779 | 1.39474 | 1.32084 | 0.0738953 | below range | — | 0.807953 | held_out_both |
| 74 | 7c205c091ab508b01ad6 | G2 | 1 | 8192 | conventional_vector | 0.627869 | 1.35724 | 1.38956 | 1.32493 | 0.064633 | below range | — | 0.800596 | held_out_both |
| 75 | 74da44e211cb3f55756b | reference_campaign | 0 | 8192 | conventional_vector | 0.628758 | 1.35414 | 1.38277 | 1.32552 | 0.0572496 | below range | — | 0.739324 | held_out_both |
| 76 | 7b805c8d5540bfcd8186 | L2 | 0 | 8192 | structured_vector | 0.628925 | 1.35356 | 1.38271 | 1.32442 | 0.058289 | below range | — | 0.790235 | held_out_both |
| 77 | d0c600e65d614c0cc0d6 | G5 | 0 | 8192 | conventional_vector | 0.63153 | 1.34448 | 1.36784 | 1.32112 | 0.0467211 | below range | — | 0.8009 | held_out_both |
| 78 | f9ada4e7332c670864cf | X1 | 0 | 4096 | persistent_spatial_cnn | 0.631582 | 1.3443 | 1.37 | 1.3186 | 0.0513992 | below range | — | 0.626551 | held_out_both |
| 79 | b60deae6fc6f0a959341 | nce8_s0 | 0 | 8192 | conventional_vector | 0.63203 | 1.34273 | 1.36956 | 1.3159 | 0.0536606 | below range | — | 0.795809 | held_out_both |
| 80 | 41ffd88d937bc889dbff | nce8_s1 | 1 | 8192 | conventional_vector | 0.632167 | 1.34226 | 1.35788 | 1.32663 | 0.0312541 | below range | — | 0.788428 | held_out_both |
| 81 | d0ccff6611b8de22b4b8 | G4 | 1 | 8192 | conventional_vector | 0.632199 | 1.34214 | 1.36822 | 1.31606 | 0.0521584 | below range | — | 0.799673 | held_out_both |
| 82 | c94f149fecc55e2e0e6c | F3 | 0 | 8192 | conventional_vector | 0.632228 | 1.34204 | 1.36913 | 1.31496 | 0.054172 | below range | — | 0.796385 | held_out_both |
| 83 | 636b922012755704b9e7 | X5 | 0 | 8192 | conventional_vector | 0.63315 | 1.33883 | 1.37354 | 1.30411 | 0.0694281 | below range | — | 0.811715 | held_out_both |
| 84 | 1b7fabdb4e6b43b25ffd | H1 | 0 | 8192 | conventional_vector | 0.633576 | 1.33734 | 1.3745 | 1.30018 | 0.0743257 | below range | — | 0.795929 | held_out_both |
| 85 | 18092f39df6ee45aee45 | F1 | 0 | 8192 | conventional_vector | 0.633835 | 1.33644 | 1.36916 | 1.30372 | 0.0654404 | below range | — | 0.788883 | held_out_both |
| 86 | 662cad2b7bbbcbfb29be | H3 | 0 | 8192 | conventional_vector | 0.636086 | 1.32859 | 1.3597 | 1.29747 | 0.0622329 | below range | — | 0.791891 | held_out_both |
| 87 | aed2b8319a45ed65bd09 | F5 | 0 | 8192 | conventional_vector | 0.636551 | 1.32696 | 1.3605 | 1.29343 | 0.067061 | below range | — | 0.804051 | held_out_both |
| 88 | 983c072c76da65434780 | F4 | 0 | 8192 | conventional_vector | 0.636673 | 1.32654 | 1.34772 | 1.30536 | 0.0423542 | below range | — | 0.79789 | held_out_both |
| 89 | ed5fe64ce706019e8adf | G1 | 0 | 8192 | conventional_vector | 0.636764 | 1.32622 | 1.36752 | 1.28493 | 0.0825972 | below range | — | 0.791895 | held_out_both |
| 90 | 954c6733b9c3433696e1 | G7 | 0 | 8192 | conventional_vector | 0.638436 | 1.32039 | 1.35194 | 1.28885 | 0.0630887 | below range | — | 0.799996 | held_out_both |
| 91 | 56ec976b6df4a2950410 | H2 | 0 | 8192 | conventional_vector | 0.639134 | 1.31796 | 1.34962 | 1.2863 | 0.0633262 | below range | — | 0.799248 | held_out_both |
| 92 | fcdc7e5a610998e3246a | G6 | 0 | 8192 | conventional_vector | 0.640099 | 1.31459 | 1.34358 | 1.2856 | 0.0579785 | below range | — | 0.797904 | held_out_both |
| 93 | 76bb3dd8beaaafe822b3 | X7 | 0 | 8192 | structured_vector | 0.64403 | 1.30089 | 1.34596 | 1.25581 | 0.0901442 | below range | — | 0.789798 | held_out_both |
| 94 | ee13f5792d6213283807 | Y1 | 0 | 8192 | structured_vector | 0.64524 | 1.29666 | 1.33088 | 1.26244 | 0.0684371 | below range | — | 0.805842 | held_out_both |
| 95 | 76c9d22df19c64a6f2e1 | reference | 0 | 12000 | conventional_vector | 0.645547 | 1.29559 | 1.32744 | 1.26375 | 0.063694 | below range | — | 0.759586 | held_out_both |
| 96 | 01963ee3e58073a5ae53 | Y6 | 0 | 8192 | structured_vector | 0.645774 | 1.2948 | 1.32766 | 1.26195 | 0.0657141 | below range | — | 0.813505 | held_out_both |
| 97 | 28a4e7b2fc78ba3e73e1 | S1 | 0 | 8192 | structured_vector | 0.647098 | 1.29018 | 1.31265 | 1.26772 | 0.0449249 | below range | — | 0.796674 | held_out_both |
| 98 | 6ce5595fb262137cf8b9 | Y5 | 0 | 8192 | structured_vector | 0.647901 | 1.28738 | 1.31925 | 1.25552 | 0.063735 | below range | — | 0.804809 | held_out_both |
| 99 | eecb7c64cc04d78b4228 | Y3 | 0 | 8192 | structured_vector | 0.649036 | 1.28343 | 1.30945 | 1.2574 | 0.052048 | below range | — | 0.815779 | held_out_both |
| 100 | f5dba845bca29d148638 | H5 | 0 | 8192 | conventional_vector | 0.650273 | 1.27911 | 1.30533 | 1.25289 | 0.0524412 | below range | — | 0.80615 | held_out_both |
| 101 | 580df21abc5b5d643384 | X4 | 0 | 8192 | structured_vector | 0.651864 | 1.27356 | 1.30554 | 1.24159 | 0.0639525 | below range | — | 0.815756 | held_out_both |
| 102 | b354f7e078733f087413 | T5 | 0 | 8192 | structured_vector | 0.652213 | 1.27235 | 1.3032 | 1.24149 | 0.0617147 | below range | — | 0.802539 | held_out_both |
| 103 | 6243f306a3f3cc22da61 | S2 | 0 | 8192 | structured_vector | 0.653229 | 1.2688 | 1.30358 | 1.23403 | 0.0695501 | below range | — | 0.798506 | held_out_both |
| 104 | 93bc132894ec682cb735 | L4 | 0 | 8192 | structured_vector | 0.654587 | 1.26407 | 1.29524 | 1.23289 | 0.062347 | below range | — | 0.791447 | held_out_both |
| 105 | b479f024a0dddeab4081 | Y4 | 0 | 8192 | structured_vector | 0.654974 | 1.26272 | 1.29157 | 1.23386 | 0.0577129 | below range | — | 0.815015 | held_out_both |
| 106 | 31b81095e6c1705e30d0 | T1 | 0 | 8192 | structured_vector | 0.659022 | 1.2486 | 1.27065 | 1.22655 | 0.0440979 | below range | — | 0.806601 | held_out_both |
| 107 | 88b956c7c4b6b5fa353b | A2 | 0 | 4096 | conventional_vector | 0.659138 | 1.2482 | 1.27731 | 1.21908 | 0.0582325 | below range | — | 0.762027 | held_out_both |
| 108 | 3234b1eb4450a8cf1d84 | D1 | 0 | 4096 | conventional_vector | 0.659336 | 1.2475 | 1.27757 | 1.21744 | 0.0601353 | below range | — | 0.760076 | held_out_both |
| 109 | abbfc7006ed129cd0003 | A1 | 1 | 4096 | conventional_vector | 0.660195 | 1.24451 | 1.27072 | 1.2183 | 0.0524257 | below range | — | 0.768621 | held_out_both |
| 110 | ee853ce4ffb7ea2bac00 | A3 | 0 | 4096 | conventional_vector | 0.660245 | 1.24433 | 1.27327 | 1.2154 | 0.0578764 | below range | — | 0.765786 | held_out_both |
| 111 | 14ee867a5bd43c4050f7 | A0 | 0 | 4096 | conventional_vector | 0.660276 | 1.24423 | 1.27323 | 1.21523 | 0.0580004 | below range | — | 0.763683 | held_out_both |
| 112 | e0f962d84151a7f7bc6f | A1 | 0 | 4096 | conventional_vector | 0.660664 | 1.24287 | 1.27156 | 1.21419 | 0.0573751 | below range | — | 0.763534 | held_out_both |
| 113 | 19de55ec1bb64bf05901 | reference-s1 | 1 | 12000 | conventional_vector | 0.660699 | 1.24275 | 1.27064 | 1.21487 | 0.0557681 | below range | — | 0.772834 | held_out_both |
| 114 | c616d1287067d1495d93 | A0 | 1 | 4096 | conventional_vector | 0.660835 | 1.24228 | 1.2687 | 1.21585 | 0.0528479 | below range | — | 0.767418 | held_out_both |
| 115 | 352a96d830a5a4c2ff40 | S3 | 0 | 8192 | structured_vector | 0.661062 | 1.24148 | 1.27303 | 1.20994 | 0.0630859 | below range | — | 0.803912 | held_out_both |
| 116 | d4c94a8a53f2ac1363c6 | motion-s1 | 1 | 12000 | conventional_vector | 0.661277 | 1.24074 | 1.26883 | 1.21264 | 0.0561912 | below range | — | 0.770142 | held_out_both |
| 117 | 20a5d84023f6028a021a | T4 | 0 | 4096 | structured_vector | 0.661587 | 1.23966 | 1.26365 | 1.21566 | 0.0479891 | below range | — | 0.760643 | held_out_both |
| 118 | 9198437ea36d0d934eba | Z3 | 0 | 4096 | persistent_spatial_cnn | 0.661763 | 1.23904 | 1.27144 | 1.20664 | 0.0648081 | below range | — | 0.71831 | held_out_both |
| 119 | e4f4e77565fb6894ac6c | D2 | 0 | 4096 | conventional_vector | 0.663106 | 1.23436 | 1.26319 | 1.20552 | 0.0576704 | below range | — | 0.76878 | held_out_both |
| 120 | 461e2ba2fcabdcc32156 | actions | 0 | 12000 | conventional_vector | 0.663469 | 1.23309 | 1.26663 | 1.19955 | 0.0670872 | below range | — | 0.778356 | held_out_both |
| 121 | 3737d9116907b7c622ae | motion | 0 | 12000 | conventional_vector | 0.663877 | 1.23167 | 1.2561 | 1.20724 | 0.048866 | below range | — | 0.776563 | held_out_both |
| 122 | 1ca45983aa28a422545b | T6 | 0 | 4096 | structured_vector | 0.666809 | 1.22144 | 1.24569 | 1.1972 | 0.0484954 | below range | — | 0.775365 | held_out_both |
| 123 | 52630e8e1c790df95c23 | D3 | 1 | 4096 | conventional_vector | 0.667352 | 1.21955 | 1.24492 | 1.19418 | 0.0507445 | below range | — | 0.765012 | held_out_both |
| 124 | ab9b7bcc02ac536cdb77 | combined | 0 | 12000 | conventional_vector | 0.668499 | 1.21555 | 1.24469 | 1.18641 | 0.0582859 | below range | — | 0.780915 | held_out_both |
| 125 | 7cdb06e6675aaffd6605 | D3 | 0 | 4096 | conventional_vector | 0.66934 | 1.21262 | 1.23954 | 1.1857 | 0.0538382 | below range | — | 0.762185 | held_out_both |
| 126 | 00cd55039c90271672a3 | L3 | 0 | 4096 | structured_vector | 0.67186 | 1.20383 | 1.22438 | 1.18328 | 0.0411074 | below range | — | 0.76199 | held_out_both |
| 127 | 5f9b5efc67f6a68eecac | T3 | 0 | 16384 | structured_vector | 0.673442 | 1.19831 | 1.22388 | 1.17274 | 0.0511358 | below range | — | 0.841746 | held_out_both |
| 128 | cefc05a2d2bd580f5bfe | Y8 | 0 | 8192 | structured_vector | 0.673951 | 1.19654 | 1.22186 | 1.17121 | 0.0506515 | below range | — | 0.824328 | held_out_both |
| 129 | f936b1db7fba0d1a7f02 | strong-motion | 0 | 10000 | conventional_vector | 0.674399 | 1.19497 | 1.22296 | 1.16699 | 0.0559743 | below range | — | 0.783492 | held_out_both |
| 130 | f443a27f3b13810c340c | X6 | 0 | 8192 | structured_vector | 0.675868 | 1.18985 | 1.22933 | 1.15038 | 0.0789468 | below range | — | 0.791581 | held_out_both |
| 131 | 9cf1b9859151732c3bf3 | H4 | 0 | 16384 | conventional_vector | 0.677186 | 1.18525 | 1.21448 | 1.15603 | 0.0584498 | below range | — | 0.831232 | held_out_both |
| 132 | f0dc0a077b4607189cc9 | G3 | 1 | 16384 | conventional_vector | 0.680013 | 1.1754 | 1.19358 | 1.15721 | 0.036365 | below range | — | 0.816366 | held_out_both |
| 133 | 993a112b240794919808 | nce8_s1 | 1 | 16384 | conventional_vector | 0.681931 | 1.16871 | 1.18476 | 1.15266 | 0.0320987 | below range | — | 0.819376 | held_out_both |
| 134 | 178a47ff50c0796ad99f | F2 | 0 | 16384 | conventional_vector | 0.682297 | 1.16743 | 1.18903 | 1.14583 | 0.0432036 | below range | — | 0.823275 | held_out_both |
| 135 | 365827baba88e6b3ec31 | T3 | 0 | 22528 | structured_vector | 0.683333 | 1.16382 | 1.18812 | 1.13952 | 0.0485991 | below range | — | 0.846697 | held_out_both |
| 136 | f4faa1aa91fe4fcca4e3 | L1 | 0 | 16384 | conventional_vector | 0.683362 | 1.16372 | 1.19262 | 1.13482 | 0.0578019 | below range | — | 0.809152 | held_out_both |
| 137 | ac2c098e6dd7a1d46fb3 | A1 | 0 | 8192 | conventional_vector | 0.683655 | 1.16269 | 1.19323 | 1.13216 | 0.0610755 | below range | — | 0.776709 | held_out_both |
| 138 | 576df4870eaf34f3902e | A0 | 0 | 8192 | conventional_vector | 0.683834 | 1.16207 | 1.19261 | 1.13153 | 0.0610759 | below range | — | 0.775667 | held_out_both |
| 139 | 37c66de7134ae298e49d | T3 | 0 | 24576 | structured_vector | 0.684007 | 1.16147 | 1.18572 | 1.13722 | 0.0484992 | below range | — | 0.84684 | held_out_both |
| 140 | b0ebc933496d8f4ca54f | ref_s1 | 1 | 16384 | conventional_vector | 0.684197 | 1.1608 | 1.19173 | 1.12988 | 0.0618543 | below range | — | 0.77643 | held_out_both |
| 141 | 1d2e473b8c5c78b1ec20 | reference_campaign | 0 | 16384 | conventional_vector | 0.686294 | 1.15349 | 1.18581 | 1.12117 | 0.0646341 | below range | — | 0.784676 | held_out_both |
| 142 | 555fb60c2a6a5579eaa5 | F1 | 0 | 16384 | conventional_vector | 0.686377 | 1.1532 | 1.18768 | 1.11872 | 0.0689576 | below range | — | 0.803148 | held_out_both |
| 143 | a0af654ffa8155cc41db | nce8_s0 | 0 | 16384 | conventional_vector | 0.686435 | 1.153 | 1.17622 | 1.12978 | 0.046433 | below range | — | 0.828973 | held_out_both |
| 144 | 03ba76cbbfec5c227edf | F3 | 0 | 16384 | conventional_vector | 0.686636 | 1.1523 | 1.17427 | 1.13033 | 0.0439425 | below range | — | 0.824022 | held_out_both |
| 145 | b1e4c17b3126e599800b | H4 | 0 | 24576 | conventional_vector | 0.68715 | 1.1505 | 1.17564 | 1.12537 | 0.0502652 | below range | — | 0.840687 | held_out_both |
| 146 | bfa67fef45814e4f1c9a | P0 | 0 | 8192 | conventional_vector | 0.68724 | 1.15019 | 1.17838 | 1.12201 | 0.0563648 | below range | — | 0.767559 | held_out_both |
| 147 | 08aca86869e330fb3f40 | reference | 0 | 24000 | conventional_vector | 0.68724 | 1.15019 | 1.17837 | 1.12201 | 0.0563648 | below range | — | 0.790233 | held_out_both |
| 148 | 677c723ad1bb8b397636 | P1 | 0 | 4096 | conventional_vector | 0.68724 | 1.15019 | 1.17837 | 1.12201 | 0.0563648 | below range | — | 0.749838 | held_out_both |
| 149 | 2d44bd9fbbd73277cf5a | P2 | 0 | 4096 | conventional_vector | 0.68724 | 1.15019 | 1.17837 | 1.12201 | 0.0563648 | below range | — | 0.749536 | held_out_both |
| 150 | b8487557da64b4a55469 | P2 | 0 | 8192 | conventional_vector | 0.68724 | 1.15019 | 1.17837 | 1.12201 | 0.0563648 | below range | — | 0.771615 | held_out_both |
| 151 | 6f6ea27da8f3b5c4a5db | P4 | 0 | 4096 | conventional_vector | 0.68724 | 1.15019 | 1.17837 | 1.12201 | 0.0563648 | below range | — | 0.581207 | held_out_both |
| 152 | e05d128f85484cf69543 | P5 | 0 | 4096 | conventional_vector | 0.68724 | 1.15019 | 1.17837 | 1.12201 | 0.0563648 | below range | — | 0.695362 | held_out_both |
| 153 | 49bba3992b76b50f2563 | P0 | 0 | 4096 | conventional_vector | 0.68724 | 1.15019 | 1.17837 | 1.12201 | 0.0563648 | below range | — | 0.744139 | held_out_both |
| 154 | d57b33b153759e9afeb9 | P3 | 0 | 4096 | conventional_vector | 0.68724 | 1.15019 | 1.17837 | 1.12201 | 0.0563648 | below range | — | 0.728086 | held_out_both |
| 155 | 96b245c38809256d73fc | Y2 | 0 | 4096 | persistent_spatial_cnn | 0.687489 | 1.14932 | 1.16395 | 1.13469 | 0.029263 | below range | — | 0.750018 | held_out_both |
| 156 | b60fa8df7180c0641f46 | G2 | 1 | 16384 | conventional_vector | 0.688511 | 1.14576 | 1.17098 | 1.12054 | 0.050436 | below range | — | 0.825379 | held_out_both |
| 157 | 1da9b50f7c68aafbd200 | G4 | 1 | 16384 | conventional_vector | 0.689283 | 1.14307 | 1.16156 | 1.12457 | 0.036983 | below range | — | 0.822522 | held_out_both |
| 158 | 94f2dc5f69def9899c8a | G5 | 0 | 16384 | conventional_vector | 0.689285 | 1.14306 | 1.17057 | 1.11555 | 0.0550234 | below range | — | 0.833034 | held_out_both |
| 159 | e677cfe4e5975c2a0e49 | F4 | 0 | 16384 | conventional_vector | 0.689689 | 1.14165 | 1.16157 | 1.12173 | 0.0398459 | below range | — | 0.826419 | held_out_both |
| 160 | cae8256be950dfd0faf6 | T2 | 0 | 4096 | structured_vector | 0.689931 | 1.14081 | 1.167 | 1.11461 | 0.0523875 | below range | — | 0.749514 | held_out_both |
| 161 | 2659052c674e751399a5 | X5 | 0 | 16384 | conventional_vector | 0.689951 | 1.14074 | 1.16702 | 1.11445 | 0.0525666 | below range | — | 0.834229 | held_out_both |
| 162 | c53c5492b4b8c59f85ec | X8 | 0 | 16384 | structured_vector | 0.690592 | 1.1385 | 1.16687 | 1.11014 | 0.056727 | below range | — | 0.841441 | held_out_both |
| 163 | ef112ca92bd998786327 | G7 | 0 | 16384 | conventional_vector | 0.690625 | 1.13839 | 1.1679 | 1.10887 | 0.05903 | below range | — | 0.829429 | held_out_both |
| 164 | 71be801bb2b64f7f2ea5 | G3 | 1 | 24576 | conventional_vector | 0.690777 | 1.13786 | 1.16166 | 1.11405 | 0.0476061 | below range | — | 0.828529 | held_out_both |
| 165 | e3a6ec3987efa8675b32 | F2 | 0 | 24576 | conventional_vector | 0.692148 | 1.13307 | 1.15276 | 1.11339 | 0.0393768 | in range | 1.1088 | 0.833022 | held_out_both |
| 166 | 95ca8aa6fde2eff74a64 | G1 | 0 | 16384 | conventional_vector | 0.692455 | 1.132 | 1.16273 | 1.10127 | 0.0614603 | in range | — | 0.82806 | held_out_both |
| 167 | 32e2ef1ef715cdc16126 | nce8_s1 | 1 | 24576 | conventional_vector | 0.692881 | 1.13052 | 1.15152 | 1.10952 | 0.041991 | in range | — | 0.837087 | held_out_both |
| 168 | e3ad810128d6a62fe06d | F5 | 0 | 16384 | conventional_vector | 0.693172 | 1.12951 | 1.15933 | 1.09968 | 0.0596464 | in range | — | 0.826268 | held_out_both |
| 169 | f736324c33b472af7466 | H1 | 0 | 16384 | conventional_vector | 0.693748 | 1.1275 | 1.1554 | 1.09959 | 0.0558162 | in range | — | 0.824015 | held_out_both |
| 170 | 50711c021f5143e8354a | G6 | 0 | 16384 | conventional_vector | 0.694076 | 1.12635 | 1.15604 | 1.09666 | 0.0593843 | in range | — | 0.828527 | held_out_both |
| 171 | 93fe210d33ab5c629bad | H2 | 0 | 16384 | conventional_vector | 0.694435 | 1.1251 | 1.15266 | 1.09754 | 0.055115 | in range | — | 0.830181 | held_out_both |
| 172 | 1ffcb5fde10fe3754311 | F2_continuation | 0 | 28000 | conventional_vector | 0.694472 | 1.12497 | 1.14527 | 1.10467 | 0.040599 | in range | — | 0.831536 | held_out_both |
| 173 | 331283a2f8d85df54d57 | D3 | 0 | 8192 | conventional_vector | 0.694481 | 1.12494 | 1.15227 | 1.09761 | 0.054654 | in range | — | 0.773113 | held_out_both |
| 174 | 4207b762fb386c0e16eb | motion-s1 | 1 | 24000 | conventional_vector | 0.695476 | 1.12147 | 1.1504 | 1.09254 | 0.0578633 | in range | — | 0.794287 | held_out_both |
| 175 | 0e092a154cfdddd803f5 | H3 | 0 | 16384 | conventional_vector | 0.695851 | 1.12016 | 1.14836 | 1.09197 | 0.0563893 | in range | — | 0.827324 | held_out_both |
| 176 | de7ff8ee55cc9e7d207d | reference_nce8 | 0 | 24576 | conventional_vector | 0.696052 | 1.11946 | 1.14196 | 1.09696 | 0.0449971 | in range | 1.12292 | 0.836029 | held_out_both |
| 177 | edee4ad388e1baa2effb | F3 | 0 | 24576 | conventional_vector | 0.696185 | 1.119 | 1.14005 | 1.09795 | 0.0421003 | in range | 1.12884 | 0.834545 | held_out_both |
| 178 | 31b4295688c7ab40b6cd | X7 | 0 | 16384 | structured_vector | 0.696195 | 1.11896 | 1.16719 | 1.07073 | 0.0964553 | in range | — | 0.822225 | held_out_both |
| 179 | 213ce46fd9c313e1549c | reference-s1 | 1 | 24000 | conventional_vector | 0.696206 | 1.11892 | 1.14301 | 1.09484 | 0.0481782 | in range | — | 0.800294 | held_out_both |
| 180 | 1caa39ead26f30d54fbf | F1 | 0 | 24576 | conventional_vector | 0.696439 | 1.11811 | 1.15137 | 1.08485 | 0.0665234 | in range | — | 0.81155 | held_out_both |
| 181 | 034469fcd2c83c40b1c4 | motion | 0 | 24000 | conventional_vector | 0.696626 | 1.11746 | 1.14281 | 1.09211 | 0.0507011 | in range | — | 0.794123 | held_out_both |
| 182 | 7a91dd1a9fc90fc9fcd3 | L2 | 0 | 16384 | structured_vector | 0.696737 | 1.11707 | 1.14325 | 1.0909 | 0.0523495 | in range | — | 0.814537 | held_out_both |
| 183 | 32faf3e386971f77f13a | ref_s1 | 1 | 24576 | conventional_vector | 0.697276 | 1.11519 | 1.14623 | 1.08416 | 0.0620681 | in range | — | 0.789947 | held_out_both |
| 184 | f39a36fd9807f8f19407 | actions | 0 | 24000 | conventional_vector | 0.698251 | 1.11179 | 1.14758 | 1.076 | 0.0715819 | in range | — | 0.789177 | held_out_both |
| 185 | 988b6800c96d42f36432 | G5 | 0 | 24576 | conventional_vector | 0.698384 | 1.11133 | 1.13779 | 1.08487 | 0.052911 | in range | 1.13416 | 0.841734 | held_out_both |
| 186 | 90004018c3ca11148daf | F4 | 0 | 24576 | conventional_vector | 0.698487 | 1.11097 | 1.13022 | 1.09172 | 0.0385036 | in range | — | 0.828534 | held_out_both |
| 187 | 2a7136cb187f2e00b3c9 | F2_continuation | 0 | 32768 | conventional_vector | 0.698848 | 1.10971 | 1.13032 | 1.0891 | 0.0412166 | in range | — | 0.831073 | held_out_both |
| 188 | 2f22f59a8109247aa476 | G4 | 1 | 24576 | conventional_vector | 0.698947 | 1.10937 | 1.13242 | 1.08631 | 0.0461173 | in range | — | 0.834518 | held_out_both |
| 189 | ae61d9bb746a0a3555ae | G2 | 1 | 24576 | conventional_vector | 0.699248 | 1.10831 | 1.13693 | 1.0797 | 0.0572337 | in range | — | 0.833327 | held_out_both |
| 190 | beba65194ec9790a2373 | X5 | 0 | 22528 | conventional_vector | 0.699278 | 1.10821 | 1.13106 | 1.08537 | 0.0456886 | in range | — | 0.835884 | held_out_both |
| 191 | 60d3414aa9999d26020b | Y3 | 0 | 16384 | structured_vector | 0.699349 | 1.10796 | 1.12259 | 1.09334 | 0.0292467 | in range | — | 0.84865 | held_out_both |
| 192 | 2e9c4d98a47ccd8da94a | G7 | 0 | 24576 | conventional_vector | 0.699401 | 1.10778 | 1.13637 | 1.0792 | 0.0571684 | in range | — | 0.837083 | held_out_both |
| 193 | fbb36e47233e43ec3d2f | combined | 0 | 24000 | conventional_vector | 0.699485 | 1.10749 | 1.13751 | 1.07747 | 0.0600422 | in range | — | 0.796535 | held_out_both |
| 194 | 3482c9d0f65fb8c74c54 | Y1 | 0 | 16384 | structured_vector | 0.699565 | 1.10721 | 1.12878 | 1.08564 | 0.0431452 | in range | — | 0.829263 | held_out_both |
| 195 | 6b51d0f64c885d948012 | X5 | 0 | 24576 | conventional_vector | 0.699828 | 1.10629 | 1.12947 | 1.08311 | 0.0463575 | in range | — | 0.837983 | held_out_both |
| 196 | c501431f636f8c2dde1b | F2_continuation | 0 | 36000 | conventional_vector | 0.700506 | 1.10393 | 1.12446 | 1.08339 | 0.0410685 | in range | — | 0.826876 | held_out_both |
| 197 | d545389aab1574060ee1 | F2_continuation | 0 | 40000 | conventional_vector | 0.70081 | 1.10287 | 1.12401 | 1.08173 | 0.0422852 | in range | — | 0.828519 | held_out_both |
| 198 | 7682aeac3925e9db6237 | S1 | 0 | 16384 | structured_vector | 0.70106 | 1.102 | 1.1225 | 1.08149 | 0.0410157 | in range | — | 0.828961 | held_out_both |
| 199 | dbfed3e217ea39e563f5 | X8 | 0 | 22528 | structured_vector | 0.701207 | 1.10148 | 1.12557 | 1.0774 | 0.0481645 | in range | — | 0.850447 | held_out_both |
| 200 | ec65416b94b4395fee77 | H5 | 0 | 16384 | conventional_vector | 0.70137 | 1.10092 | 1.12304 | 1.0788 | 0.0442415 | in range | — | 0.830625 | held_out_both |
| 201 | cfc4f895cd634b58322a | G1 | 0 | 24576 | conventional_vector | 0.701514 | 1.10041 | 1.12933 | 1.0715 | 0.0578316 | in range | 1.07018 | 0.831828 | held_out_both |
| 202 | 6338a10580b32e204459 | X8 | 0 | 24576 | structured_vector | 0.701765 | 1.09954 | 1.12363 | 1.07544 | 0.0481857 | in range | 1.14035 | 0.851047 | held_out_both |
| 203 | de18cdc2d50d9747712f | F5 | 0 | 24576 | conventional_vector | 0.702077 | 1.09845 | 1.1272 | 1.0697 | 0.0574966 | in range | 1.13975 | 0.837976 | held_out_both |
| 204 | f24f6e98ab3bbff70268 | H2 | 0 | 24576 | conventional_vector | 0.702324 | 1.09759 | 1.12417 | 1.07101 | 0.0531601 | in range | — | 0.836936 | held_out_both |
| 205 | 2f14113c0a52f4690a42 | G6 | 0 | 24576 | conventional_vector | 0.702388 | 1.09736 | 1.12757 | 1.06716 | 0.0604057 | in range | 1.13118 | 0.836028 | held_out_both |
| 206 | 2dcf49e2dbdeb8d4ce9d | Y5 | 0 | 16384 | structured_vector | 0.70329 | 1.09422 | 1.12012 | 1.06832 | 0.0518077 | in range | — | 0.847278 | held_out_both |
| 207 | b4797f20281467138a48 | H1 | 0 | 24576 | conventional_vector | 0.703424 | 1.09375 | 1.12005 | 1.06746 | 0.0525863 | in range | — | 0.835427 | held_out_both |
| 208 | 40a1b642bcac83378430 | X7 | 0 | 22528 | structured_vector | 0.704724 | 1.08922 | 1.13666 | 1.04178 | 0.0948788 | in range | — | 0.828093 | held_out_both |
| 209 | 37acf9e722a0664f6d73 | X4 | 0 | 16384 | structured_vector | 0.704857 | 1.08875 | 1.11268 | 1.06483 | 0.0478551 | in range | — | 0.85104 | held_out_both |
| 210 | dca03eecb718b68f704e | Y6 | 0 | 16384 | structured_vector | 0.704932 | 1.08849 | 1.10923 | 1.06776 | 0.0414696 | in range | — | 0.85194 | held_out_both |
| 211 | 17beb6a981d697e76b11 | X7 | 0 | 24576 | structured_vector | 0.705052 | 1.08807 | 1.13574 | 1.0404 | 0.0953376 | in range | — | 0.828388 | held_out_both |
| 212 | 1c27e2029da14617e58d | H3 | 0 | 24576 | conventional_vector | 0.705138 | 1.08777 | 1.11421 | 1.06134 | 0.052866 | in range | — | 0.83093 | held_out_both |
| 213 | 7bc93bbf8a809d35f7da | strong-motion | 0 | 20000 | conventional_vector | 0.705925 | 1.08503 | 1.11375 | 1.05631 | 0.0574386 | in range | — | 0.801356 | held_out_both |
| 214 | 1fc7ec65bda112aae76b | Y4 | 0 | 16384 | structured_vector | 0.706031 | 1.08466 | 1.10403 | 1.0653 | 0.0387295 | in range | — | 0.848779 | held_out_both |
| 215 | bd4e55198eee0d676111 | L1 | 0 | 24576 | conventional_vector | 0.707263 | 1.08036 | 1.10531 | 1.05542 | 0.0498891 | in range | — | 0.822812 | held_out_both |
| 216 | 15dc3d1a11162127eec2 | T5 | 0 | 16384 | structured_vector | 0.707269 | 1.08034 | 1.10185 | 1.05884 | 0.0430067 | in range | — | 0.845195 | held_out_both |
| 217 | d90cc17e9db87646471c | H5 | 0 | 24576 | conventional_vector | 0.707334 | 1.08012 | 1.10191 | 1.05832 | 0.0435885 | in range | — | 0.838888 | held_out_both |
| 218 | bf79ba83fabd4eef9fd7 | S2 | 0 | 16384 | structured_vector | 0.70752 | 1.07947 | 1.11107 | 1.04786 | 0.0632048 | in range | — | 0.844292 | held_out_both |
| 219 | a7d7d0446ab8bdb6043f | Y3 | 0 | 22528 | structured_vector | 0.708702 | 1.07534 | 1.08779 | 1.0629 | 0.024882 | in range | — | 0.851658 | held_out_both |
| 220 | e466b449dce5988ca441 | L4 | 0 | 16384 | structured_vector | 0.708814 | 1.07495 | 1.10445 | 1.04545 | 0.0589993 | in range | — | 0.826098 | held_out_both |
| 221 | bdf1270cd717d129612c | reference_campaign | 0 | 24576 | conventional_vector | 0.709085 | 1.07401 | 1.10114 | 1.04688 | 0.0542571 | in range | — | 0.794591 | held_out_both |
| 222 | 6ae1c3bf253bc1514190 | Y3 | 0 | 24576 | structured_vector | 0.709108 | 1.07393 | 1.08651 | 1.06135 | 0.0251602 | in range | — | 0.851351 | held_out_both |
| 223 | 9e01a1fcce01dba0c7c3 | S3 | 0 | 16384 | structured_vector | 0.709341 | 1.07312 | 1.0972 | 1.04904 | 0.0481598 | in range | — | 0.839183 | held_out_both |
| 224 | 143917bdb08df3ec966f | S1 | 0 | 24576 | structured_vector | 0.709354 | 1.07307 | 1.0945 | 1.05164 | 0.0428554 | in range | — | 0.838284 | held_out_both |
| 225 | f04090b31a1303403382 | T1 | 0 | 16384 | structured_vector | 0.709902 | 1.07116 | 1.08864 | 1.05368 | 0.0349628 | in range | — | 0.843233 | held_out_both |
| 226 | 3b15804e5b4c57f4d1da | Y5 | 0 | 22528 | structured_vector | 0.712519 | 1.06203 | 1.08469 | 1.03938 | 0.0453053 | in range | — | 0.861397 | held_out_both |
| 227 | 98582c476db5026fcbf3 | Y5 | 0 | 24576 | structured_vector | 0.713107 | 1.05998 | 1.08256 | 1.03741 | 0.0451467 | in range | 0.999177 | 0.86094 | held_out_both |
| 228 | 1e786ee29006105ac120 | Y4 | 0 | 22528 | structured_vector | 0.713844 | 1.05741 | 1.075 | 1.03982 | 0.0351755 | in range | — | 0.857198 | held_out_both |
| 229 | 76e00720d5c8b09bb7b8 | X4 | 0 | 22528 | structured_vector | 0.714185 | 1.05622 | 1.07781 | 1.03463 | 0.0431855 | in range | — | 0.859889 | held_out_both |
| 230 | ebd7e3414b0013eee0b0 | reference_campaign | 0 | 32768 | conventional_vector | 0.71438 | 1.05554 | 1.08121 | 1.02987 | 0.0513398 | in range | — | 0.796994 | held_out_both |
| 231 | ba785817fbaa5aae8514 | Y6 | 0 | 22528 | structured_vector | 0.714392 | 1.0555 | 1.07351 | 1.03749 | 0.0360281 | in range | — | 0.860198 | held_out_both |
| 232 | 4695f46c882066a16a5c | Y4 | 0 | 24576 | structured_vector | 0.71451 | 1.05509 | 1.07242 | 1.03775 | 0.0346696 | in range | — | 0.858252 | held_out_both |
| 233 | 53a66e1d5600f9818172 | X4 | 0 | 24576 | structured_vector | 0.714664 | 1.05455 | 1.07615 | 1.03295 | 0.0431948 | in range | 1.01459 | 0.858836 | held_out_both |
| 234 | 5f298fc8cb0d0feac91b | T5 | 0 | 22528 | structured_vector | 0.714786 | 1.05413 | 1.07624 | 1.03201 | 0.0442337 | in range | — | 0.849231 | held_out_both |
| 235 | 5821a522aeeed243f0f5 | Y6 | 0 | 24576 | structured_vector | 0.714951 | 1.05355 | 1.07168 | 1.03543 | 0.036248 | in range | — | 0.860497 | held_out_both |
| 236 | 505864216381ea1ce4aa | L1 | 0 | 32768 | conventional_vector | 0.715007 | 1.05336 | 1.07539 | 1.03132 | 0.0440726 | in range | — | 0.819058 | held_out_both |
| 237 | 221e8c840a6d64244c65 | T5 | 0 | 24576 | structured_vector | 0.71528 | 1.0524 | 1.07468 | 1.03013 | 0.0445498 | in range | 1.08617 | 0.849234 | held_out_both |
| 238 | 1831ab38c21acd4b1406 | S2 | 0 | 24576 | structured_vector | 0.715359 | 1.05213 | 1.08253 | 1.02172 | 0.0608112 | in range | — | 0.844889 | held_out_both |
| 239 | 22aaad00482688b94d63 | T4 | 0 | 8192 | structured_vector | 0.716584 | 1.04786 | 1.06743 | 1.02829 | 0.0391422 | in range | — | 0.806149 | held_out_both |
| 240 | 83170794df9c9c958f71 | T1 | 0 | 22528 | structured_vector | 0.716601 | 1.0478 | 1.06718 | 1.02842 | 0.0387584 | in range | — | 0.849848 | held_out_both |
| 241 | f62d8a373ce9c9bf3dab | T6 | 0 | 8192 | structured_vector | 0.716787 | 1.04715 | 1.07023 | 1.02407 | 0.0461658 | in range | — | 0.811241 | held_out_both |
| 242 | 78419d089f67764cf702 | T1 | 0 | 24576 | structured_vector | 0.716946 | 1.0466 | 1.06603 | 1.02716 | 0.0388736 | in range | 1.03035 | 0.852255 | held_out_both |
| 243 | fa1c236900a3b0a201c3 | L3 | 0 | 8192 | structured_vector | 0.717049 | 1.04623 | 1.0653 | 1.02717 | 0.0381261 | in range | — | 0.804793 | held_out_both |
| 244 | 894178eafa00b19f4231 | S3 | 0 | 24576 | structured_vector | 0.717192 | 1.04574 | 1.0694 | 1.02207 | 0.0473246 | in range | — | 0.847751 | held_out_both |
| 245 | d4fb715a43dcfe0a1ec8 | strong-motion | 0 | 30000 | conventional_vector | 0.717726 | 1.04387 | 1.07428 | 1.01346 | 0.0608205 | in range | — | 0.801357 | held_out_both |
| 246 | 3fcc5010e3ab341c0448 | L2 | 0 | 24576 | structured_vector | 0.719324 | 1.0383 | 1.06344 | 1.01317 | 0.0502744 | in range | — | 0.835411 | held_out_both |
| 247 | 41e238e7ef8f9d06f9b1 | strong | 0 | 40000 | conventional_vector | 0.719934 | 1.03617 | 1.06517 | 1.00718 | 0.0579833 | in range | 0.982441 | 0.802121 | held_out_both |
| 248 | d211c29c4bcb20c0a368 | Y1 | 0 | 24576 | structured_vector | 0.720767 | 1.03327 | 1.05563 | 1.01091 | 0.0447156 | in range | — | 0.842627 | held_out_both |
| 249 | a0018b8d869a3bec388b | strong-motion | 0 | 40000 | conventional_vector | 0.721195 | 1.03178 | 1.06249 | 1.00107 | 0.0614256 | in range | — | 0.794609 | held_out_both |
| 250 | caae166bfd4d6a7df246 | Z4 | 0 | 4096 | persistent_spatial_cnn | 0.724357 | 1.02075 | 1.03482 | 1.00668 | 0.0281364 | in range | — | 0.751816 | held_out_both |
| 251 | 909e3cb57e4613c3bb30 | X3 | 0 | 4096 | persistent_spatial_cnn | 0.724476 | 1.02033 | 1.03743 | 1.00324 | 0.0341885 | in range | — | 0.784572 | held_out_both |
| 252 | b0b52b13acea5471c735 | L2 | 0 | 32768 | structured_vector | 0.725011 | 1.01847 | 1.04361 | 0.993329 | 0.0502789 | in range | — | 0.838576 | held_out_both |
| 253 | a44003f4289a93fd5054 | L4 | 0 | 24576 | structured_vector | 0.72504 | 1.01837 | 1.04258 | 0.994154 | 0.0484284 | in range | — | 0.841594 | held_out_both |
| 254 | fe673881e04dee44c525 | X2 | 0 | 4096 | persistent_spatial_cnn | 0.725507 | 1.01674 | 1.02763 | 1.00585 | 0.0217768 | in range | — | 0.770862 | held_out_both |
| 255 | 0cd50554bcacbd293881 | Y1 | 0 | 32768 | structured_vector | 0.7256 | 1.01642 | 1.04081 | 0.992023 | 0.0487861 | in range | — | 0.839924 | held_out_both |
| 256 | 63c0d50705094818499d | T2 | 0 | 8192 | structured_vector | 0.726281 | 1.01404 | 1.03037 | 0.99771 | 0.0326595 | in range | — | 0.809134 | held_out_both |
| 257 | 963b836d0213460bf147 | L4 | 0 | 32768 | structured_vector | 0.729721 | 1.00204 | 1.0242 | 0.979879 | 0.0443256 | in range | — | 0.84263 | held_out_both |
| 258 | e3a09c8ec3574e12c7a5 | Y8 | 0 | 16384 | structured_vector | 0.730638 | 0.998845 | 1.01442 | 0.983267 | 0.0311562 | in range | — | 0.862442 | held_out_both |
| 259 | 0c09b97a91c5627f3abf | L1 | 0 | 49152 | conventional_vector | 0.731061 | 0.997369 | 1.01837 | 0.97637 | 0.0419993 | in range | — | 0.812009 | held_out_both |
| 260 | c91c9e2f2749deac7af8 | X6 | 0 | 16384 | structured_vector | 0.731737 | 0.995012 | 1.03091 | 0.959112 | 0.0717991 | in range | — | 0.840977 | held_out_both |
| 261 | 88a4129db9cad6106061 | Y8 | 0 | 22528 | structured_vector | 0.737213 | 0.975917 | 0.992112 | 0.959722 | 0.0323905 | in range | — | 0.86605 | held_out_both |
| 262 | ce07d36339dd41468d3f | Y8 | 0 | 24576 | structured_vector | 0.737689 | 0.974255 | 0.990377 | 0.958134 | 0.0322427 | in range | 0.988016 | 0.866808 | held_out_both |
| 263 | 6e99f3573d6b0d674d48 | Y1 | 0 | 45056 | structured_vector | 0.737788 | 0.973911 | 0.997551 | 0.95027 | 0.0472817 | in range | — | 0.831059 | held_out_both |
| 264 | b06e958c1358af605d8a | X6 | 0 | 22528 | structured_vector | 0.739023 | 0.969603 | 1.00401 | 0.935199 | 0.068807 | in range | — | 0.853286 | held_out_both |
| 265 | 549ffd499aab43f10af9 | Z1 | 0 | 4096 | persistent_spatial_cnn | 0.739191 | 0.969017 | 0.977457 | 0.960578 | 0.0168787 | in range | — | 0.788309 | held_out_both |
| 266 | 06c3718858492117304d | Y7 | 0 | 4096 | persistent_spatial_cnn | 0.739528 | 0.967841 | 0.972979 | 0.962703 | 0.0102753 | in range | — | 0.785012 | held_out_both |
| 267 | 980d785f1682c934ef01 | L2 | 0 | 49152 | structured_vector | 0.739556 | 0.967743 | 0.990969 | 0.944516 | 0.0464521 | in range | — | 0.830024 | held_out_both |
| 268 | 792227a0fb32bddb163f | X6 | 0 | 24576 | structured_vector | 0.739591 | 0.967621 | 1.00191 | 0.933329 | 0.0685846 | in range | 0.9664 | 0.851336 | held_out_both |
| 269 | 24a7dd11da87dfec22b8 | L3 | 0 | 16384 | structured_vector | 0.739901 | 0.966541 | 0.987632 | 0.94545 | 0.0421822 | in range | — | 0.833467 | held_out_both |
| 270 | ca54c00ec7201bb90859 | T4 | 0 | 16384 | structured_vector | 0.741868 | 0.959681 | 0.976827 | 0.942536 | 0.0342911 | in range | — | 0.846843 | held_out_both |
| 271 | 8280aafa8738d52ce889 | Z2 | 0 | 4096 | persistent_spatial_cnn | 0.744672 | 0.949902 | 0.957484 | 0.942319 | 0.0151653 | in range | — | 0.791004 | held_out_both |
| 272 | fba6fb08d51135ea9cdb | T6 | 0 | 16384 | structured_vector | 0.744836 | 0.949329 | 0.966862 | 0.931796 | 0.0350662 | in range | — | 0.842192 | held_out_both |
| 273 | 3564ed30ff2f4c149b6f | L3 | 0 | 24576 | structured_vector | 0.745289 | 0.947751 | 0.968568 | 0.926934 | 0.0416332 | in range | — | 0.840086 | held_out_both |
| 274 | 025b38a4e48b8035a4ed | L1 | 0 | 65536 | conventional_vector | 0.745428 | 0.947266 | 0.968518 | 0.926014 | 0.0425046 | in range | — | 0.806771 | held_out_both |
| 275 | e3d0ee4fb750c8ceeb3d | T4 | 0 | 22528 | structured_vector | 0.745681 | 0.946385 | 0.962094 | 0.930676 | 0.0314179 | in range | — | 0.852848 | held_out_both |
| 276 | 44f81664137af94f46af | L4 | 0 | 49152 | structured_vector | 0.745951 | 0.945441 | 0.96905 | 0.921833 | 0.0472175 | in range | — | 0.840393 | held_out_both |
| 277 | 45c84e811d1a8f775006 | T4 | 0 | 24576 | structured_vector | 0.746249 | 0.944404 | 0.960118 | 0.92869 | 0.0314284 | in range | 0.991006 | 0.852999 | held_out_both |
| 278 | 4f183a54411cfe01a16e | T2 | 0 | 16384 | structured_vector | 0.747051 | 0.941607 | 0.95993 | 0.923283 | 0.0366477 | in range | — | 0.840681 | held_out_both |
| 279 | 97de786778d6968db7cb | L3 | 0 | 32768 | structured_vector | 0.747568 | 0.939801 | 0.959649 | 0.919954 | 0.0396957 | in range | — | 0.838876 | held_out_both |
| 280 | 6eabf3c153441fe1a827 | T6 | 0 | 22528 | structured_vector | 0.747604 | 0.939676 | 0.954432 | 0.92492 | 0.0295129 | in range | — | 0.841894 | held_out_both |
| 281 | 0bfc9fdb7136ac0f9087 | T6 | 0 | 24576 | structured_vector | 0.748215 | 0.937547 | 0.952252 | 0.922841 | 0.0294112 | in range | — | 0.841743 | held_out_both |
| 282 | 45fbda34fd8395b69a31 | T2 | 0 | 22528 | structured_vector | 0.749539 | 0.932929 | 0.950165 | 0.915692 | 0.0344734 | in range | — | 0.848643 | held_out_both |
| 283 | 608fb75225d821ac6069 | T2 | 0 | 24576 | structured_vector | 0.749893 | 0.931695 | 0.948834 | 0.914557 | 0.0342766 | in range | — | 0.846088 | held_out_both |
| 284 | d95660d972184e4e78d2 | L1 | 0 | 81920 | conventional_vector | 0.750245 | 0.930466 | 0.950884 | 0.910048 | 0.0408367 | in range | — | 0.797902 | held_out_both |
| 285 | 3c9e6a5498cf54938f05 | L2 | 0 | 65536 | structured_vector | 0.750437 | 0.929797 | 0.952322 | 0.907273 | 0.0450487 | in range | — | 0.818762 | held_out_both |
| 286 | 888ab4f0ef04ad1af15a | L1 | 0 | 98304 | conventional_vector | 0.750668 | 0.928992 | 0.948981 | 0.909002 | 0.0399789 | in range | — | 0.798798 | held_out_both |
| 287 | 1a1b22fdd13ad1864c46 | L1 | 0 | 100000 | conventional_vector | 0.750719 | 0.928816 | 0.948796 | 0.908836 | 0.0399604 | in range | — | 0.798947 | held_out_both |
| 288 | 2fd4336c79430b4c9a5a | Z3 | 0 | 8192 | persistent_spatial_cnn | 0.75257 | 0.922358 | 0.944061 | 0.900655 | 0.0434059 | in range | — | 0.794158 | held_out_both |
| 289 | a4a96eb48584163e6a9e | L3 | 0 | 49152 | structured_vector | 0.753319 | 0.919746 | 0.934888 | 0.904604 | 0.0302844 | in range | — | 0.822976 | held_out_both |
| 290 | cdb761abaaa38908374c | L2 | 0 | 81920 | structured_vector | 0.753428 | 0.919368 | 0.9411 | 0.897635 | 0.0434645 | in range | — | 0.813349 | held_out_both |
| 291 | b375b38779a57fd74619 | L2 | 0 | 90112 | structured_vector | 0.75425 | 0.916499 | 0.937981 | 0.895017 | 0.0429643 | in range | — | 0.813795 | held_out_both |
| 292 | 74ed19406c191016b576 | X1 | 0 | 8192 | persistent_spatial_cnn | 0.755891 | 0.910778 | 0.926158 | 0.895398 | 0.0307597 | in range | — | 0.783061 | held_out_both |
| 293 | 0b1c69cc62791a358b21 | L4 | 0 | 65536 | structured_vector | 0.756243 | 0.909549 | 0.933927 | 0.885171 | 0.0487562 | in range | — | 0.83349 | held_out_both |
| 294 | d2eb18425fc474477dda | Y7 | 0 | 8192 | persistent_spatial_cnn | 0.756622 | 0.908229 | 0.925506 | 0.890953 | 0.0345536 | in range | — | 0.817423 | held_out_both |
| 295 | 2f902d3fa7ab4f5cd86e | L4 | 0 | 81920 | structured_vector | 0.758698 | 0.900988 | 0.92447 | 0.877505 | 0.0469657 | in range | — | 0.832582 | held_out_both |
| 296 | bb20f5a3b0f1ab856e67 | L4 | 0 | 88064 | structured_vector | 0.759846 | 0.896986 | 0.920629 | 0.873343 | 0.0472857 | in range | — | 0.831682 | held_out_both |
| 297 | 6666ebe8522c6f1e242d | L3 | 0 | 65536 | structured_vector | 0.759855 | 0.896954 | 0.910021 | 0.883886 | 0.0261352 | in range | — | 0.818467 | held_out_both |
| 298 | 8adcc08f695e51cb3d4c | Z1 | 0 | 8192 | persistent_spatial_cnn | 0.760359 | 0.895194 | 0.914213 | 0.876176 | 0.0380366 | in range | — | 0.821661 | held_out_both |
| 299 | 55a390a280e3b1bc25b6 | L3 | 0 | 81920 | structured_vector | 0.7621 | 0.889123 | 0.902449 | 0.875798 | 0.0266508 | in range | — | 0.815306 | held_out_both |
| 300 | 7566b4ece6e591222f62 | L3 | 0 | 94208 | structured_vector | 0.762397 | 0.888089 | 0.901335 | 0.874844 | 0.0264904 | in range | — | 0.8132 | held_out_both |
| 301 | 539956ede96041eea029 | Z2 | 0 | 8192 | persistent_spatial_cnn | 0.763015 | 0.885933 | 0.902463 | 0.869403 | 0.0330601 | in range | — | 0.813081 | held_out_both |
| 302 | 47cc27765668cc7a2520 | X3 | 0 | 8192 | persistent_spatial_cnn | 0.765083 | 0.878721 | 0.896171 | 0.861271 | 0.0349 | in range | — | 0.815487 | held_out_both |
| 303 | b401ab867b9e91664317 | X1 | 0 | 16384 | persistent_spatial_cnn | 0.766268 | 0.874587 | 0.890849 | 0.858325 | 0.0325238 | in range | — | 0.832887 | held_out_both |
| 304 | 55d3637eaa53a8a4ed2d | Z2 | 0 | 16384 | persistent_spatial_cnn | 0.766796 | 0.872746 | 0.890577 | 0.854915 | 0.0356623 | in range | — | 0.85346 | held_out_both |
| 305 | 1f631731b4af24baedcd | X1 | 0 | 22528 | persistent_spatial_cnn | 0.766838 | 0.872601 | 0.887084 | 0.858118 | 0.0289661 | in range | — | 0.848646 | held_out_both |
| 306 | 428b17ad23f490bf30ba | Y2 | 0 | 8192 | persistent_spatial_cnn | 0.767241 | 0.871196 | 0.890062 | 0.85233 | 0.0377328 | in range | — | 0.799288 | held_out_both |
| 307 | c459d24b7bbf9c755119 | X1 | 0 | 24576 | persistent_spatial_cnn | 0.767274 | 0.871082 | 0.885596 | 0.856567 | 0.0290295 | in range | 0.778523 | 0.849998 | held_out_both |
| 308 | 2ec21379cf1929b34cae | Z2 | 0 | 22528 | persistent_spatial_cnn | 0.769221 | 0.864289 | 0.881795 | 0.846784 | 0.035011 | in range | — | 0.862473 | held_out_both |
| 309 | 59e9dc77d4ae8ed49952 | Z2 | 0 | 24576 | persistent_spatial_cnn | 0.769453 | 0.863481 | 0.880747 | 0.846215 | 0.0345321 | in range | 0.906408 | 0.862775 | held_out_both |
| 310 | 3bd6d9b21e96fd3e4753 | Y2 | 0 | 16384 | persistent_spatial_cnn | 0.772106 | 0.854228 | 0.866854 | 0.841603 | 0.0252503 | in range | — | 0.851051 | held_out_both |
| 311 | b63eed1fcc163a6734f7 | Y7 | 0 | 16384 | persistent_spatial_cnn | 0.773036 | 0.850987 | 0.867209 | 0.834766 | 0.0324431 | in range | — | 0.853467 | held_out_both |
| 312 | 0b0ac91f025d1a9c5e04 | Z1 | 0 | 16384 | persistent_spatial_cnn | 0.773875 | 0.848058 | 0.864726 | 0.83139 | 0.0333359 | in range | — | 0.858116 | held_out_both |
| 313 | 83474b8999711c102932 | Y2 | 0 | 22528 | persistent_spatial_cnn | 0.773893 | 0.847998 | 0.85887 | 0.837125 | 0.0217453 | in range | — | 0.863504 | held_out_both |
| 314 | c06d7ead06ec0791c910 | Y2 | 0 | 24576 | persistent_spatial_cnn | 0.773952 | 0.847791 | 0.858479 | 0.837102 | 0.021377 | in range | 0.750919 | 0.863654 | held_out_both |
| 315 | 5f3a4f0f66d6dbfab62d | Y7 | 0 | 22528 | persistent_spatial_cnn | 0.775172 | 0.843537 | 0.857919 | 0.829155 | 0.0287636 | in range | — | 0.861715 | held_out_both |
| 316 | ff7ffd1767dc6b35d0ea | Y7 | 0 | 24576 | persistent_spatial_cnn | 0.775536 | 0.842267 | 0.856574 | 0.827959 | 0.028615 | in range | 0.91829 | 0.860361 | held_out_both |
| 317 | 0a4ab50651288f1ca630 | X3 | 0 | 16384 | persistent_spatial_cnn | 0.776426 | 0.839164 | 0.85683 | 0.821498 | 0.0353313 | in range | — | 0.851495 | held_out_both |
| 318 | c67a9f387f2f159e73ce | Z1 | 0 | 22528 | persistent_spatial_cnn | 0.777812 | 0.83433 | 0.848861 | 0.8198 | 0.0290604 | in range | — | 0.866377 | held_out_both |
| 319 | 93a6b57ed34ab1e89b0b | Z1 | 0 | 24576 | persistent_spatial_cnn | 0.77816 | 0.833117 | 0.847407 | 0.818827 | 0.0285806 | in range | 0.893708 | 0.866826 | held_out_both |
| 320 | c9ad0a50c046ba323593 | X3 | 0 | 22528 | persistent_spatial_cnn | 0.77863 | 0.831477 | 0.848675 | 0.814279 | 0.0343967 | in range | — | 0.863514 | held_out_both |
| 321 | 2b93106b159f8da6ac35 | Z3 | 0 | 16384 | persistent_spatial_cnn | 0.778858 | 0.830681 | 0.841775 | 0.819587 | 0.022188 | in range | — | 0.840251 | held_out_both |
| 322 | 7dbdd459dab8eb36e3b3 | X3 | 0 | 24576 | persistent_spatial_cnn | 0.778926 | 0.830446 | 0.847536 | 0.813355 | 0.0341812 | above range | 0.820606 | 0.86532 | held_out_both |
| 323 | 3d93522f12c3ca61b5c6 | Z4 | 0 | 8192 | persistent_spatial_cnn | 0.779265 | 0.829261 | 0.845369 | 0.813152 | 0.0322171 | above range | — | 0.792512 | held_out_both |
| 324 | d593fda8e166e8393eb0 | Z3 | 0 | 22528 | persistent_spatial_cnn | 0.781733 | 0.820656 | 0.831368 | 0.809944 | 0.0214241 | above range | — | 0.853309 | held_out_both |
| 325 | 0a858aa55d9d7d5209dc | Z3 | 0 | 24576 | persistent_spatial_cnn | 0.78232 | 0.818609 | 0.82899 | 0.808228 | 0.0207618 | above range | — | 0.852863 | held_out_both |
| 326 | 7074a918f5af9e21eede | Z4 | 0 | 16384 | persistent_spatial_cnn | 0.804449 | 0.741436 | 0.760357 | 0.722514 | 0.0378428 | above range | — | 0.836639 | held_out_both |
| 327 | 8792138989ddf059f78e | Z4 | 0 | 22528 | persistent_spatial_cnn | 0.810005 | 0.722058 | 0.738436 | 0.705679 | 0.0327571 | above range | — | 0.84745 | held_out_both |
| 328 | 7e88b4ed5c1016ca8c1d | Z4 | 0 | 24576 | persistent_spatial_cnn | 0.810516 | 0.720276 | 0.736531 | 0.704021 | 0.0325095 | above range | — | 0.850607 | held_out_both |

## In-range held-out leaders

| rank | checkpoint_id | model | seed | updates | architecture_family | encoded_temporal_variance_ratio | estimated_official_score | screen_estimated_official_score | confirm_estimated_official_score | split_score_gap | extrapolation | official_score | retrieval | coverage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 165 | e3a6ec3987efa8675b32 | F2 | 0 | 24576 | conventional_vector | 0.692148 | 1.13307 | 1.15276 | 1.11339 | 0.0393768 | in range | 1.1088 | 0.833022 | held_out_both |
| 166 | 95ca8aa6fde2eff74a64 | G1 | 0 | 16384 | conventional_vector | 0.692455 | 1.132 | 1.16273 | 1.10127 | 0.0614603 | in range | — | 0.82806 | held_out_both |
| 167 | 32e2ef1ef715cdc16126 | nce8_s1 | 1 | 24576 | conventional_vector | 0.692881 | 1.13052 | 1.15152 | 1.10952 | 0.041991 | in range | — | 0.837087 | held_out_both |
| 168 | e3ad810128d6a62fe06d | F5 | 0 | 16384 | conventional_vector | 0.693172 | 1.12951 | 1.15933 | 1.09968 | 0.0596464 | in range | — | 0.826268 | held_out_both |
| 169 | f736324c33b472af7466 | H1 | 0 | 16384 | conventional_vector | 0.693748 | 1.1275 | 1.1554 | 1.09959 | 0.0558162 | in range | — | 0.824015 | held_out_both |
| 170 | 50711c021f5143e8354a | G6 | 0 | 16384 | conventional_vector | 0.694076 | 1.12635 | 1.15604 | 1.09666 | 0.0593843 | in range | — | 0.828527 | held_out_both |
| 171 | 93fe210d33ab5c629bad | H2 | 0 | 16384 | conventional_vector | 0.694435 | 1.1251 | 1.15266 | 1.09754 | 0.055115 | in range | — | 0.830181 | held_out_both |
| 172 | 1ffcb5fde10fe3754311 | F2_continuation | 0 | 28000 | conventional_vector | 0.694472 | 1.12497 | 1.14527 | 1.10467 | 0.040599 | in range | — | 0.831536 | held_out_both |
| 173 | 331283a2f8d85df54d57 | D3 | 0 | 8192 | conventional_vector | 0.694481 | 1.12494 | 1.15227 | 1.09761 | 0.054654 | in range | — | 0.773113 | held_out_both |
| 174 | 4207b762fb386c0e16eb | motion-s1 | 1 | 24000 | conventional_vector | 0.695476 | 1.12147 | 1.1504 | 1.09254 | 0.0578633 | in range | — | 0.794287 | held_out_both |
| 175 | 0e092a154cfdddd803f5 | H3 | 0 | 16384 | conventional_vector | 0.695851 | 1.12016 | 1.14836 | 1.09197 | 0.0563893 | in range | — | 0.827324 | held_out_both |
| 176 | de7ff8ee55cc9e7d207d | reference_nce8 | 0 | 24576 | conventional_vector | 0.696052 | 1.11946 | 1.14196 | 1.09696 | 0.0449971 | in range | 1.12292 | 0.836029 | held_out_both |
| 177 | edee4ad388e1baa2effb | F3 | 0 | 24576 | conventional_vector | 0.696185 | 1.119 | 1.14005 | 1.09795 | 0.0421003 | in range | 1.12884 | 0.834545 | held_out_both |
| 178 | 31b4295688c7ab40b6cd | X7 | 0 | 16384 | structured_vector | 0.696195 | 1.11896 | 1.16719 | 1.07073 | 0.0964553 | in range | — | 0.822225 | held_out_both |
| 179 | 213ce46fd9c313e1549c | reference-s1 | 1 | 24000 | conventional_vector | 0.696206 | 1.11892 | 1.14301 | 1.09484 | 0.0481782 | in range | — | 0.800294 | held_out_both |
| 180 | 1caa39ead26f30d54fbf | F1 | 0 | 24576 | conventional_vector | 0.696439 | 1.11811 | 1.15137 | 1.08485 | 0.0665234 | in range | — | 0.81155 | held_out_both |
| 181 | 034469fcd2c83c40b1c4 | motion | 0 | 24000 | conventional_vector | 0.696626 | 1.11746 | 1.14281 | 1.09211 | 0.0507011 | in range | — | 0.794123 | held_out_both |
| 182 | 7a91dd1a9fc90fc9fcd3 | L2 | 0 | 16384 | structured_vector | 0.696737 | 1.11707 | 1.14325 | 1.0909 | 0.0523495 | in range | — | 0.814537 | held_out_both |
| 183 | 32faf3e386971f77f13a | ref_s1 | 1 | 24576 | conventional_vector | 0.697276 | 1.11519 | 1.14623 | 1.08416 | 0.0620681 | in range | — | 0.789947 | held_out_both |
| 184 | f39a36fd9807f8f19407 | actions | 0 | 24000 | conventional_vector | 0.698251 | 1.11179 | 1.14758 | 1.076 | 0.0715819 | in range | — | 0.789177 | held_out_both |
| 185 | 988b6800c96d42f36432 | G5 | 0 | 24576 | conventional_vector | 0.698384 | 1.11133 | 1.13779 | 1.08487 | 0.052911 | in range | 1.13416 | 0.841734 | held_out_both |
| 186 | 90004018c3ca11148daf | F4 | 0 | 24576 | conventional_vector | 0.698487 | 1.11097 | 1.13022 | 1.09172 | 0.0385036 | in range | — | 0.828534 | held_out_both |
| 187 | 2a7136cb187f2e00b3c9 | F2_continuation | 0 | 32768 | conventional_vector | 0.698848 | 1.10971 | 1.13032 | 1.0891 | 0.0412166 | in range | — | 0.831073 | held_out_both |
| 188 | 2f22f59a8109247aa476 | G4 | 1 | 24576 | conventional_vector | 0.698947 | 1.10937 | 1.13242 | 1.08631 | 0.0461173 | in range | — | 0.834518 | held_out_both |
| 189 | ae61d9bb746a0a3555ae | G2 | 1 | 24576 | conventional_vector | 0.699248 | 1.10831 | 1.13693 | 1.0797 | 0.0572337 | in range | — | 0.833327 | held_out_both |
| 190 | beba65194ec9790a2373 | X5 | 0 | 22528 | conventional_vector | 0.699278 | 1.10821 | 1.13106 | 1.08537 | 0.0456886 | in range | — | 0.835884 | held_out_both |
| 191 | 60d3414aa9999d26020b | Y3 | 0 | 16384 | structured_vector | 0.699349 | 1.10796 | 1.12259 | 1.09334 | 0.0292467 | in range | — | 0.84865 | held_out_both |
| 192 | 2e9c4d98a47ccd8da94a | G7 | 0 | 24576 | conventional_vector | 0.699401 | 1.10778 | 1.13637 | 1.0792 | 0.0571684 | in range | — | 0.837083 | held_out_both |
| 193 | fbb36e47233e43ec3d2f | combined | 0 | 24000 | conventional_vector | 0.699485 | 1.10749 | 1.13751 | 1.07747 | 0.0600422 | in range | — | 0.796535 | held_out_both |
| 194 | 3482c9d0f65fb8c74c54 | Y1 | 0 | 16384 | structured_vector | 0.699565 | 1.10721 | 1.12878 | 1.08564 | 0.0431452 | in range | — | 0.829263 | held_out_both |
| 195 | 6b51d0f64c885d948012 | X5 | 0 | 24576 | conventional_vector | 0.699828 | 1.10629 | 1.12947 | 1.08311 | 0.0463575 | in range | — | 0.837983 | held_out_both |
| 196 | c501431f636f8c2dde1b | F2_continuation | 0 | 36000 | conventional_vector | 0.700506 | 1.10393 | 1.12446 | 1.08339 | 0.0410685 | in range | — | 0.826876 | held_out_both |
| 197 | d545389aab1574060ee1 | F2_continuation | 0 | 40000 | conventional_vector | 0.70081 | 1.10287 | 1.12401 | 1.08173 | 0.0422852 | in range | — | 0.828519 | held_out_both |
| 198 | 7682aeac3925e9db6237 | S1 | 0 | 16384 | structured_vector | 0.70106 | 1.102 | 1.1225 | 1.08149 | 0.0410157 | in range | — | 0.828961 | held_out_both |
| 199 | dbfed3e217ea39e563f5 | X8 | 0 | 22528 | structured_vector | 0.701207 | 1.10148 | 1.12557 | 1.0774 | 0.0481645 | in range | — | 0.850447 | held_out_both |
| 200 | ec65416b94b4395fee77 | H5 | 0 | 16384 | conventional_vector | 0.70137 | 1.10092 | 1.12304 | 1.0788 | 0.0442415 | in range | — | 0.830625 | held_out_both |
| 201 | cfc4f895cd634b58322a | G1 | 0 | 24576 | conventional_vector | 0.701514 | 1.10041 | 1.12933 | 1.0715 | 0.0578316 | in range | 1.07018 | 0.831828 | held_out_both |
| 202 | 6338a10580b32e204459 | X8 | 0 | 24576 | structured_vector | 0.701765 | 1.09954 | 1.12363 | 1.07544 | 0.0481857 | in range | 1.14035 | 0.851047 | held_out_both |
| 203 | de18cdc2d50d9747712f | F5 | 0 | 24576 | conventional_vector | 0.702077 | 1.09845 | 1.1272 | 1.0697 | 0.0574966 | in range | 1.13975 | 0.837976 | held_out_both |
| 204 | f24f6e98ab3bbff70268 | H2 | 0 | 24576 | conventional_vector | 0.702324 | 1.09759 | 1.12417 | 1.07101 | 0.0531601 | in range | — | 0.836936 | held_out_both |
| 205 | 2f14113c0a52f4690a42 | G6 | 0 | 24576 | conventional_vector | 0.702388 | 1.09736 | 1.12757 | 1.06716 | 0.0604057 | in range | 1.13118 | 0.836028 | held_out_both |
| 206 | 2dcf49e2dbdeb8d4ce9d | Y5 | 0 | 16384 | structured_vector | 0.70329 | 1.09422 | 1.12012 | 1.06832 | 0.0518077 | in range | — | 0.847278 | held_out_both |
| 207 | b4797f20281467138a48 | H1 | 0 | 24576 | conventional_vector | 0.703424 | 1.09375 | 1.12005 | 1.06746 | 0.0525863 | in range | — | 0.835427 | held_out_both |
| 208 | 40a1b642bcac83378430 | X7 | 0 | 22528 | structured_vector | 0.704724 | 1.08922 | 1.13666 | 1.04178 | 0.0948788 | in range | — | 0.828093 | held_out_both |
| 209 | 37acf9e722a0664f6d73 | X4 | 0 | 16384 | structured_vector | 0.704857 | 1.08875 | 1.11268 | 1.06483 | 0.0478551 | in range | — | 0.85104 | held_out_both |
| 210 | dca03eecb718b68f704e | Y6 | 0 | 16384 | structured_vector | 0.704932 | 1.08849 | 1.10923 | 1.06776 | 0.0414696 | in range | — | 0.85194 | held_out_both |
| 211 | 17beb6a981d697e76b11 | X7 | 0 | 24576 | structured_vector | 0.705052 | 1.08807 | 1.13574 | 1.0404 | 0.0953376 | in range | — | 0.828388 | held_out_both |
| 212 | 1c27e2029da14617e58d | H3 | 0 | 24576 | conventional_vector | 0.705138 | 1.08777 | 1.11421 | 1.06134 | 0.052866 | in range | — | 0.83093 | held_out_both |
| 213 | 7bc93bbf8a809d35f7da | strong-motion | 0 | 20000 | conventional_vector | 0.705925 | 1.08503 | 1.11375 | 1.05631 | 0.0574386 | in range | — | 0.801356 | held_out_both |
| 214 | 1fc7ec65bda112aae76b | Y4 | 0 | 16384 | structured_vector | 0.706031 | 1.08466 | 1.10403 | 1.0653 | 0.0387295 | in range | — | 0.848779 | held_out_both |
| 215 | bd4e55198eee0d676111 | L1 | 0 | 24576 | conventional_vector | 0.707263 | 1.08036 | 1.10531 | 1.05542 | 0.0498891 | in range | — | 0.822812 | held_out_both |
| 216 | 15dc3d1a11162127eec2 | T5 | 0 | 16384 | structured_vector | 0.707269 | 1.08034 | 1.10185 | 1.05884 | 0.0430067 | in range | — | 0.845195 | held_out_both |
| 217 | d90cc17e9db87646471c | H5 | 0 | 24576 | conventional_vector | 0.707334 | 1.08012 | 1.10191 | 1.05832 | 0.0435885 | in range | — | 0.838888 | held_out_both |
| 218 | bf79ba83fabd4eef9fd7 | S2 | 0 | 16384 | structured_vector | 0.70752 | 1.07947 | 1.11107 | 1.04786 | 0.0632048 | in range | — | 0.844292 | held_out_both |
| 219 | a7d7d0446ab8bdb6043f | Y3 | 0 | 22528 | structured_vector | 0.708702 | 1.07534 | 1.08779 | 1.0629 | 0.024882 | in range | — | 0.851658 | held_out_both |
| 220 | e466b449dce5988ca441 | L4 | 0 | 16384 | structured_vector | 0.708814 | 1.07495 | 1.10445 | 1.04545 | 0.0589993 | in range | — | 0.826098 | held_out_both |
| 221 | bdf1270cd717d129612c | reference_campaign | 0 | 24576 | conventional_vector | 0.709085 | 1.07401 | 1.10114 | 1.04688 | 0.0542571 | in range | — | 0.794591 | held_out_both |
| 222 | 6ae1c3bf253bc1514190 | Y3 | 0 | 24576 | structured_vector | 0.709108 | 1.07393 | 1.08651 | 1.06135 | 0.0251602 | in range | — | 0.851351 | held_out_both |
| 223 | 9e01a1fcce01dba0c7c3 | S3 | 0 | 16384 | structured_vector | 0.709341 | 1.07312 | 1.0972 | 1.04904 | 0.0481598 | in range | — | 0.839183 | held_out_both |
| 224 | 143917bdb08df3ec966f | S1 | 0 | 24576 | structured_vector | 0.709354 | 1.07307 | 1.0945 | 1.05164 | 0.0428554 | in range | — | 0.838284 | held_out_both |
| 225 | f04090b31a1303403382 | T1 | 0 | 16384 | structured_vector | 0.709902 | 1.07116 | 1.08864 | 1.05368 | 0.0349628 | in range | — | 0.843233 | held_out_both |
| 226 | 3b15804e5b4c57f4d1da | Y5 | 0 | 22528 | structured_vector | 0.712519 | 1.06203 | 1.08469 | 1.03938 | 0.0453053 | in range | — | 0.861397 | held_out_both |
| 227 | 98582c476db5026fcbf3 | Y5 | 0 | 24576 | structured_vector | 0.713107 | 1.05998 | 1.08256 | 1.03741 | 0.0451467 | in range | 0.999177 | 0.86094 | held_out_both |
| 228 | 1e786ee29006105ac120 | Y4 | 0 | 22528 | structured_vector | 0.713844 | 1.05741 | 1.075 | 1.03982 | 0.0351755 | in range | — | 0.857198 | held_out_both |
| 229 | 76e00720d5c8b09bb7b8 | X4 | 0 | 22528 | structured_vector | 0.714185 | 1.05622 | 1.07781 | 1.03463 | 0.0431855 | in range | — | 0.859889 | held_out_both |
| 230 | ebd7e3414b0013eee0b0 | reference_campaign | 0 | 32768 | conventional_vector | 0.71438 | 1.05554 | 1.08121 | 1.02987 | 0.0513398 | in range | — | 0.796994 | held_out_both |
| 231 | ba785817fbaa5aae8514 | Y6 | 0 | 22528 | structured_vector | 0.714392 | 1.0555 | 1.07351 | 1.03749 | 0.0360281 | in range | — | 0.860198 | held_out_both |
| 232 | 4695f46c882066a16a5c | Y4 | 0 | 24576 | structured_vector | 0.71451 | 1.05509 | 1.07242 | 1.03775 | 0.0346696 | in range | — | 0.858252 | held_out_both |
| 233 | 53a66e1d5600f9818172 | X4 | 0 | 24576 | structured_vector | 0.714664 | 1.05455 | 1.07615 | 1.03295 | 0.0431948 | in range | 1.01459 | 0.858836 | held_out_both |
| 234 | 5f298fc8cb0d0feac91b | T5 | 0 | 22528 | structured_vector | 0.714786 | 1.05413 | 1.07624 | 1.03201 | 0.0442337 | in range | — | 0.849231 | held_out_both |
| 235 | 5821a522aeeed243f0f5 | Y6 | 0 | 24576 | structured_vector | 0.714951 | 1.05355 | 1.07168 | 1.03543 | 0.036248 | in range | — | 0.860497 | held_out_both |
| 236 | 505864216381ea1ce4aa | L1 | 0 | 32768 | conventional_vector | 0.715007 | 1.05336 | 1.07539 | 1.03132 | 0.0440726 | in range | — | 0.819058 | held_out_both |
| 237 | 221e8c840a6d64244c65 | T5 | 0 | 24576 | structured_vector | 0.71528 | 1.0524 | 1.07468 | 1.03013 | 0.0445498 | in range | 1.08617 | 0.849234 | held_out_both |
| 238 | 1831ab38c21acd4b1406 | S2 | 0 | 24576 | structured_vector | 0.715359 | 1.05213 | 1.08253 | 1.02172 | 0.0608112 | in range | — | 0.844889 | held_out_both |
| 239 | 22aaad00482688b94d63 | T4 | 0 | 8192 | structured_vector | 0.716584 | 1.04786 | 1.06743 | 1.02829 | 0.0391422 | in range | — | 0.806149 | held_out_both |
| 240 | 83170794df9c9c958f71 | T1 | 0 | 22528 | structured_vector | 0.716601 | 1.0478 | 1.06718 | 1.02842 | 0.0387584 | in range | — | 0.849848 | held_out_both |
| 241 | f62d8a373ce9c9bf3dab | T6 | 0 | 8192 | structured_vector | 0.716787 | 1.04715 | 1.07023 | 1.02407 | 0.0461658 | in range | — | 0.811241 | held_out_both |
| 242 | 78419d089f67764cf702 | T1 | 0 | 24576 | structured_vector | 0.716946 | 1.0466 | 1.06603 | 1.02716 | 0.0388736 | in range | 1.03035 | 0.852255 | held_out_both |
| 243 | fa1c236900a3b0a201c3 | L3 | 0 | 8192 | structured_vector | 0.717049 | 1.04623 | 1.0653 | 1.02717 | 0.0381261 | in range | — | 0.804793 | held_out_both |
| 244 | 894178eafa00b19f4231 | S3 | 0 | 24576 | structured_vector | 0.717192 | 1.04574 | 1.0694 | 1.02207 | 0.0473246 | in range | — | 0.847751 | held_out_both |
| 245 | d4fb715a43dcfe0a1ec8 | strong-motion | 0 | 30000 | conventional_vector | 0.717726 | 1.04387 | 1.07428 | 1.01346 | 0.0608205 | in range | — | 0.801357 | held_out_both |
| 246 | 3fcc5010e3ab341c0448 | L2 | 0 | 24576 | structured_vector | 0.719324 | 1.0383 | 1.06344 | 1.01317 | 0.0502744 | in range | — | 0.835411 | held_out_both |
| 247 | 41e238e7ef8f9d06f9b1 | strong | 0 | 40000 | conventional_vector | 0.719934 | 1.03617 | 1.06517 | 1.00718 | 0.0579833 | in range | 0.982441 | 0.802121 | held_out_both |
| 248 | d211c29c4bcb20c0a368 | Y1 | 0 | 24576 | structured_vector | 0.720767 | 1.03327 | 1.05563 | 1.01091 | 0.0447156 | in range | — | 0.842627 | held_out_both |
| 249 | a0018b8d869a3bec388b | strong-motion | 0 | 40000 | conventional_vector | 0.721195 | 1.03178 | 1.06249 | 1.00107 | 0.0614256 | in range | — | 0.794609 | held_out_both |
| 250 | caae166bfd4d6a7df246 | Z4 | 0 | 4096 | persistent_spatial_cnn | 0.724357 | 1.02075 | 1.03482 | 1.00668 | 0.0281364 | in range | — | 0.751816 | held_out_both |
| 251 | 909e3cb57e4613c3bb30 | X3 | 0 | 4096 | persistent_spatial_cnn | 0.724476 | 1.02033 | 1.03743 | 1.00324 | 0.0341885 | in range | — | 0.784572 | held_out_both |
| 252 | b0b52b13acea5471c735 | L2 | 0 | 32768 | structured_vector | 0.725011 | 1.01847 | 1.04361 | 0.993329 | 0.0502789 | in range | — | 0.838576 | held_out_both |
| 253 | a44003f4289a93fd5054 | L4 | 0 | 24576 | structured_vector | 0.72504 | 1.01837 | 1.04258 | 0.994154 | 0.0484284 | in range | — | 0.841594 | held_out_both |
| 254 | fe673881e04dee44c525 | X2 | 0 | 4096 | persistent_spatial_cnn | 0.725507 | 1.01674 | 1.02763 | 1.00585 | 0.0217768 | in range | — | 0.770862 | held_out_both |
| 255 | 0cd50554bcacbd293881 | Y1 | 0 | 32768 | structured_vector | 0.7256 | 1.01642 | 1.04081 | 0.992023 | 0.0487861 | in range | — | 0.839924 | held_out_both |
| 256 | 63c0d50705094818499d | T2 | 0 | 8192 | structured_vector | 0.726281 | 1.01404 | 1.03037 | 0.99771 | 0.0326595 | in range | — | 0.809134 | held_out_both |
| 257 | 963b836d0213460bf147 | L4 | 0 | 32768 | structured_vector | 0.729721 | 1.00204 | 1.0242 | 0.979879 | 0.0443256 | in range | — | 0.84263 | held_out_both |
| 258 | e3a09c8ec3574e12c7a5 | Y8 | 0 | 16384 | structured_vector | 0.730638 | 0.998845 | 1.01442 | 0.983267 | 0.0311562 | in range | — | 0.862442 | held_out_both |
| 259 | 0c09b97a91c5627f3abf | L1 | 0 | 49152 | conventional_vector | 0.731061 | 0.997369 | 1.01837 | 0.97637 | 0.0419993 | in range | — | 0.812009 | held_out_both |
| 260 | c91c9e2f2749deac7af8 | X6 | 0 | 16384 | structured_vector | 0.731737 | 0.995012 | 1.03091 | 0.959112 | 0.0717991 | in range | — | 0.840977 | held_out_both |
| 261 | 88a4129db9cad6106061 | Y8 | 0 | 22528 | structured_vector | 0.737213 | 0.975917 | 0.992112 | 0.959722 | 0.0323905 | in range | — | 0.86605 | held_out_both |
| 262 | ce07d36339dd41468d3f | Y8 | 0 | 24576 | structured_vector | 0.737689 | 0.974255 | 0.990377 | 0.958134 | 0.0322427 | in range | 0.988016 | 0.866808 | held_out_both |
| 263 | 6e99f3573d6b0d674d48 | Y1 | 0 | 45056 | structured_vector | 0.737788 | 0.973911 | 0.997551 | 0.95027 | 0.0472817 | in range | — | 0.831059 | held_out_both |
| 264 | b06e958c1358af605d8a | X6 | 0 | 22528 | structured_vector | 0.739023 | 0.969603 | 1.00401 | 0.935199 | 0.068807 | in range | — | 0.853286 | held_out_both |
| 265 | 549ffd499aab43f10af9 | Z1 | 0 | 4096 | persistent_spatial_cnn | 0.739191 | 0.969017 | 0.977457 | 0.960578 | 0.0168787 | in range | — | 0.788309 | held_out_both |
| 266 | 06c3718858492117304d | Y7 | 0 | 4096 | persistent_spatial_cnn | 0.739528 | 0.967841 | 0.972979 | 0.962703 | 0.0102753 | in range | — | 0.785012 | held_out_both |
| 267 | 980d785f1682c934ef01 | L2 | 0 | 49152 | structured_vector | 0.739556 | 0.967743 | 0.990969 | 0.944516 | 0.0464521 | in range | — | 0.830024 | held_out_both |
| 268 | 792227a0fb32bddb163f | X6 | 0 | 24576 | structured_vector | 0.739591 | 0.967621 | 1.00191 | 0.933329 | 0.0685846 | in range | 0.9664 | 0.851336 | held_out_both |
| 269 | 24a7dd11da87dfec22b8 | L3 | 0 | 16384 | structured_vector | 0.739901 | 0.966541 | 0.987632 | 0.94545 | 0.0421822 | in range | — | 0.833467 | held_out_both |
| 270 | ca54c00ec7201bb90859 | T4 | 0 | 16384 | structured_vector | 0.741868 | 0.959681 | 0.976827 | 0.942536 | 0.0342911 | in range | — | 0.846843 | held_out_both |
| 271 | 8280aafa8738d52ce889 | Z2 | 0 | 4096 | persistent_spatial_cnn | 0.744672 | 0.949902 | 0.957484 | 0.942319 | 0.0151653 | in range | — | 0.791004 | held_out_both |
| 272 | fba6fb08d51135ea9cdb | T6 | 0 | 16384 | structured_vector | 0.744836 | 0.949329 | 0.966862 | 0.931796 | 0.0350662 | in range | — | 0.842192 | held_out_both |
| 273 | 3564ed30ff2f4c149b6f | L3 | 0 | 24576 | structured_vector | 0.745289 | 0.947751 | 0.968568 | 0.926934 | 0.0416332 | in range | — | 0.840086 | held_out_both |
| 274 | 025b38a4e48b8035a4ed | L1 | 0 | 65536 | conventional_vector | 0.745428 | 0.947266 | 0.968518 | 0.926014 | 0.0425046 | in range | — | 0.806771 | held_out_both |
| 275 | e3d0ee4fb750c8ceeb3d | T4 | 0 | 22528 | structured_vector | 0.745681 | 0.946385 | 0.962094 | 0.930676 | 0.0314179 | in range | — | 0.852848 | held_out_both |
| 276 | 44f81664137af94f46af | L4 | 0 | 49152 | structured_vector | 0.745951 | 0.945441 | 0.96905 | 0.921833 | 0.0472175 | in range | — | 0.840393 | held_out_both |
| 277 | 45c84e811d1a8f775006 | T4 | 0 | 24576 | structured_vector | 0.746249 | 0.944404 | 0.960118 | 0.92869 | 0.0314284 | in range | 0.991006 | 0.852999 | held_out_both |
| 278 | 4f183a54411cfe01a16e | T2 | 0 | 16384 | structured_vector | 0.747051 | 0.941607 | 0.95993 | 0.923283 | 0.0366477 | in range | — | 0.840681 | held_out_both |
| 279 | 97de786778d6968db7cb | L3 | 0 | 32768 | structured_vector | 0.747568 | 0.939801 | 0.959649 | 0.919954 | 0.0396957 | in range | — | 0.838876 | held_out_both |
| 280 | 6eabf3c153441fe1a827 | T6 | 0 | 22528 | structured_vector | 0.747604 | 0.939676 | 0.954432 | 0.92492 | 0.0295129 | in range | — | 0.841894 | held_out_both |
| 281 | 0bfc9fdb7136ac0f9087 | T6 | 0 | 24576 | structured_vector | 0.748215 | 0.937547 | 0.952252 | 0.922841 | 0.0294112 | in range | — | 0.841743 | held_out_both |
| 282 | 45fbda34fd8395b69a31 | T2 | 0 | 22528 | structured_vector | 0.749539 | 0.932929 | 0.950165 | 0.915692 | 0.0344734 | in range | — | 0.848643 | held_out_both |
| 283 | 608fb75225d821ac6069 | T2 | 0 | 24576 | structured_vector | 0.749893 | 0.931695 | 0.948834 | 0.914557 | 0.0342766 | in range | — | 0.846088 | held_out_both |
| 284 | d95660d972184e4e78d2 | L1 | 0 | 81920 | conventional_vector | 0.750245 | 0.930466 | 0.950884 | 0.910048 | 0.0408367 | in range | — | 0.797902 | held_out_both |
| 285 | 3c9e6a5498cf54938f05 | L2 | 0 | 65536 | structured_vector | 0.750437 | 0.929797 | 0.952322 | 0.907273 | 0.0450487 | in range | — | 0.818762 | held_out_both |
| 286 | 888ab4f0ef04ad1af15a | L1 | 0 | 98304 | conventional_vector | 0.750668 | 0.928992 | 0.948981 | 0.909002 | 0.0399789 | in range | — | 0.798798 | held_out_both |
| 287 | 1a1b22fdd13ad1864c46 | L1 | 0 | 100000 | conventional_vector | 0.750719 | 0.928816 | 0.948796 | 0.908836 | 0.0399604 | in range | — | 0.798947 | held_out_both |
| 288 | 2fd4336c79430b4c9a5a | Z3 | 0 | 8192 | persistent_spatial_cnn | 0.75257 | 0.922358 | 0.944061 | 0.900655 | 0.0434059 | in range | — | 0.794158 | held_out_both |
| 289 | a4a96eb48584163e6a9e | L3 | 0 | 49152 | structured_vector | 0.753319 | 0.919746 | 0.934888 | 0.904604 | 0.0302844 | in range | — | 0.822976 | held_out_both |
| 290 | cdb761abaaa38908374c | L2 | 0 | 81920 | structured_vector | 0.753428 | 0.919368 | 0.9411 | 0.897635 | 0.0434645 | in range | — | 0.813349 | held_out_both |
| 291 | b375b38779a57fd74619 | L2 | 0 | 90112 | structured_vector | 0.75425 | 0.916499 | 0.937981 | 0.895017 | 0.0429643 | in range | — | 0.813795 | held_out_both |
| 292 | 74ed19406c191016b576 | X1 | 0 | 8192 | persistent_spatial_cnn | 0.755891 | 0.910778 | 0.926158 | 0.895398 | 0.0307597 | in range | — | 0.783061 | held_out_both |
| 293 | 0b1c69cc62791a358b21 | L4 | 0 | 65536 | structured_vector | 0.756243 | 0.909549 | 0.933927 | 0.885171 | 0.0487562 | in range | — | 0.83349 | held_out_both |
| 294 | d2eb18425fc474477dda | Y7 | 0 | 8192 | persistent_spatial_cnn | 0.756622 | 0.908229 | 0.925506 | 0.890953 | 0.0345536 | in range | — | 0.817423 | held_out_both |
| 295 | 2f902d3fa7ab4f5cd86e | L4 | 0 | 81920 | structured_vector | 0.758698 | 0.900988 | 0.92447 | 0.877505 | 0.0469657 | in range | — | 0.832582 | held_out_both |
| 296 | bb20f5a3b0f1ab856e67 | L4 | 0 | 88064 | structured_vector | 0.759846 | 0.896986 | 0.920629 | 0.873343 | 0.0472857 | in range | — | 0.831682 | held_out_both |
| 297 | 6666ebe8522c6f1e242d | L3 | 0 | 65536 | structured_vector | 0.759855 | 0.896954 | 0.910021 | 0.883886 | 0.0261352 | in range | — | 0.818467 | held_out_both |
| 298 | 8adcc08f695e51cb3d4c | Z1 | 0 | 8192 | persistent_spatial_cnn | 0.760359 | 0.895194 | 0.914213 | 0.876176 | 0.0380366 | in range | — | 0.821661 | held_out_both |
| 299 | 55a390a280e3b1bc25b6 | L3 | 0 | 81920 | structured_vector | 0.7621 | 0.889123 | 0.902449 | 0.875798 | 0.0266508 | in range | — | 0.815306 | held_out_both |
| 300 | 7566b4ece6e591222f62 | L3 | 0 | 94208 | structured_vector | 0.762397 | 0.888089 | 0.901335 | 0.874844 | 0.0264904 | in range | — | 0.8132 | held_out_both |
| 301 | 539956ede96041eea029 | Z2 | 0 | 8192 | persistent_spatial_cnn | 0.763015 | 0.885933 | 0.902463 | 0.869403 | 0.0330601 | in range | — | 0.813081 | held_out_both |
| 302 | 47cc27765668cc7a2520 | X3 | 0 | 8192 | persistent_spatial_cnn | 0.765083 | 0.878721 | 0.896171 | 0.861271 | 0.0349 | in range | — | 0.815487 | held_out_both |
| 303 | b401ab867b9e91664317 | X1 | 0 | 16384 | persistent_spatial_cnn | 0.766268 | 0.874587 | 0.890849 | 0.858325 | 0.0325238 | in range | — | 0.832887 | held_out_both |
| 304 | 55d3637eaa53a8a4ed2d | Z2 | 0 | 16384 | persistent_spatial_cnn | 0.766796 | 0.872746 | 0.890577 | 0.854915 | 0.0356623 | in range | — | 0.85346 | held_out_both |
| 305 | 1f631731b4af24baedcd | X1 | 0 | 22528 | persistent_spatial_cnn | 0.766838 | 0.872601 | 0.887084 | 0.858118 | 0.0289661 | in range | — | 0.848646 | held_out_both |
| 306 | 428b17ad23f490bf30ba | Y2 | 0 | 8192 | persistent_spatial_cnn | 0.767241 | 0.871196 | 0.890062 | 0.85233 | 0.0377328 | in range | — | 0.799288 | held_out_both |
| 307 | c459d24b7bbf9c755119 | X1 | 0 | 24576 | persistent_spatial_cnn | 0.767274 | 0.871082 | 0.885596 | 0.856567 | 0.0290295 | in range | 0.778523 | 0.849998 | held_out_both |
| 308 | 2ec21379cf1929b34cae | Z2 | 0 | 22528 | persistent_spatial_cnn | 0.769221 | 0.864289 | 0.881795 | 0.846784 | 0.035011 | in range | — | 0.862473 | held_out_both |
| 309 | 59e9dc77d4ae8ed49952 | Z2 | 0 | 24576 | persistent_spatial_cnn | 0.769453 | 0.863481 | 0.880747 | 0.846215 | 0.0345321 | in range | 0.906408 | 0.862775 | held_out_both |
| 310 | 3bd6d9b21e96fd3e4753 | Y2 | 0 | 16384 | persistent_spatial_cnn | 0.772106 | 0.854228 | 0.866854 | 0.841603 | 0.0252503 | in range | — | 0.851051 | held_out_both |
| 311 | b63eed1fcc163a6734f7 | Y7 | 0 | 16384 | persistent_spatial_cnn | 0.773036 | 0.850987 | 0.867209 | 0.834766 | 0.0324431 | in range | — | 0.853467 | held_out_both |
| 312 | 0b0ac91f025d1a9c5e04 | Z1 | 0 | 16384 | persistent_spatial_cnn | 0.773875 | 0.848058 | 0.864726 | 0.83139 | 0.0333359 | in range | — | 0.858116 | held_out_both |
| 313 | 83474b8999711c102932 | Y2 | 0 | 22528 | persistent_spatial_cnn | 0.773893 | 0.847998 | 0.85887 | 0.837125 | 0.0217453 | in range | — | 0.863504 | held_out_both |
| 314 | c06d7ead06ec0791c910 | Y2 | 0 | 24576 | persistent_spatial_cnn | 0.773952 | 0.847791 | 0.858479 | 0.837102 | 0.021377 | in range | 0.750919 | 0.863654 | held_out_both |
| 315 | 5f3a4f0f66d6dbfab62d | Y7 | 0 | 22528 | persistent_spatial_cnn | 0.775172 | 0.843537 | 0.857919 | 0.829155 | 0.0287636 | in range | — | 0.861715 | held_out_both |
| 316 | ff7ffd1767dc6b35d0ea | Y7 | 0 | 24576 | persistent_spatial_cnn | 0.775536 | 0.842267 | 0.856574 | 0.827959 | 0.028615 | in range | 0.91829 | 0.860361 | held_out_both |
| 317 | 0a4ab50651288f1ca630 | X3 | 0 | 16384 | persistent_spatial_cnn | 0.776426 | 0.839164 | 0.85683 | 0.821498 | 0.0353313 | in range | — | 0.851495 | held_out_both |
| 318 | c67a9f387f2f159e73ce | Z1 | 0 | 22528 | persistent_spatial_cnn | 0.777812 | 0.83433 | 0.848861 | 0.8198 | 0.0290604 | in range | — | 0.866377 | held_out_both |
| 319 | 93a6b57ed34ab1e89b0b | Z1 | 0 | 24576 | persistent_spatial_cnn | 0.77816 | 0.833117 | 0.847407 | 0.818827 | 0.0285806 | in range | 0.893708 | 0.866826 | held_out_both |
| 320 | c9ad0a50c046ba323593 | X3 | 0 | 22528 | persistent_spatial_cnn | 0.77863 | 0.831477 | 0.848675 | 0.814279 | 0.0343967 | in range | — | 0.863514 | held_out_both |
| 321 | 2b93106b159f8da6ac35 | Z3 | 0 | 16384 | persistent_spatial_cnn | 0.778858 | 0.830681 | 0.841775 | 0.819587 | 0.022188 | in range | — | 0.840251 | held_out_both |

## Other coverage rankings

| rank | checkpoint_id | model | seed | updates | architecture_family | encoded_temporal_variance_ratio | estimated_official_score | screen_estimated_official_score | confirm_estimated_official_score | split_score_gap | extrapolation | official_score | retrieval | coverage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 9c1604396615ec8500e5 | model | 0 | 6000 | conventional_vector | 0.586802 | 1.50046 | 1.5299 | 1.47103 | 0.0588711 | below range | — | 0.766679 | full_corpus |
| 2 | 11d802b7487e73815b5f | ref_wide | 0 | 24000 | conventional_vector | 0.692042 | 1.13344 | 1.15603 | 1.11086 | 0.0451772 | below range | — | 0.858884 | full_corpus |
| 3 | eb79a93ae7f73fd162a8 | ref_long | 0 | 24000 | conventional_vector | 0.701892 | 1.09909 | 1.12404 | 1.07415 | 0.0498874 | in range | 1.09121 | 0.856321 | full_corpus |
| 1 | e7cbb23605cf2fe372c5 | archive_031d79654cc2 | — | 60 | conventional_vector | 7.41443e-05 | 3.54663 | 3.54663 | 3.54663 | 7.11882e-06 | below range | — | 0.00300213 | unknown |
| 2 | 425b0ac1f3d9f248cdca | archive_4be4bb04b9aa | — | 2 | conventional_vector | 0.000438834 | 3.54536 | 3.54538 | 3.54534 | 3.96161e-05 | below range | — | 0.00120121 | unknown |
| 3 | 213d04aa6609abd1db9d | archive_c8f56ef9e32b | — | 2 | conventional_vector | 0.00183177 | 3.5405 | 3.5407 | 3.5403 | 0.000394269 | below range | — | 0.0223658 | unknown |
| 4 | 3a50b06ff68e63d8364c | archive_3717ea90ed9e | — | 2 | conventional_vector | 0.0171804 | 3.48697 | 3.48921 | 3.48474 | 0.00447052 | below range | — | 0.01306 | unknown |
| 5 | c2bd35698da902ba66a5 | archive_21c2df57e787 | — | 40 | conventional_vector | 0.315853 | 2.44537 | 2.46169 | 2.42906 | 0.0326352 | below range | — | 0.0115639 | unknown |
| 6 | 965f8fb729fbe0b10abc | model | — | — | conventional_vector | 0.580924 | 1.52096 | 1.54599 | 1.49593 | 0.0500562 | below range | — | 0.740094 | unknown |

## Family comparisons

| architecture_family | n | median_estimate | estimate_leader | max_estimate | highest_in_range_estimate | best_speed | speed_leader |
| --- | --- | --- | --- | --- | --- | --- | --- |
| conventional_vector | 163 | 1.21555 | lewm_batch256_probe | 3.54674 | 1.13307 | 0.507772 | P3 |
| persistent_spatial_cnn | 45 | 0.871196 | X2 | 3.54611 | 1.02075 | 0.60722 | X2 |
| structured_vector | 120 | 1.07515 | T3 | 1.75906 | 1.11896 | 0.567636 | Y5 |

## Within-family speed rankings

| family_rank | checkpoint_id | model | seed | updates | architecture_family | speed_based_score | speed_rmse | velocity_rmse | teacher_nmse | autoregressive_nmse | displacement_rmse | retrieval | predicted_temporal_variance_ratio | h25_encoded_velocity_distance | h25_predicted_velocity_distance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | d57b33b153759e9afeb9 | P3 | 0 | 4096 | conventional_vector | 1.36668 | 0.507772 | 0.71377 | 0.0886816 | 0.15536 | 7.03966 | 0.728086 | 0.6556 | 0.0927523 | 0.10136 |
| 2 | 18092f39df6ee45aee45 | F1 | 0 | 8192 | conventional_vector | 1.23643 | 0.539686 | 0.760947 | 0.0668232 | 0.124239 | 5.2929 | 0.788883 | 0.60888 | 0.0847468 | 0.0773647 |
| 3 | 1caa39ead26f30d54fbf | F1 | 0 | 24576 | conventional_vector | 1.23458 | 0.540139 | 0.778155 | 0.054538 | 0.100247 | 5.02322 | 0.81155 | 0.681643 | 0.0618407 | 0.0601993 |
| 4 | feb9094d7a3efb3774e5 | F1 | 0 | 4096 | conventional_vector | 1.20605 | 0.547128 | 0.771672 | 0.0714025 | 0.129704 | 6.23187 | 0.7567 | 0.536537 | 0.0739445 | 0.088182 |
| 5 | 555fb60c2a6a5579eaa5 | F1 | 0 | 16384 | conventional_vector | 1.18969 | 0.551137 | 0.777267 | 0.0574277 | 0.104673 | 5.24765 | 0.803148 | 0.670511 | 0.0617736 | 0.065657 |
| 6 | de18cdc2d50d9747712f | F5 | 0 | 24576 | conventional_vector | 1.08847 | 0.575937 | 0.82795 | 0.0422563 | 0.0932546 | 4.68379 | 0.837976 | 0.687014 | 0.0943391 | 0.0851594 |
| 7 | 2e9c4d98a47ccd8da94a | G7 | 0 | 24576 | conventional_vector | 1.0779 | 0.578527 | 0.829912 | 0.0404796 | 0.0902816 | 4.80559 | 0.837083 | 0.684661 | 0.0831009 | 0.0860256 |
| 8 | e3ad810128d6a62fe06d | F5 | 0 | 16384 | conventional_vector | 1.07698 | 0.578751 | 0.834167 | 0.0455188 | 0.0981306 | 4.9046 | 0.826268 | 0.674967 | 0.0949919 | 0.0889449 |
| 9 | 988b6800c96d42f36432 | G5 | 0 | 24576 | conventional_vector | 1.07565 | 0.579079 | 0.829615 | 0.0439475 | 0.0968872 | 4.74896 | 0.841734 | 0.685507 | 0.0794265 | 0.076272 |
| 10 | 2f14113c0a52f4690a42 | G6 | 0 | 24576 | conventional_vector | 1.07435 | 0.579397 | 0.830712 | 0.0400111 | 0.0901424 | 4.71967 | 0.836028 | 0.689912 | 0.0965348 | 0.0960718 |
| 11 | f24f6e98ab3bbff70268 | H2 | 0 | 24576 | conventional_vector | 1.07105 | 0.580204 | 0.839139 | 0.0478496 | 0.0986562 | 4.74336 | 0.836936 | 0.68653 | 0.0793154 | 0.0716595 |
| 12 | 505864216381ea1ce4aa | L1 | 0 | 32768 | conventional_vector | 1.07085 | 0.580255 | 0.837127 | 0.0585913 | 0.125272 | 5.0924 | 0.819058 | 0.694383 | 0.0746476 | 0.0656125 |
| 13 | 50711c021f5143e8354a | G6 | 0 | 16384 | conventional_vector | 1.07031 | 0.580385 | 0.829849 | 0.0429738 | 0.0956536 | 4.93372 | 0.828527 | 0.679497 | 0.0979717 | 0.0937152 |
| 14 | 90004018c3ca11148daf | F4 | 0 | 24576 | conventional_vector | 1.07012 | 0.580433 | 0.833263 | 0.0437303 | 0.0954102 | 4.77996 | 0.828534 | 0.685042 | 0.0780051 | 0.0708388 |
| 15 | b4797f20281467138a48 | H1 | 0 | 24576 | conventional_vector | 1.06993 | 0.580479 | 0.833262 | 0.0422622 | 0.0903734 | 4.7324 | 0.835427 | 0.688622 | 0.0748089 | 0.0814001 |
| 16 | de7ff8ee55cc9e7d207d | reference_nce8 | 0 | 24576 | conventional_vector | 1.06967 | 0.580543 | 0.828501 | 0.0460572 | 0.102666 | 4.76584 | 0.836029 | 0.681062 | 0.0889484 | 0.0660984 |
| 17 | d90cc17e9db87646471c | H5 | 0 | 24576 | conventional_vector | 1.0687 | 0.580781 | 0.831448 | 0.0583904 | 0.117419 | 4.77423 | 0.838888 | 0.689329 | 0.0618726 | 0.0640527 |
| 18 | ef112ca92bd998786327 | G7 | 0 | 16384 | conventional_vector | 1.06658 | 0.581301 | 0.83233 | 0.0438803 | 0.096491 | 4.96336 | 0.829429 | 0.675545 | 0.0852662 | 0.0785659 |
| 19 | edee4ad388e1baa2effb | F3 | 0 | 24576 | conventional_vector | 1.06175 | 0.582483 | 0.835758 | 0.0442324 | 0.0940059 | 4.71859 | 0.834545 | 0.681569 | 0.089575 | 0.0805674 |
| 20 | 71be801bb2b64f7f2ea5 | G3 | 1 | 24576 | conventional_vector | 1.06013 | 0.58288 | 0.838199 | 0.0476847 | 0.102257 | 4.84583 | 0.828529 | 0.675737 | 0.0815332 | 0.0652862 |
| 21 | e677cfe4e5975c2a0e49 | F4 | 0 | 16384 | conventional_vector | 1.05981 | 0.582959 | 0.834879 | 0.0467868 | 0.100169 | 4.93614 | 0.826419 | 0.675641 | 0.0827124 | 0.0726331 |
| 22 | ec65416b94b4395fee77 | H5 | 0 | 16384 | conventional_vector | 1.05797 | 0.583409 | 0.833285 | 0.0615642 | 0.122174 | 4.9403 | 0.830625 | 0.679808 | 0.0712214 | 0.0652476 |
| 23 | beba65194ec9790a2373 | X5 | 0 | 22528 | conventional_vector | 1.05785 | 0.583439 | 0.84886 | 0.053383 | 0.107608 | 4.8673 | 0.835884 | 0.683071 | 0.0630977 | 0.0626872 |
| 24 | 94f2dc5f69def9899c8a | G5 | 0 | 16384 | conventional_vector | 1.05722 | 0.583594 | 0.833543 | 0.0470869 | 0.102199 | 4.93186 | 0.833034 | 0.674352 | 0.0834456 | 0.0827459 |
| 25 | f4faa1aa91fe4fcca4e3 | L1 | 0 | 16384 | conventional_vector | 1.05667 | 0.583727 | 0.837971 | 0.0601254 | 0.12286 | 5.1553 | 0.809152 | 0.662546 | 0.0703036 | 0.0775066 |
| 26 | f5dba845bca29d148638 | H5 | 0 | 8192 | conventional_vector | 1.05424 | 0.584323 | 0.834921 | 0.070793 | 0.136404 | 5.30397 | 0.80615 | 0.628299 | 0.078454 | 0.0904548 |
| 27 | a0af654ffa8155cc41db | nce8_s0 | 0 | 16384 | conventional_vector | 1.05399 | 0.584385 | 0.832625 | 0.0494621 | 0.10662 | 5.01144 | 0.828973 | 0.668438 | 0.0900005 | 0.0730735 |
| 28 | 6b51d0f64c885d948012 | X5 | 0 | 24576 | conventional_vector | 1.05363 | 0.584474 | 0.849085 | 0.0532176 | 0.107352 | 4.84515 | 0.837983 | 0.683351 | 0.0635767 | 0.0605337 |
| 29 | e3a6ec3987efa8675b32 | F2 | 0 | 24576 | conventional_vector | 1.05322 | 0.584573 | 0.834543 | 0.0507344 | 0.104289 | 4.77911 | 0.833022 | 0.676633 | 0.0926611 | 0.078388 |
| 30 | 7bc93bbf8a809d35f7da | strong-motion | 0 | 20000 | conventional_vector | 1.05292 | 0.584648 | 0.832948 | 0.0562859 | 0.11328 | 5.08973 | 0.801356 | 0.69142 | 0.113304 | 0.0996353 |
| 31 | 4207b762fb386c0e16eb | motion-s1 | 1 | 24000 | conventional_vector | 1.05254 | 0.584739 | 0.845552 | 0.03671 | 0.0910816 | 4.69996 | 0.794287 | 0.682508 | 0.106532 | 0.0870888 |
| 32 | ae61d9bb746a0a3555ae | G2 | 1 | 24576 | conventional_vector | 1.05201 | 0.584871 | 0.833627 | 0.0455722 | 0.0969258 | 4.72605 | 0.833327 | 0.683761 | 0.0869727 | 0.0824959 |
| 33 | f736324c33b472af7466 | H1 | 0 | 16384 | conventional_vector | 1.04885 | 0.585644 | 0.839126 | 0.044985 | 0.095424 | 4.90441 | 0.824015 | 0.677356 | 0.0788089 | 0.0837179 |
| 34 | 1ffcb5fde10fe3754311 | F2_continuation | 0 | 28000 | conventional_vector | 1.04859 | 0.585709 | 0.835768 | 0.0516764 | 0.107695 | 4.881 | 0.831536 | 0.68152 | 0.0913002 | 0.0804021 |
| 35 | 2a7136cb187f2e00b3c9 | F2_continuation | 0 | 32768 | conventional_vector | 1.04855 | 0.585719 | 0.836961 | 0.0509613 | 0.108022 | 4.81351 | 0.831073 | 0.684734 | 0.0906033 | 0.0823745 |
| 36 | 1c27e2029da14617e58d | H3 | 0 | 24576 | conventional_vector | 1.04823 | 0.585796 | 0.841623 | 0.0464795 | 0.0949529 | 4.75501 | 0.83093 | 0.691247 | 0.095649 | 0.0790841 |
| 37 | 034469fcd2c83c40b1c4 | motion | 0 | 24000 | conventional_vector | 1.04572 | 0.586411 | 0.845119 | 0.0385217 | 0.0956362 | 4.66621 | 0.794123 | 0.681907 | 0.100024 | 0.0786307 |
| 38 | 93fe210d33ab5c629bad | H2 | 0 | 16384 | conventional_vector | 1.04399 | 0.586836 | 0.835448 | 0.0501262 | 0.103502 | 4.93589 | 0.830181 | 0.677501 | 0.0805523 | 0.0804152 |
| 39 | f936b1db7fba0d1a7f02 | strong-motion | 0 | 10000 | conventional_vector | 1.04337 | 0.586986 | 0.835619 | 0.0627976 | 0.119019 | 5.25923 | 0.783492 | 0.655723 | 0.151759 | 0.0925351 |
| 40 | 32e2ef1ef715cdc16126 | nce8_s1 | 1 | 24576 | conventional_vector | 1.04299 | 0.587079 | 0.835303 | 0.0472384 | 0.105482 | 4.84161 | 0.837087 | 0.678145 | 0.0772322 | 0.0668961 |
| 41 | 1da9b50f7c68aafbd200 | G4 | 1 | 16384 | conventional_vector | 1.04292 | 0.587098 | 0.831944 | 0.0474461 | 0.101976 | 4.9783 | 0.822522 | 0.674049 | 0.0870691 | 0.0794213 |
| 42 | 0e092a154cfdddd803f5 | H3 | 0 | 16384 | conventional_vector | 1.04259 | 0.587179 | 0.843515 | 0.0485715 | 0.0987278 | 4.86954 | 0.827324 | 0.681306 | 0.0999456 | 0.0795328 |
| 43 | 993a112b240794919808 | nce8_s1 | 1 | 16384 | conventional_vector | 1.04253 | 0.587194 | 0.835873 | 0.0520296 | 0.113047 | 5.19433 | 0.819376 | 0.665857 | 0.0821697 | 0.0634193 |
| 44 | 213ce46fd9c313e1549c | reference-s1 | 1 | 24000 | conventional_vector | 1.03977 | 0.587868 | 0.848976 | 0.0373772 | 0.0885285 | 4.66146 | 0.800294 | 0.682124 | 0.0899356 | 0.0729625 |
| 45 | cfc4f895cd634b58322a | G1 | 0 | 24576 | conventional_vector | 1.03911 | 0.588029 | 0.840148 | 0.0464611 | 0.0977368 | 4.69828 | 0.831828 | 0.685917 | 0.0812689 | 0.0690877 |
| 46 | d0c600e65d614c0cc0d6 | G5 | 0 | 8192 | conventional_vector | 1.03909 | 0.588036 | 0.841344 | 0.0613294 | 0.122465 | 5.27798 | 0.8009 | 0.607907 | 0.0729881 | 0.0730489 |
| 47 | 03ba76cbbfec5c227edf | F3 | 0 | 16384 | conventional_vector | 1.03899 | 0.588061 | 0.839933 | 0.0478888 | 0.101668 | 5.0022 | 0.824022 | 0.670158 | 0.0879063 | 0.0750994 |
| 48 | 41ffd88d937bc889dbff | nce8_s1 | 1 | 8192 | conventional_vector | 1.03664 | 0.588636 | 0.838681 | 0.0601516 | 0.125906 | 5.65746 | 0.788428 | 0.608574 | 0.086439 | 0.0769943 |
| 49 | 983c072c76da65434780 | F4 | 0 | 8192 | conventional_vector | 1.03407 | 0.589265 | 0.842225 | 0.0567586 | 0.112873 | 5.25474 | 0.79789 | 0.615268 | 0.0838788 | 0.0750231 |
| 50 | fcdc7e5a610998e3246a | G6 | 0 | 8192 | conventional_vector | 1.03379 | 0.589335 | 0.837989 | 0.0546818 | 0.114058 | 5.31443 | 0.797904 | 0.617646 | 0.0832839 | 0.0722078 |
| 51 | f0dc0a077b4607189cc9 | G3 | 1 | 16384 | conventional_vector | 1.03201 | 0.58977 | 0.842286 | 0.0526504 | 0.11402 | 5.06356 | 0.816366 | 0.662607 | 0.0884395 | 0.07847 |
| 52 | b1e4c17b3126e599800b | H4 | 0 | 24576 | conventional_vector | 1.03193 | 0.589789 | 0.842997 | 0.0575904 | 0.114135 | 4.79221 | 0.840687 | 0.669369 | 0.0517881 | 0.0544036 |
| 53 | 2659052c674e751399a5 | X5 | 0 | 16384 | conventional_vector | 1.03173 | 0.589838 | 0.853301 | 0.055764 | 0.111441 | 5.07798 | 0.834229 | 0.671867 | 0.0704157 | 0.0668042 |
| 54 | a0018b8d869a3bec388b | strong-motion | 0 | 40000 | conventional_vector | 1.03169 | 0.589849 | 0.845583 | 0.0537056 | 0.111854 | 4.80819 | 0.794609 | 0.712386 | 0.0977986 | 0.0636286 |
| 55 | 54ae8d6f35f37cba17d2 | ref_holdout | 0 | 6000 | conventional_vector | 1.03109 | 0.589996 | 0.835147 | 0.0375582 | 0.0818638 | 4.84101 | 0.772664 | 0.60101 | 0.0954735 | 0.0650855 |
| 56 | 1b7fabdb4e6b43b25ffd | H1 | 0 | 8192 | conventional_vector | 1.03055 | 0.590129 | 0.844184 | 0.05492 | 0.113749 | 5.42759 | 0.795929 | 0.609665 | 0.0772022 | 0.0724369 |
| 57 | ed5fe64ce706019e8adf | G1 | 0 | 8192 | conventional_vector | 1.03015 | 0.590226 | 0.847262 | 0.0571615 | 0.113551 | 5.19971 | 0.791895 | 0.612685 | 0.0775098 | 0.0785296 |
| 58 | 178a47ff50c0796ad99f | F2 | 0 | 16384 | conventional_vector | 1.03003 | 0.590257 | 0.838693 | 0.053404 | 0.10953 | 4.96194 | 0.823275 | 0.665158 | 0.0970644 | 0.0770908 |
| 59 | 04d380e14f49c03a4d72 | F2 | 0 | 8192 | conventional_vector | 1.02993 | 0.59028 | 0.840135 | 0.0640444 | 0.12738 | 5.35754 | 0.78435 | 0.599858 | 0.100271 | 0.0974818 |
| 60 | 2f22f59a8109247aa476 | G4 | 1 | 24576 | conventional_vector | 1.02833 | 0.590673 | 0.837046 | 0.0443931 | 0.0965681 | 4.78908 | 0.834518 | 0.683437 | 0.0779481 | 0.0726541 |
| 61 | 56ec976b6df4a2950410 | H2 | 0 | 8192 | conventional_vector | 1.02617 | 0.5912 | 0.849526 | 0.0609773 | 0.12418 | 5.32598 | 0.799248 | 0.614444 | 0.0801688 | 0.0891661 |
| 62 | ef7887b93c0f376ee63b | H5 | 0 | 4096 | conventional_vector | 1.02567 | 0.591324 | 0.847609 | 0.0764568 | 0.144873 | 5.84868 | 0.773253 | 0.563679 | 0.101867 | 0.0713039 |
| 63 | d4fb715a43dcfe0a1ec8 | strong-motion | 0 | 30000 | conventional_vector | 1.02556 | 0.59135 | 0.846567 | 0.0543179 | 0.111874 | 4.91123 | 0.801357 | 0.71063 | 0.104312 | 0.0643444 |
| 64 | 636b922012755704b9e7 | X5 | 0 | 8192 | conventional_vector | 1.02313 | 0.591946 | 0.849233 | 0.0632763 | 0.122727 | 5.46141 | 0.811715 | 0.608973 | 0.0719432 | 0.0841946 |
| 65 | d545389aab1574060ee1 | F2_continuation | 0 | 40000 | conventional_vector | 1.02228 | 0.592154 | 0.83813 | 0.0508494 | 0.107779 | 4.81605 | 0.828519 | 0.686324 | 0.0904647 | 0.0773619 |
| 66 | 0c09b97a91c5627f3abf | L1 | 0 | 49152 | conventional_vector | 1.02201 | 0.592219 | 0.849167 | 0.0573813 | 0.120581 | 5.15479 | 0.812009 | 0.71831 | 0.0646566 | 0.0474471 |
| 67 | c501431f636f8c2dde1b | F2_continuation | 0 | 36000 | conventional_vector | 1.02161 | 0.592319 | 0.838152 | 0.0509918 | 0.107871 | 4.81968 | 0.826876 | 0.685667 | 0.0914796 | 0.0789775 |
| 68 | 41e238e7ef8f9d06f9b1 | strong | 0 | 40000 | conventional_vector | 1.02116 | 0.592429 | 0.849877 | 0.0539946 | 0.109127 | 4.82349 | 0.802121 | 0.712032 | 0.0942602 | 0.0710973 |
| 69 | 95ca8aa6fde2eff74a64 | G1 | 0 | 16384 | conventional_vector | 1.02069 | 0.592543 | 0.840982 | 0.0483034 | 0.102042 | 4.84725 | 0.82806 | 0.675927 | 0.0830574 | 0.075576 |
| 70 | 44a1898339d6a3c18b6b | G3 | 1 | 8192 | conventional_vector | 1.02006 | 0.592698 | 0.847057 | 0.0591398 | 0.123189 | 5.5712 | 0.791144 | 0.600315 | 0.0965488 | 0.08355 |
| 71 | 3737d9116907b7c622ae | motion | 0 | 12000 | conventional_vector | 1.0194 | 0.59286 | 0.83966 | 0.0455441 | 0.106661 | 4.96987 | 0.776563 | 0.646376 | 0.11317 | 0.0950955 |
| 72 | 954c6733b9c3433696e1 | G7 | 0 | 8192 | conventional_vector | 1.01923 | 0.592902 | 0.838511 | 0.0524371 | 0.10752 | 5.20954 | 0.799996 | 0.614383 | 0.0878523 | 0.0939758 |
| 73 | bfa67fef45814e4f1c9a | P0 | 0 | 8192 | conventional_vector | 1.0161 | 0.593668 | 0.837073 | 0.0594836 | 0.1247 | 5.27607 | 0.767559 | 0.666459 | 0.0927525 | 0.0778607 |
| 74 | fbb36e47233e43ec3d2f | combined | 0 | 24000 | conventional_vector | 1.01584 | 0.593732 | 0.857441 | 0.0341056 | 0.0854933 | 4.65878 | 0.796535 | 0.686214 | 0.0983862 | 0.0808803 |
| 75 | aed2b8319a45ed65bd09 | F5 | 0 | 8192 | conventional_vector | 1.01519 | 0.593891 | 0.848853 | 0.0541727 | 0.112653 | 5.38617 | 0.804051 | 0.610666 | 0.0824653 | 0.0791556 |
| 76 | d0ccff6611b8de22b4b8 | G4 | 1 | 8192 | conventional_vector | 1.01396 | 0.594192 | 0.841889 | 0.0558433 | 0.115052 | 5.44131 | 0.799673 | 0.617015 | 0.0806781 | 0.0778061 |
| 77 | bd4e55198eee0d676111 | L1 | 0 | 24576 | conventional_vector | 1.01327 | 0.594362 | 0.848383 | 0.0613305 | 0.124962 | 5.19709 | 0.822812 | 0.687057 | 0.0762854 | 0.0622648 |
| 78 | 025b38a4e48b8035a4ed | L1 | 0 | 65536 | conventional_vector | 1.012 | 0.594673 | 0.8588 | 0.0580146 | 0.120814 | 5.16734 | 0.806771 | 0.730925 | 0.0554051 | 0.0457053 |
| 79 | b60deae6fc6f0a959341 | nce8_s0 | 0 | 8192 | conventional_vector | 1.01193 | 0.59469 | 0.845194 | 0.0627596 | 0.129884 | 5.54801 | 0.795809 | 0.604632 | 0.102865 | 0.0826299 |
| 80 | 08aca86869e330fb3f40 | reference | 0 | 24000 | conventional_vector | 1.01171 | 0.594744 | 0.852725 | 0.0357829 | 0.0920875 | 4.65359 | 0.790233 | 0.673416 | 0.0927525 | 0.0765122 |
| 81 | 9cf1b9859151732c3bf3 | H4 | 0 | 16384 | conventional_vector | 1.01099 | 0.594921 | 0.844238 | 0.0608673 | 0.12025 | 4.97958 | 0.831232 | 0.655817 | 0.0508683 | 0.0563014 |
| 82 | b60fa8df7180c0641f46 | G2 | 1 | 16384 | conventional_vector | 1.01004 | 0.595154 | 0.844139 | 0.0494617 | 0.102422 | 4.872 | 0.825379 | 0.672812 | 0.0935952 | 0.0826097 |
| 83 | b0ebc933496d8f4ca54f | ref_s1 | 1 | 16384 | conventional_vector | 1.0084 | 0.595554 | 0.856786 | 0.0416916 | 0.100862 | 4.92246 | 0.77643 | 0.670683 | 0.114586 | 0.0821088 |
| 84 | d4c94a8a53f2ac1363c6 | motion-s1 | 1 | 12000 | conventional_vector | 1.00328 | 0.59681 | 0.853527 | 0.0431678 | 0.100221 | 5.0787 | 0.770142 | 0.646266 | 0.106079 | 0.0880243 |
| 85 | 8f690b1ac87dabfd231b | E2 | 0 | 8192 | conventional_vector | 1.00091 | 0.597389 | 0.845428 | 0.0513068 | 0.112319 | 8.94621 | 0.760344 | 0.580669 | 0.0957631 | 0.0848867 |
| 86 | 49bba3992b76b50f2563 | P0 | 0 | 4096 | conventional_vector | 1.00065 | 0.597454 | 0.845868 | 0.073903 | 0.155106 | 7.01156 | 0.744139 | 0.652924 | 0.0927523 | 0.0924796 |
| 87 | 662cad2b7bbbcbfb29be | H3 | 0 | 8192 | conventional_vector | 0.999611 | 0.597708 | 0.852301 | 0.0547404 | 0.108968 | 5.18818 | 0.791891 | 0.615277 | 0.0747172 | 0.0612984 |
| 88 | d95660d972184e4e78d2 | L1 | 0 | 81920 | conventional_vector | 0.999548 | 0.597724 | 0.863378 | 0.058189 | 0.123637 | 5.22236 | 0.797902 | 0.736911 | 0.0572339 | 0.0425457 |
| 89 | ebd7e3414b0013eee0b0 | reference_campaign | 0 | 32768 | conventional_vector | 0.998077 | 0.598084 | 0.853656 | 0.0382376 | 0.0959901 | 4.71584 | 0.796994 | 0.700223 | 0.0932261 | 0.0809035 |
| 90 | 19de55ec1bb64bf05901 | reference-s1 | 1 | 12000 | conventional_vector | 0.997039 | 0.598339 | 0.855957 | 0.0456119 | 0.10335 | 5.1054 | 0.772834 | 0.642528 | 0.101707 | 0.0843081 |
| 91 | c94f149fecc55e2e0e6c | F3 | 0 | 8192 | conventional_vector | 0.996753 | 0.598408 | 0.843272 | 0.05681 | 0.113767 | 5.28294 | 0.796385 | 0.606707 | 0.0876496 | 0.0756783 |
| 92 | 32faf3e386971f77f13a | ref_s1 | 1 | 24576 | conventional_vector | 0.994481 | 0.598965 | 0.860201 | 0.0377942 | 0.0945774 | 4.68136 | 0.789947 | 0.684144 | 0.0992336 | 0.0768379 |
| 93 | 1a1b22fdd13ad1864c46 | L1 | 0 | 100000 | conventional_vector | 0.989074 | 0.60029 | 0.870387 | 0.0579304 | 0.124509 | 5.22416 | 0.798947 | 0.738376 | 0.0567784 | 0.039089 |
| 94 | 888ab4f0ef04ad1af15a | L1 | 0 | 98304 | conventional_vector | 0.988495 | 0.600432 | 0.870628 | 0.0579325 | 0.124514 | 5.22328 | 0.798798 | 0.738353 | 0.0567701 | 0.0391402 |
| 95 | bdf1270cd717d129612c | reference_campaign | 0 | 24576 | conventional_vector | 0.987234 | 0.600741 | 0.857413 | 0.0401897 | 0.0986061 | 4.81508 | 0.794591 | 0.693313 | 0.0973119 | 0.0810837 |
| 96 | 88b956c7c4b6b5fa353b | A2 | 0 | 4096 | conventional_vector | 0.986841 | 0.600837 | 0.857246 | 0.0500464 | 0.115091 | 5.26494 | 0.762027 | 0.636299 | 0.135708 | 0.100667 |
| 97 | 331283a2f8d85df54d57 | D3 | 0 | 8192 | conventional_vector | 0.986702 | 0.600871 | 0.860722 | 0.0505942 | 0.117091 | 5.17689 | 0.773113 | 0.672943 | 0.107308 | 0.081964 |
| 98 | a8aaa0347c44bbb58d97 | nce8_s0 | 0 | 4096 | conventional_vector | 0.985897 | 0.601068 | 0.853695 | 0.0658633 | 0.128471 | 5.62322 | 0.756891 | 0.544998 | 0.106946 | 0.0915882 |
| 99 | 1d2e473b8c5c78b1ec20 | reference_campaign | 0 | 16384 | conventional_vector | 0.985824 | 0.601086 | 0.856002 | 0.0454904 | 0.110975 | 5.02741 | 0.784676 | 0.666821 | 0.108703 | 0.0999989 |
| 100 | c472a530244d38dc0511 | nce8_s1 | 1 | 4096 | conventional_vector | 0.98469 | 0.601364 | 0.851252 | 0.0701127 | 0.138064 | 5.65927 | 0.772069 | 0.550828 | 0.089047 | 0.0621464 |
| 101 | 677c723ad1bb8b397636 | P1 | 0 | 4096 | conventional_vector | 0.984604 | 0.601385 | 0.852657 | 0.0710511 | 0.152103 | 6.64403 | 0.749838 | 0.651437 | 0.0927525 | 0.0785459 |
| 102 | 7c205c091ab508b01ad6 | G2 | 1 | 8192 | conventional_vector | 0.983738 | 0.601597 | 0.844902 | 0.0554759 | 0.113718 | 5.43174 | 0.800596 | 0.606045 | 0.0943298 | 0.0717251 |
| 103 | 5134f9ce23d1a9c613c7 | E2 | 0 | 4096 | conventional_vector | 0.983102 | 0.601753 | 0.847349 | 0.0588376 | 0.122137 | 8.08204 | 0.731195 | 0.531953 | 0.105382 | 0.0720105 |
| 104 | 006d13d9f369aeba3c56 | G2 | 1 | 4096 | conventional_vector | 0.980895 | 0.602294 | 0.856051 | 0.0550257 | 0.11491 | 5.56721 | 0.777177 | 0.537915 | 0.0956501 | 0.0671478 |
| 105 | 52630e8e1c790df95c23 | D3 | 1 | 4096 | conventional_vector | 0.979807 | 0.602561 | 0.865812 | 0.0497584 | 0.120334 | 5.24425 | 0.765012 | 0.64774 | 0.115845 | 0.0864539 |
| 106 | 76c9d22df19c64a6f2e1 | reference | 0 | 12000 | conventional_vector | 0.979763 | 0.602571 | 0.863519 | 0.0437685 | 0.105062 | 5.26613 | 0.759586 | 0.626896 | 0.112233 | 0.0890452 |
| 107 | abbfc7006ed129cd0003 | A1 | 1 | 4096 | conventional_vector | 0.978353 | 0.602917 | 0.862119 | 0.047799 | 0.113508 | 5.28548 | 0.768621 | 0.639407 | 0.114297 | 0.103704 |
| 108 | e4f4e77565fb6894ac6c | D2 | 0 | 4096 | conventional_vector | 0.974874 | 0.603769 | 0.860126 | 0.0470284 | 0.110521 | 5.27369 | 0.76878 | 0.642958 | 0.120965 | 0.097742 |
| 109 | f6b0ee8aced1e305230b | L1 | 0 | 8192 | conventional_vector | 0.973898 | 0.604008 | 0.860576 | 0.0633418 | 0.123455 | 5.40248 | 0.788878 | 0.606586 | 0.0679301 | 0.0735898 |
| 110 | ce821d26fa7e84dc6239 | G7 | 0 | 4096 | conventional_vector | 0.973408 | 0.604128 | 0.855518 | 0.0576495 | 0.118568 | 5.40722 | 0.768769 | 0.548595 | 0.0984564 | 0.0913642 |
| 111 | 48b3f8b9268829db1a0c | F2 | 0 | 4096 | conventional_vector | 0.973285 | 0.604158 | 0.852173 | 0.0671189 | 0.125766 | 5.66804 | 0.764528 | 0.537449 | 0.112084 | 0.0970985 |
| 112 | 2019d9da56414fc4f241 | ref_s1 | 1 | 8192 | conventional_vector | 0.972624 | 0.60432 | 0.869036 | 0.0501624 | 0.111184 | 5.36952 | 0.746705 | 0.595546 | 0.117504 | 0.097871 |
| 113 | fd890bdcd5cea8fce963 | F4 | 0 | 4096 | conventional_vector | 0.971626 | 0.604565 | 0.85534 | 0.0611282 | 0.120333 | 5.82672 | 0.765891 | 0.54731 | 0.105644 | 0.0862877 |
| 114 | ac2c098e6dd7a1d46fb3 | A1 | 0 | 8192 | conventional_vector | 0.971077 | 0.604699 | 0.863596 | 0.0458292 | 0.11007 | 5.14281 | 0.776709 | 0.661564 | 0.107978 | 0.0924873 |
| 115 | 14ee867a5bd43c4050f7 | A0 | 0 | 4096 | conventional_vector | 0.968599 | 0.605307 | 0.863659 | 0.0493523 | 0.115745 | 5.2354 | 0.763683 | 0.638694 | 0.127821 | 0.100289 |
| 116 | ab9b7bcc02ac536cdb77 | combined | 0 | 12000 | conventional_vector | 0.968104 | 0.605428 | 0.86793 | 0.0384766 | 0.0912084 | 4.84642 | 0.780915 | 0.65142 | 0.108331 | 0.0903843 |
| 117 | c616d1287067d1495d93 | A0 | 1 | 4096 | conventional_vector | 0.968087 | 0.605432 | 0.862912 | 0.0476346 | 0.111421 | 5.38235 | 0.767418 | 0.639915 | 0.107716 | 0.102624 |
| 118 | 7cdb06e6675aaffd6605 | D3 | 0 | 4096 | conventional_vector | 0.966866 | 0.605731 | 0.857722 | 0.050733 | 0.117634 | 5.26748 | 0.762185 | 0.648274 | 0.128986 | 0.0951979 |
| 119 | b8487557da64b4a55469 | P2 | 0 | 8192 | conventional_vector | 0.966622 | 0.605791 | 0.862251 | 0.0545144 | 0.122161 | 5.35812 | 0.771615 | 0.668086 | 0.0927525 | 0.0778328 |
| 120 | ee853ce4ffb7ea2bac00 | A3 | 0 | 4096 | conventional_vector | 0.96653 | 0.605813 | 0.862606 | 0.0485941 | 0.114845 | 5.23223 | 0.765786 | 0.638748 | 0.131049 | 0.103957 |
| 121 | e0f962d84151a7f7bc6f | A1 | 0 | 4096 | conventional_vector | 0.9664 | 0.605845 | 0.86181 | 0.0488936 | 0.117159 | 5.22906 | 0.763534 | 0.639389 | 0.130287 | 0.103715 |
| 122 | 576df4870eaf34f3902e | A0 | 0 | 8192 | conventional_vector | 0.964224 | 0.606378 | 0.865522 | 0.0458832 | 0.109784 | 5.16675 | 0.775667 | 0.662035 | 0.105878 | 0.0909103 |
| 123 | 6f6d377e7159a31c549f | G6 | 0 | 4096 | conventional_vector | 0.963993 | 0.606435 | 0.85503 | 0.0601628 | 0.119698 | 5.65127 | 0.764997 | 0.547164 | 0.112697 | 0.0958776 |
| 124 | 356a6fd1895a3ef45d7b | H4 | 0 | 8192 | conventional_vector | 0.963333 | 0.606597 | 0.855965 | 0.0691567 | 0.135819 | 5.32166 | 0.808711 | 0.590874 | 0.0545421 | 0.0661594 |
| 125 | c2ba68cb049ecf348bb0 | motion | 0 | 6000 | conventional_vector | 0.960149 | 0.607377 | 0.862505 | 0.05245 | 0.118426 | 5.47127 | 0.732717 | 0.579419 | 0.117338 | 0.0938138 |
| 126 | 3234b1eb4450a8cf1d84 | D1 | 0 | 4096 | conventional_vector | 0.956031 | 0.608386 | 0.865519 | 0.0513254 | 0.121278 | 5.33937 | 0.760076 | 0.637398 | 0.128401 | 0.0979642 |
| 127 | 15574ba7577fc0e57f94 | F3 | 0 | 4096 | conventional_vector | 0.953988 | 0.608886 | 0.853925 | 0.0660992 | 0.125056 | 5.65871 | 0.771164 | 0.536048 | 0.0974275 | 0.0880409 |
| 128 | 40fcc4e38806ccd96e00 | G4 | 1 | 4096 | conventional_vector | 0.951719 | 0.609442 | 0.87243 | 0.0574417 | 0.117982 | 5.47697 | 0.781672 | 0.540369 | 0.0861412 | 0.0696465 |
| 129 | 74da44e211cb3f55756b | reference_campaign | 0 | 8192 | conventional_vector | 0.951058 | 0.609604 | 0.870026 | 0.0509015 | 0.117162 | 5.38809 | 0.739324 | 0.60291 | 0.123234 | 0.108258 |
| 130 | c784f5eb3296590a419b | H3 | 0 | 4096 | conventional_vector | 0.949759 | 0.609922 | 0.867154 | 0.0586587 | 0.115028 | 5.4769 | 0.769356 | 0.547775 | 0.07768 | 0.0765251 |
| 131 | 41c2a69f17c90eaca402 | G5 | 0 | 4096 | conventional_vector | 0.94935 | 0.610023 | 0.858531 | 0.061442 | 0.11823 | 5.66377 | 0.776413 | 0.537946 | 0.107385 | 0.0936645 |
| 132 | 2d44bd9fbbd73277cf5a | P2 | 0 | 4096 | conventional_vector | 0.949261 | 0.610044 | 0.867596 | 0.0686608 | 0.152268 | 6.94278 | 0.749536 | 0.656628 | 0.0927525 | 0.0753741 |
| 133 | e2b0d7f78480887db396 | F5 | 0 | 4096 | conventional_vector | 0.948288 | 0.610283 | 0.867474 | 0.0593267 | 0.120961 | 5.5501 | 0.765918 | 0.545877 | 0.0987841 | 0.0890715 |
| 134 | 476fe490ddd46cd7d5dc | G1 | 0 | 4096 | conventional_vector | 0.938971 | 0.612566 | 0.861977 | 0.0589611 | 0.116035 | 5.4345 | 0.77416 | 0.546035 | 0.0989423 | 0.0991534 |
| 135 | 396f6559344eee1f7e27 | motion-s1 | 1 | 6000 | conventional_vector | 0.938859 | 0.612593 | 0.87521 | 0.0520199 | 0.119486 | 5.65121 | 0.712159 | 0.568157 | 0.124059 | 0.0875729 |
| 136 | 90b7f8e86d77743c398b | G3 | 1 | 4096 | conventional_vector | 0.937579 | 0.612907 | 0.867101 | 0.0678072 | 0.130538 | 5.74533 | 0.767262 | 0.538396 | 0.0778787 | 0.0680915 |
| 137 | 279b6cf9294a143852ac | H2 | 0 | 4096 | conventional_vector | 0.936486 | 0.613175 | 0.865123 | 0.0575092 | 0.11584 | 5.43779 | 0.771909 | 0.551915 | 0.0993734 | 0.0882088 |
| 138 | 9da8a06741c46e741ea3 | H1 | 0 | 4096 | conventional_vector | 0.935034 | 0.61353 | 0.86551 | 0.0608503 | 0.120485 | 5.60789 | 0.762606 | 0.54495 | 0.100862 | 0.0857565 |
| 139 | bb68987f84c569795420 | H4 | 0 | 4096 | conventional_vector | 0.933409 | 0.613928 | 0.870787 | 0.0731257 | 0.139078 | 5.60297 | 0.780145 | 0.537635 | 0.0827032 | 0.0701356 |
| 140 | a3298d0c51074a5d53aa | L1 | 0 | 4096 | conventional_vector | 0.91239 | 0.619078 | 0.881763 | 0.0671512 | 0.128924 | 5.70596 | 0.766816 | 0.538368 | 0.0702974 | 0.0735113 |
| 141 | eab9dfac5207219f2590 | E1 | 0 | 4096 | conventional_vector | 0.906822 | 0.620442 | 0.883019 | 0.0553257 | 0.1234 | 13.6724 | 0.693068 | 0.479277 | 0.0894583 | 0.0765075 |
| 142 | cad9e30120010ba194b0 | X5 | 0 | 4096 | conventional_vector | 0.904051 | 0.621121 | 0.87417 | 0.0718136 | 0.137411 | 5.86734 | 0.769812 | 0.546181 | 0.0812879 | 0.0891578 |
| 143 | f39a36fd9807f8f19407 | actions | 0 | 24000 | conventional_vector | 0.902408 | 0.621524 | 0.902791 | 0.0366992 | 0.0896163 | 4.67785 | 0.789177 | 0.682821 | 0.0889556 | 0.0727976 |
| 144 | 9217342328e5708c77ab | reference | 0 | 6000 | conventional_vector | 0.896885 | 0.622877 | 0.906861 | 0.0507165 | 0.1184 | 6.11555 | 0.675359 | 0.547419 | 0.124525 | 0.0869491 |
| 145 | 20296cf6b8efdbccbf38 | reference-s1 | 1 | 6000 | conventional_vector | 0.893756 | 0.623644 | 0.89341 | 0.0535328 | 0.118893 | 5.49177 | 0.724766 | 0.571068 | 0.118908 | 0.089922 |
| 146 | e05d128f85484cf69543 | P5 | 0 | 4096 | conventional_vector | 0.888971 | 0.624816 | 0.892885 | — | 0.240527 | 6.45513 | 0.695362 | 0.649003 | 0.0927525 | 0.066344 |
| 147 | dc9bd77f3aa5de186711 | reference_campaign | 0 | 4096 | conventional_vector | 0.866824 | 0.630242 | 0.894341 | 0.0558859 | 0.131 | 5.67416 | 0.690543 | 0.537027 | 0.111138 | 0.0932178 |
| 148 | 461e2ba2fcabdcc32156 | actions | 0 | 12000 | conventional_vector | 0.86081 | 0.631716 | 0.914311 | 0.040674 | 0.0920019 | 4.88465 | 0.778356 | 0.644992 | 0.109548 | 0.0755644 |
| 149 | 4474ad2512de98c3d262 | ref_s1 | 1 | 4096 | conventional_vector | 0.829966 | 0.639273 | 0.909155 | 0.0545305 | 0.121866 | 5.82364 | 0.684501 | 0.524633 | 0.117589 | 0.0928067 |
| 150 | 6f6ea27da8f3b5c4a5db | P4 | 0 | 4096 | conventional_vector | 0.764757 | 0.65525 | 0.929161 | — | 0.478201 | 6.91664 | 0.581207 | 0.528221 | 0.0927525 | 0.0610371 |
| 151 | 7740a530902015387c9d | actions | 0 | 6000 | conventional_vector | 0.761042 | 0.65616 | 0.965382 | 0.0476021 | 0.101367 | 5.37923 | 0.733187 | 0.568946 | 0.095815 | 0.0718334 |
| 152 | 53368b32e49d65c88c7a | E4 | 0 | 4096 | conventional_vector | 0.748541 | 0.659223 | 0.903709 | 0.158566 | 0.333636 | 112.27 | 0.34411 | 0.524475 | 0.00530719 | -0.0073093 |
| 153 | 3113e9aacd40d587516a | lewm_a | 0 | 10000 | conventional_vector | 0.621585 | 0.690328 | 0.926361 | — | 0.301383 | 5621.95 | 0.0441409 | 0.319963 | 0.0920788 | 0.0786444 |
| 154 | 5798a02dd52bb3292f11 | lewm_b | 0 | 10000 | conventional_vector | 0.504264 | 0.719073 | 1.02036 | — | 0.12127 | 4.84039 | 0.298497 | 0.309539 | 0.0172288 | -0.0073351 |
| 155 | c9317b4a590f205978c7 | E3 | 0 | 4096 | conventional_vector | 0.322724 | 0.763551 | 1.06469 | 0.160893 | 0.398882 | 61.3288 | 0.174004 | 0.473606 | 0.0196414 | 0.00496857 |
| 156 | 0a596c459b41887c0c35 | lewm_c3 | 0 | 10000 | conventional_vector | 0.156157 | 0.804362 | 1.05787 | — | 0.174151 | 2129.43 | 0.0114133 | 0.162307 | 0.0391253 | 0.0382921 |
| 157 | 63b46738a56a357cfc65 | lewm-b256 | 0 | 4000 | conventional_vector | 0.15434 | 0.804807 | 1.08124 | — | 0.075925 | 8728.91 | 0.169947 | 0.205508 | 0.0218618 | -0.0141177 |
| 158 | 52c40f3e4993e9654e38 | lewm-b128 | 0 | 8000 | conventional_vector | 0.147947 | 0.806373 | 1.10408 | — | 0.0347668 | 4284.57 | 0.226563 | 0.225334 | -0.00317638 | -0.0197536 |
| 159 | 7cb58fec503e9ed03730 | lewm-b512 | 0 | 2000 | conventional_vector | 0.0506437 | 0.830214 | 1.10435 | — | 0.416707 | 2617.46 | 0.0418747 | 0.189477 | 0.0165236 | -0.0227175 |
| 160 | 5ffe4bf02772a66f25e5 | lewm_long | 0 | 40000 | conventional_vector | 0.0444078 | 0.831741 | 1.11793 | — | 0.108911 | 4.64225 | 0.355861 | 0.397012 | 0.00329988 | 0.00626591 |
| 161 | a4d7f739ccb0ee9245e4 | lewm_batch128_probe | 0 | 40 | conventional_vector | -0.512563 | 0.968204 | 1.20577 | — | 0.536437 | 67649.5 | 0.00270363 | 0.277656 | 0.0240876 | 0.0165078 |
| 162 | fd9d36c5cae5c1eaf239 | lewm_batch256_probe | 0 | 40 | conventional_vector | -0.564531 | 0.980937 | 1.22241 | — | 0.501449 | 50226.4 | 0.00285333 | 0.235343 | 0.00939092 | -0.0125723 |
| 163 | 6b901b1dc331d529ec76 | lewm_2080_batch512_probe | 0 | 40 | conventional_vector | -1.2861 | 1.15773 | 1.35224 | — | 1.20471 | 69340.6 | 0.00315363 | 0.643954 | 0.0232605 | -0.000229315 |
| 1 | fe673881e04dee44c525 | X2 | 0 | 4096 | persistent_spatial_cnn | 0.960791 | 0.60722 | 0.85421 | 0.041127 | 0.108904 | 15.1151 | 0.770862 | 0.720651 | 0.0985274 | 0.0580159 |
| 2 | 539956ede96041eea029 | Z2 | 0 | 8192 | persistent_spatial_cnn | 0.937157 | 0.61301 | 0.869226 | 0.0266518 | 0.0819443 | 6.82284 | 0.813081 | 0.7497 | 0.0360199 | 0.0396997 |
| 3 | b63eed1fcc163a6734f7 | Y7 | 0 | 16384 | persistent_spatial_cnn | 0.928178 | 0.61521 | 0.88008 | 0.0185863 | 0.0652986 | 7.89105 | 0.853467 | 0.76747 | 0.0334284 | 0.0227092 |
| 4 | 47cc27765668cc7a2520 | X3 | 0 | 8192 | persistent_spatial_cnn | 0.917758 | 0.617763 | 0.879992 | 0.0237685 | 0.0827327 | 9.18308 | 0.815487 | 0.757719 | 0.0385392 | 0.0463366 |
| 5 | d2eb18425fc474477dda | Y7 | 0 | 8192 | persistent_spatial_cnn | 0.917422 | 0.617845 | 0.880623 | 0.0241538 | 0.0771382 | 8.92763 | 0.817423 | 0.748425 | 0.00698068 | 0.0471547 |
| 6 | 8adcc08f695e51cb3d4c | Z1 | 0 | 8192 | persistent_spatial_cnn | 0.908558 | 0.620017 | 0.880345 | 0.0247905 | 0.0712387 | 7.06474 | 0.821661 | 0.752354 | 0.0224897 | 0.0437743 |
| 7 | 5f3a4f0f66d6dbfab62d | Y7 | 0 | 22528 | persistent_spatial_cnn | 0.904306 | 0.621059 | 0.891929 | 0.0172457 | 0.0638427 | 7.64133 | 0.861715 | 0.77329 | 0.0377718 | 0.0306812 |
| 8 | 06c3718858492117304d | Y7 | 0 | 4096 | persistent_spatial_cnn | 0.904155 | 0.621096 | 0.896407 | 0.0351131 | 0.0961886 | 7.809 | 0.785012 | 0.724562 | 0.0201035 | 0.0177536 |
| 9 | 2ec21379cf1929b34cae | Z2 | 0 | 22528 | persistent_spatial_cnn | 0.897659 | 0.622687 | 0.898652 | 0.016621 | 0.0625565 | 7.75007 | 0.862473 | 0.768309 | 0.0393187 | 0.0209651 |
| 10 | ff7ffd1767dc6b35d0ea | Y7 | 0 | 24576 | persistent_spatial_cnn | 0.895399 | 0.623241 | 0.892745 | 0.0171366 | 0.0636754 | 7.73354 | 0.860361 | 0.773036 | 0.0361884 | 0.0267313 |
| 11 | 2b93106b159f8da6ac35 | Z3 | 0 | 16384 | persistent_spatial_cnn | 0.893651 | 0.62367 | 0.892428 | 0.0377395 | 0.09395 | 7.21101 | 0.840251 | 0.773115 | 0.0349933 | 0.0194114 |
| 12 | 59e9dc77d4ae8ed49952 | Z2 | 0 | 24576 | persistent_spatial_cnn | 0.893474 | 0.623713 | 0.900836 | 0.0165378 | 0.0621576 | 7.87312 | 0.862775 | 0.76832 | 0.0358559 | 0.0186257 |
| 13 | d593fda8e166e8393eb0 | Z3 | 0 | 22528 | persistent_spatial_cnn | 0.893418 | 0.623726 | 0.900419 | 0.0335664 | 0.0893423 | 7.22786 | 0.853309 | 0.777309 | 0.0299144 | 0.023909 |
| 14 | 74ed19406c191016b576 | X1 | 0 | 8192 | persistent_spatial_cnn | 0.892309 | 0.623998 | 0.888197 | 0.0350226 | 0.0989611 | 9.20748 | 0.783061 | 0.746805 | 0.0250909 | 0.0371202 |
| 15 | 549ffd499aab43f10af9 | Z1 | 0 | 4096 | persistent_spatial_cnn | 0.883283 | 0.62621 | 0.887561 | 0.0374587 | 0.0935861 | 7.23239 | 0.788309 | 0.729355 | 0.0621742 | 0.0629011 |
| 16 | 0a858aa55d9d7d5209dc | Z3 | 0 | 24576 | persistent_spatial_cnn | 0.882772 | 0.626335 | 0.902162 | 0.0334198 | 0.0886336 | 7.15711 | 0.852863 | 0.777566 | 0.0299102 | 0.0231919 |
| 17 | 8280aafa8738d52ce889 | Z2 | 0 | 4096 | persistent_spatial_cnn | 0.881787 | 0.626576 | 0.879112 | 0.0372388 | 0.0982667 | 7.41584 | 0.791004 | 0.737876 | 0.0273444 | 0.0183341 |
| 18 | 0a4ab50651288f1ca630 | X3 | 0 | 16384 | persistent_spatial_cnn | 0.880233 | 0.626957 | 0.889909 | 0.0178068 | 0.0645814 | 10.9969 | 0.851495 | 0.771655 | 0.0157748 | 0.0123387 |
| 19 | 55d3637eaa53a8a4ed2d | Z2 | 0 | 16384 | persistent_spatial_cnn | 0.879204 | 0.627209 | 0.894618 | 0.0184104 | 0.06534 | 7.54187 | 0.85346 | 0.765527 | 0.034094 | 0.0187931 |
| 20 | b401ab867b9e91664317 | X1 | 0 | 16384 | persistent_spatial_cnn | 0.871639 | 0.629063 | 0.897754 | 0.0212397 | 0.0695442 | 8.77987 | 0.832887 | 0.76181 | 0.0134631 | 0.0161881 |
| 21 | 0b0ac91f025d1a9c5e04 | Z1 | 0 | 16384 | persistent_spatial_cnn | 0.862382 | 0.631331 | 0.897523 | 0.0195091 | 0.0598962 | 7.58553 | 0.858116 | 0.771286 | 0.0378904 | 0.0358806 |
| 22 | 1f631731b4af24baedcd | X1 | 0 | 22528 | persistent_spatial_cnn | 0.854709 | 0.633211 | 0.90455 | 0.0187214 | 0.0666819 | 10.6195 | 0.848646 | 0.765773 | 0.0157647 | 0.0171996 |
| 23 | 909e3cb57e4613c3bb30 | X3 | 0 | 4096 | persistent_spatial_cnn | 0.85391 | 0.633406 | 0.900761 | 0.0339714 | 0.0912759 | 8.58957 | 0.784572 | 0.713974 | 0.0620458 | 0.0781139 |
| 24 | c67a9f387f2f159e73ce | Z1 | 0 | 22528 | persistent_spatial_cnn | 0.84177 | 0.636381 | 0.907668 | 0.0178852 | 0.0572631 | 7.75111 | 0.866377 | 0.776214 | 0.0417709 | 0.0372328 |
| 25 | 93a6b57ed34ab1e89b0b | Z1 | 0 | 24576 | persistent_spatial_cnn | 0.841171 | 0.636528 | 0.908996 | 0.0177701 | 0.0567083 | 7.73983 | 0.866826 | 0.776503 | 0.0391656 | 0.0372207 |
| 26 | 3bd6d9b21e96fd3e4753 | Y2 | 0 | 16384 | persistent_spatial_cnn | 0.840724 | 0.636637 | 0.905222 | 0.0219748 | 0.0761398 | 11.8666 | 0.851051 | 0.769735 | 0.0306499 | 0.0115126 |
| 27 | 428b17ad23f490bf30ba | Y2 | 0 | 8192 | persistent_spatial_cnn | 0.825435 | 0.640383 | 0.907314 | 0.0333945 | 0.0954528 | 9.55476 | 0.799288 | 0.753379 | 0.0206499 | 0.0220649 |
| 28 | c9ad0a50c046ba323593 | X3 | 0 | 22528 | persistent_spatial_cnn | 0.823152 | 0.640942 | 0.911577 | 0.0157219 | 0.0636945 | 10.3363 | 0.863514 | 0.775345 | 0.0298346 | 0.021039 |
| 29 | 2fd4336c79430b4c9a5a | Z3 | 0 | 8192 | persistent_spatial_cnn | 0.82073 | 0.641536 | 0.905709 | 0.051845 | 0.118029 | 7.00248 | 0.794158 | 0.740475 | 0.0437755 | 0.0361845 |
| 30 | 7dbdd459dab8eb36e3b3 | X3 | 0 | 24576 | persistent_spatial_cnn | 0.8178 | 0.642254 | 0.914121 | 0.0156367 | 0.0638337 | 10.4031 | 0.86532 | 0.775482 | 0.0296654 | 0.0197952 |
| 31 | c459d24b7bbf9c755119 | X1 | 0 | 24576 | persistent_spatial_cnn | 0.815278 | 0.642871 | 0.913141 | 0.0185914 | 0.0662129 | 10.6791 | 0.849998 | 0.76582 | 0.0141551 | 0.0180963 |
| 32 | 83474b8999711c102932 | Y2 | 0 | 22528 | persistent_spatial_cnn | 0.803362 | 0.645791 | 0.924862 | 0.0196097 | 0.0717593 | 11.8141 | 0.863504 | 0.771961 | 0.0316335 | 0.0125124 |
| 33 | c06d7ead06ec0791c910 | Y2 | 0 | 24576 | persistent_spatial_cnn | 0.802772 | 0.645936 | 0.925175 | 0.0194682 | 0.0712755 | 11.822 | 0.863654 | 0.772134 | 0.0337584 | 0.0132956 |
| 34 | 9198437ea36d0d934eba | Z3 | 0 | 4096 | persistent_spatial_cnn | 0.782528 | 0.650895 | 0.933517 | 0.066399 | 0.134714 | 6.93369 | 0.71831 | 0.638986 | 0.0588177 | 0.0675395 |
| 35 | f9ada4e7332c670864cf | X1 | 0 | 4096 | persistent_spatial_cnn | 0.772234 | 0.653418 | 0.934101 | 0.0474609 | 0.113703 | 10.2086 | 0.626551 | 0.616208 | 0.010068 | 0.0210162 |
| 36 | 3d93522f12c3ca61b5c6 | Z4 | 0 | 8192 | persistent_spatial_cnn | 0.742913 | 0.660602 | 0.947838 | 0.024443 | 0.0993568 | 9.10737 | 0.792512 | 0.766088 | 0.0504344 | 0.0298813 |
| 37 | 7074a918f5af9e21eede | Z4 | 0 | 16384 | persistent_spatial_cnn | 0.723882 | 0.665264 | 0.964723 | 0.016347 | 0.0880616 | 9.3567 | 0.836639 | 0.797984 | 0.0331273 | 0.0266891 |
| 38 | 96b245c38809256d73fc | Y2 | 0 | 4096 | persistent_spatial_cnn | 0.72231 | 0.665649 | 0.942099 | 0.041697 | 0.107995 | 11.2925 | 0.750018 | 0.675402 | 0.0332066 | 0.0297019 |
| 39 | 8792138989ddf059f78e | Z4 | 0 | 22528 | persistent_spatial_cnn | 0.710905 | 0.668444 | 0.972362 | 0.0136746 | 0.0797442 | 9.21034 | 0.84745 | 0.805502 | 0.0331779 | 0.0242206 |
| 40 | 7e88b4ed5c1016ca8c1d | Z4 | 0 | 24576 | persistent_spatial_cnn | 0.702929 | 0.670398 | 0.974501 | 0.0135339 | 0.0790115 | 9.14202 | 0.850607 | 0.806665 | 0.0310417 | 0.025627 |
| 41 | caae166bfd4d6a7df246 | Z4 | 0 | 4096 | persistent_spatial_cnn | 0.694476 | 0.672469 | 0.964979 | 0.0307364 | 0.110907 | 9.2108 | 0.751816 | 0.709144 | 0.0294392 | 0.0178429 |
| 42 | c660f71b944dcc2ce7b9 | X2 | 0 | 16384 | persistent_spatial_cnn | 0.390205 | 0.747018 | 1.04353 | 0.000728681 | 0.00158353 | 296.378 | 0.0252209 | 0.0002227 | 0.0156912 | 0.0158431 |
| 43 | 3f96084775cfb0a92eea | X2 | 0 | 24576 | persistent_spatial_cnn | 0.382488 | 0.748909 | 1.03968 | 0.000285225 | 0.000604441 | 154.307 | 0.0466985 | 0.000136976 | 0.0387047 | 0.0340407 |
| 44 | abd07d695fed5f95a668 | X2 | 0 | 8192 | persistent_spatial_cnn | 0.382245 | 0.748968 | 1.02658 | 0.190192 | 0.88442 | 2876.6 | 0.00961511 | 0.157418 | -0.0393857 | -0.0613902 |
| 45 | f9dbea64146cdbcfc892 | X2 | 0 | 22528 | persistent_spatial_cnn | 0.373634 | 0.751078 | 1.03932 | 0.000295081 | 0.000609646 | 154.702 | 0.0459473 | 0.000131479 | 0.0327454 | 0.0334982 |
| 1 | 98582c476db5026fcbf3 | Y5 | 0 | 24576 | structured_vector | 1.12235 | 0.567636 | 0.810731 | 0.0402475 | 0.0844476 | 4.48796 | 0.86094 | 0.698755 | 0.0672507 | 0.0655508 |
| 2 | 3b15804e5b4c57f4d1da | Y5 | 0 | 22528 | structured_vector | 1.12108 | 0.567948 | 0.811902 | 0.0404616 | 0.085204 | 4.49768 | 0.861397 | 0.698747 | 0.0674905 | 0.0673797 |
| 3 | 76e00720d5c8b09bb7b8 | X4 | 0 | 22528 | structured_vector | 1.11822 | 0.568647 | 0.819896 | 0.0400978 | 0.0848846 | 4.7442 | 0.859889 | 0.701327 | 0.0671056 | 0.0726591 |
| 4 | 2dcf49e2dbdeb8d4ce9d | Y5 | 0 | 16384 | structured_vector | 1.10756 | 0.571261 | 0.814683 | 0.0440892 | 0.0924878 | 4.53965 | 0.847278 | 0.685627 | 0.0816817 | 0.0763998 |
| 5 | 53a66e1d5600f9818172 | X4 | 0 | 24576 | structured_vector | 1.10705 | 0.571384 | 0.818585 | 0.0398652 | 0.0841669 | 4.74567 | 0.858836 | 0.701416 | 0.0670546 | 0.0712519 |
| 6 | 4695f46c882066a16a5c | Y4 | 0 | 24576 | structured_vector | 1.10687 | 0.571429 | 0.817248 | 0.0443265 | 0.0935765 | 9.10124 | 0.858252 | 0.700546 | 0.0500698 | 0.0562359 |
| 7 | 1e786ee29006105ac120 | Y4 | 0 | 22528 | structured_vector | 1.10659 | 0.571498 | 0.817593 | 0.0445299 | 0.0940374 | 9.47748 | 0.857198 | 0.700824 | 0.0493613 | 0.0568838 |
| 8 | 5f298fc8cb0d0feac91b | T5 | 0 | 22528 | structured_vector | 1.10514 | 0.571853 | 0.817775 | 0.0396359 | 0.0862186 | 5.71552 | 0.849231 | 0.701225 | 0.108804 | 0.0910288 |
| 9 | ba785817fbaa5aae8514 | Y6 | 0 | 22528 | structured_vector | 1.10477 | 0.571942 | 0.819847 | 0.041684 | 0.0873456 | 4.66479 | 0.860198 | 0.699158 | 0.0824337 | 0.0773534 |
| 10 | 221e8c840a6d64244c65 | T5 | 0 | 24576 | structured_vector | 1.10361 | 0.572228 | 0.818434 | 0.0395126 | 0.0854353 | 5.74794 | 0.849234 | 0.701249 | 0.108317 | 0.0902465 |
| 11 | 5821a522aeeed243f0f5 | Y6 | 0 | 24576 | structured_vector | 1.1036 | 0.57223 | 0.82061 | 0.0414727 | 0.0867199 | 4.66177 | 0.860497 | 0.699553 | 0.082572 | 0.0742115 |
| 12 | b479f024a0dddeab4081 | Y4 | 0 | 8192 | structured_vector | 1.10353 | 0.572247 | 0.815288 | 0.0562153 | 0.116169 | 10.3909 | 0.815015 | 0.632136 | 0.0533696 | 0.0420191 |
| 13 | 37acf9e722a0664f6d73 | X4 | 0 | 16384 | structured_vector | 1.09937 | 0.573267 | 0.822012 | 0.0437924 | 0.0913284 | 4.69385 | 0.85104 | 0.691065 | 0.0739185 | 0.0740037 |
| 14 | 76bb3dd8beaaafe822b3 | X7 | 0 | 8192 | structured_vector | 1.09792 | 0.573622 | 0.815785 | 0.0540468 | 0.102916 | 6.19839 | 0.789798 | 0.616588 | 0.107724 | 0.0830562 |
| 15 | 6338a10580b32e204459 | X8 | 0 | 24576 | structured_vector | 1.09568 | 0.57417 | 0.822883 | 0.0262355 | 0.070769 | 4.74948 | 0.851047 | 0.690399 | 0.094777 | 0.0893735 |
| 16 | 365827baba88e6b3ec31 | T3 | 0 | 22528 | structured_vector | 1.09557 | 0.574199 | 0.82177 | 0.0249718 | 0.0700306 | 5.71327 | 0.846697 | 0.668948 | 0.099605 | 0.0898119 |
| 17 | dbfed3e217ea39e563f5 | X8 | 0 | 22528 | structured_vector | 1.09533 | 0.574257 | 0.823 | 0.0264449 | 0.0716428 | 4.7583 | 0.850447 | 0.689965 | 0.0954195 | 0.0915838 |
| 18 | 6ae1c3bf253bc1514190 | Y3 | 0 | 24576 | structured_vector | 1.09496 | 0.574347 | 0.821215 | 0.0302742 | 0.0778023 | 4.55485 | 0.851351 | 0.697584 | 0.0763234 | 0.0790391 |
| 19 | 40a1b642bcac83378430 | X7 | 0 | 22528 | structured_vector | 1.09401 | 0.574579 | 0.82336 | 0.0466539 | 0.0874369 | 5.14089 | 0.828093 | 0.687566 | 0.0918294 | 0.0699291 |
| 20 | 31b4295688c7ab40b6cd | X7 | 0 | 16384 | structured_vector | 1.09335 | 0.574741 | 0.816608 | 0.049055 | 0.091815 | 5.55864 | 0.822225 | 0.675875 | 0.0954087 | 0.0681724 |
| 21 | a7d7d0446ab8bdb6043f | Y3 | 0 | 22528 | structured_vector | 1.09318 | 0.574783 | 0.821022 | 0.0304471 | 0.0784709 | 4.56759 | 0.851658 | 0.69782 | 0.076906 | 0.0794921 |
| 22 | b0b52b13acea5471c735 | L2 | 0 | 32768 | structured_vector | 1.09295 | 0.57484 | 0.820299 | 0.0558822 | 0.115378 | 5.86907 | 0.838576 | 0.707387 | 0.111187 | 0.0870807 |
| 23 | c53c5492b4b8c59f85ec | X8 | 0 | 16384 | structured_vector | 1.09165 | 0.575158 | 0.823884 | 0.0298018 | 0.0781292 | 4.7755 | 0.841441 | 0.677218 | 0.107878 | 0.0986729 |
| 24 | 17beb6a981d697e76b11 | X7 | 0 | 24576 | structured_vector | 1.09149 | 0.575196 | 0.823495 | 0.0463724 | 0.0869574 | 5.12656 | 0.828388 | 0.688092 | 0.0896913 | 0.0693074 |
| 25 | 15dc3d1a11162127eec2 | T5 | 0 | 16384 | structured_vector | 1.08755 | 0.576162 | 0.821163 | 0.0430425 | 0.0935264 | 5.75405 | 0.845195 | 0.690284 | 0.117202 | 0.0931942 |
| 26 | dca03eecb718b68f704e | Y6 | 0 | 16384 | structured_vector | 1.08747 | 0.576183 | 0.822062 | 0.0453925 | 0.094585 | 4.865 | 0.85194 | 0.687343 | 0.0989169 | 0.0851538 |
| 27 | 83170794df9c9c958f71 | T1 | 0 | 22528 | structured_vector | 1.08502 | 0.576783 | 0.823669 | 0.040075 | 0.0872748 | 4.56588 | 0.849848 | 0.70258 | 0.0896717 | 0.0681167 |
| 28 | 5f9b5efc67f6a68eecac | T3 | 0 | 16384 | structured_vector | 1.08466 | 0.576872 | 0.823716 | 0.0288066 | 0.0775522 | 7.37743 | 0.841746 | 0.656874 | 0.108089 | 0.0963527 |
| 29 | 1fc7ec65bda112aae76b | Y4 | 0 | 16384 | structured_vector | 1.08403 | 0.577025 | 0.821197 | 0.047847 | 0.100632 | 6.82214 | 0.848779 | 0.688306 | 0.0522897 | 0.0527787 |
| 30 | eecb7c64cc04d78b4228 | Y3 | 0 | 8192 | structured_vector | 1.08315 | 0.577241 | 0.822087 | 0.0428385 | 0.102985 | 5.08841 | 0.815779 | 0.627473 | 0.09731 | 0.0870887 |
| 31 | 37c66de7134ae298e49d | T3 | 0 | 24576 | structured_vector | 1.08261 | 0.577374 | 0.823393 | 0.0248226 | 0.0695189 | 5.32925 | 0.84684 | 0.669422 | 0.0991715 | 0.0874378 |
| 32 | 78419d089f67764cf702 | T1 | 0 | 24576 | structured_vector | 1.08236 | 0.577434 | 0.824008 | 0.0398212 | 0.0866026 | 4.54524 | 0.852255 | 0.702491 | 0.0884978 | 0.0657292 |
| 33 | 0cd50554bcacbd293881 | Y1 | 0 | 32768 | structured_vector | 1.07938 | 0.578164 | 0.824088 | 0.0606699 | 0.123157 | 78.6853 | 0.839924 | 0.704812 | 0.0599556 | 0.0593577 |
| 34 | 894178eafa00b19f4231 | S3 | 0 | 24576 | structured_vector | 1.07897 | 0.578264 | 0.823023 | 0.0398079 | 0.086327 | 5.35434 | 0.847751 | 0.701723 | 0.105588 | 0.0824216 |
| 35 | 60d3414aa9999d26020b | Y3 | 0 | 16384 | structured_vector | 1.07728 | 0.578679 | 0.824685 | 0.033985 | 0.0866252 | 4.63815 | 0.84865 | 0.686254 | 0.0870495 | 0.0899794 |
| 36 | 980d785f1682c934ef01 | L2 | 0 | 49152 | structured_vector | 1.07687 | 0.578778 | 0.833084 | 0.0546974 | 0.117956 | 6.36237 | 0.830024 | 0.724686 | 0.0893693 | 0.0802494 |
| 37 | d211c29c4bcb20c0a368 | Y1 | 0 | 24576 | structured_vector | 1.0766 | 0.578846 | 0.826984 | 0.0630466 | 0.125821 | 85.4665 | 0.842627 | 0.698314 | 0.061507 | 0.0820286 |
| 38 | 7a91dd1a9fc90fc9fcd3 | L2 | 0 | 16384 | structured_vector | 1.07621 | 0.578941 | 0.826293 | 0.0607148 | 0.132986 | 5.86906 | 0.814537 | 0.669205 | 0.120031 | 0.101794 |
| 39 | 6ce5595fb262137cf8b9 | Y5 | 0 | 8192 | structured_vector | 1.07378 | 0.579536 | 0.81807 | 0.0569855 | 0.12332 | 4.98794 | 0.804809 | 0.616546 | 0.105867 | 0.0824004 |
| 40 | 3fcc5010e3ab341c0448 | L2 | 0 | 24576 | structured_vector | 1.07198 | 0.579976 | 0.820541 | 0.058996 | 0.120431 | 6.03977 | 0.835411 | 0.693546 | 0.116069 | 0.0718722 |
| 41 | 352a96d830a5a4c2ff40 | S3 | 0 | 8192 | structured_vector | 1.07142 | 0.580115 | 0.825049 | 0.0513276 | 0.107283 | 5.64674 | 0.803912 | 0.636136 | 0.109386 | 0.0848593 |
| 42 | 1831ab38c21acd4b1406 | S2 | 0 | 24576 | structured_vector | 1.06984 | 0.580501 | 0.829944 | 0.0449046 | 0.0985786 | 13.3274 | 0.844889 | 0.699907 | 0.0829856 | 0.0833578 |
| 43 | b354f7e078733f087413 | T5 | 0 | 8192 | structured_vector | 1.06871 | 0.580778 | 0.817993 | 0.0520153 | 0.109429 | 6.01744 | 0.802539 | 0.626185 | 0.143106 | 0.0906888 |
| 44 | 01963ee3e58073a5ae53 | Y6 | 0 | 8192 | structured_vector | 1.06844 | 0.580845 | 0.821958 | 0.051941 | 0.111429 | 4.96521 | 0.813505 | 0.619396 | 0.13592 | 0.10341 |
| 45 | f04090b31a1303403382 | T1 | 0 | 16384 | structured_vector | 1.06607 | 0.581425 | 0.826672 | 0.0435317 | 0.0943662 | 4.57768 | 0.843233 | 0.694455 | 0.0894346 | 0.06703 |
| 46 | 580df21abc5b5d643384 | X4 | 0 | 8192 | structured_vector | 1.06477 | 0.581745 | 0.823333 | 0.0509448 | 0.105787 | 4.82144 | 0.815756 | 0.629948 | 0.112753 | 0.0953156 |
| 47 | 6e99f3573d6b0d674d48 | Y1 | 0 | 45056 | structured_vector | 1.06258 | 0.582281 | 0.830844 | 0.0573816 | 0.11754 | 206.018 | 0.831059 | 0.717996 | 0.0430781 | 0.0486855 |
| 48 | 31b81095e6c1705e30d0 | T1 | 0 | 8192 | structured_vector | 1.06156 | 0.58253 | 0.828633 | 0.0508429 | 0.103661 | 4.76789 | 0.806601 | 0.633411 | 0.0906099 | 0.0591103 |
| 49 | 9e01a1fcce01dba0c7c3 | S3 | 0 | 16384 | structured_vector | 1.06138 | 0.582574 | 0.826641 | 0.0436752 | 0.0941444 | 5.3521 | 0.839183 | 0.691728 | 0.111204 | 0.0878549 |
| 50 | 3482c9d0f65fb8c74c54 | Y1 | 0 | 16384 | structured_vector | 1.05758 | 0.583505 | 0.828799 | 0.0693367 | 0.135654 | 88.5532 | 0.829263 | 0.66989 | 0.0764949 | 0.0721256 |
| 51 | 3c9e6a5498cf54938f05 | L2 | 0 | 65536 | structured_vector | 1.05438 | 0.584291 | 0.841782 | 0.0531639 | 0.114885 | 6.25673 | 0.818762 | 0.735588 | 0.0830699 | 0.0629617 |
| 52 | 7b805c8d5540bfcd8186 | L2 | 0 | 8192 | structured_vector | 1.05424 | 0.584323 | 0.829436 | 0.0598409 | 0.126346 | 6.40638 | 0.790235 | 0.601622 | 0.142016 | 0.113042 |
| 53 | b375b38779a57fd74619 | L2 | 0 | 90112 | structured_vector | 1.05057 | 0.585223 | 0.851334 | 0.051735 | 0.118314 | 6.15151 | 0.813795 | 0.741948 | 0.0853606 | 0.0633751 |
| 54 | bf79ba83fabd4eef9fd7 | S2 | 0 | 16384 | structured_vector | 1.04998 | 0.585368 | 0.838032 | 0.0484324 | 0.103846 | 11.3747 | 0.844292 | 0.689449 | 0.0883568 | 0.0867835 |
| 55 | ee13f5792d6213283807 | Y1 | 0 | 8192 | structured_vector | 1.04907 | 0.58559 | 0.822406 | 0.0681737 | 0.131192 | 127.184 | 0.805842 | 0.616794 | 0.0730165 | 0.0733922 |
| 56 | 97de786778d6968db7cb | L3 | 0 | 32768 | structured_vector | 1.049 | 0.585607 | 0.847994 | 0.0921954 | 0.19118 | 6.61516 | 0.838876 | 0.717132 | 0.0559534 | 0.0536933 |
| 57 | b532433021762d5d04a1 | T3 | 0 | 8192 | structured_vector | 1.04817 | 0.585811 | 0.829985 | 0.0437303 | 0.107849 | 7.00737 | 0.801948 | 0.584052 | 0.111982 | 0.0904721 |
| 58 | 143917bdb08df3ec966f | S1 | 0 | 24576 | structured_vector | 1.04679 | 0.58615 | 0.842307 | 0.0509638 | 0.10991 | 11.215 | 0.838284 | 0.692965 | 0.0961948 | 0.0813255 |
| 59 | cdb761abaaa38908374c | L2 | 0 | 81920 | structured_vector | 1.04515 | 0.586552 | 0.848547 | 0.0519827 | 0.117175 | 6.1117 | 0.813349 | 0.741726 | 0.0860678 | 0.0635288 |
| 60 | e0e44f871b3335aa3ea6 | X8 | 0 | 8192 | structured_vector | 1.04307 | 0.58706 | 0.831415 | 0.0378176 | 0.094696 | 4.88834 | 0.807953 | 0.605979 | 0.126091 | 0.113839 |
| 61 | 45fbda34fd8395b69a31 | T2 | 0 | 22528 | structured_vector | 1.03926 | 0.587993 | 0.83881 | 0.0994147 | 0.182534 | 4.72281 | 0.848643 | 0.720311 | 0.0595085 | 0.0727471 |
| 62 | 80917150afd1dd33d35e | L2 | 0 | 4096 | structured_vector | 1.03913 | 0.588026 | 0.826137 | 0.0662382 | 0.144536 | 6.76687 | 0.75015 | 0.513241 | 0.14187 | 0.128526 |
| 63 | e3a09c8ec3574e12c7a5 | Y8 | 0 | 16384 | structured_vector | 1.03861 | 0.588153 | 0.838558 | 0.0654495 | 0.0965632 | 4.7366 | 0.862442 | 0.717779 | 0.0680905 | 0.0567084 |
| 64 | 963b836d0213460bf147 | L4 | 0 | 32768 | structured_vector | 1.03787 | 0.588334 | 0.833135 | 0.0470904 | 0.106772 | 5.33848 | 0.84263 | 0.711702 | 0.0775152 | 0.0664226 |
| 65 | 0bfc9fdb7136ac0f9087 | T6 | 0 | 24576 | structured_vector | 1.03758 | 0.588404 | 0.847515 | 0.0766876 | 0.167365 | 5.88187 | 0.841743 | 0.724292 | 0.0552893 | 0.0732429 |
| 66 | 608fb75225d821ac6069 | T2 | 0 | 24576 | structured_vector | 1.03732 | 0.58847 | 0.838728 | 0.0991036 | 0.181927 | 4.71221 | 0.846088 | 0.720698 | 0.0576798 | 0.0730924 |
| 67 | 6eabf3c153441fe1a827 | T6 | 0 | 22528 | structured_vector | 1.03508 | 0.589019 | 0.847061 | 0.0770283 | 0.168209 | 6.27193 | 0.841894 | 0.724133 | 0.0548534 | 0.0755389 |
| 68 | 0715602b5cc6cf14893d | Y6 | 0 | 4096 | structured_vector | 1.03407 | 0.589264 | 0.830772 | 0.0529022 | 0.115542 | 5.03517 | 0.762893 | 0.551272 | 0.14784 | 0.112135 |
| 69 | 88a4129db9cad6106061 | Y8 | 0 | 22528 | structured_vector | 1.0331 | 0.589502 | 0.842036 | 0.0605266 | 0.0905274 | 4.58919 | 0.86605 | 0.727929 | 0.0639639 | 0.0516231 |
| 70 | 4f183a54411cfe01a16e | T2 | 0 | 16384 | structured_vector | 1.03264 | 0.589617 | 0.84058 | 0.104379 | 0.190858 | 4.83636 | 0.840681 | 0.711579 | 0.0663818 | 0.0638931 |
| 71 | 9370a2db854d61d3b949 | Y1 | 0 | 4096 | structured_vector | 1.03238 | 0.589681 | 0.825079 | 0.0723808 | 0.138658 | 351.266 | 0.77478 | 0.553111 | 0.0838163 | 0.0734439 |
| 72 | a44003f4289a93fd5054 | L4 | 0 | 24576 | structured_vector | 1.03195 | 0.589784 | 0.837207 | 0.0498218 | 0.109585 | 5.34521 | 0.841594 | 0.697463 | 0.0930182 | 0.0759345 |
| 73 | e3d0ee4fb750c8ceeb3d | T4 | 0 | 22528 | structured_vector | 1.03118 | 0.589972 | 0.843328 | 0.0737889 | 0.157483 | 4.82111 | 0.852848 | 0.721444 | 0.064709 | 0.0614695 |
| 74 | a8e2d6ce208fb4933601 | Y4 | 0 | 4096 | structured_vector | 1.0311 | 0.589993 | 0.830645 | 0.0552152 | 0.118435 | 4.94187 | 0.769513 | 0.575682 | 0.067672 | 0.0422359 |
| 75 | ce07d36339dd41468d3f | Y8 | 0 | 24576 | structured_vector | 1.02994 | 0.590278 | 0.843858 | 0.0602427 | 0.0895959 | 4.594 | 0.866808 | 0.728026 | 0.0630379 | 0.0507584 |
| 76 | 4d4894ed2a404def7a81 | T5 | 0 | 4096 | structured_vector | 1.02918 | 0.590465 | 0.826216 | 0.0543603 | 0.116884 | 6.69111 | 0.767266 | 0.549751 | 0.156741 | 0.118135 |
| 77 | 72157edc8f6b9d069fb4 | X7 | 0 | 4096 | structured_vector | 1.02791 | 0.590776 | 0.83454 | 0.05198 | 0.0944744 | 5.64058 | 0.776734 | 0.545921 | 0.13146 | 0.0949523 |
| 78 | 45c84e811d1a8f775006 | T4 | 0 | 24576 | structured_vector | 1.02782 | 0.590798 | 0.843637 | 0.0734759 | 0.156679 | 4.79127 | 0.852999 | 0.721956 | 0.06404 | 0.0588652 |
| 79 | 7682aeac3925e9db6237 | S1 | 0 | 16384 | structured_vector | 1.02704 | 0.590988 | 0.84623 | 0.0545097 | 0.115662 | 11.6333 | 0.828961 | 0.682296 | 0.101997 | 0.0840488 |
| 80 | cf83a44458773e900b11 | Y5 | 0 | 4096 | structured_vector | 1.02682 | 0.591041 | 0.829098 | 0.0534676 | 0.119422 | 5.01906 | 0.765605 | 0.550182 | 0.120804 | 0.0832074 |
| 81 | 28a4e7b2fc78ba3e73e1 | S1 | 0 | 8192 | structured_vector | 1.0267 | 0.591071 | 0.846564 | 0.0644278 | 0.130854 | 13.5954 | 0.796674 | 0.618 | 0.109805 | 0.0949925 |
| 82 | fba6fb08d51135ea9cdb | T6 | 0 | 16384 | structured_vector | 1.02464 | 0.591577 | 0.845936 | 0.0817112 | 0.176059 | 6.18326 | 0.842192 | 0.715889 | 0.0625255 | 0.0750611 |
| 83 | 6f98cb930d409da4c229 | Y3 | 0 | 4096 | structured_vector | 1.02463 | 0.591577 | 0.834044 | 0.0502179 | 0.124148 | 4.87597 | 0.776719 | 0.56432 | 0.133741 | 0.11432 |
| 84 | f62d8a373ce9c9bf3dab | T6 | 0 | 8192 | structured_vector | 1.02097 | 0.592475 | 0.842296 | 0.0945881 | 0.203511 | 16.2819 | 0.811241 | 0.675494 | 0.0567836 | 0.0715393 |
| 85 | 6666ebe8522c6f1e242d | L3 | 0 | 65536 | structured_vector | 1.01962 | 0.592807 | 0.864858 | 0.0855573 | 0.184324 | 5.94817 | 0.818467 | 0.739561 | 0.047486 | 0.0470647 |
| 86 | a4a96eb48584163e6a9e | L3 | 0 | 49152 | structured_vector | 1.0194 | 0.59286 | 0.85265 | 0.0888943 | 0.187238 | 6.31563 | 0.822976 | 0.727325 | 0.050983 | 0.064889 |
| 87 | bb20f5a3b0f1ab856e67 | L4 | 0 | 88064 | structured_vector | 1.01812 | 0.593173 | 0.857668 | 0.0369284 | 0.0941678 | 5.43729 | 0.831682 | 0.747255 | 0.0597889 | 0.0539521 |
| 88 | 44f81664137af94f46af | L4 | 0 | 49152 | structured_vector | 1.01686 | 0.593483 | 0.843504 | 0.0450231 | 0.103759 | 5.52279 | 0.840393 | 0.728989 | 0.0716815 | 0.0771671 |
| 89 | 2b6ac2cbbb92c1c189c1 | X4 | 0 | 4096 | structured_vector | 1.0164 | 0.593595 | 0.833474 | 0.0510102 | 0.113611 | 5.05966 | 0.773721 | 0.550997 | 0.158551 | 0.115665 |
| 90 | 2f902d3fa7ab4f5cd86e | L4 | 0 | 81920 | structured_vector | 1.01585 | 0.593731 | 0.857307 | 0.0374561 | 0.0940481 | 5.51912 | 0.832582 | 0.745443 | 0.05972 | 0.0574191 |
| 91 | fa1c236900a3b0a201c3 | L3 | 0 | 8192 | structured_vector | 1.01558 | 0.593796 | 0.846626 | 0.0963969 | 0.203024 | 6.40828 | 0.804793 | 0.669512 | 0.0752435 | 0.0708361 |
| 92 | cefc05a2d2bd580f5bfe | Y8 | 0 | 8192 | structured_vector | 1.0147 | 0.59401 | 0.843588 | 0.0765081 | 0.107467 | 4.99772 | 0.824328 | 0.656142 | 0.0886838 | 0.0680281 |
| 93 | 7566b4ece6e591222f62 | L3 | 0 | 94208 | structured_vector | 1.01404 | 0.594173 | 0.87017 | 0.0805023 | 0.182071 | 5.78625 | 0.8132 | 0.745281 | 0.0510726 | 0.0474121 |
| 94 | 700682cb1235fe105b9a | X8 | 0 | 4096 | structured_vector | 1.01249 | 0.594553 | 0.850697 | 0.045013 | 0.116588 | 5.23811 | 0.76335 | 0.539676 | 0.149316 | 0.116003 |
| 95 | 93bc132894ec682cb735 | L4 | 0 | 8192 | structured_vector | 1.01091 | 0.594941 | 0.842958 | 0.0587528 | 0.130258 | 5.67265 | 0.791447 | 0.625983 | 0.101305 | 0.0710836 |
| 96 | 0b1c69cc62791a358b21 | L4 | 0 | 65536 | structured_vector | 1.00982 | 0.595206 | 0.851299 | 0.040523 | 0.0963174 | 5.70631 | 0.83349 | 0.740764 | 0.0616641 | 0.0599877 |
| 97 | ca54c00ec7201bb90859 | T4 | 0 | 16384 | structured_vector | 1.00897 | 0.595415 | 0.84607 | 0.0774531 | 0.165355 | 5.04602 | 0.846843 | 0.712511 | 0.0747173 | 0.0665417 |
| 98 | 3564ed30ff2f4c149b6f | L3 | 0 | 24576 | structured_vector | 1.00851 | 0.595527 | 0.852644 | 0.0937148 | 0.192289 | 6.26707 | 0.840086 | 0.711392 | 0.063316 | 0.0525175 |
| 99 | 55a390a280e3b1bc25b6 | L3 | 0 | 81920 | structured_vector | 1.00851 | 0.595529 | 0.868985 | 0.0822145 | 0.1833 | 5.78129 | 0.815306 | 0.743575 | 0.0500899 | 0.0487316 |
| 100 | 22aaad00482688b94d63 | T4 | 0 | 8192 | structured_vector | 1.00806 | 0.595639 | 0.846028 | 0.0823391 | 0.176746 | 6.13342 | 0.806149 | 0.675871 | 0.0846498 | 0.0669492 |
| 101 | 24a7dd11da87dfec22b8 | L3 | 0 | 16384 | structured_vector | 1.00707 | 0.595882 | 0.85483 | 0.0973252 | 0.204892 | 6.49233 | 0.833467 | 0.697213 | 0.0810671 | 0.0679774 |
| 102 | e466b449dce5988ca441 | L4 | 0 | 16384 | structured_vector | 1.00655 | 0.596007 | 0.845454 | 0.0525842 | 0.11732 | 5.39495 | 0.826098 | 0.680786 | 0.102623 | 0.0914506 |
| 103 | c84da6d4ce3ef783163a | S3 | 0 | 4096 | structured_vector | 1.00203 | 0.597116 | 0.836461 | 0.0547212 | 0.11638 | 5.84872 | 0.765302 | 0.5573 | 0.098449 | 0.0675808 |
| 104 | 6243f306a3f3cc22da61 | S2 | 0 | 8192 | structured_vector | 0.999472 | 0.597742 | 0.847171 | 0.0553539 | 0.116847 | 8.40842 | 0.798506 | 0.630165 | 0.11053 | 0.0884295 |
| 105 | e9739a807ecd63e61433 | T3 | 0 | 4096 | structured_vector | 0.999333 | 0.597776 | 0.844518 | 0.0469202 | 0.117143 | 5.81067 | 0.757207 | 0.495895 | 0.141809 | 0.115769 |
| 106 | 63c0d50705094818499d | T2 | 0 | 8192 | structured_vector | 0.999058 | 0.597844 | 0.843377 | 0.118209 | 0.217318 | 5.27724 | 0.809134 | 0.675344 | 0.089324 | 0.0779465 |
| 107 | d8eb0ea81014f27c813b | T1 | 0 | 4096 | structured_vector | 0.996164 | 0.598553 | 0.844031 | 0.0523775 | 0.111356 | 5.38224 | 0.766204 | 0.561826 | 0.10062 | 0.0656042 |
| 108 | c91c9e2f2749deac7af8 | X6 | 0 | 16384 | structured_vector | 0.987229 | 0.600742 | 0.859338 | 0.0626023 | 0.0988349 | 5.14941 | 0.840977 | 0.718817 | 0.083186 | 0.0639098 |
| 109 | b06e958c1358af605d8a | X6 | 0 | 22528 | structured_vector | 0.986724 | 0.600866 | 0.860163 | 0.0572249 | 0.0884485 | 4.9762 | 0.853286 | 0.728548 | 0.0718167 | 0.0536455 |
| 110 | 792227a0fb32bddb163f | X6 | 0 | 24576 | structured_vector | 0.984707 | 0.60136 | 0.861931 | 0.0570581 | 0.0880993 | 4.9629 | 0.851336 | 0.728734 | 0.0710996 | 0.0524777 |
| 111 | a02e5c89b0e9d03f47d4 | Y8 | 0 | 4096 | structured_vector | 0.978041 | 0.602993 | 0.8493 | 0.0801769 | 0.1179 | 5.15782 | 0.785267 | 0.584557 | 0.139802 | 0.103947 |
| 112 | 313e7322daef15c13875 | S1 | 0 | 4096 | structured_vector | 0.974114 | 0.603955 | 0.857422 | 0.0645669 | 0.130218 | 13.1882 | 0.760954 | 0.550459 | 0.1214 | 0.095907 |
| 113 | f443a27f3b13810c340c | X6 | 0 | 8192 | structured_vector | 0.96101 | 0.607166 | 0.874979 | 0.0800772 | 0.128237 | 5.79893 | 0.791581 | 0.65064 | 0.110898 | 0.0703893 |
| 114 | 00cd55039c90271672a3 | L3 | 0 | 4096 | structured_vector | 0.955726 | 0.608461 | 0.864167 | 0.0872062 | 0.185946 | 14.7226 | 0.76199 | 0.621553 | 0.0976405 | 0.0720717 |
| 115 | 1ca45983aa28a422545b | T6 | 0 | 4096 | structured_vector | 0.950021 | 0.609858 | 0.85987 | 0.102682 | 0.217043 | 11.5629 | 0.775365 | 0.62228 | 0.079094 | 0.0705068 |
| 116 | 20a5d84023f6028a021a | T4 | 0 | 4096 | structured_vector | 0.946351 | 0.610757 | 0.855812 | 0.0852835 | 0.189145 | 10.5202 | 0.760643 | 0.610962 | 0.12293 | 0.0737293 |
| 117 | cae8256be950dfd0faf6 | T2 | 0 | 4096 | structured_vector | 0.945047 | 0.611077 | 0.860988 | 0.126776 | 0.234643 | 8.84519 | 0.749514 | 0.624398 | 0.102848 | 0.0668303 |
| 118 | 7677187e1ec8c1281f8d | L4 | 0 | 4096 | structured_vector | 0.940623 | 0.612161 | 0.864171 | 0.0561819 | 0.122318 | 5.55941 | 0.760034 | 0.549342 | 0.109252 | 0.0783229 |
| 119 | a95b19f240f0a05edcef | S2 | 0 | 4096 | structured_vector | 0.927889 | 0.615281 | 0.868765 | 0.0577267 | 0.127036 | 8.76382 | 0.756295 | 0.559888 | 0.123962 | 0.0913011 |
| 120 | 1f1379656c11d39f17f6 | X6 | 0 | 4096 | structured_vector | 0.917884 | 0.617732 | 0.883392 | 0.0779754 | 0.127218 | 5.65918 | 0.764837 | 0.585136 | 0.100686 | 0.0602101 |

## Top velocity readouts

| checkpoint_id | model | seed | updates | architecture_family | speed_rmse | velocity_rmse | teacher_nmse | autoregressive_nmse | displacement_rmse | retrieval | predicted_temporal_variance_ratio | h25_encoded_velocity_distance | h25_predicted_velocity_distance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| d57b33b153759e9afeb9 | P3 | 0 | 4096 | conventional_vector | 0.507772 | 0.71377 | 0.0886816 | 0.15536 | 7.03966 | 0.728086 | 0.6556 | 0.0927523 | 0.10136 |
| 18092f39df6ee45aee45 | F1 | 0 | 8192 | conventional_vector | 0.539686 | 0.760947 | 0.0668232 | 0.124239 | 5.2929 | 0.788883 | 0.60888 | 0.0847468 | 0.0773647 |
| feb9094d7a3efb3774e5 | F1 | 0 | 4096 | conventional_vector | 0.547128 | 0.771672 | 0.0714025 | 0.129704 | 6.23187 | 0.7567 | 0.536537 | 0.0739445 | 0.088182 |

## Highest retrieval

| rank | checkpoint_id | model | seed | updates | architecture_family | encoded_temporal_variance_ratio | estimated_official_score | screen_estimated_official_score | confirm_estimated_official_score | split_score_gap | extrapolation | official_score | retrieval | coverage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 319 | 93a6b57ed34ab1e89b0b | Z1 | 0 | 24576 | persistent_spatial_cnn | 0.77816 | 0.833117 | 0.847407 | 0.818827 | 0.0285806 | in range | 0.893708 | 0.866826 | held_out_both |
| 262 | ce07d36339dd41468d3f | Y8 | 0 | 24576 | structured_vector | 0.737689 | 0.974255 | 0.990377 | 0.958134 | 0.0322427 | in range | 0.988016 | 0.866808 | held_out_both |
| 318 | c67a9f387f2f159e73ce | Z1 | 0 | 22528 | persistent_spatial_cnn | 0.777812 | 0.83433 | 0.848861 | 0.8198 | 0.0290604 | in range | — | 0.866377 | held_out_both |
| 261 | 88a4129db9cad6106061 | Y8 | 0 | 22528 | structured_vector | 0.737213 | 0.975917 | 0.992112 | 0.959722 | 0.0323905 | in range | — | 0.86605 | held_out_both |
| 322 | 7dbdd459dab8eb36e3b3 | X3 | 0 | 24576 | persistent_spatial_cnn | 0.778926 | 0.830446 | 0.847536 | 0.813355 | 0.0341812 | above range | 0.820606 | 0.86532 | held_out_both |
| 314 | c06d7ead06ec0791c910 | Y2 | 0 | 24576 | persistent_spatial_cnn | 0.773952 | 0.847791 | 0.858479 | 0.837102 | 0.021377 | in range | 0.750919 | 0.863654 | held_out_both |
| 320 | c9ad0a50c046ba323593 | X3 | 0 | 22528 | persistent_spatial_cnn | 0.77863 | 0.831477 | 0.848675 | 0.814279 | 0.0343967 | in range | — | 0.863514 | held_out_both |
| 313 | 83474b8999711c102932 | Y2 | 0 | 22528 | persistent_spatial_cnn | 0.773893 | 0.847998 | 0.85887 | 0.837125 | 0.0217453 | in range | — | 0.863504 | held_out_both |
| 309 | 59e9dc77d4ae8ed49952 | Z2 | 0 | 24576 | persistent_spatial_cnn | 0.769453 | 0.863481 | 0.880747 | 0.846215 | 0.0345321 | in range | 0.906408 | 0.862775 | held_out_both |
| 308 | 2ec21379cf1929b34cae | Z2 | 0 | 22528 | persistent_spatial_cnn | 0.769221 | 0.864289 | 0.881795 | 0.846784 | 0.035011 | in range | — | 0.862473 | held_out_both |
| 258 | e3a09c8ec3574e12c7a5 | Y8 | 0 | 16384 | structured_vector | 0.730638 | 0.998845 | 1.01442 | 0.983267 | 0.0311562 | in range | — | 0.862442 | held_out_both |
| 315 | 5f3a4f0f66d6dbfab62d | Y7 | 0 | 22528 | persistent_spatial_cnn | 0.775172 | 0.843537 | 0.857919 | 0.829155 | 0.0287636 | in range | — | 0.861715 | held_out_both |
| 226 | 3b15804e5b4c57f4d1da | Y5 | 0 | 22528 | structured_vector | 0.712519 | 1.06203 | 1.08469 | 1.03938 | 0.0453053 | in range | — | 0.861397 | held_out_both |
| 227 | 98582c476db5026fcbf3 | Y5 | 0 | 24576 | structured_vector | 0.713107 | 1.05998 | 1.08256 | 1.03741 | 0.0451467 | in range | 0.999177 | 0.86094 | held_out_both |
| 235 | 5821a522aeeed243f0f5 | Y6 | 0 | 24576 | structured_vector | 0.714951 | 1.05355 | 1.07168 | 1.03543 | 0.036248 | in range | — | 0.860497 | held_out_both |

## Extended training and suspended runs

| model | final_updates | final_is_suspension | at_24576_estimated_official_score | best_estimated_official_score_updates | best_estimated_official_score | final_estimated_official_score | final_minus_24576_estimated_official_score | at_24576_speed_rmse | best_speed_rmse_updates | best_speed_rmse | final_speed_rmse | final_minus_24576_speed_rmse | at_24576_retrieval | best_retrieval_updates | best_retrieval | final_retrieval | final_minus_24576_retrieval |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L1 | 100000 | False | 1.08036 | 4096 | 1.58179 | 0.928816 | -0.151548 | 0.594362 | 32768 | 0.580255 | 0.60029 | 0.00592759 | 0.822812 | 24576 | 0.822812 | 0.798947 | -0.0238655 |
| L2 | 90112 | True | 1.0383 | 4096 | 1.63107 | 0.916499 | -0.121803 | 0.579976 | 32768 | 0.57484 | 0.585223 | 0.00524727 | 0.835411 | 32768 | 0.838576 | 0.813795 | -0.0216164 |
| L3 | 94208 | True | 0.947751 | 4096 | 1.20383 | 0.888089 | -0.0596617 | 0.595527 | 32768 | 0.585607 | 0.594173 | -0.0013546 | 0.840086 | 24576 | 0.840086 | 0.8132 | -0.0268866 |
| L4 | 88064 | True | 1.01837 | 4096 | 1.52356 | 0.896986 | -0.121382 | 0.589784 | 32768 | 0.588334 | 0.593173 | 0.00338906 | 0.841594 | 32768 | 0.84263 | 0.831682 | -0.0099127 |
| Y1 | 45056 | True | 1.03327 | 4096 | 1.51515 | 0.973911 | -0.0593596 | 0.578846 | 32768 | 0.578164 | 0.582281 | 0.00343439 | 0.842627 | 24576 | 0.842627 | 0.831059 | -0.0115675 |

## Best checkpoint per run and seed

| campaign | model | seed | available_checkpoints | final_updates | final_id | best_estimated_official_score_updates | best_estimated_official_score | final_minus_best_estimated_official_score | best_speed_rmse_updates | best_speed_rmse | final_minus_best_speed_rmse | best_retrieval_updates | best_retrieval | final_minus_best_retrieval |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 20261120-cnn-ablations | actions | 0 | 3 | 24000 | f39a36fd9807f8f19407 | 6000 | 1.45312 | -0.34133 | 24000 | 0.621524 | 0 | 24000 | 0.789177 | 0 |
| 20261120-cnn-ablations | combined | 0 | 2 | 24000 | fbb36e47233e43ec3d2f | 12000 | 1.21555 | -0.108059 | 24000 | 0.593732 | 0 | 24000 | 0.796535 | 0 |
| 20261120-cnn-ablations | lewm_2080_batch512_probe | 0 | 1 | 40 | 6b901b1dc331d529ec76 | 40 | 3.54659 | 0 | 40 | 1.15773 | 0 | 40 | 0.00315363 | 0 |
| 20261120-cnn-ablations | lewm_batch128_probe | 0 | 1 | 40 | a4d7f739ccb0ee9245e4 | 40 | 3.54672 | 0 | 40 | 0.968204 | 0 | 40 | 0.00270363 | 0 |
| 20261120-cnn-ablations | lewm_batch256_probe | 0 | 1 | 40 | fd9d36c5cae5c1eaf239 | 40 | 3.54674 | 0 | 40 | 0.980937 | 0 | 40 | 0.00285333 | 0 |
| 20261120-cnn-ablations | motion | 0 | 3 | 24000 | 034469fcd2c83c40b1c4 | 6000 | 1.42599 | -0.308534 | 24000 | 0.586411 | 0 | 24000 | 0.794123 | 0 |
| 20261120-cnn-ablations | reference | 0 | 3 | 24000 | 08aca86869e330fb3f40 | 6000 | 1.53313 | -0.38294 | 24000 | 0.594744 | 0 | 24000 | 0.790233 | 0 |
| 20261120-motion-lewm | lewm-b128 | 0 | 1 | 8000 | 52c40f3e4993e9654e38 | 8000 | 2.72653 | 0 | 8000 | 0.806373 | 0 | 8000 | 0.226563 | 0 |
| 20261120-motion-lewm | lewm-b256 | 0 | 1 | 4000 | 63b46738a56a357cfc65 | 4000 | 2.72531 | 0 | 4000 | 0.804807 | 0 | 4000 | 0.169947 | 0 |
| 20261120-motion-lewm | lewm-b512 | 0 | 1 | 2000 | 7cb58fec503e9ed03730 | 2000 | 2.26055 | 0 | 2000 | 0.830214 | 0 | 2000 | 0.0418747 | 0 |
| 20261120-motion-lewm | motion-s1 | 1 | 3 | 24000 | 4207b762fb386c0e16eb | 6000 | 1.47033 | -0.348857 | 24000 | 0.584739 | 0 | 24000 | 0.794287 | 0 |
| 20261120-motion-lewm | reference-s1 | 1 | 3 | 24000 | 213ce46fd9c313e1549c | 6000 | 1.45222 | -0.3333 | 24000 | 0.587868 | 0 | 24000 | 0.800294 | 0 |
| 20261120-motion-lewm | strong-motion | 0 | 4 | 40000 | a0018b8d869a3bec388b | 10000 | 1.19497 | -0.163195 | 20000 | 0.584648 | 0.00520119 | 30000 | 0.801357 | -0.00674825 |
| breakthrough_campaign | L1 | 0 | 10 | 100000 | 1a1b22fdd13ad1864c46 | 4096 | 1.58179 | -0.652976 | 32768 | 0.580255 | 0.0200348 | 24576 | 0.822812 | -0.0238655 |
| breakthrough_campaign | L2 | 0 | 9 | 90112 | b375b38779a57fd74619 | 4096 | 1.63107 | -0.714571 | 32768 | 0.57484 | 0.0103831 | 32768 | 0.838576 | -0.0247809 |
| breakthrough_campaign | L3 | 0 | 9 | 94208 | 7566b4ece6e591222f62 | 4096 | 1.20383 | -0.315741 | 32768 | 0.585607 | 0.00856555 | 24576 | 0.840086 | -0.0268866 |
| breakthrough_campaign | L4 | 0 | 9 | 88064 | bb20f5a3b0f1ab856e67 | 4096 | 1.52356 | -0.626576 | 32768 | 0.588334 | 0.00483888 | 32768 | 0.84263 | -0.0109489 |
| breakthrough_campaign | X1 | 0 | 5 | 24576 | c459d24b7bbf9c755119 | 4096 | 1.3443 | -0.473214 | 8192 | 0.623998 | 0.0188732 | 24576 | 0.849998 | 0 |
| breakthrough_campaign | X2 | 0 | 5 | 24576 | 3f96084775cfb0a92eea | 16384 | 3.54611 | -0.00115086 | 4096 | 0.60722 | 0.141689 | 4096 | 0.770862 | -0.724164 |
| breakthrough_campaign | X3 | 0 | 5 | 24576 | 7dbdd459dab8eb36e3b3 | 4096 | 1.02033 | -0.189889 | 8192 | 0.617763 | 0.0244907 | 24576 | 0.86532 | 0 |
| breakthrough_campaign | X4 | 0 | 5 | 24576 | 53a66e1d5600f9818172 | 4096 | 1.52362 | -0.469071 | 22528 | 0.568647 | 0.00273705 | 22528 | 0.859889 | -0.00105332 |
| breakthrough_campaign | X5 | 0 | 5 | 24576 | 6b51d0f64c885d948012 | 4096 | 1.55633 | -0.45004 | 22528 | 0.583439 | 0.00103572 | 24576 | 0.837983 | 0 |
| breakthrough_campaign | X6 | 0 | 5 | 24576 | 792227a0fb32bddb163f | 4096 | 1.43277 | -0.465146 | 16384 | 0.600742 | 0.000617987 | 22528 | 0.853286 | -0.00195062 |
| breakthrough_campaign | X7 | 0 | 5 | 24576 | 17beb6a981d697e76b11 | 4096 | 1.52621 | -0.438131 | 8192 | 0.573622 | 0.00157359 | 24576 | 0.828388 | 0 |
| breakthrough_campaign | X8 | 0 | 5 | 24576 | 6338a10580b32e204459 | 4096 | 1.58984 | -0.490305 | 24576 | 0.57417 | 0 | 24576 | 0.851047 | 0 |
| campaign-f2-continuation | F2_continuation | 0 | 4 | 40000 | d545389aab1574060ee1 | 28000 | 1.12497 | -0.0221036 | 28000 | 0.585709 | 0.00644517 | 28000 | 0.831536 | -0.00301746 |
| campaign-stage1 | reference_campaign | 0 | 5 | 32768 | ebd7e3414b0013eee0b0 | 4096 | 1.56898 | -0.513438 | 32768 | 0.598084 | 0 | 32768 | 0.796994 | 0 |
| campaign-stage6 | nce8_s0 | 0 | 3 | 16384 | a0af654ffa8155cc41db | 4096 | 1.53938 | -0.386381 | 16384 | 0.584385 | 0 | 16384 | 0.828973 | 0 |
| campaign-stage6 | nce8_s1 | 1 | 4 | 24576 | 32e2ef1ef715cdc16126 | 4096 | 1.53529 | -0.404769 | 24576 | 0.587079 | 0 | 24576 | 0.837087 | 0 |
| campaign-stage6 | ref_s1 | 1 | 4 | 24576 | 32faf3e386971f77f13a | 4096 | 1.60952 | -0.494328 | 16384 | 0.595554 | 0.00341141 | 24576 | 0.789947 | 0 |
| campaign-stage6 | reference_nce8 | 0 | 1 | 24576 | de7ff8ee55cc9e7d207d | 24576 | 1.11946 | 0 | 24576 | 0.580543 | 0 | 24576 | 0.836029 | 0 |
| campaign-stage6-final | F1 | 0 | 4 | 24576 | 1caa39ead26f30d54fbf | 4096 | 1.55491 | -0.436797 | 8192 | 0.539686 | 0.000453353 | 24576 | 0.81155 | 0 |
| campaign-stage6-final | F2 | 0 | 4 | 24576 | e3a6ec3987efa8675b32 | 4096 | 1.55951 | -0.426432 | 24576 | 0.584573 | 0 | 24576 | 0.833022 | 0 |
| campaign-stage6-final | F3 | 0 | 4 | 24576 | edee4ad388e1baa2effb | 4096 | 1.56335 | -0.444353 | 24576 | 0.582483 | 0 | 24576 | 0.834545 | 0 |
| campaign-stage6-final | F4 | 0 | 4 | 24576 | 90004018c3ca11148daf | 4096 | 1.53667 | -0.425697 | 24576 | 0.580433 | 0 | 24576 | 0.828534 | 0 |
| campaign-stage6-final | F5 | 0 | 4 | 24576 | de18cdc2d50d9747712f | 4096 | 1.54529 | -0.446838 | 24576 | 0.575937 | 0 | 24576 | 0.837976 | 0 |
| campaign-stage7 | G1 | 0 | 4 | 24576 | cfc4f895cd634b58322a | 4096 | 1.54819 | -0.447777 | 24576 | 0.588029 | 0 | 24576 | 0.831828 | 0 |
| campaign-stage7 | G2 | 1 | 4 | 24576 | ae61d9bb746a0a3555ae | 4096 | 1.58057 | -0.472254 | 24576 | 0.584871 | 0 | 24576 | 0.833327 | 0 |
| campaign-stage7 | G3 | 1 | 4 | 24576 | 71be801bb2b64f7f2ea5 | 4096 | 1.59129 | -0.453434 | 24576 | 0.58288 | 0 | 24576 | 0.828529 | 0 |
| campaign-stage7 | G4 | 1 | 4 | 24576 | 2f22f59a8109247aa476 | 4096 | 1.57193 | -0.462564 | 16384 | 0.587098 | 0.00357521 | 24576 | 0.834518 | 0 |
| campaign-stage7 | G5 | 0 | 4 | 24576 | 988b6800c96d42f36432 | 4096 | 1.5609 | -0.449568 | 24576 | 0.579079 | 0 | 24576 | 0.841734 | 0 |
| campaign-stage7 | G6 | 0 | 4 | 24576 | 2f14113c0a52f4690a42 | 4096 | 1.54157 | -0.444204 | 24576 | 0.579397 | 0 | 24576 | 0.836028 | 0 |
| campaign-stage7 | G7 | 0 | 4 | 24576 | 2e9c4d98a47ccd8da94a | 4096 | 1.52135 | -0.413571 | 24576 | 0.578527 | 0 | 24576 | 0.837083 | 0 |
| campaign-stages23 | E1 | 0 | 1 | 4096 | eab9dfac5207219f2590 | 4096 | 1.75073 | 0 | 4096 | 0.620442 | 0 | 4096 | 0.693068 | 0 |
| campaign-stages23 | E2 | 0 | 2 | 8192 | 8f690b1ac87dabfd231b | 4096 | 1.58847 | -0.126243 | 8192 | 0.597389 | 0 | 8192 | 0.760344 | 0 |
| campaign-stages23 | E3 | 0 | 1 | 4096 | c9317b4a590f205978c7 | 4096 | 1.56451 | 0 | 4096 | 0.763551 | 0 | 4096 | 0.174004 | 0 |
| campaign-stages23 | E4 | 0 | 1 | 4096 | 53368b32e49d65c88c7a | 4096 | 1.40303 | 0 | 4096 | 0.659223 | 0 | 4096 | 0.34411 | 0 |
| campaign-stages23 | P0 | 0 | 2 | 8192 | bfa67fef45814e4f1c9a | 8192 | 1.15019 | 0 | 8192 | 0.593668 | 0 | 8192 | 0.767559 | 0 |
| campaign-stages23 | P1 | 0 | 1 | 4096 | 677c723ad1bb8b397636 | 4096 | 1.15019 | 0 | 4096 | 0.601385 | 0 | 4096 | 0.749838 | 0 |
| campaign-stages23 | P2 | 0 | 2 | 8192 | b8487557da64b4a55469 | 4096 | 1.15019 | 0 | 8192 | 0.605791 | 0 | 8192 | 0.771615 | 0 |
| campaign-stages23 | P3 | 0 | 1 | 4096 | d57b33b153759e9afeb9 | 4096 | 1.15019 | 0 | 4096 | 0.507772 | 0 | 4096 | 0.728086 | 0 |
| campaign-stages23 | P4 | 0 | 1 | 4096 | 6f6ea27da8f3b5c4a5db | 4096 | 1.15019 | 0 | 4096 | 0.65525 | 0 | 4096 | 0.581207 | 0 |
| campaign-stages23 | P5 | 0 | 1 | 4096 | e05d128f85484cf69543 | 4096 | 1.15019 | 0 | 4096 | 0.624816 | 0 | 4096 | 0.695362 | 0 |
| campaign-stages45 | A0 | 0 | 2 | 8192 | 576df4870eaf34f3902e | 4096 | 1.24423 | -0.0821577 | 4096 | 0.605307 | 0.00107178 | 8192 | 0.775667 | 0 |
| campaign-stages45 | A0 | 1 | 1 | 4096 | c616d1287067d1495d93 | 4096 | 1.24228 | 0 | 4096 | 0.605432 | 0 | 4096 | 0.767418 | 0 |
| campaign-stages45 | A1 | 0 | 2 | 8192 | ac2c098e6dd7a1d46fb3 | 4096 | 1.24287 | -0.0801801 | 8192 | 0.604699 | 0 | 8192 | 0.776709 | 0 |
| campaign-stages45 | A1 | 1 | 1 | 4096 | abbfc7006ed129cd0003 | 4096 | 1.24451 | 0 | 4096 | 0.602917 | 0 | 4096 | 0.768621 | 0 |
| campaign-stages45 | A2 | 0 | 1 | 4096 | 88b956c7c4b6b5fa353b | 4096 | 1.2482 | 0 | 4096 | 0.600837 | 0 | 4096 | 0.762027 | 0 |
| campaign-stages45 | A3 | 0 | 1 | 4096 | ee853ce4ffb7ea2bac00 | 4096 | 1.24433 | 0 | 4096 | 0.605813 | 0 | 4096 | 0.765786 | 0 |
| campaign-stages45 | D1 | 0 | 1 | 4096 | 3234b1eb4450a8cf1d84 | 4096 | 1.2475 | 0 | 4096 | 0.608386 | 0 | 4096 | 0.760076 | 0 |
| campaign-stages45 | D2 | 0 | 1 | 4096 | e4f4e77565fb6894ac6c | 4096 | 1.23436 | 0 | 4096 | 0.603769 | 0 | 4096 | 0.76878 | 0 |
| campaign-stages45 | D3 | 0 | 2 | 8192 | 331283a2f8d85df54d57 | 4096 | 1.21262 | -0.0876793 | 8192 | 0.600871 | 0 | 8192 | 0.773113 | 0 |
| campaign-stages45 | D3 | 1 | 1 | 4096 | 52630e8e1c790df95c23 | 4096 | 1.21955 | 0 | 4096 | 0.602561 | 0 | 4096 | 0.765012 | 0 |
| historical_exports | lewm_a | 0 | 1 | 10000 | 3113e9aacd40d587516a | 10000 | 2.1543 | 0 | 10000 | 0.690328 | 0 | 10000 | 0.0441409 | 0 |
| historical_exports | lewm_b | 0 | 1 | 10000 | 5798a02dd52bb3292f11 | 10000 | 2.33112 | 0 | 10000 | 0.719073 | 0 | 10000 | 0.298497 | 0 |
| historical_exports | lewm_c3 | 0 | 1 | 10000 | 0a596c459b41887c0c35 | 10000 | 2.79733 | 0 | 10000 | 0.804362 | 0 | 10000 | 0.0114133 | 0 |
| historical_exports | lewm_long | 0 | 1 | 40000 | 5ffe4bf02772a66f25e5 | 40000 | 2.07905 | 0 | 40000 | 0.831741 | 0 | 40000 | 0.355861 | 0 |
| historical_exports | model | — | 1 | — | 965f8fb729fbe0b10abc | — | 1.52096 | 0 | — | 0.599636 | 0 | — | 0.740094 | 0 |
| historical_exports | model | 0 | 1 | 6000 | 9c1604396615ec8500e5 | 6000 | 1.50046 | 0 | 6000 | 0.610022 | 0 | 6000 | 0.766679 | 0 |
| historical_exports | ref_holdout | 0 | 1 | 6000 | 54ae8d6f35f37cba17d2 | 6000 | 1.39781 | 0 | 6000 | 0.589996 | 0 | 6000 | 0.772664 | 0 |
| historical_exports | ref_long | 0 | 1 | 24000 | eb79a93ae7f73fd162a8 | 24000 | 1.09909 | 0 | 24000 | 0.574188 | 0 | 24000 | 0.856321 | 0 |
| historical_exports | ref_wide | 0 | 1 | 24000 | 11d802b7487e73815b5f | 24000 | 1.13344 | 0 | 24000 | 0.561569 | 0 | 24000 | 0.858884 | 0 |
| historical_exports | strong | 0 | 1 | 40000 | 41e238e7ef8f9d06f9b1 | 40000 | 1.03617 | 0 | 40000 | 0.592429 | 0 | 40000 | 0.802121 | 0 |
| historical_training_cache | archive_031d79654cc2 | — | 1 | 60 | e7cbb23605cf2fe372c5 | 60 | 3.54663 | 0 | 60 | 0.835082 | 0 | 60 | 0.00300213 | 0 |
| historical_training_cache | archive_21c2df57e787 | — | 1 | 40 | c2bd35698da902ba66a5 | 40 | 2.44537 | 0 | 40 | 0.893956 | 0 | 40 | 0.0115639 | 0 |
| historical_training_cache | archive_3717ea90ed9e | — | 1 | 2 | 3a50b06ff68e63d8364c | 2 | 3.48697 | 0 | 2 | 0.858306 | 0 | 2 | 0.01306 | 0 |
| historical_training_cache | archive_4be4bb04b9aa | — | 1 | 2 | 425b0ac1f3d9f248cdca | 2 | 3.54536 | 0 | 2 | 1.24121 | 0 | 2 | 0.00120121 | 0 |
| historical_training_cache | archive_c8f56ef9e32b | — | 1 | 2 | 213d04aa6609abd1db9d | 2 | 3.5405 | 0 | 2 | 0.867483 | 0 | 2 | 0.0223658 | 0 |
| hybrid_structured | H1 | 0 | 4 | 24576 | b4797f20281467138a48 | 4096 | 1.5596 | -0.465844 | 24576 | 0.580479 | 0 | 24576 | 0.835427 | 0 |
| hybrid_structured | H2 | 0 | 4 | 24576 | f24f6e98ab3bbff70268 | 4096 | 1.53884 | -0.441249 | 24576 | 0.580204 | 0 | 24576 | 0.836936 | 0 |
| hybrid_structured | H3 | 0 | 4 | 24576 | 1c27e2029da14617e58d | 4096 | 1.54869 | -0.460913 | 24576 | 0.585796 | 0 | 24576 | 0.83093 | 0 |
| hybrid_structured | H4 | 0 | 4 | 24576 | b1e4c17b3126e599800b | 4096 | 1.57627 | -0.425768 | 24576 | 0.589789 | 0 | 24576 | 0.840687 | 0 |
| hybrid_structured | H5 | 0 | 4 | 24576 | d90cc17e9db87646471c | 4096 | 1.48819 | -0.408074 | 24576 | 0.580781 | 0 | 24576 | 0.838888 | 0 |
| hybrid_structured | S1 | 0 | 4 | 24576 | 143917bdb08df3ec966f | 4096 | 1.52264 | -0.449567 | 24576 | 0.58615 | 0 | 24576 | 0.838284 | 0 |
| hybrid_structured | S2 | 0 | 4 | 24576 | 1831ab38c21acd4b1406 | 4096 | 1.49472 | -0.442589 | 24576 | 0.580501 | 0 | 24576 | 0.844889 | 0 |
| hybrid_structured | S3 | 0 | 4 | 24576 | 894178eafa00b19f4231 | 4096 | 1.49762 | -0.451878 | 24576 | 0.578264 | 0 | 24576 | 0.847751 | 0 |
| round_y | Y1 | 0 | 6 | 45056 | 6e99f3573d6b0d674d48 | 4096 | 1.51515 | -0.541244 | 32768 | 0.578164 | 0.00411651 | 24576 | 0.842627 | -0.0115675 |
| round_y | Y2 | 0 | 5 | 24576 | c06d7ead06ec0791c910 | 4096 | 1.14932 | -0.301532 | 16384 | 0.636637 | 0.0092985 | 24576 | 0.863654 | 0 |
| round_y | Y3 | 0 | 5 | 24576 | 6ae1c3bf253bc1514190 | 4096 | 1.48133 | -0.407401 | 24576 | 0.574347 | 0 | 22528 | 0.851658 | -0.000306616 |
| round_y | Y4 | 0 | 5 | 24576 | 4695f46c882066a16a5c | 4096 | 1.46291 | -0.407822 | 24576 | 0.571429 | 0 | 24576 | 0.858252 | 0 |
| round_y | Y5 | 0 | 5 | 24576 | 98582c476db5026fcbf3 | 4096 | 1.51718 | -0.457201 | 24576 | 0.567636 | 0 | 22528 | 0.861397 | -0.000457218 |
| round_y | Y6 | 0 | 5 | 24576 | 5821a522aeeed243f0f5 | 4096 | 1.52561 | -0.472063 | 22528 | 0.571942 | 0.000287145 | 24576 | 0.860497 | 0 |
| round_y | Y7 | 0 | 5 | 24576 | ff7ffd1767dc6b35d0ea | 4096 | 0.967841 | -0.125574 | 16384 | 0.61521 | 0.00803112 | 22528 | 0.861715 | -0.00135452 |
| round_y | Y8 | 0 | 5 | 24576 | ce07d36339dd41468d3f | 4096 | 1.43368 | -0.459425 | 16384 | 0.588153 | 0.00212541 | 24576 | 0.866808 | 0 |
| round_z | Z1 | 0 | 5 | 24576 | 93a6b57ed34ab1e89b0b | 4096 | 0.969017 | -0.1359 | 8192 | 0.620017 | 0.0165105 | 24576 | 0.866826 | 0 |
| round_z | Z2 | 0 | 5 | 24576 | 59e9dc77d4ae8ed49952 | 4096 | 0.949902 | -0.0864204 | 8192 | 0.61301 | 0.0107029 | 24576 | 0.862775 | 0 |
| round_z | Z3 | 0 | 5 | 24576 | 0a858aa55d9d7d5209dc | 4096 | 1.23904 | -0.420432 | 16384 | 0.62367 | 0.00266531 | 22528 | 0.853309 | -0.000445495 |
| round_z | Z4 | 0 | 5 | 24576 | 7e88b4ed5c1016ca8c1d | 4096 | 1.02075 | -0.300472 | 8192 | 0.660602 | 0.00979653 | 24576 | 0.850607 | 0 |
| structured_dynamics_improvement | T1 | 0 | 5 | 24576 | 78419d089f67764cf702 | 4096 | 1.49905 | -0.45245 | 22528 | 0.576783 | 0.000650567 | 24576 | 0.852255 | 0 |
| structured_dynamics_improvement | T2 | 0 | 5 | 24576 | 608fb75225d821ac6069 | 4096 | 1.14081 | -0.209113 | 22528 | 0.587993 | 0.000476152 | 22528 | 0.848643 | -0.00255483 |
| structured_dynamics_improvement | T3 | 0 | 5 | 24576 | 37c66de7134ae298e49d | 4096 | 1.75906 | -0.597595 | 22528 | 0.574199 | 0.00317535 | 24576 | 0.84684 | 0 |
| structured_dynamics_improvement | T4 | 0 | 5 | 24576 | 45c84e811d1a8f775006 | 4096 | 1.23966 | -0.295253 | 22528 | 0.589972 | 0.000825262 | 24576 | 0.852999 | 0 |
| structured_dynamics_improvement | T5 | 0 | 5 | 24576 | 221e8c840a6d64244c65 | 4096 | 1.51803 | -0.465631 | 22528 | 0.571853 | 0.000375104 | 24576 | 0.849234 | 0 |
| structured_dynamics_improvement | T6 | 0 | 5 | 24576 | 0bfc9fdb7136ac0f9087 | 4096 | 1.22144 | -0.283898 | 24576 | 0.588404 | 0 | 16384 | 0.842192 | -0.000449102 |

## Split disagreement leaders

| rank | checkpoint_id | model | seed | updates | architecture_family | encoded_temporal_variance_ratio | estimated_official_score | screen_estimated_official_score | confirm_estimated_official_score | split_score_gap | extrapolation | official_score | retrieval | coverage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 12 | 7cb58fec503e9ed03730 | lewm-b512 | 0 | 2000 | conventional_vector | 0.368851 | 2.26055 | 2.32514 | 2.19595 | 0.129188 | below range | — | 0.0418747 | held_out_both |
| 9 | 52c40f3e4993e9654e38 | lewm-b128 | 0 | 8000 | conventional_vector | 0.235233 | 2.72653 | 2.7849 | 2.66817 | 0.11673 | below range | — | 0.226563 | held_out_both |
| 10 | 63b46738a56a357cfc65 | lewm-b256 | 0 | 4000 | conventional_vector | 0.235582 | 2.72531 | 2.77918 | 2.67144 | 0.107743 | below range | — | 0.169947 | held_out_both |
| 178 | 31b4295688c7ab40b6cd | X7 | 0 | 16384 | structured_vector | 0.696195 | 1.11896 | 1.16719 | 1.07073 | 0.0964553 | in range | — | 0.822225 | held_out_both |
| 211 | 17beb6a981d697e76b11 | X7 | 0 | 24576 | structured_vector | 0.705052 | 1.08807 | 1.13574 | 1.0404 | 0.0953376 | in range | — | 0.828388 | held_out_both |
| 208 | 40a1b642bcac83378430 | X7 | 0 | 22528 | structured_vector | 0.704724 | 1.08922 | 1.13666 | 1.04178 | 0.0948788 | in range | — | 0.828093 | held_out_both |
| 93 | 76bb3dd8beaaafe822b3 | X7 | 0 | 8192 | structured_vector | 0.64403 | 1.30089 | 1.34596 | 1.25581 | 0.0901442 | below range | — | 0.789798 | held_out_both |
| 14 | 5ffe4bf02772a66f25e5 | lewm_long | 0 | 40000 | conventional_vector | 0.420896 | 2.07905 | 2.12358 | 2.03451 | 0.0890653 | below range | — | 0.355861 | held_out_both |
| 16 | eab9dfac5207219f2590 | E1 | 0 | 4096 | conventional_vector | 0.515038 | 1.75073 | 1.7924 | 1.70907 | 0.0833247 | below range | — | 0.693068 | held_out_both |
| 89 | ed5fe64ce706019e8adf | G1 | 0 | 8192 | conventional_vector | 0.636764 | 1.32622 | 1.36752 | 1.28493 | 0.0825972 | below range | — | 0.791895 | held_out_both |
| 11 | 5798a02dd52bb3292f11 | lewm_b | 0 | 10000 | conventional_vector | 0.348615 | 2.33112 | 2.37219 | 2.29006 | 0.0821283 | below range | — | 0.298497 | held_out_both |
| 130 | f443a27f3b13810c340c | X6 | 0 | 8192 | structured_vector | 0.675868 | 1.18985 | 1.22933 | 1.15038 | 0.0789468 | below range | — | 0.791581 | held_out_both |
| 35 | 476fe490ddd46cd7d5dc | G1 | 0 | 4096 | conventional_vector | 0.573116 | 1.54819 | 1.58758 | 1.5088 | 0.0787769 | below range | — | 0.77416 | held_out_both |
| 30 | 9da8a06741c46e741ea3 | H1 | 0 | 4096 | conventional_vector | 0.569845 | 1.5596 | 1.59789 | 1.52131 | 0.0765769 | below range | — | 0.762606 | held_out_both |
| 43 | 72157edc8f6b9d069fb4 | X7 | 0 | 4096 | structured_vector | 0.57942 | 1.52621 | 1.56447 | 1.48794 | 0.0765373 | below range | — | 0.776734 | held_out_both |

## Extrapolation and collapse diagnostics

| checkpoint_id | model | seed | updates | architecture_family | estimated_official_score | extrapolation | screen_extrapolation | confirm_extrapolation | screen_encoded_effective_rank | confirm_encoded_effective_rank | screen_encoded_top1_variance | screen_encoded_collapse_fraction | speed_rmse | velocity_rmse | teacher_nmse | autoregressive_nmse | displacement_rmse | retrieval | predicted_temporal_variance_ratio | h25_encoded_velocity_distance | h25_predicted_velocity_distance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fd9d36c5cae5c1eaf239 | lewm_batch256_probe | 0 | 40 | conventional_vector | 3.54674 | below range | below range | below range | 1.0008 | 1.0008 | 0.999941 | 0.0104167 | 0.980937 | 1.22241 | — | 0.501449 | 50226.4 | 0.00285333 | 0.235343 | 0.00939092 | -0.0125723 |
| a4d7f739ccb0ee9245e4 | lewm_batch128_probe | 0 | 40 | conventional_vector | 3.54672 | below range | below range | below range | 1.0009 | 1.00091 | 0.999933 | 0 | 0.968204 | 1.20577 | — | 0.536437 | 67649.5 | 0.00270363 | 0.277656 | 0.0240876 | 0.0165078 |
| 6b901b1dc331d529ec76 | lewm_2080_batch512_probe | 0 | 40 | conventional_vector | 3.54659 | below range | below range | below range | 1.00146 | 1.00146 | 0.999888 | 0 | 1.15773 | 1.35224 | — | 1.20471 | 69340.6 | 0.00315363 | 0.643954 | 0.0232605 | -0.000229315 |
| c660f71b944dcc2ce7b9 | X2 | 0 | 16384 | persistent_spatial_cnn | 3.54611 | below range | below range | below range | 1.00311 | 1.00281 | 0.999721 | 0 | 0.747018 | 1.04353 | 0.000728681 | 0.00158353 | 296.378 | 0.0252209 | 0.0002227 | 0.0156912 | 0.0158431 |
| f9dbea64146cdbcfc892 | X2 | 0 | 22528 | persistent_spatial_cnn | 3.54498 | below range | below range | below range | 1.00695 | 1.00678 | 0.999315 | 0 | 0.751078 | 1.03932 | 0.000295081 | 0.000609646 | 154.702 | 0.0459473 | 0.000131479 | 0.0327454 | 0.0334982 |
| 3f96084775cfb0a92eea | X2 | 0 | 24576 | persistent_spatial_cnn | 3.54496 | below range | below range | below range | 1.00709 | 1.00693 | 0.999301 | 0 | 0.748909 | 1.03968 | 0.000285225 | 0.000604441 | 154.307 | 0.0466985 | 0.000136976 | 0.0387047 | 0.0340407 |
| abd07d695fed5f95a668 | X2 | 0 | 8192 | persistent_spatial_cnn | 3.53481 | below range | below range | below range | 1.0871 | 1.08751 | 0.989782 | 0.0546875 | 0.748968 | 1.02658 | 0.190192 | 0.88442 | 2876.6 | 0.00961511 | 0.157418 | -0.0393857 | -0.0613902 |
| 0a596c459b41887c0c35 | lewm_c3 | 0 | 10000 | conventional_vector | 2.79733 | below range | below range | below range | 3.40991 | 3.4506 | 0.422681 | 0 | 0.804362 | 1.05787 | — | 0.174151 | 2129.43 | 0.0114133 | 0.162307 | 0.0391253 | 0.0382921 |
| 52c40f3e4993e9654e38 | lewm-b128 | 0 | 8000 | conventional_vector | 2.72653 | below range | below range | below range | 9.04641 | 9.07482 | 0.170108 | 0 | 0.806373 | 1.10408 | — | 0.0347668 | 4284.57 | 0.226563 | 0.225334 | -0.00317638 | -0.0197536 |
| 63b46738a56a357cfc65 | lewm-b256 | 0 | 4000 | conventional_vector | 2.72531 | below range | below range | below range | 9.14089 | 9.25947 | 0.189691 | 0 | 0.804807 | 1.08124 | — | 0.075925 | 8728.91 | 0.169947 | 0.205508 | 0.0218618 | -0.0141177 |
| 5798a02dd52bb3292f11 | lewm_b | 0 | 10000 | conventional_vector | 2.33112 | below range | below range | below range | 24.101 | 24.8341 | 0.0873598 | 0 | 0.719073 | 1.02036 | — | 0.12127 | 4.84039 | 0.298497 | 0.309539 | 0.0172288 | -0.0073351 |
| 7cb58fec503e9ed03730 | lewm-b512 | 0 | 2000 | conventional_vector | 2.26055 | below range | below range | below range | 10.5595 | 10.7483 | 0.193006 | 0 | 0.830214 | 1.10435 | — | 0.416707 | 2617.46 | 0.0418747 | 0.189477 | 0.0165236 | -0.0227175 |
| 3113e9aacd40d587516a | lewm_a | 0 | 10000 | conventional_vector | 2.1543 | below range | below range | below range | 9.33111 | 9.59742 | 0.23375 | 0 | 0.690328 | 0.926361 | — | 0.301383 | 5621.95 | 0.0441409 | 0.319963 | 0.0920788 | 0.0786444 |
| 5ffe4bf02772a66f25e5 | lewm_long | 0 | 40000 | conventional_vector | 2.07905 | below range | below range | below range | 31.9251 | 32.8922 | 0.06073 | 0 | 0.831741 | 1.11793 | — | 0.108911 | 4.64225 | 0.355861 | 0.397012 | 0.00329988 | 0.00626591 |
| e9739a807ecd63e61433 | T3 | 0 | 4096 | structured_vector | 1.75906 | below range | below range | below range | 45.4858 | 46.0189 | 0.0439187 | 0 | 0.597776 | 0.844518 | 0.0469202 | 0.117143 | 5.81067 | 0.757207 | 0.495895 | 0.141809 | 0.115769 |
| eab9dfac5207219f2590 | E1 | 0 | 4096 | conventional_vector | 1.75073 | below range | below range | below range | 40.706 | 40.9601 | 0.0431046 | 0 | 0.620442 | 0.883019 | 0.0553257 | 0.1234 | 13.6724 | 0.693068 | 0.479277 | 0.0894583 | 0.0765075 |
| 80917150afd1dd33d35e | L2 | 0 | 4096 | structured_vector | 1.63107 | below range | below range | below range | 52.2527 | 53.0884 | 0.0400948 | 0 | 0.588026 | 0.826137 | 0.0662382 | 0.144536 | 6.76687 | 0.75015 | 0.513241 | 0.14187 | 0.128526 |
| 4474ad2512de98c3d262 | ref_s1 | 1 | 4096 | conventional_vector | 1.60952 | below range | below range | below range | 56.4689 | 56.8041 | 0.0332261 | 0 | 0.639273 | 0.909155 | 0.0545305 | 0.121866 | 5.82364 | 0.684501 | 0.524633 | 0.117589 | 0.0928067 |
| 90b7f8e86d77743c398b | G3 | 1 | 4096 | conventional_vector | 1.59129 | below range | below range | below range | 58.001 | 58.3887 | 0.0343714 | 0 | 0.612907 | 0.867101 | 0.0678072 | 0.130538 | 5.74533 | 0.767262 | 0.538396 | 0.0778787 | 0.0680915 |
| 700682cb1235fe105b9a | X8 | 0 | 4096 | structured_vector | 1.58984 | below range | below range | below range | 52.4978 | 53.2463 | 0.0376355 | 0 | 0.594553 | 0.850697 | 0.045013 | 0.116588 | 5.23811 | 0.76335 | 0.539676 | 0.149316 | 0.116003 |
| 5134f9ce23d1a9c613c7 | E2 | 0 | 4096 | conventional_vector | 1.58847 | below range | below range | below range | 54.708 | 54.9718 | 0.0372657 | 0 | 0.601753 | 0.847349 | 0.0588376 | 0.122137 | 8.08204 | 0.731195 | 0.531953 | 0.105382 | 0.0720105 |
| a3298d0c51074a5d53aa | L1 | 0 | 4096 | conventional_vector | 1.58179 | below range | below range | below range | 55.0944 | 55.4207 | 0.0366122 | 0 | 0.619078 | 0.881763 | 0.0671512 | 0.128924 | 5.70596 | 0.766816 | 0.538368 | 0.0702974 | 0.0735113 |
| 006d13d9f369aeba3c56 | G2 | 1 | 4096 | conventional_vector | 1.58057 | below range | below range | below range | 58.2915 | 58.4484 | 0.0341956 | 0 | 0.602294 | 0.856051 | 0.0550257 | 0.11491 | 5.56721 | 0.777177 | 0.537915 | 0.0956501 | 0.0671478 |
| bb68987f84c569795420 | H4 | 0 | 4096 | conventional_vector | 1.57627 | below range | below range | below range | 57.1739 | 57.182 | 0.0357851 | 0 | 0.613928 | 0.870787 | 0.0731257 | 0.139078 | 5.60297 | 0.780145 | 0.537635 | 0.0827032 | 0.0701356 |
| 40fcc4e38806ccd96e00 | G4 | 1 | 4096 | conventional_vector | 1.57193 | below range | below range | below range | 57.4417 | 57.4953 | 0.0331455 | 0 | 0.609442 | 0.87243 | 0.0574417 | 0.117982 | 5.47697 | 0.781672 | 0.540369 | 0.0861412 | 0.0696465 |
| dc9bd77f3aa5de186711 | reference_campaign | 0 | 4096 | conventional_vector | 1.56898 | below range | below range | below range | 59.5586 | 60.1191 | 0.0350781 | 0 | 0.630242 | 0.894341 | 0.0558859 | 0.131 | 5.67416 | 0.690543 | 0.537027 | 0.111138 | 0.0932178 |
| c9317b4a590f205978c7 | E3 | 0 | 4096 | conventional_vector | 1.56451 | below range | below range | below range | 25.9975 | 26.1253 | 0.0822367 | 0 | 0.763551 | 1.06469 | 0.160893 | 0.398882 | 61.3288 | 0.174004 | 0.473606 | 0.0196414 | 0.00496857 |
| 15574ba7577fc0e57f94 | F3 | 0 | 4096 | conventional_vector | 1.56335 | below range | below range | below range | 61.0118 | 60.8936 | 0.0344918 | 0 | 0.608886 | 0.853925 | 0.0660992 | 0.125056 | 5.65871 | 0.771164 | 0.536048 | 0.0974275 | 0.0880409 |
| 41c2a69f17c90eaca402 | G5 | 0 | 4096 | conventional_vector | 1.5609 | below range | below range | below range | 59.8305 | 59.6652 | 0.0357131 | 0 | 0.610023 | 0.858531 | 0.061442 | 0.11823 | 5.66377 | 0.776413 | 0.537946 | 0.107385 | 0.0936645 |
| 9da8a06741c46e741ea3 | H1 | 0 | 4096 | conventional_vector | 1.5596 | below range | below range | below range | 58.8729 | 58.7186 | 0.0343456 | 0 | 0.61353 | 0.86551 | 0.0608503 | 0.120485 | 5.60789 | 0.762606 | 0.54495 | 0.100862 | 0.0857565 |
| 48b3f8b9268829db1a0c | F2 | 0 | 4096 | conventional_vector | 1.55951 | below range | below range | below range | 62.0891 | 62.0509 | 0.033694 | 0 | 0.604158 | 0.852173 | 0.0671189 | 0.125766 | 5.66804 | 0.764528 | 0.537449 | 0.112084 | 0.0970985 |
| cad9e30120010ba194b0 | X5 | 0 | 4096 | conventional_vector | 1.55633 | below range | below range | below range | 58.3014 | 58.1242 | 0.0345916 | 0 | 0.621121 | 0.87417 | 0.0718136 | 0.137411 | 5.86734 | 0.769812 | 0.546181 | 0.0812879 | 0.0891578 |
| feb9094d7a3efb3774e5 | F1 | 0 | 4096 | conventional_vector | 1.55491 | below range | below range | below range | 62.6883 | 62.5871 | 0.0320809 | 0 | 0.547128 | 0.771672 | 0.0714025 | 0.129704 | 6.23187 | 0.7567 | 0.536537 | 0.0739445 | 0.088182 |
| c784f5eb3296590a419b | H3 | 0 | 4096 | conventional_vector | 1.54869 | below range | below range | below range | 59.0515 | 58.9462 | 0.0345999 | 0 | 0.609922 | 0.867154 | 0.0586587 | 0.115028 | 5.4769 | 0.769356 | 0.547775 | 0.07768 | 0.0765251 |
| 476fe490ddd46cd7d5dc | G1 | 0 | 4096 | conventional_vector | 1.54819 | below range | below range | below range | 58.8334 | 58.9189 | 0.0351888 | 0 | 0.612566 | 0.861977 | 0.0589611 | 0.116035 | 5.4345 | 0.77416 | 0.546035 | 0.0989423 | 0.0991534 |
| e2b0d7f78480887db396 | F5 | 0 | 4096 | conventional_vector | 1.54529 | below range | below range | below range | 57.6561 | 57.6124 | 0.0358417 | 0 | 0.610283 | 0.867474 | 0.0593267 | 0.120961 | 5.5501 | 0.765918 | 0.545877 | 0.0987841 | 0.0890715 |
| 6f6d377e7159a31c549f | G6 | 0 | 4096 | conventional_vector | 1.54157 | below range | below range | below range | 62.3206 | 62.0826 | 0.0346635 | 0 | 0.606435 | 0.85503 | 0.0601628 | 0.119698 | 5.65127 | 0.764997 | 0.547164 | 0.112697 | 0.0958776 |
| a8aaa0347c44bbb58d97 | nce8_s0 | 0 | 4096 | conventional_vector | 1.53938 | below range | below range | below range | 62.7129 | 62.6443 | 0.0343844 | 0 | 0.601068 | 0.853695 | 0.0658633 | 0.128471 | 5.62322 | 0.756891 | 0.544998 | 0.106946 | 0.0915882 |
| 279b6cf9294a143852ac | H2 | 0 | 4096 | conventional_vector | 1.53884 | below range | below range | below range | 58.5108 | 58.5007 | 0.0355791 | 0 | 0.613175 | 0.865123 | 0.0575092 | 0.11584 | 5.43779 | 0.771909 | 0.551915 | 0.0993734 | 0.0882088 |
| fd890bdcd5cea8fce963 | F4 | 0 | 4096 | conventional_vector | 1.53667 | below range | below range | below range | 62.178 | 62.2046 | 0.0340035 | 0 | 0.604565 | 0.85534 | 0.0611282 | 0.120333 | 5.82672 | 0.765891 | 0.54731 | 0.105644 | 0.0862877 |
| c472a530244d38dc0511 | nce8_s1 | 1 | 4096 | conventional_vector | 1.53529 | below range | below range | below range | 61.4483 | 61.1459 | 0.0339218 | 0 | 0.601364 | 0.851252 | 0.0701127 | 0.138064 | 5.65927 | 0.772069 | 0.550828 | 0.089047 | 0.0621464 |
| 9217342328e5708c77ab | reference | 0 | 6000 | conventional_vector | 1.53313 | below range | below range | below range | 60.0688 | 60.3936 | 0.0325136 | 0 | 0.622877 | 0.906861 | 0.0507165 | 0.1184 | 6.11555 | 0.675359 | 0.547419 | 0.124525 | 0.0869491 |
| 72157edc8f6b9d069fb4 | X7 | 0 | 4096 | structured_vector | 1.52621 | below range | below range | below range | 56.4818 | 56.5476 | 0.0348331 | 0 | 0.590776 | 0.83454 | 0.05198 | 0.0944744 | 5.64058 | 0.776734 | 0.545921 | 0.13146 | 0.0949523 |
| 0715602b5cc6cf14893d | Y6 | 0 | 4096 | structured_vector | 1.52561 | below range | below range | below range | 53.3137 | 53.3626 | 0.0381344 | 0 | 0.589264 | 0.830772 | 0.0529022 | 0.115542 | 5.03517 | 0.762893 | 0.551272 | 0.14784 | 0.112135 |
| 2b6ac2cbbb92c1c189c1 | X4 | 0 | 4096 | structured_vector | 1.52362 | below range | below range | below range | 55.1479 | 55.3279 | 0.0374378 | 0 | 0.593595 | 0.833474 | 0.0510102 | 0.113611 | 5.05966 | 0.773721 | 0.550997 | 0.158551 | 0.115665 |
| 7677187e1ec8c1281f8d | L4 | 0 | 4096 | structured_vector | 1.52356 | below range | below range | below range | 58.2524 | 58.3267 | 0.0351767 | 0 | 0.612161 | 0.864171 | 0.0561819 | 0.122318 | 5.55941 | 0.760034 | 0.549342 | 0.109252 | 0.0783229 |
| 313e7322daef15c13875 | S1 | 0 | 4096 | structured_vector | 1.52264 | below range | below range | below range | 60.3416 | 60.3122 | 0.0343174 | 0 | 0.603955 | 0.857422 | 0.0645669 | 0.130218 | 13.1882 | 0.760954 | 0.550459 | 0.1214 | 0.095907 |
| ce821d26fa7e84dc6239 | G7 | 0 | 4096 | conventional_vector | 1.52135 | below range | below range | below range | 59.2265 | 58.9025 | 0.0357556 | 0 | 0.604128 | 0.855518 | 0.0576495 | 0.118568 | 5.40722 | 0.768769 | 0.548595 | 0.0984564 | 0.0913642 |
| 4d4894ed2a404def7a81 | T5 | 0 | 4096 | structured_vector | 1.51803 | below range | below range | below range | 58.8385 | 58.9111 | 0.0352041 | 0 | 0.590465 | 0.826216 | 0.0543603 | 0.116884 | 6.69111 | 0.767266 | 0.549751 | 0.156741 | 0.118135 |
| cf83a44458773e900b11 | Y5 | 0 | 4096 | structured_vector | 1.51718 | below range | below range | below range | 56.0808 | 56.146 | 0.0358924 | 0 | 0.591041 | 0.829098 | 0.0534676 | 0.119422 | 5.01906 | 0.765605 | 0.550182 | 0.120804 | 0.0832074 |
| 9370a2db854d61d3b949 | Y1 | 0 | 4096 | structured_vector | 1.51515 | below range | below range | below range | 57.5017 | 57.7522 | 0.0353141 | 0 | 0.589681 | 0.825079 | 0.0723808 | 0.138658 | 351.266 | 0.77478 | 0.553111 | 0.0838163 | 0.0734439 |
| d8eb0ea81014f27c813b | T1 | 0 | 4096 | structured_vector | 1.49905 | below range | below range | below range | 57.5079 | 57.6552 | 0.0361636 | 0 | 0.598553 | 0.844031 | 0.0523775 | 0.111356 | 5.38224 | 0.766204 | 0.561826 | 0.10062 | 0.0656042 |
| c84da6d4ce3ef783163a | S3 | 0 | 4096 | structured_vector | 1.49762 | below range | below range | below range | 58.5166 | 58.1877 | 0.0362882 | 0 | 0.597116 | 0.836461 | 0.0547212 | 0.11638 | 5.84872 | 0.765302 | 0.5573 | 0.098449 | 0.0675808 |
| a95b19f240f0a05edcef | S2 | 0 | 4096 | structured_vector | 1.49472 | below range | below range | below range | 59.1714 | 59.2158 | 0.033433 | 0 | 0.615281 | 0.868765 | 0.0577267 | 0.127036 | 8.76382 | 0.756295 | 0.559888 | 0.123962 | 0.0913011 |
| ef7887b93c0f376ee63b | H5 | 0 | 4096 | conventional_vector | 1.48819 | below range | below range | below range | 72.0646 | 71.4619 | 0.0282631 | 0 | 0.591324 | 0.847609 | 0.0764568 | 0.144873 | 5.84868 | 0.773253 | 0.563679 | 0.101867 | 0.0713039 |
| 6f98cb930d409da4c229 | Y3 | 0 | 4096 | structured_vector | 1.48133 | below range | below range | below range | 58.0562 | 57.7421 | 0.0346619 | 0 | 0.591577 | 0.834044 | 0.0502179 | 0.124148 | 4.87597 | 0.776719 | 0.56432 | 0.133741 | 0.11432 |
| 396f6559344eee1f7e27 | motion-s1 | 1 | 6000 | conventional_vector | 1.47033 | below range | below range | below range | 66.5176 | 67.1382 | 0.0317907 | 0 | 0.612593 | 0.87521 | 0.0520199 | 0.119486 | 5.65121 | 0.712159 | 0.568157 | 0.124059 | 0.0875729 |
| a8e2d6ce208fb4933601 | Y4 | 0 | 4096 | structured_vector | 1.46291 | below range | below range | below range | 56.069 | 55.8353 | 0.0351832 | 0 | 0.589993 | 0.830645 | 0.0552152 | 0.118435 | 4.94187 | 0.769513 | 0.575682 | 0.067672 | 0.0422359 |
| 8f690b1ac87dabfd231b | E2 | 0 | 8192 | conventional_vector | 1.46223 | below range | below range | below range | 66.7886 | 66.428 | 0.0296539 | 0 | 0.597389 | 0.845428 | 0.0513068 | 0.112319 | 8.94621 | 0.760344 | 0.580669 | 0.0957631 | 0.0848867 |
| 7740a530902015387c9d | actions | 0 | 6000 | conventional_vector | 1.45312 | below range | below range | below range | 60.6356 | 61.1915 | 0.0308889 | 0 | 0.65616 | 0.965382 | 0.0476021 | 0.101367 | 5.37923 | 0.733187 | 0.568946 | 0.095815 | 0.0718334 |
| 20296cf6b8efdbccbf38 | reference-s1 | 1 | 6000 | conventional_vector | 1.45222 | below range | below range | below range | 68.2427 | 68.6676 | 0.0289452 | 0 | 0.623644 | 0.89341 | 0.0535328 | 0.118893 | 5.49177 | 0.724766 | 0.571068 | 0.118908 | 0.089922 |
| a02e5c89b0e9d03f47d4 | Y8 | 0 | 4096 | structured_vector | 1.43368 | below range | below range | below range | 60.6347 | 60.4121 | 0.0346359 | 0 | 0.602993 | 0.8493 | 0.0801769 | 0.1179 | 5.15782 | 0.785267 | 0.584557 | 0.139802 | 0.103947 |
| 1f1379656c11d39f17f6 | X6 | 0 | 4096 | structured_vector | 1.43277 | below range | below range | below range | 62.193 | 61.7713 | 0.0328353 | 0 | 0.617732 | 0.883392 | 0.0779754 | 0.127218 | 5.65918 | 0.764837 | 0.585136 | 0.100686 | 0.0602101 |
| b532433021762d5d04a1 | T3 | 0 | 8192 | structured_vector | 1.42901 | below range | below range | below range | 63.0869 | 63.3767 | 0.0314428 | 0 | 0.585811 | 0.829985 | 0.0437303 | 0.107849 | 7.00737 | 0.801948 | 0.584052 | 0.111982 | 0.0904721 |
| c2ba68cb049ecf348bb0 | motion | 0 | 6000 | conventional_vector | 1.42599 | below range | below range | below range | 70.5887 | 70.8869 | 0.0288211 | 0 | 0.607377 | 0.862505 | 0.05245 | 0.118426 | 5.47127 | 0.732717 | 0.579419 | 0.117338 | 0.0938138 |
| 53368b32e49d65c88c7a | E4 | 0 | 4096 | conventional_vector | 1.40303 | below range | below range | below range | 27.2108 | 26.9022 | 0.0659907 | 0 | 0.659223 | 0.903709 | 0.158566 | 0.333636 | 112.27 | 0.34411 | 0.524475 | 0.00530719 | -0.0073093 |
| 356a6fd1895a3ef45d7b | H4 | 0 | 8192 | conventional_vector | 1.39782 | below range | below range | below range | 73.3134 | 73.1478 | 0.0291192 | 0 | 0.606597 | 0.855965 | 0.0691567 | 0.135819 | 5.32166 | 0.808711 | 0.590874 | 0.0545421 | 0.0661594 |
| 54ae8d6f35f37cba17d2 | ref_holdout | 0 | 6000 | conventional_vector | 1.39781 | below range | below range | below range | 70.1809 | 70.1469 | 0.027001 | 0 | 0.589996 | 0.835147 | 0.0375582 | 0.0818638 | 4.84101 | 0.772664 | 0.60101 | 0.0954735 | 0.0650855 |
| f6b0ee8aced1e305230b | L1 | 0 | 8192 | conventional_vector | 1.3734 | below range | below range | below range | 73.962 | 74.0887 | 0.0268899 | 0 | 0.604008 | 0.860576 | 0.0633418 | 0.123455 | 5.40248 | 0.788878 | 0.606586 | 0.0679301 | 0.0735898 |
| 2019d9da56414fc4f241 | ref_s1 | 1 | 8192 | conventional_vector | 1.37198 | below range | below range | below range | 75.4764 | 75.1332 | 0.0250496 | 0 | 0.60432 | 0.869036 | 0.0501624 | 0.111184 | 5.36952 | 0.746705 | 0.595546 | 0.117504 | 0.097871 |
| 44a1898339d6a3c18b6b | G3 | 1 | 8192 | conventional_vector | 1.3635 | below range | below range | below range | 74.0545 | 73.9917 | 0.027318 | 0 | 0.592698 | 0.847057 | 0.0591398 | 0.123189 | 5.5712 | 0.791144 | 0.600315 | 0.0965488 | 0.08355 |
| 04d380e14f49c03a4d72 | F2 | 0 | 8192 | conventional_vector | 1.3612 | below range | below range | below range | 77.4721 | 77.403 | 0.0271812 | 0 | 0.59028 | 0.840135 | 0.0640444 | 0.12738 | 5.35754 | 0.78435 | 0.599858 | 0.100271 | 0.0974818 |
| e0e44f871b3335aa3ea6 | X8 | 0 | 8192 | structured_vector | 1.35779 | below range | below range | below range | 68.2807 | 68.3475 | 0.0307375 | 0 | 0.58706 | 0.831415 | 0.0378176 | 0.094696 | 4.88834 | 0.807953 | 0.605979 | 0.126091 | 0.113839 |
| 7c205c091ab508b01ad6 | G2 | 1 | 8192 | conventional_vector | 1.35724 | below range | below range | below range | 76.0648 | 75.7354 | 0.0265092 | 0 | 0.601597 | 0.844902 | 0.0554759 | 0.113718 | 5.43174 | 0.800596 | 0.606045 | 0.0943298 | 0.0717251 |
| 74da44e211cb3f55756b | reference_campaign | 0 | 8192 | conventional_vector | 1.35414 | below range | below range | below range | 77.2011 | 77.2866 | 0.0270836 | 0 | 0.609604 | 0.870026 | 0.0509015 | 0.117162 | 5.38809 | 0.739324 | 0.60291 | 0.123234 | 0.108258 |
| 7b805c8d5540bfcd8186 | L2 | 0 | 8192 | structured_vector | 1.35356 | below range | below range | below range | 73.7472 | 73.724 | 0.0282245 | 0 | 0.584323 | 0.829436 | 0.0598409 | 0.126346 | 6.40638 | 0.790235 | 0.601622 | 0.142016 | 0.113042 |
| d0c600e65d614c0cc0d6 | G5 | 0 | 8192 | conventional_vector | 1.34448 | below range | below range | below range | 75.8214 | 75.3097 | 0.0266288 | 0 | 0.588036 | 0.841344 | 0.0613294 | 0.122465 | 5.27798 | 0.8009 | 0.607907 | 0.0729881 | 0.0730489 |
| f9ada4e7332c670864cf | X1 | 0 | 4096 | persistent_spatial_cnn | 1.3443 | below range | below range | below range | 77.3884 | 76.6063 | 0.0275249 | 0 | 0.653418 | 0.934101 | 0.0474609 | 0.113703 | 10.2086 | 0.626551 | 0.616208 | 0.010068 | 0.0210162 |
| b60deae6fc6f0a959341 | nce8_s0 | 0 | 8192 | conventional_vector | 1.34273 | below range | below range | below range | 77.3637 | 77.2866 | 0.0290932 | 0 | 0.59469 | 0.845194 | 0.0627596 | 0.129884 | 5.54801 | 0.795809 | 0.604632 | 0.102865 | 0.0826299 |
| 41ffd88d937bc889dbff | nce8_s1 | 1 | 8192 | conventional_vector | 1.34226 | below range | below range | below range | 76.7291 | 76.2005 | 0.0262713 | 0 | 0.588636 | 0.838681 | 0.0601516 | 0.125906 | 5.65746 | 0.788428 | 0.608574 | 0.086439 | 0.0769943 |
| d0ccff6611b8de22b4b8 | G4 | 1 | 8192 | conventional_vector | 1.34214 | below range | below range | below range | 75.3192 | 74.9608 | 0.0267238 | 0 | 0.594192 | 0.841889 | 0.0558433 | 0.115052 | 5.44131 | 0.799673 | 0.617015 | 0.0806781 | 0.0778061 |
| c94f149fecc55e2e0e6c | F3 | 0 | 8192 | conventional_vector | 1.34204 | below range | below range | below range | 76.1817 | 75.9391 | 0.0275514 | 0 | 0.598408 | 0.843272 | 0.05681 | 0.113767 | 5.28294 | 0.796385 | 0.606707 | 0.0876496 | 0.0756783 |
| 636b922012755704b9e7 | X5 | 0 | 8192 | conventional_vector | 1.33883 | below range | below range | below range | 74.3835 | 74.2769 | 0.0281315 | 0 | 0.591946 | 0.849233 | 0.0632763 | 0.122727 | 5.46141 | 0.811715 | 0.608973 | 0.0719432 | 0.0841946 |
| 1b7fabdb4e6b43b25ffd | H1 | 0 | 8192 | conventional_vector | 1.33734 | below range | below range | below range | 76.5736 | 76.3277 | 0.0278098 | 0 | 0.590129 | 0.844184 | 0.05492 | 0.113749 | 5.42759 | 0.795929 | 0.609665 | 0.0772022 | 0.0724369 |
| 18092f39df6ee45aee45 | F1 | 0 | 8192 | conventional_vector | 1.33644 | below range | below range | below range | 78.8704 | 78.4955 | 0.027723 | 0 | 0.539686 | 0.760947 | 0.0668232 | 0.124239 | 5.2929 | 0.788883 | 0.60888 | 0.0847468 | 0.0773647 |
| 662cad2b7bbbcbfb29be | H3 | 0 | 8192 | conventional_vector | 1.32859 | below range | below range | below range | 76.8097 | 76.4833 | 0.0259668 | 0 | 0.597708 | 0.852301 | 0.0547404 | 0.108968 | 5.18818 | 0.791891 | 0.615277 | 0.0747172 | 0.0612984 |
| aed2b8319a45ed65bd09 | F5 | 0 | 8192 | conventional_vector | 1.32696 | below range | below range | below range | 74.9551 | 74.6823 | 0.0273573 | 0 | 0.593891 | 0.848853 | 0.0541727 | 0.112653 | 5.38617 | 0.804051 | 0.610666 | 0.0824653 | 0.0791556 |
| 983c072c76da65434780 | F4 | 0 | 8192 | conventional_vector | 1.32654 | below range | below range | below range | 77.1262 | 77.1891 | 0.0267937 | 0 | 0.589265 | 0.842225 | 0.0567586 | 0.112873 | 5.25474 | 0.79789 | 0.615268 | 0.0838788 | 0.0750231 |
| ed5fe64ce706019e8adf | G1 | 0 | 8192 | conventional_vector | 1.32622 | below range | below range | below range | 76.3087 | 76.2126 | 0.0282087 | 0 | 0.590226 | 0.847262 | 0.0571615 | 0.113551 | 5.19971 | 0.791895 | 0.612685 | 0.0775098 | 0.0785296 |
| 954c6733b9c3433696e1 | G7 | 0 | 8192 | conventional_vector | 1.32039 | below range | below range | below range | 75.6304 | 75.1538 | 0.0274716 | 0 | 0.592902 | 0.838511 | 0.0524371 | 0.10752 | 5.20954 | 0.799996 | 0.614383 | 0.0878523 | 0.0939758 |
| 56ec976b6df4a2950410 | H2 | 0 | 8192 | conventional_vector | 1.31796 | below range | below range | below range | 76.5685 | 76.5514 | 0.0276059 | 0 | 0.5912 | 0.849526 | 0.0609773 | 0.12418 | 5.32598 | 0.799248 | 0.614444 | 0.0801688 | 0.0891661 |
| fcdc7e5a610998e3246a | G6 | 0 | 8192 | conventional_vector | 1.31459 | below range | below range | below range | 78.828 | 78.4458 | 0.0271415 | 0 | 0.589335 | 0.837989 | 0.0546818 | 0.114058 | 5.31443 | 0.797904 | 0.617646 | 0.0832839 | 0.0722078 |
| 76bb3dd8beaaafe822b3 | X7 | 0 | 8192 | structured_vector | 1.30089 | below range | below range | below range | 71.0679 | 70.6867 | 0.0294403 | 0 | 0.573622 | 0.815785 | 0.0540468 | 0.102916 | 6.19839 | 0.789798 | 0.616588 | 0.107724 | 0.0830562 |
| ee13f5792d6213283807 | Y1 | 0 | 8192 | structured_vector | 1.29666 | below range | below range | below range | 76.7497 | 76.1247 | 0.0279565 | 0 | 0.58559 | 0.822406 | 0.0681737 | 0.131192 | 127.184 | 0.805842 | 0.616794 | 0.0730165 | 0.0733922 |
| 76c9d22df19c64a6f2e1 | reference | 0 | 12000 | conventional_vector | 1.29559 | below range | below range | below range | 78.951 | 79.4695 | 0.0251175 | 0 | 0.602571 | 0.863519 | 0.0437685 | 0.105062 | 5.26613 | 0.759586 | 0.626896 | 0.112233 | 0.0890452 |
| 01963ee3e58073a5ae53 | Y6 | 0 | 8192 | structured_vector | 1.2948 | below range | below range | below range | 70.6402 | 69.935 | 0.0297698 | 0 | 0.580845 | 0.821958 | 0.051941 | 0.111429 | 4.96521 | 0.813505 | 0.619396 | 0.13592 | 0.10341 |
| 28a4e7b2fc78ba3e73e1 | S1 | 0 | 8192 | structured_vector | 1.29018 | below range | below range | below range | 75.9442 | 75.7311 | 0.0277997 | 0 | 0.591071 | 0.846564 | 0.0644278 | 0.130854 | 13.5954 | 0.796674 | 0.618 | 0.109805 | 0.0949925 |
| 6ce5595fb262137cf8b9 | Y5 | 0 | 8192 | structured_vector | 1.28738 | below range | below range | below range | 72.778 | 72.3157 | 0.0283706 | 0 | 0.579536 | 0.81807 | 0.0569855 | 0.12332 | 4.98794 | 0.804809 | 0.616546 | 0.105867 | 0.0824004 |
| eecb7c64cc04d78b4228 | Y3 | 0 | 8192 | structured_vector | 1.28343 | below range | below range | below range | 70.5855 | 69.8573 | 0.0295049 | 0 | 0.577241 | 0.822087 | 0.0428385 | 0.102985 | 5.08841 | 0.815779 | 0.627473 | 0.09731 | 0.0870887 |
| f5dba845bca29d148638 | H5 | 0 | 8192 | conventional_vector | 1.27911 | below range | below range | below range | 95.5809 | 94.9795 | 0.0240803 | 0 | 0.584323 | 0.834921 | 0.070793 | 0.136404 | 5.30397 | 0.80615 | 0.628299 | 0.078454 | 0.0904548 |
| 580df21abc5b5d643384 | X4 | 0 | 8192 | structured_vector | 1.27356 | below range | below range | below range | 71.8372 | 71.4045 | 0.0287928 | 0 | 0.581745 | 0.823333 | 0.0509448 | 0.105787 | 4.82144 | 0.815756 | 0.629948 | 0.112753 | 0.0953156 |
| b354f7e078733f087413 | T5 | 0 | 8192 | structured_vector | 1.27235 | below range | below range | below range | 76.2875 | 75.8746 | 0.0281458 | 0 | 0.580778 | 0.817993 | 0.0520153 | 0.109429 | 6.01744 | 0.802539 | 0.626185 | 0.143106 | 0.0906888 |
| 6243f306a3f3cc22da61 | S2 | 0 | 8192 | structured_vector | 1.2688 | below range | below range | below range | 74.0111 | 73.9751 | 0.0269461 | 0 | 0.597742 | 0.847171 | 0.0553539 | 0.116847 | 8.40842 | 0.798506 | 0.630165 | 0.11053 | 0.0884295 |
| 93bc132894ec682cb735 | L4 | 0 | 8192 | structured_vector | 1.26407 | below range | below range | below range | 74.5538 | 74.2238 | 0.0280892 | 0 | 0.594941 | 0.842958 | 0.0587528 | 0.130258 | 5.67265 | 0.791447 | 0.625983 | 0.101305 | 0.0710836 |
| b479f024a0dddeab4081 | Y4 | 0 | 8192 | structured_vector | 1.26272 | below range | below range | below range | 74.2438 | 73.6208 | 0.0289833 | 0 | 0.572247 | 0.815288 | 0.0562153 | 0.116169 | 10.3909 | 0.815015 | 0.632136 | 0.0533696 | 0.0420191 |
| 31b81095e6c1705e30d0 | T1 | 0 | 8192 | structured_vector | 1.2486 | below range | below range | below range | 74.6191 | 74.2031 | 0.029732 | 0 | 0.58253 | 0.828633 | 0.0508429 | 0.103661 | 4.76789 | 0.806601 | 0.633411 | 0.0906099 | 0.0591103 |
| 88b956c7c4b6b5fa353b | A2 | 0 | 4096 | conventional_vector | 1.2482 | below range | below range | below range | 85.921 | 86.2494 | 0.0240453 | 0 | 0.600837 | 0.857246 | 0.0500464 | 0.115091 | 5.26494 | 0.762027 | 0.636299 | 0.135708 | 0.100667 |
| 3234b1eb4450a8cf1d84 | D1 | 0 | 4096 | conventional_vector | 1.2475 | below range | below range | below range | 85.7122 | 86.3333 | 0.0240053 | 0 | 0.608386 | 0.865519 | 0.0513254 | 0.121278 | 5.33937 | 0.760076 | 0.637398 | 0.128401 | 0.0979642 |
| abbfc7006ed129cd0003 | A1 | 1 | 4096 | conventional_vector | 1.24451 | below range | below range | below range | 86.0273 | 85.9256 | 0.0234197 | 0 | 0.602917 | 0.862119 | 0.047799 | 0.113508 | 5.28548 | 0.768621 | 0.639407 | 0.114297 | 0.103704 |
| ee853ce4ffb7ea2bac00 | A3 | 0 | 4096 | conventional_vector | 1.24433 | below range | below range | below range | 85.7957 | 86.2957 | 0.0243285 | 0 | 0.605813 | 0.862606 | 0.0485941 | 0.114845 | 5.23223 | 0.765786 | 0.638748 | 0.131049 | 0.103957 |
| 14ee867a5bd43c4050f7 | A0 | 0 | 4096 | conventional_vector | 1.24423 | below range | below range | below range | 85.866 | 86.2926 | 0.0243793 | 0 | 0.605307 | 0.863659 | 0.0493523 | 0.115745 | 5.2354 | 0.763683 | 0.638694 | 0.127821 | 0.100289 |
| e0f962d84151a7f7bc6f | A1 | 0 | 4096 | conventional_vector | 1.24287 | below range | below range | below range | 85.8485 | 86.2693 | 0.0242116 | 0 | 0.605845 | 0.86181 | 0.0488936 | 0.117159 | 5.22906 | 0.763534 | 0.639389 | 0.130287 | 0.103715 |
| 19de55ec1bb64bf05901 | reference-s1 | 1 | 12000 | conventional_vector | 1.24275 | below range | below range | below range | 85.0203 | 84.7546 | 0.02432 | 0 | 0.598339 | 0.855957 | 0.0456119 | 0.10335 | 5.1054 | 0.772834 | 0.642528 | 0.101707 | 0.0843081 |
| c616d1287067d1495d93 | A0 | 1 | 4096 | conventional_vector | 1.24228 | below range | below range | below range | 86.1088 | 85.9883 | 0.0234394 | 0 | 0.605432 | 0.862912 | 0.0476346 | 0.111421 | 5.38235 | 0.767418 | 0.639915 | 0.107716 | 0.102624 |
| 352a96d830a5a4c2ff40 | S3 | 0 | 8192 | structured_vector | 1.24148 | below range | below range | below range | 74.6476 | 74.2934 | 0.0282539 | 0 | 0.580115 | 0.825049 | 0.0513276 | 0.107283 | 5.64674 | 0.803912 | 0.636136 | 0.109386 | 0.0848593 |
| d4c94a8a53f2ac1363c6 | motion-s1 | 1 | 12000 | conventional_vector | 1.24074 | below range | below range | below range | 83.6141 | 83.6256 | 0.0252568 | 0 | 0.59681 | 0.853527 | 0.0431678 | 0.100221 | 5.0787 | 0.770142 | 0.646266 | 0.106079 | 0.0880243 |
| 20a5d84023f6028a021a | T4 | 0 | 4096 | structured_vector | 1.23966 | below range | below range | below range | 79.915 | 79.6825 | 0.0273598 | 0 | 0.610757 | 0.855812 | 0.0852835 | 0.189145 | 10.5202 | 0.760643 | 0.610962 | 0.12293 | 0.0737293 |
| 9198437ea36d0d934eba | Z3 | 0 | 4096 | persistent_spatial_cnn | 1.23904 | below range | below range | below range | 80.8067 | 79.9557 | 0.0278858 | 0 | 0.650895 | 0.933517 | 0.066399 | 0.134714 | 6.93369 | 0.71831 | 0.638986 | 0.0588177 | 0.0675395 |
| e4f4e77565fb6894ac6c | D2 | 0 | 4096 | conventional_vector | 1.23436 | below range | below range | below range | 86.2164 | 86.6209 | 0.0242837 | 0 | 0.603769 | 0.860126 | 0.0470284 | 0.110521 | 5.27369 | 0.76878 | 0.642958 | 0.120965 | 0.097742 |
| 461e2ba2fcabdcc32156 | actions | 0 | 12000 | conventional_vector | 1.23309 | below range | below range | below range | 78.9747 | 79.1802 | 0.0259533 | 0 | 0.631716 | 0.914311 | 0.040674 | 0.0920019 | 4.88465 | 0.778356 | 0.644992 | 0.109548 | 0.0755644 |
| 3737d9116907b7c622ae | motion | 0 | 12000 | conventional_vector | 1.23167 | below range | below range | below range | 86.2258 | 86.2541 | 0.0245914 | 0 | 0.59286 | 0.83966 | 0.0455441 | 0.106661 | 4.96987 | 0.776563 | 0.646376 | 0.11317 | 0.0950955 |
| 1ca45983aa28a422545b | T6 | 0 | 4096 | structured_vector | 1.22144 | below range | below range | below range | 86.3786 | 86.259 | 0.0255766 | 0 | 0.609858 | 0.85987 | 0.102682 | 0.217043 | 11.5629 | 0.775365 | 0.62228 | 0.079094 | 0.0705068 |
| 52630e8e1c790df95c23 | D3 | 1 | 4096 | conventional_vector | 1.21955 | below range | below range | below range | 90.6289 | 90.5629 | 0.0227933 | 0 | 0.602561 | 0.865812 | 0.0497584 | 0.120334 | 5.24425 | 0.765012 | 0.64774 | 0.115845 | 0.0864539 |
| ab9b7bcc02ac536cdb77 | combined | 0 | 12000 | conventional_vector | 1.21555 | below range | below range | below range | 81.911 | 81.6805 | 0.0246322 | 0 | 0.605428 | 0.86793 | 0.0384766 | 0.0912084 | 4.84642 | 0.780915 | 0.65142 | 0.108331 | 0.0903843 |
| 7cdb06e6675aaffd6605 | D3 | 0 | 4096 | conventional_vector | 1.21262 | below range | below range | below range | 90.6336 | 90.9687 | 0.0234341 | 0 | 0.605731 | 0.857722 | 0.050733 | 0.117634 | 5.26748 | 0.762185 | 0.648274 | 0.128986 | 0.0951979 |
| 00cd55039c90271672a3 | L3 | 0 | 4096 | structured_vector | 1.20383 | below range | below range | below range | 80.745 | 80.4145 | 0.028737 | 0 | 0.608461 | 0.864167 | 0.0872062 | 0.185946 | 14.7226 | 0.76199 | 0.621553 | 0.0976405 | 0.0720717 |
| 5f9b5efc67f6a68eecac | T3 | 0 | 16384 | structured_vector | 1.19831 | below range | below range | below range | 77.4146 | 77.2056 | 0.0280348 | 0 | 0.576872 | 0.823716 | 0.0288066 | 0.0775522 | 7.37743 | 0.841746 | 0.656874 | 0.108089 | 0.0963527 |
| cefc05a2d2bd580f5bfe | Y8 | 0 | 8192 | structured_vector | 1.19654 | below range | below range | below range | 78.6537 | 77.6337 | 0.0259723 | 0 | 0.59401 | 0.843588 | 0.0765081 | 0.107467 | 4.99772 | 0.824328 | 0.656142 | 0.0886838 | 0.0680281 |
| f936b1db7fba0d1a7f02 | strong-motion | 0 | 10000 | conventional_vector | 1.19497 | below range | below range | below range | 107.894 | 108.62 | 0.0205179 | 0 | 0.586986 | 0.835619 | 0.0627976 | 0.119019 | 5.25923 | 0.783492 | 0.655723 | 0.151759 | 0.0925351 |
| f443a27f3b13810c340c | X6 | 0 | 8192 | structured_vector | 1.18985 | below range | below range | below range | 78.3384 | 77.7006 | 0.0270494 | 0 | 0.607166 | 0.874979 | 0.0800772 | 0.128237 | 5.79893 | 0.791581 | 0.65064 | 0.110898 | 0.0703893 |
| 9cf1b9859151732c3bf3 | H4 | 0 | 16384 | conventional_vector | 1.18525 | below range | below range | below range | 87.1829 | 86.5685 | 0.0250415 | 0 | 0.594921 | 0.844238 | 0.0608673 | 0.12025 | 4.97958 | 0.831232 | 0.655817 | 0.0508683 | 0.0563014 |
| f0dc0a077b4607189cc9 | G3 | 1 | 16384 | conventional_vector | 1.1754 | below range | below range | below range | 88.4776 | 88.5904 | 0.0240437 | 0 | 0.58977 | 0.842286 | 0.0526504 | 0.11402 | 5.06356 | 0.816366 | 0.662607 | 0.0884395 | 0.07847 |
| 993a112b240794919808 | nce8_s1 | 1 | 16384 | conventional_vector | 1.16871 | below range | below range | below range | 89.873 | 89.3666 | 0.022844 | 0 | 0.587194 | 0.835873 | 0.0520296 | 0.113047 | 5.19433 | 0.819376 | 0.665857 | 0.0821697 | 0.0634193 |
| 178a47ff50c0796ad99f | F2 | 0 | 16384 | conventional_vector | 1.16743 | below range | below range | below range | 89.6963 | 89.702 | 0.0245464 | 0 | 0.590257 | 0.838693 | 0.053404 | 0.10953 | 4.96194 | 0.823275 | 0.665158 | 0.0970644 | 0.0770908 |
| 365827baba88e6b3ec31 | T3 | 0 | 22528 | structured_vector | 1.16382 | below range | below range | below range | 80.1231 | 79.6821 | 0.0268778 | 0 | 0.574199 | 0.82177 | 0.0249718 | 0.0700306 | 5.71327 | 0.846697 | 0.668948 | 0.099605 | 0.0898119 |
| f4faa1aa91fe4fcca4e3 | L1 | 0 | 16384 | conventional_vector | 1.16372 | below range | below range | below range | 92.7127 | 93.0697 | 0.023608 | 0 | 0.583727 | 0.837971 | 0.0601254 | 0.12286 | 5.1553 | 0.809152 | 0.662546 | 0.0703036 | 0.0775066 |
| ac2c098e6dd7a1d46fb3 | A1 | 0 | 8192 | conventional_vector | 1.16269 | below range | below range | in range | 93.8242 | 93.9742 | 0.0231155 | 0 | 0.604699 | 0.863596 | 0.0458292 | 0.11007 | 5.14281 | 0.776709 | 0.661564 | 0.107978 | 0.0924873 |
| 576df4870eaf34f3902e | A0 | 0 | 8192 | conventional_vector | 1.16207 | below range | below range | in range | 93.8493 | 93.9901 | 0.0231622 | 0 | 0.606378 | 0.865522 | 0.0458832 | 0.109784 | 5.16675 | 0.775667 | 0.662035 | 0.105878 | 0.0909103 |
| 37c66de7134ae298e49d | T3 | 0 | 24576 | structured_vector | 1.16147 | below range | below range | below range | 80.1266 | 79.6849 | 0.0267755 | 0 | 0.577374 | 0.823393 | 0.0248226 | 0.0695189 | 5.32925 | 0.84684 | 0.669422 | 0.0991715 | 0.0874378 |
| b0ebc933496d8f4ca54f | ref_s1 | 1 | 16384 | conventional_vector | 1.1608 | below range | below range | in range | 89.2685 | 89.2353 | 0.0232012 | 0 | 0.595554 | 0.856786 | 0.0416916 | 0.100862 | 4.92246 | 0.77643 | 0.670683 | 0.114586 | 0.0821088 |
| 1d2e473b8c5c78b1ec20 | reference_campaign | 0 | 16384 | conventional_vector | 1.15349 | below range | below range | in range | 93.7138 | 94.036 | 0.0232011 | 0 | 0.601086 | 0.856002 | 0.0454904 | 0.110975 | 5.02741 | 0.784676 | 0.666821 | 0.108703 | 0.0999989 |
| 555fb60c2a6a5579eaa5 | F1 | 0 | 16384 | conventional_vector | 1.1532 | below range | below range | in range | 91.1801 | 90.8203 | 0.0254319 | 0 | 0.551137 | 0.777267 | 0.0574277 | 0.104673 | 5.24765 | 0.803148 | 0.670511 | 0.0617736 | 0.065657 |
| a0af654ffa8155cc41db | nce8_s0 | 0 | 16384 | conventional_vector | 1.153 | below range | below range | in range | 89.9024 | 89.8345 | 0.0249253 | 0 | 0.584385 | 0.832625 | 0.0494621 | 0.10662 | 5.01144 | 0.828973 | 0.668438 | 0.0900005 | 0.0730735 |
| 03ba76cbbfec5c227edf | F3 | 0 | 16384 | conventional_vector | 1.1523 | below range | below range | in range | 88.6672 | 88.1945 | 0.0239127 | 0 | 0.588061 | 0.839933 | 0.0478888 | 0.101668 | 5.0022 | 0.824022 | 0.670158 | 0.0879063 | 0.0750994 |
| b1e4c17b3126e599800b | H4 | 0 | 24576 | conventional_vector | 1.1505 | below range | below range | in range | 89.9837 | 89.2742 | 0.0235081 | 0 | 0.589789 | 0.842997 | 0.0575904 | 0.114135 | 4.79221 | 0.840687 | 0.669369 | 0.0517881 | 0.0544036 |
| bfa67fef45814e4f1c9a | P0 | 0 | 8192 | conventional_vector | 1.15019 | below range | below range | in range | 89.2917 | 89.3693 | 0.0227074 | 0 | 0.593668 | 0.837073 | 0.0594836 | 0.1247 | 5.27607 | 0.767559 | 0.666459 | 0.0927525 | 0.0778607 |
| 08aca86869e330fb3f40 | reference | 0 | 24000 | conventional_vector | 1.15019 | below range | below range | in range | 89.2917 | 89.3693 | 0.0227074 | 0 | 0.594744 | 0.852725 | 0.0357829 | 0.0920875 | 4.65359 | 0.790233 | 0.673416 | 0.0927525 | 0.0765122 |
| 677c723ad1bb8b397636 | P1 | 0 | 4096 | conventional_vector | 1.15019 | below range | below range | in range | 89.2917 | 89.3693 | 0.0227074 | 0 | 0.601385 | 0.852657 | 0.0710511 | 0.152103 | 6.64403 | 0.749838 | 0.651437 | 0.0927525 | 0.0785459 |
| 2d44bd9fbbd73277cf5a | P2 | 0 | 4096 | conventional_vector | 1.15019 | below range | below range | in range | 89.2917 | 89.3693 | 0.0227074 | 0 | 0.610044 | 0.867596 | 0.0686608 | 0.152268 | 6.94278 | 0.749536 | 0.656628 | 0.0927525 | 0.0753741 |
| b8487557da64b4a55469 | P2 | 0 | 8192 | conventional_vector | 1.15019 | below range | below range | in range | 89.2917 | 89.3693 | 0.0227074 | 0 | 0.605791 | 0.862251 | 0.0545144 | 0.122161 | 5.35812 | 0.771615 | 0.668086 | 0.0927525 | 0.0778328 |
| 6f6ea27da8f3b5c4a5db | P4 | 0 | 4096 | conventional_vector | 1.15019 | below range | below range | in range | 89.2917 | 89.3693 | 0.0227074 | 0 | 0.65525 | 0.929161 | — | 0.478201 | 6.91664 | 0.581207 | 0.528221 | 0.0927525 | 0.0610371 |
| e05d128f85484cf69543 | P5 | 0 | 4096 | conventional_vector | 1.15019 | below range | below range | in range | 89.2917 | 89.3693 | 0.0227074 | 0 | 0.624816 | 0.892885 | — | 0.240527 | 6.45513 | 0.695362 | 0.649003 | 0.0927525 | 0.066344 |
| 49bba3992b76b50f2563 | P0 | 0 | 4096 | conventional_vector | 1.15019 | below range | below range | in range | 89.2917 | 89.3693 | 0.0227074 | 0 | 0.597454 | 0.845868 | 0.073903 | 0.155106 | 7.01156 | 0.744139 | 0.652924 | 0.0927523 | 0.0924796 |
| d57b33b153759e9afeb9 | P3 | 0 | 4096 | conventional_vector | 1.15019 | below range | below range | in range | 89.2917 | 89.3693 | 0.0227074 | 0 | 0.507772 | 0.71377 | 0.0886816 | 0.15536 | 7.03966 | 0.728086 | 0.6556 | 0.0927523 | 0.10136 |
| 96b245c38809256d73fc | Y2 | 0 | 4096 | persistent_spatial_cnn | 1.14932 | below range | below range | below range | 85.491 | 85.0691 | 0.0270549 | 0 | 0.665649 | 0.942099 | 0.041697 | 0.107995 | 11.2925 | 0.750018 | 0.675402 | 0.0332066 | 0.0297019 |
| b60fa8df7180c0641f46 | G2 | 1 | 16384 | conventional_vector | 1.14576 | below range | below range | in range | 90.9768 | 90.62 | 0.0240559 | 0 | 0.595154 | 0.844139 | 0.0494617 | 0.102422 | 4.872 | 0.825379 | 0.672812 | 0.0935952 | 0.0826097 |
| 1da9b50f7c68aafbd200 | G4 | 1 | 16384 | conventional_vector | 1.14307 | below range | below range | in range | 88.4101 | 88.0533 | 0.0235571 | 0 | 0.587098 | 0.831944 | 0.0474461 | 0.101976 | 4.9783 | 0.822522 | 0.674049 | 0.0870691 | 0.0794213 |
| 94f2dc5f69def9899c8a | G5 | 0 | 16384 | conventional_vector | 1.14306 | below range | below range | in range | 88.5315 | 88.2891 | 0.0241787 | 0 | 0.583594 | 0.833543 | 0.0470869 | 0.102199 | 4.93186 | 0.833034 | 0.674352 | 0.0834456 | 0.0827459 |
| e677cfe4e5975c2a0e49 | F4 | 0 | 16384 | conventional_vector | 1.14165 | below range | below range | in range | 89.0211 | 89.1778 | 0.0235269 | 0 | 0.582959 | 0.834879 | 0.0467868 | 0.100169 | 4.93614 | 0.826419 | 0.675641 | 0.0827124 | 0.0726331 |
| cae8256be950dfd0faf6 | T2 | 0 | 4096 | structured_vector | 1.14081 | below range | below range | in range | 88.5228 | 87.6115 | 0.0249919 | 0 | 0.611077 | 0.860988 | 0.126776 | 0.234643 | 8.84519 | 0.749514 | 0.624398 | 0.102848 | 0.0668303 |
| 2659052c674e751399a5 | X5 | 0 | 16384 | conventional_vector | 1.14074 | below range | below range | in range | 88.6396 | 87.9914 | 0.0247947 | 0 | 0.589838 | 0.853301 | 0.055764 | 0.111441 | 5.07798 | 0.834229 | 0.671867 | 0.0704157 | 0.0668042 |
| c53c5492b4b8c59f85ec | X8 | 0 | 16384 | structured_vector | 1.1385 | below range | below range | in range | 79.5131 | 79.3715 | 0.0273581 | 0 | 0.575158 | 0.823884 | 0.0298018 | 0.0781292 | 4.7755 | 0.841441 | 0.677218 | 0.107878 | 0.0986729 |
| ef112ca92bd998786327 | G7 | 0 | 16384 | conventional_vector | 1.13839 | below range | below range | in range | 87.4707 | 87.5114 | 0.0243414 | 0 | 0.581301 | 0.83233 | 0.0438803 | 0.096491 | 4.96336 | 0.829429 | 0.675545 | 0.0852662 | 0.0785659 |
| 71be801bb2b64f7f2ea5 | G3 | 1 | 24576 | conventional_vector | 1.13786 | below range | below range | in range | 91.4618 | 91.4753 | 0.0233396 | 0 | 0.58288 | 0.838199 | 0.0476847 | 0.102257 | 4.84583 | 0.828529 | 0.675737 | 0.0815332 | 0.0652862 |
| 7dbdd459dab8eb36e3b3 | X3 | 0 | 24576 | persistent_spatial_cnn | 0.830446 | above range | in range | above range | 160.764 | 162.176 | 0.0157146 | 0 | 0.642254 | 0.914121 | 0.0156367 | 0.0638337 | 10.4031 | 0.86532 | 0.775482 | 0.0296654 | 0.0197952 |
| 3d93522f12c3ca61b5c6 | Z4 | 0 | 8192 | persistent_spatial_cnn | 0.829261 | above range | in range | above range | 182.68 | 182.364 | 0.0152046 | 0 | 0.660602 | 0.947838 | 0.024443 | 0.0993568 | 9.10737 | 0.792512 | 0.766088 | 0.0504344 | 0.0298813 |
| d593fda8e166e8393eb0 | Z3 | 0 | 22528 | persistent_spatial_cnn | 0.820656 | above range | in range | above range | 171.171 | 171.198 | 0.0172134 | 0 | 0.623726 | 0.900419 | 0.0335664 | 0.0893423 | 7.22786 | 0.853309 | 0.777309 | 0.0299144 | 0.023909 |
| 0a858aa55d9d7d5209dc | Z3 | 0 | 24576 | persistent_spatial_cnn | 0.818609 | above range | above range | above range | 171.124 | 171.195 | 0.0168539 | 0 | 0.626335 | 0.902162 | 0.0334198 | 0.0886336 | 7.15711 | 0.852863 | 0.777566 | 0.0299102 | 0.0231919 |
| 7074a918f5af9e21eede | Z4 | 0 | 16384 | persistent_spatial_cnn | 0.741436 | above range | above range | above range | 193.631 | 194.263 | 0.0128395 | 0 | 0.665264 | 0.964723 | 0.016347 | 0.0880616 | 9.3567 | 0.836639 | 0.797984 | 0.0331273 | 0.0266891 |
| 8792138989ddf059f78e | Z4 | 0 | 22528 | persistent_spatial_cnn | 0.722058 | above range | above range | above range | 193.941 | 194.293 | 0.0129098 | 0 | 0.668444 | 0.972362 | 0.0136746 | 0.0797442 | 9.21034 | 0.84745 | 0.805502 | 0.0331779 | 0.0242206 |
| 7e88b4ed5c1016ca8c1d | Z4 | 0 | 24576 | persistent_spatial_cnn | 0.720276 | above range | above range | above range | 193.919 | 194.411 | 0.0128659 | 0 | 0.670398 | 0.974501 | 0.0135339 | 0.0790115 | 9.14202 | 0.850607 | 0.806665 | 0.0310417 | 0.025627 |

## Unrestricted top 15

| shortlist_rank | checkpoint_id | model | seed | updates | architecture_family | estimated_official_score | speed_based_score | split_score_gap | extrapolation | onnx_mib | cpu_estimated_full_suite_seconds | checker_eligible | shares_encoder_with_official | reason |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | fd9d36c5cae5c1eaf239 | lewm_batch256_probe | 0 | 40 | conventional_vector | 3.54674 | -0.564531 | 4.58374e-06 | below range | 7.74835 | — | — | False | Highest frozen estimate among unevaluated held-out scored exports |
| 2 | a4d7f739ccb0ee9245e4 | lewm_batch128_probe | 0 | 40 | conventional_vector | 3.54672 | -0.512563 | 7.32875e-06 | below range | 7.74835 | — | — | False | Highest frozen estimate among unevaluated held-out scored exports |
| 3 | 6b901b1dc331d529ec76 | lewm_2080_batch512_probe | 0 | 40 | conventional_vector | 3.54659 | -1.2861 | 6.7174e-06 | below range | 7.74835 | — | — | False | Highest frozen estimate among unevaluated held-out scored exports |
| 4 | c660f71b944dcc2ce7b9 | X2 | 0 | 16384 | persistent_spatial_cnn | 3.54611 | 0.390205 | 9.06635e-05 | below range | 7.09939 | — | — | False | Highest frozen estimate among unevaluated held-out scored exports |
| 5 | f9dbea64146cdbcfc892 | X2 | 0 | 22528 | persistent_spatial_cnn | 3.54498 | 0.373634 | 3.19455e-06 | below range | 7.09939 | — | — | False | Highest frozen estimate among unevaluated held-out scored exports |
| 6 | 3f96084775cfb0a92eea | X2 | 0 | 24576 | persistent_spatial_cnn | 3.54496 | 0.382488 | 6.58871e-06 | below range | 7.09939 | — | — | False | Highest frozen estimate among unevaluated held-out scored exports |
| 7 | abd07d695fed5f95a668 | X2 | 0 | 8192 | persistent_spatial_cnn | 3.53481 | 0.382245 | 0.000993116 | below range | 7.09939 | — | — | False | Highest frozen estimate among unevaluated held-out scored exports |
| 8 | 0a596c459b41887c0c35 | lewm_c3 | 0 | 10000 | conventional_vector | 2.79733 | 0.156157 | 0.0141019 | below range | 3.37351 | — | — | False | Highest frozen estimate among unevaluated held-out scored exports |
| 9 | 52c40f3e4993e9654e38 | lewm-b128 | 0 | 8000 | conventional_vector | 2.72653 | 0.147947 | 0.11673 | below range | 7.74835 | — | — | False | Highest frozen estimate among unevaluated held-out scored exports |
| 10 | 63b46738a56a357cfc65 | lewm-b256 | 0 | 4000 | conventional_vector | 2.72531 | 0.15434 | 0.107743 | below range | 7.74835 | — | — | False | Highest frozen estimate among unevaluated held-out scored exports |
| 11 | 5798a02dd52bb3292f11 | lewm_b | 0 | 10000 | conventional_vector | 2.33112 | 0.504264 | 0.0821283 | below range | 7.07785 | — | — | False | Highest frozen estimate among unevaluated held-out scored exports |
| 12 | 7cb58fec503e9ed03730 | lewm-b512 | 0 | 2000 | conventional_vector | 2.26055 | 0.0506437 | 0.129188 | below range | 7.74835 | — | — | False | Highest frozen estimate among unevaluated held-out scored exports |
| 13 | 3113e9aacd40d587516a | lewm_a | 0 | 10000 | conventional_vector | 2.1543 | 0.621585 | 0.004595 | below range | 13.5521 | — | — | False | Highest frozen estimate among unevaluated held-out scored exports |
| 14 | 5ffe4bf02772a66f25e5 | lewm_long | 0 | 40000 | conventional_vector | 2.07905 | 0.0444078 | 0.0890653 | below range | 7.74835 | — | — | False | Highest frozen estimate among unevaluated held-out scored exports |
| 15 | e9739a807ecd63e61433 | T3 | 0 | 4096 | structured_vector | 1.75906 | 0.999333 | 0.04286 | below range | 6.05825 | — | — | False | Highest frozen estimate among unevaluated held-out scored exports |

## Diversity-aware checked shortlist

| shortlist_rank | checkpoint_id | model | seed | updates | architecture_family | estimated_official_score | speed_based_score | split_score_gap | extrapolation | onnx_mib | cpu_estimated_full_suite_seconds | checker_eligible | shares_encoder_with_official | reason |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1caa39ead26f30d54fbf | F1 | 0 | 24576 | conventional_vector | 1.11811 | 1.23458 | 0.0665234 | in range | 5.76254 | 11.9618 | True | False | Best in-range speed readout among competitive checkpoints |
| 2 | 95ca8aa6fde2eff74a64 | G1 | 0 | 16384 | conventional_vector | 1.132 | 1.02069 | 0.0614603 | in range | 6.04208 | 12.0471 | True | False | High in-range frozen estimate and a distinct training run |
| 3 | 31b4295688c7ab40b6cd | X7 | 0 | 16384 | structured_vector | 1.11896 | 1.09335 | 0.0964553 | in range | 6.09554 | 23.2727 | True | False | High in-range frozen estimate and a distinct training run |
| 4 | 909e3cb57e4613c3bb30 | X3 | 0 | 4096 | persistent_spatial_cnn | 1.02033 | 0.85391 | 0.0341885 | in range | 5.54658 | 20.3199 | True | False | High in-range frozen estimate and a distinct training run |
| 5 | 32e2ef1ef715cdc16126 | nce8_s1 | 1 | 24576 | conventional_vector | 1.13052 | 1.04299 | 0.041991 | in range | 5.70205 | 10.7276 | True | False | High in-range frozen estimate and a distinct training run |
| 6 | 7a91dd1a9fc90fc9fcd3 | L2 | 0 | 16384 | structured_vector | 1.11707 | 1.07621 | 0.0523495 | in range | 6.05771 | 21.7452 | True | False | High in-range frozen estimate and a distinct training run |
| 7 | 549ffd499aab43f10af9 | Z1 | 0 | 4096 | persistent_spatial_cnn | 0.969017 | 0.883283 | 0.0168787 | in range | 6.90014 | 18.2758 | True | False | High in-range frozen estimate and a distinct training run |
| 8 | e3ad810128d6a62fe06d | F5 | 0 | 16384 | conventional_vector | 1.12951 | 1.07698 | 0.0596464 | in range | 6.04208 | 11.4783 | True | False | High in-range frozen estimate and a distinct training run |
| 9 | 60d3414aa9999d26020b | Y3 | 0 | 16384 | structured_vector | 1.10796 | 1.07728 | 0.0292467 | in range | 6.05825 | 21.4009 | True | False | High in-range frozen estimate and a distinct training run |
| 10 | 06c3718858492117304d | Y7 | 0 | 4096 | persistent_spatial_cnn | 0.967841 | 0.904155 | 0.0102753 | in range | 5.54658 | 17.8888 | True | False | High in-range frozen estimate and a distinct training run |
| 11 | 50711c021f5143e8354a | G6 | 0 | 16384 | conventional_vector | 1.12635 | 1.07031 | 0.0593843 | in range | 5.7305 | 11.3017 | True | False | High in-range frozen estimate and a distinct training run |
| 12 | 7682aeac3925e9db6237 | S1 | 0 | 16384 | structured_vector | 1.102 | 1.02704 | 0.0410157 | in range | 5.59197 | 20.8721 | True | False | High in-range frozen estimate and a distinct training run |
| 13 | 74ed19406c191016b576 | X1 | 0 | 8192 | persistent_spatial_cnn | 0.910778 | 0.892309 | 0.0307597 | in range | 5.54658 | 18.5568 | True | False | High in-range frozen estimate and a distinct training run |
| 14 | 1ffcb5fde10fe3754311 | F2_continuation | 0 | 28000 | conventional_vector | 1.12497 | 1.04859 | 0.040599 | in range | 5.70162 | 10.9821 | True | False | High in-range frozen estimate and a distinct training run |
| 15 | dbfed3e217ea39e563f5 | X8 | 0 | 22528 | structured_vector | 1.10148 | 1.09533 | 0.0481645 | in range | 6.05825 | 21.5099 | True | False | High in-range frozen estimate and a distinct training run |

## Checked artifact identities

| shortlist_rank | checkpoint_id | model | seed | updates | architecture_family | onnx_path | onnx_sha256 | native_export_status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1caa39ead26f30d54fbf | F1 | 0 | 24576 | conventional_vector | /cs/local/nbu/people/ashah264/stable-challenge-world-models/corpus/experiments/campaign-stage6-final/training/F1/cnn-mlp-ref_nce8x/seed0/step_24576/model.onnx | 325526476645d53fc27ae9ee0bf01375c6a3a2206d2791b93444e5fc1ec7ebcc | matched native and CPU ONNX on the same 64 real windows |
| 2 | 95ca8aa6fde2eff74a64 | G1 | 0 | 16384 | conventional_vector | /cs/local/nbu/people/ashah264/stable-challenge-world-models/corpus/experiments/campaign-stage7/training/G1/cnn-mlp-ref_nce8x/seed0/step_16384/model.onnx | 952090ff58f4af9adffa06006543caf20797d0f5e6a697859a5b4fa1e10ad004 | matched native and CPU ONNX on the same 64 real windows |
| 3 | 31b4295688c7ab40b6cd | X7 | 0 | 16384 | structured_vector | /cs/local/nbu/people/ashah264/stable-challenge-world-models/corpus/experiments/breakthrough_campaign/training/X7/cnn-mlp-ref_nce8x/seed0/step_16384/model.onnx | 14b6aec1bae3b168dbdc7e81f1d4bd6e99d513bd337e75366c699c053a79ebbc | matched native and CPU ONNX on the same 64 real windows |
| 4 | 909e3cb57e4613c3bb30 | X3 | 0 | 4096 | persistent_spatial_cnn | /cs/local/nbu/people/ashah264/stable-challenge-world-models/corpus/experiments/breakthrough_campaign/training/X3/cnn-mlp-ref_nce8x/seed0/step_04096/model.onnx | 41c5aca5c70dfde2d75d43625afb9865871b305cceda6007719beee5a137d542 | matched native and CPU ONNX on the same 64 real windows |
| 5 | 32e2ef1ef715cdc16126 | nce8_s1 | 1 | 24576 | conventional_vector | /cs/local/nbu/people/ashah264/stable-challenge-world-models/corpus/experiments/campaign-stage6/training/nce8_s1/cnn-mlp-ref_nce8x/seed1/step_24576/model.onnx | 8c6148d9a63b07ed90f1736bab0734329c3eaf370a05b86fcc0595595d25f4c5 | matched native and CPU ONNX on the same 64 real windows |
| 6 | 7a91dd1a9fc90fc9fcd3 | L2 | 0 | 16384 | structured_vector | /cs/local/nbu/people/ashah264/stable-challenge-world-models/corpus/experiments/breakthrough_campaign/training/L2/cnn-mlp-ref_nce8x/seed0/step_16384/model.onnx | 25341284a894d9f65db7108ca530f465234a38d270c1b0f3505b1e77d289a7ed | matched native and CPU ONNX on the same 64 real windows |
| 7 | 549ffd499aab43f10af9 | Z1 | 0 | 4096 | persistent_spatial_cnn | /cs/local/nbu/people/ashah264/stable-challenge-world-models/corpus/experiments/round_z/training/Z1/cnn-mlp-ref_nce8x/seed0/step_04096/model.onnx | 1dbe79e26ccf404fae83e00211f7fba22f18dd4218f0e47baf0a9a4655c542d6 | matched native and CPU ONNX on the same 64 real windows |
| 8 | e3ad810128d6a62fe06d | F5 | 0 | 16384 | conventional_vector | /cs/local/nbu/people/ashah264/stable-challenge-world-models/corpus/experiments/campaign-stage6-final/training/F5/cnn-mlp-ref_nce8x/seed0/step_16384/model.onnx | f9475c7e3d6270df607ba32bdae60641ec8e3ca65655f0987c176a90b8999665 | matched native and CPU ONNX on the same 64 real windows |
| 9 | 60d3414aa9999d26020b | Y3 | 0 | 16384 | structured_vector | /cs/local/nbu/people/ashah264/stable-challenge-world-models/corpus/experiments/round_y/training/Y3/cnn-mlp-ref_nce8x/seed0/step_16384/model.onnx | 8f05c891ce6b3eb4327795f12f58ac3cc8fca9efb4d1f53585ed6073edfb9164 | matched native and CPU ONNX on the same 64 real windows |
| 10 | 06c3718858492117304d | Y7 | 0 | 4096 | persistent_spatial_cnn | /cs/local/nbu/people/ashah264/stable-challenge-world-models/corpus/experiments/round_y/training/Y7/cnn-mlp-ref_nce8x/seed0/step_04096/model.onnx | ec4be2953dc69ff33be31bb4f5f51af91d375ca3cfe5c31e07956b7716646c46 | matched native and CPU ONNX on the same 64 real windows |
| 11 | 50711c021f5143e8354a | G6 | 0 | 16384 | conventional_vector | /cs/local/nbu/people/ashah264/stable-challenge-world-models/corpus/experiments/campaign-stage7/training/G6/cnn-mlp-ref_nce8x/seed0/step_16384/model.onnx | c10123d6c0d8a9d2c3fac397589705e4ebd96933b60fc0eb910abdbab16f98cd | matched native and CPU ONNX on the same 64 real windows |
| 12 | 7682aeac3925e9db6237 | S1 | 0 | 16384 | structured_vector | /cs/local/nbu/people/ashah264/stable-challenge-world-models/corpus/experiments/hybrid_structured/training/S1/cnn-mlp-ref_nce8x/seed0/step_16384/model.onnx | d9f78779e51400a2f82008b624dd5849a211fb93311324fbb7f89f0ffb5abc32 | matched native and CPU ONNX on the same 64 real windows |
| 13 | 74ed19406c191016b576 | X1 | 0 | 8192 | persistent_spatial_cnn | /cs/local/nbu/people/ashah264/stable-challenge-world-models/corpus/experiments/breakthrough_campaign/training/X1/cnn-mlp-ref_nce8x/seed0/step_08192/model.onnx | 282d61d3d5d2f76168dae604b80698cdb932c2e41fc6a64137ecf3cf3329327f | matched native and CPU ONNX on the same 64 real windows |
| 14 | 1ffcb5fde10fe3754311 | F2_continuation | 0 | 28000 | conventional_vector | /cs/local/nbu/people/ashah264/stable-challenge-world-models/corpus/experiments/campaign-f2-continuation/training/F2_continuation/cnn-mlp-ref_nce8x/seed0/step_28000/model.onnx | fb01d9f3d2e6da49c42ccaed3107daf1ab9338b84f77b8cbbd6799ae9c7551aa | matched native and CPU ONNX on the same 64 real windows |
| 15 | dbfed3e217ea39e563f5 | X8 | 0 | 22528 | structured_vector | /cs/local/nbu/people/ashah264/stable-challenge-world-models/corpus/experiments/checkpoint_reevaluation/exports/dbfed3e217ea39e563f5/model.onnx | e2a4cbd2f99a53d1498ade394673ade71ddc15d015dba92d213928370894c5ef | matched native and CPU ONNX on the same 64 real windows |

## Evaluation failures

| path | checkpoint_id | model | updates | stage | error |
| --- | --- | --- | --- | --- | --- |

## Temporal and static variance audit

| checkpoint_id | model | updates | split | encoded_temporal_variance_ratio | episode_window_mean_variance_fraction | environment_mean_variance_fraction | effective_rank | leading_pc_variance_fraction | collapsed_feature_fraction | feature_variance | retrieval |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fd9d36c5cae5c1eaf239 | lewm_batch256_probe | 40 | screen | 4.25605e-05 | 0.999957 | 0.999939 | 1.0008 | 0.999941 | 0.0104167 | 0.270411 | 0.00269461 |
| fd9d36c5cae5c1eaf239 | lewm_batch256_probe | 40 | confirm | 4.38749e-05 | 0.999956 | 0.999939 | 1.0008 | 0.999941 | 0.0104167 | 0.270747 | 0.00301205 |
| a4d7f739ccb0ee9245e4 | lewm_batch128_probe | 40 | screen | 4.79239e-05 | 0.999952 | 0.99993 | 1.0009 | 0.999933 | 0 | 0.261673 | 0.00239521 |
| a4d7f739ccb0ee9245e4 | lewm_batch128_probe | 40 | confirm | 5.00254e-05 | 0.99995 | 0.99993 | 1.00091 | 0.999933 | 0 | 0.262008 | 0.00301205 |
| 6b901b1dc331d529ec76 | lewm_2080_batch512_probe | 40 | screen | 8.35599e-05 | 0.999916 | 0.999885 | 1.00146 | 0.999888 | 0 | 0.242998 | 0.00299401 |
| 6b901b1dc331d529ec76 | lewm_2080_batch512_probe | 40 | confirm | 8.54861e-05 | 0.999915 | 0.999885 | 1.00146 | 0.999888 | 0 | 0.243251 | 0.00331325 |
| c660f71b944dcc2ce7b9 | X2 | 16384 | screen | 0.000235693 | 0.999764 | 0.999686 | 1.00311 | 0.999721 | 0 | 14.0882 | 0.0266467 |
| c660f71b944dcc2ce7b9 | X2 | 16384 | confirm | 0.000209696 | 0.99979 | 0.999705 | 1.00281 | 0.999751 | 0 | 14.0694 | 0.0237952 |
| f9dbea64146cdbcfc892 | X2 | 22528 | screen | 0.000547194 | 0.999453 | 0.999307 | 1.00695 | 0.999315 | 0 | 26.3717 | 0.045509 |
| f9dbea64146cdbcfc892 | X2 | 22528 | confirm | 0.00054811 | 0.999452 | 0.999321 | 1.00678 | 0.999331 | 0 | 26.3729 | 0.0463855 |
| 3f96084775cfb0a92eea | X2 | 24576 | screen | 0.000551754 | 0.999448 | 0.999294 | 1.00709 | 0.999301 | 0 | 27.0644 | 0.0461078 |
| 3f96084775cfb0a92eea | X2 | 24576 | confirm | 0.000553643 | 0.999446 | 0.999308 | 1.00693 | 0.999317 | 0 | 27.0675 | 0.0472892 |
| abd07d695fed5f95a668 | X2 | 8192 | screen | 0.00332145 | 0.996679 | 0.989494 | 1.0871 | 0.989782 | 0.0546875 | 0.0722987 | 0.00778443 |
| abd07d695fed5f95a668 | X2 | 8192 | confirm | 0.00360622 | 0.996394 | 0.989335 | 1.08751 | 0.989641 | 0.0585938 | 0.07211 | 0.0114458 |
| 0a596c459b41887c0c35 | lewm_c3 | 10000 | screen | 0.216954 | 0.783046 | 0.419379 | 3.40991 | 0.422681 | 0 | 0.575844 | 0.0107784 |
| 0a596c459b41887c0c35 | lewm_c3 | 10000 | confirm | 0.21291 | 0.78709 | 0.429609 | 3.4506 | 0.43575 | 0 | 0.56538 | 0.0120482 |
| 52c40f3e4993e9654e38 | lewm-b128 | 8000 | screen | 0.218497 | 0.781503 | 0.00790451 | 9.04641 | 0.170108 | 0 | 1.22003 | 0.231138 |
| 52c40f3e4993e9654e38 | lewm-b128 | 8000 | confirm | 0.251968 | 0.748032 | 0.00277286 | 9.07482 | 0.183858 | 0 | 1.22361 | 0.221988 |
| 63b46738a56a357cfc65 | lewm-b256 | 4000 | screen | 0.220135 | 0.779865 | 0.00816462 | 9.14089 | 0.189691 | 0 | 1.21368 | 0.177545 |
| 63b46738a56a357cfc65 | lewm-b256 | 4000 | confirm | 0.25103 | 0.74897 | 0.00108636 | 9.25947 | 0.18045 | 0 | 1.21904 | 0.162349 |
| 5798a02dd52bb3292f11 | lewm_b | 10000 | screen | 0.33684 | 0.66316 | 0.00603978 | 24.101 | 0.0873598 | 0 | 1.01018 | 0.299102 |
| 5798a02dd52bb3292f11 | lewm_b | 10000 | confirm | 0.36039 | 0.63961 | 0.0047076 | 24.8341 | 0.0815016 | 0 | 0.999071 | 0.297892 |
| 7cb58fec503e9ed03730 | lewm-b512 | 2000 | screen | 0.350329 | 0.649671 | 0.00437852 | 10.5595 | 0.193006 | 0 | 1.14621 | 0.0476048 |
| 7cb58fec503e9ed03730 | lewm-b512 | 2000 | confirm | 0.387373 | 0.612627 | 0.00104467 | 10.7483 | 0.175397 | 0 | 1.15515 | 0.0361446 |
| 3113e9aacd40d587516a | lewm_a | 10000 | screen | 0.398658 | 0.601342 | 0.0196619 | 9.33111 | 0.23375 | 0 | 1.19134 | 0.0452096 |
| 3113e9aacd40d587516a | lewm_a | 10000 | confirm | 0.399976 | 0.600024 | 0.0281745 | 9.59742 | 0.218218 | 0 | 1.15098 | 0.0430723 |
| 5ffe4bf02772a66f25e5 | lewm_long | 40000 | screen | 0.408126 | 0.591874 | 0.00410107 | 31.9251 | 0.06073 | 0 | 1.01796 | 0.354192 |
| 5ffe4bf02772a66f25e5 | lewm_long | 40000 | confirm | 0.433666 | 0.566334 | 0.0034305 | 32.8922 | 0.0578144 | 0 | 1.01401 | 0.35753 |
| e9739a807ecd63e61433 | T3 | 4096 | screen | 0.506505 | 0.493495 | 0.0227042 | 45.4858 | 0.0439187 | 0 | 0.590667 | 0.757186 |
| e9739a807ecd63e61433 | T3 | 4096 | confirm | 0.518795 | 0.481205 | 0.0228589 | 46.0189 | 0.0478975 | 0 | 0.582038 | 0.757229 |
| e3a6ec3987efa8675b32 | F2 | 24576 | screen | 0.686503 | 0.313497 | 0.0106189 | 92.5721 | 0.0229762 | 0 | 0.888771 | 0.836826 |
| e3a6ec3987efa8675b32 | F2 | 24576 | confirm | 0.697794 | 0.302206 | 0.0100313 | 92.6528 | 0.0261718 | 0 | 0.901033 | 0.829217 |
| 95ca8aa6fde2eff74a64 | G1 | 16384 | screen | 0.683644 | 0.316356 | 0.0113558 | 90.7298 | 0.0236401 | 0 | 0.859374 | 0.834132 |
| 95ca8aa6fde2eff74a64 | G1 | 16384 | confirm | 0.701267 | 0.298733 | 0.0107194 | 90.6173 | 0.0268418 | 0 | 0.876589 | 0.821988 |
| 32e2ef1ef715cdc16126 | nce8_s1 | 24576 | screen | 0.68686 | 0.31314 | 0.0107101 | 92.4418 | 0.0223278 | 0 | 0.886079 | 0.837126 |
| 32e2ef1ef715cdc16126 | nce8_s1 | 24576 | confirm | 0.698901 | 0.301099 | 0.0102517 | 91.8376 | 0.0252535 | 0 | 0.901726 | 0.837048 |
| e3ad810128d6a62fe06d | F5 | 16384 | screen | 0.68462 | 0.31538 | 0.0122433 | 89.092 | 0.0236506 | 0 | 0.847547 | 0.829042 |
| e3ad810128d6a62fe06d | F5 | 16384 | confirm | 0.701723 | 0.298277 | 0.0117994 | 88.7415 | 0.027875 | 0 | 0.859654 | 0.823494 |
| f736324c33b472af7466 | H1 | 16384 | screen | 0.685746 | 0.314254 | 0.0106819 | 90.3875 | 0.0247487 | 0 | 0.857377 | 0.826946 |
| f736324c33b472af7466 | H1 | 16384 | confirm | 0.701751 | 0.298249 | 0.0103258 | 90.1589 | 0.027678 | 0 | 0.867112 | 0.821084 |
| 6338a10580b32e204459 | X8 | 24576 | screen | 0.694857 | 0.305143 | 0.0153875 | 81.7716 | 0.0262256 | 0 | 0.740267 | 0.852395 |
| 6338a10580b32e204459 | X8 | 24576 | confirm | 0.708674 | 0.291326 | 0.0150625 | 81.6056 | 0.0285613 | 0 | 0.748492 | 0.849699 |
| de18cdc2d50d9747712f | F5 | 24576 | screen | 0.693834 | 0.306166 | 0.0112126 | 91.7174 | 0.0223555 | 0 | 0.879435 | 0.841916 |
| de18cdc2d50d9747712f | F5 | 24576 | confirm | 0.710321 | 0.289679 | 0.0109797 | 91.3608 | 0.0262334 | 0 | 0.891648 | 0.834036 |
| 1caa39ead26f30d54fbf | F1 | 24576 | screen | 0.686901 | 0.313099 | 0.00990997 | 93.4698 | 0.0244916 | 0 | 0.894104 | 0.815269 |
| 1caa39ead26f30d54fbf | F1 | 24576 | confirm | 0.705976 | 0.294024 | 0.00991953 | 93.1153 | 0.0261285 | 0 | 0.912593 | 0.807831 |
| 31b4295688c7ab40b6cd | X7 | 16384 | screen | 0.682366 | 0.317634 | 0.0168087 | 82.6645 | 0.0265575 | 0 | 0.718512 | 0.821257 |
| 31b4295688c7ab40b6cd | X7 | 16384 | confirm | 0.710024 | 0.289976 | 0.016196 | 82.5633 | 0.0299696 | 0 | 0.735119 | 0.823193 |
| 909e3cb57e4613c3bb30 | X3 | 4096 | screen | 0.719574 | 0.280426 | 0.0124367 | 97.3863 | 0.0231323 | 0 | 0.871322 | 0.772156 |
| 909e3cb57e4613c3bb30 | X3 | 4096 | confirm | 0.729378 | 0.270622 | 0.011396 | 96.3628 | 0.0271599 | 0 | 0.872929 | 0.796988 |
| 7a91dd1a9fc90fc9fcd3 | L2 | 16384 | screen | 0.689231 | 0.310769 | 0.0126517 | 94.3155 | 0.0254335 | 0 | 0.738999 | 0.823653 |
| 7a91dd1a9fc90fc9fcd3 | L2 | 16384 | confirm | 0.704242 | 0.295758 | 0.0122131 | 93.89 | 0.0276062 | 0 | 0.738704 | 0.805422 |
| 549ffd499aab43f10af9 | Z1 | 4096 | screen | 0.736771 | 0.263229 | 0.010587 | 102.853 | 0.0229152 | 0 | 0.887734 | 0.781437 |
| 549ffd499aab43f10af9 | Z1 | 4096 | confirm | 0.741611 | 0.258389 | 0.0102976 | 101.499 | 0.0256694 | 0 | 0.894604 | 0.795181 |
| 60d3414aa9999d26020b | Y3 | 16384 | screen | 0.695156 | 0.304844 | 0.0116175 | 81.2793 | 0.0266882 | 0 | 0.721292 | 0.848204 |
| 60d3414aa9999d26020b | Y3 | 16384 | confirm | 0.703542 | 0.296458 | 0.0115565 | 80.5498 | 0.0294194 | 0 | 0.725083 | 0.849096 |
| 06c3718858492117304d | Y7 | 4096 | screen | 0.738055 | 0.261945 | 0.00931641 | 104.982 | 0.0234028 | 0 | 0.871636 | 0.776048 |
| 06c3718858492117304d | Y7 | 4096 | confirm | 0.741001 | 0.258999 | 0.00945506 | 103.915 | 0.0254833 | 0 | 0.870942 | 0.793976 |
| 50711c021f5143e8354a | G6 | 16384 | screen | 0.685562 | 0.314438 | 0.0105754 | 90.51 | 0.0248244 | 0 | 0.844341 | 0.829042 |
| 50711c021f5143e8354a | G6 | 16384 | confirm | 0.70259 | 0.29741 | 0.0100811 | 90.3981 | 0.0273565 | 0 | 0.859019 | 0.828012 |
| 7682aeac3925e9db6237 | S1 | 16384 | screen | 0.695179 | 0.304821 | 0.0148644 | 88.0291 | 0.0241207 | 0 | 0.737833 | 0.83503 |
| 7682aeac3925e9db6237 | S1 | 16384 | confirm | 0.70694 | 0.29306 | 0.0145885 | 88.0113 | 0.0261871 | 0 | 0.748453 | 0.822892 |
| 74ed19406c191016b576 | X1 | 8192 | screen | 0.751481 | 0.248519 | 0.00939888 | 110.956 | 0.0222225 | 0 | 0.915717 | 0.773653 |
| 74ed19406c191016b576 | X1 | 8192 | confirm | 0.760301 | 0.239699 | 0.00890879 | 111.027 | 0.0260227 | 0 | 0.902174 | 0.79247 |
| 1ffcb5fde10fe3754311 | F2_continuation | 28000 | screen | 0.688651 | 0.311349 | 0.0103662 | 93.7671 | 0.0227179 | 0 | 0.893558 | 0.82994 |
| 1ffcb5fde10fe3754311 | F2_continuation | 28000 | confirm | 0.700293 | 0.299707 | 0.00981388 | 93.8305 | 0.0257708 | 0 | 0.906016 | 0.833133 |
| dbfed3e217ea39e563f5 | X8 | 22528 | screen | 0.694302 | 0.305698 | 0.0155613 | 81.7695 | 0.0263613 | 0 | 0.734258 | 0.851497 |
| dbfed3e217ea39e563f5 | X8 | 22528 | confirm | 0.708113 | 0.291887 | 0.0152462 | 81.5843 | 0.0286194 | 0 | 0.742666 | 0.849398 |

## Displacement error outliers

| checkpoint_id | model | updates | split | mean_per_horizon_rmse | p50_error | p95_error | p99_error | maximum_error | max_error_horizon | max_error_episode | fraction_errors_above_20px | all_decodes_finite |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 6b901b1dc331d529ec76 | lewm_2080_batch512_probe | 40 | screen | 69249 | 48338.8 | 129506 | 130186 | 131048 | 20 | 3182 | 1 | True |
| 6b901b1dc331d529ec76 | lewm_2080_batch512_probe | 40 | confirm | 69432.2 | 48418.2 | 129464 | 130288 | 131071 | 20 | 3228 | 1 | True |
| a4d7f739ccb0ee9245e4 | lewm_batch128_probe | 40 | screen | 67669.8 | 60404.6 | 137021 | 141417 | 146075 | 25 | 3268 | 1 | True |
| a4d7f739ccb0ee9245e4 | lewm_batch128_probe | 40 | confirm | 67629.1 | 60482.7 | 137251 | 141850 | 145594 | 25 | 3211 | 1 | True |
| fd9d36c5cae5c1eaf239 | lewm_batch256_probe | 40 | screen | 50206.1 | 30294.7 | 100772 | 103193 | 105046 | 15 | 3189 | 1 | True |
| fd9d36c5cae5c1eaf239 | lewm_batch256_probe | 40 | confirm | 50246.6 | 30048.6 | 100620 | 102915 | 106706 | 15 | 3256 | 1 | True |
| 52c40f3e4993e9654e38 | lewm-b128 | 8000 | screen | 4293.39 | 2971.93 | 7837.36 | 9254.76 | 14204.4 | 25 | 3122 | 0.556886 | True |
| 52c40f3e4993e9654e38 | lewm-b128 | 8000 | confirm | 4275.75 | 2850.05 | 7826.31 | 9216.77 | 12701.3 | 25 | 3118 | 0.55512 | True |
| 63b46738a56a357cfc65 | lewm-b256 | 4000 | screen | 8740.2 | 5621.8 | 17532.7 | 20776.4 | 26653.7 | 25 | 3045 | 0.556886 | True |
| 63b46738a56a357cfc65 | lewm-b256 | 4000 | confirm | 8717.61 | 5579.98 | 17355.3 | 20721.8 | 28921.9 | 25 | 3278 | 0.55512 | True |
| 7cb58fec503e9ed03730 | lewm-b512 | 2000 | screen | 2555.11 | 1118.46 | 5491.71 | 7122.75 | 11615.4 | 5 | 3126 | 0.62006 | True |
| 7cb58fec503e9ed03730 | lewm-b512 | 2000 | confirm | 2679.81 | 1133.36 | 5595.03 | 7632.22 | 18159.5 | 25 | 3141 | 0.639458 | True |
| abd07d695fed5f95a668 | X2 | 8192 | screen | 3051.99 | 2098.06 | 4921.5 | 11250.5 | 44059.7 | 25 | 3245 | 1 | True |
| abd07d695fed5f95a668 | X2 | 8192 | confirm | 2701.21 | 2041.19 | 4798.74 | 8519.59 | 16350.4 | 25 | 3236 | 1 | True |
| c660f71b944dcc2ce7b9 | X2 | 16384 | screen | 296.849 | 223.312 | 603.749 | 827.327 | 1928.47 | 25 | 3245 | 0.991617 | True |
| c660f71b944dcc2ce7b9 | X2 | 16384 | confirm | 295.907 | 221.416 | 609.69 | 832.281 | 1163.82 | 25 | 3227 | 0.992771 | True |
| 3f96084775cfb0a92eea | X2 | 24576 | screen | 157.727 | 71.0856 | 366.874 | 582.821 | 974.074 | 25 | 3214 | 0.908084 | True |
| 3f96084775cfb0a92eea | X2 | 24576 | confirm | 150.887 | 70.2049 | 337.668 | 515.448 | 866.983 | 25 | 3178 | 0.910843 | True |
| c9317b4a590f205978c7 | E3 | 4096 | screen | 59.1279 | 38.0568 | 118.342 | 169.76 | 318.833 | 25 | 3072 | 0.766168 | True |
| c9317b4a590f205978c7 | E3 | 4096 | confirm | 63.5298 | 36.6384 | 131.404 | 201.781 | 341.086 | 5 | 3044 | 0.751506 | True |
| 53368b32e49d65c88c7a | E4 | 4096 | screen | 114.473 | 23.6183 | 255.268 | 366.799 | 875.495 | 20 | 3189 | 0.544611 | True |
| 53368b32e49d65c88c7a | E4 | 4096 | confirm | 110.067 | 23.6721 | 250.967 | 350.586 | 575.266 | 25 | 3280 | 0.543976 | True |
| 3113e9aacd40d587516a | lewm_a | 10000 | screen | 5717.67 | 9.62838 | 12322.2 | 16913.6 | 31902.3 | 10 | 3147 | 0.447305 | True |
| 3113e9aacd40d587516a | lewm_a | 10000 | confirm | 5526.23 | 9.97445 | 12298.4 | 16564.8 | 26414.7 | 10 | 3124 | 0.453916 | True |
| 0a596c459b41887c0c35 | lewm_c3 | 10000 | screen | 2173.17 | 43.1319 | 5477 | 6217.91 | 6658.35 | 10 | 3150 | 0.666766 | True |
| 0a596c459b41887c0c35 | lewm_c3 | 10000 | confirm | 2085.69 | 39.9583 | 5473.94 | 6246.32 | 6634.1 | 10 | 3134 | 0.662048 | True |
| 9370a2db854d61d3b949 | Y1 | 4096 | screen | 350.38 | 132.987 | 767.195 | 1006.22 | 1522.29 | 20 | 3244 | 0.555988 | True |
| 9370a2db854d61d3b949 | Y1 | 4096 | confirm | 352.152 | 128.44 | 775.25 | 1042.02 | 1662.3 | 25 | 3046 | 0.552711 | True |
| ee13f5792d6213283807 | Y1 | 8192 | screen | 128.006 | 47.169 | 282.57 | 380.299 | 577.049 | 25 | 3254 | 0.54521 | True |
| ee13f5792d6213283807 | Y1 | 8192 | confirm | 126.362 | 43.5878 | 275.753 | 370.906 | 483.546 | 15 | 3080 | 0.541867 | True |
| 3482c9d0f65fb8c74c54 | Y1 | 16384 | screen | 87.3145 | 29.7408 | 192.144 | 254.079 | 361.473 | 25 | 3045 | 0.534431 | True |
| 3482c9d0f65fb8c74c54 | Y1 | 16384 | confirm | 89.792 | 28.7686 | 201.067 | 261.146 | 351.747 | 20 | 3272 | 0.53012 | True |
| d211c29c4bcb20c0a368 | Y1 | 24576 | screen | 85.5658 | 31.4001 | 189.342 | 256.084 | 388.552 | 20 | 3068 | 0.536228 | True |
| d211c29c4bcb20c0a368 | Y1 | 24576 | confirm | 85.3672 | 32.7681 | 184.384 | 247.991 | 342.261 | 15 | 3034 | 0.531024 | True |
| 0cd50554bcacbd293881 | Y1 | 32768 | screen | 79.4134 | 38.6029 | 169.175 | 209.106 | 309.054 | 25 | 3210 | 0.544012 | True |
| 0cd50554bcacbd293881 | Y1 | 32768 | confirm | 77.9572 | 36.0391 | 166.147 | 218.153 | 301.809 | 25 | 3019 | 0.537651 | True |
| 6e99f3573d6b0d674d48 | Y1 | 45056 | screen | 203.517 | 56.2039 | 469.927 | 604.106 | 737.877 | 25 | 3028 | 0.552096 | True |
| 6e99f3573d6b0d674d48 | Y1 | 45056 | confirm | 208.519 | 61.8306 | 481.013 | 622.906 | 858.836 | 25 | 3032 | 0.54759 | True |
| f9dbea64146cdbcfc892 | X2 | 22528 | screen | 157.627 | 82.4147 | 348.528 | 555.558 | 914.529 | 25 | 3214 | 0.92994 | True |
| f9dbea64146cdbcfc892 | X2 | 22528 | confirm | 151.777 | 85.0943 | 340.22 | 506.502 | 843.95 | 25 | 3178 | 0.937349 | True |
| e7cbb23605cf2fe372c5 | archive_031d79654cc2 | 60 | screen | 25783.6 | 26357.4 | 37447.8 | 39472.6 | 44958.5 | 20 | 3320 | 1 | True |
| e7cbb23605cf2fe372c5 | archive_031d79654cc2 | 60 | confirm | 25675.5 | 26286.6 | 37514.1 | 39635 | 44016.8 | 20 | 3280 | 1 | True |
| c2bd35698da902ba66a5 | archive_21c2df57e787 | 40 | screen | 53.6918 | 35.7037 | 115.439 | 146.469 | 227.687 | 25 | 3295 | 0.724251 | True |
| c2bd35698da902ba66a5 | archive_21c2df57e787 | 40 | confirm | 51.9609 | 35.4495 | 112.461 | 140.257 | 178.334 | 25 | 3240 | 0.73012 | True |
| 3a50b06ff68e63d8364c | archive_3717ea90ed9e | 2 | screen | 157.119 | 87.4591 | 341.604 | 364.64 | 389.557 | 25 | 3049 | 0.967066 | True |
| 3a50b06ff68e63d8364c | archive_3717ea90ed9e | 2 | confirm | 156.932 | 87.6889 | 342.973 | 362.432 | 391.372 | 25 | 3121 | 0.972892 | True |
| 425b0ac1f3d9f248cdca | archive_4be4bb04b9aa | 2 | screen | 124567 | 91081.9 | 216895 | 218071 | 219834 | 5 | 3150 | 1 | True |
| 425b0ac1f3d9f248cdca | archive_4be4bb04b9aa | 2 | confirm | 124763 | 90943.2 | 216801 | 218062 | 219798 | 5 | 3167 | 1 | True |
| 213d04aa6609abd1db9d | archive_c8f56ef9e32b | 2 | screen | 53.419 | 47.3048 | 105.806 | 132.519 | 159.869 | 25 | 3115 | 0.82485 | True |
| 213d04aa6609abd1db9d | archive_c8f56ef9e32b | 2 | confirm | 53.613 | 48.326 | 104.497 | 128.644 | 151.333 | 25 | 3096 | 0.827108 | True |

## Teacher forcing unavailable

| checkpoint_id | model | seed | updates | architecture_family | screen_teacher_nmse | confirm_teacher_nmse | teacher_status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 6b901b1dc331d529ec76 | lewm_2080_batch512_probe | 0 | 40 | conventional_vector | — | — | No architecture-specific teacher-forced replay matching the exported recurrence: AssertionError: No recurrence through this exported state boundary |
| a4d7f739ccb0ee9245e4 | lewm_batch128_probe | 0 | 40 | conventional_vector | — | — | No architecture-specific teacher-forced replay matching the exported recurrence: AssertionError: No recurrence through this exported state boundary |
| fd9d36c5cae5c1eaf239 | lewm_batch256_probe | 0 | 40 | conventional_vector | — | — | No architecture-specific teacher-forced replay matching the exported recurrence: AssertionError: No recurrence through this exported state boundary |
| 52c40f3e4993e9654e38 | lewm-b128 | 0 | 8000 | conventional_vector | — | — | No architecture-specific teacher-forced replay matching the exported recurrence: AssertionError: No recurrence through this exported state boundary |
| 63b46738a56a357cfc65 | lewm-b256 | 0 | 4000 | conventional_vector | — | — | No architecture-specific teacher-forced replay matching the exported recurrence: AssertionError: No recurrence through this exported state boundary |
| 7cb58fec503e9ed03730 | lewm-b512 | 0 | 2000 | conventional_vector | — | — | No architecture-specific teacher-forced replay matching the exported recurrence: AssertionError: No recurrence through this exported state boundary |
| 6f6ea27da8f3b5c4a5db | P4 | 0 | 4096 | conventional_vector | — | — | No architecture-specific teacher-forced replay matching the exported recurrence: AssertionError: There are no five explicit exported transition boundaries: ValueError: No validated one-transition adapter |
| e05d128f85484cf69543 | P5 | 0 | 4096 | conventional_vector | — | — | No architecture-specific teacher-forced replay matching the exported recurrence: AssertionError: There are no five explicit exported transition boundaries: ValueError: No validated one-transition adapter |
| 3113e9aacd40d587516a | lewm_a | 0 | 10000 | conventional_vector | — | — | No architecture-specific teacher-forced replay matching the exported recurrence: AssertionError: No recurrence through this exported state boundary |
| 5798a02dd52bb3292f11 | lewm_b | 0 | 10000 | conventional_vector | — | — | No architecture-specific teacher-forced replay matching the exported recurrence: AssertionError: No recurrence through this exported state boundary |
| 0a596c459b41887c0c35 | lewm_c3 | 0 | 10000 | conventional_vector | — | — | No architecture-specific teacher-forced replay matching the exported recurrence: AssertionError: No recurrence through this exported state boundary |
| 5ffe4bf02772a66f25e5 | lewm_long | 0 | 40000 | conventional_vector | — | — | No architecture-specific teacher-forced replay matching the exported recurrence: AssertionError: No recurrence through this exported state boundary |
| e7cbb23605cf2fe372c5 | archive_031d79654cc2 | — | 60 | conventional_vector | — | — | No architecture-specific teacher-forced replay matching the exported recurrence: AssertionError: No recurrence through this exported state boundary |
| 425b0ac1f3d9f248cdca | archive_4be4bb04b9aa | — | 2 | conventional_vector | — | — | No architecture-specific teacher-forced replay matching the exported recurrence: AssertionError: No recurrence through this exported state boundary |

## Reproduction and full tables

[Reproduction commands](../README.md) · [Master metric dictionary](../../master_metrics/report/metric_dictionary.md)

- [checkpoint_inventory.csv](checkpoint_inventory.csv)
- [checkpoint_metrics.csv](checkpoint_metrics.csv)
- [checkpoint_score_predictions.csv](checkpoint_score_predictions.csv)
- [architecture_family_rankings.csv](architecture_family_rankings.csv)
- [best_checkpoint_per_run.csv](best_checkpoint_per_run.csv)
- [submission_candidates.csv](submission_candidates.csv)
- [evaluation_failures.csv](evaluation_failures.csv)
- [evaluation_manifest.json](evaluation_manifest.json)
- [checkpoint_inventory_initial.csv](checkpoint_inventory_initial.csv)
- [inventory_exclusions.csv](inventory_exclusions.csv)
- [inventory_failures.csv](inventory_failures.csv)
- [missing_archived_artifacts.csv](missing_archived_artifacts.csv)
- [representation_warnings.csv](representation_warnings.csv)
- [physical_error_warnings.csv](physical_error_warnings.csv)
- [teacher_forcing_availability.csv](teacher_forcing_availability.csv)
