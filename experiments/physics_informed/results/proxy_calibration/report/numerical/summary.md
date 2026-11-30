Use weakly anchored retrieval for numerical estimates of comparable checkpoints, with the recent mean as a fallback. Stop searching for a tighter mapping on these labels and retain F5's official result.

The weakly anchored formula is **-0.03438 + 1.37758 × retrieval Top-1** (as a fraction). Its leave-one-model-out RMSE was **0.02273**, compared with **0.02574** for the mean. It beat the mean in **7/7** recent-model omission analyses. The improvement is modest and still above the 0.020 target. With G1 excluded, its RMSE was 0.01105, compared with 0.01180 for the mean.

For G7, the estimate is **1.12047** with predictive SD **0.03561** and approximate 80% and 95% intervals of **[1.07739, 1.16218]** and **[1.04913, 1.19105]**. The mean fallback is **1.11941**. The local window expansion reduced median retrieval measurement SD from **1.15** to **0.66** percentage points.
