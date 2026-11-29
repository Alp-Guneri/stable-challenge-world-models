# Stage 1 · Evaluation and reference control

Stage 1 uses the established world-model holdout and creates fixed screening and confirmation episode lists. The shared [split generator](shared.py) uses seed 61427 to shuffle each environment independently and takes the first half, rounded up, for screening.

| Purpose | Episodes | Red | Green |
|---|---:|---:|---:|
| Reference and future predictor fitting | IDs 0–2998 | | |
| Probe fitting | IDs 0–2665 | | |
| Probe hyperparameter selection | IDs 2666–2998 | | |
| Screening | 167 | 74 | 93 |
| Confirmation | 166 | 74 | 92 |

The last two rows partition episode IDs 2999–3331. Four windows per episode use the same seed-0 windows as the previous proxy evaluation. This gives 668 screening windows and 664 confirmation windows. Use screening for model selection, then run the chosen model and the two anchors with the explicit `--split confirm` argument. Stage 1 runs screening only. Previous experiments evaluated the entire holdout, so confirmation is reserved for decisions in this campaign and historical results already include these episodes.

## Metrics

[The evaluator](evaluate_stage.py) reports 5, 10, 15, 20 and 25 environment steps separately, pooled and by environment. Wall-clear queries require 4 px red or 3 px green clearance on each segment from t−1 through the forecast endpoint. Scores need at least 20 windows from 10 distinct episodes. On screening, +5 clears this threshold in both environments. +10 clears it pooled. The output records counts for every row.

- **Retrieval.** Cosine top-1 reuses `proxy_eval.retrieval_hits` in the mixed pool and again with only same-environment candidates. A candidate can be the correct future or a window from another episode. Screening has 665 mixed, 293 red and 369 green eligible candidates per query. Confirmation has 661 mixed, 293 red and 365 green. The clear mask filters queries while keeping candidates fixed.
- **Normalized MSE.** The original denominator rolls target windows by one row in the relevant pool. The additional different-episode denominator rolls by four windows, one episode. Both columns are retained because the original negative can come from the same episode.
- **Motion R² and 50/50 blend.** Motion uses the historical centroid of frame difference and ridge with alpha 1, independently at each horizon, fit from one fixed sampled window per fitting episode. The blend remains the equally weighted combination of anchor-scaled mixed retrieval and motion R². The historical floor and 6k holdout reference are recalibrated on each evaluation subset. An unavailable or nonpositive anchor span leaves that blend blank. The aggregate uses the five horizon means. The unchanged historical proxy fit its probes by splitting the held-out pool internally. Stage 1 fits these readouts on development episodes, so the new numeric scores have their own calibration and should be compared within Stage 1.
- **Action ranking.** Each query ranks the recorded controls against seven different-episode sequences from the same environment, using fixed episode shifts and the original cosine ranking and tie policy. Top-1, MRR, and whether recorded order beats the fixed within-block reorder are reported. The historical action diagnostic keeps its original pools and +20/+25 reporting.
- **Physical errors.** Fit the same regularized linear and small nonlinear probe families as the existing state diagnostics, with position and instantaneous velocity targets. Use the same probe on encoded real future and predicted future embeddings. Report 2D position and displacement RMSE in pixels and instantaneous velocity RMSE in pixels per environment step. Displacement is computed from decoded future position minus decoded current position. Only the initial trailing triplet and future action prefixes enter the world model. Training targets and diagnostic labels may use intermediate or future observations.

The screening results replicate the retrieval/physical mismatch. At +5 steps in green, the frozen 24k reference obtains 87.1% within-environment top-1 and 3.145 px position RMSE. Per-frame LeWM obtains 14.5% top-1 and 3.134 px. This compares predictions on the same 372 green queries. A separate ranking uses the physical velocity errors, which were 0.740 and 1.453 px/step respectively.

## Reference run and checkpoints

The official ablation trainer runs `cnn-mlp-ref`, batch 128, seed 0, FP32, 32,768 steps, with the same training episode split, loss and separate AdamW/cosine optimizer settings as the formal control. The launcher uses the six CPUs and 48 GiB provided by the existing `gpu2003` allocation, with the formal run's six loader workers. The first launch failed before the optimizer initialized because the trainer required an absolute output path. The retry uses an absolute path and the trainer now resolves relative paths before passing them to stable-pretraining.

Outputs are under `corpus/experiments/campaign-stage1/reference/cnn-mlp-ref/seed0`. The five milestones each publish a full Lightning checkpoint by atomic rename. A separate CPU worker validates the two optimizer and scheduler states, exports ONNX, preserves the metrics for the completed steps, checks the challenge input/output contract, then evaluates and refreshes the screening table. The four-step smoke run on `gpu1902` verified early and final checkpoints, optimizer and scheduler contents, ONNX export and the official contract including action-prefix causality. The production training process started before the metric-snapshot callback was expanded, so its worker reads the milestone CSV from the flushed live log.

## Frozen development cache

The provisional cache uses the existing 24k-step seed-0 reference in `corpus/experiments/20261120-cnn-ablations/reference.onnx`. Its `verified.json` identifies the exact source by SHA-256. The three shards cover 195,710 embeddings over 2,999 episodes, including every valid time from t=10 onward and 120,735 legal 25-step rollout starts. They store float32 256-D latents, raw next actions, position and one-step velocity labels, episode IDs, steps and scene IDs. The previous action is stored as an explicitly labeled diagnostic target. The cache excludes all 333 reserved episodes. Rebuilding from a selected formal checkpoint replaces the provisional source for matched-budget comparisons.

Each shard compared 64 randomly sampled cached outputs with full ONNX inference and also checked that changing actions leaves z0 identical. Maximum absolute difference across shards was 6.2e−6. The first Blackwell pass missed the numeric tolerance due to reduced-precision convolution. Disabling TF32 for cache generation corrected it. [The cache reader](frozen_data.py) validates episode boundaries and builds z[t] plus action blocks as inputs, with dense t+1 through t+25 latents and physical state as targets. It starts no optimization.

| Work | Hardware | Observed cost |
|---|---|---|
| Reference training | 2080 Ti on gpu2003 | About 7 optimizer steps/s after warm-up at batch 128, 0.82 GiB peak PyTorch allocation and about 1.06 GiB total VRAM in the sampled interval |
| GPU utilization sample | 2080 Ti on gpu2003 | 25–30% over five one-second samples |
| Reference cache | 2080 Ti on gpu1901 and gpu1902 | About 2.5k latents/s per card, about 80 MiB peak allocation |
| Reference cache | 5060 Ti on braves | About 10.6k latents/s, about 104 MiB peak allocation |
| Standard screening | Six-CPU workers | About 44–80 sec per tested model after process startup, with three historical latent caches reused |

Allow roughly 75–85 minutes for the full matched reference run at the measured rate and about 1–2 minutes per screening model on CPU. Cached frozen-encoder ablations skip all image encoder passes during fitting. Full training cost for a replacement predictor depends on rollout length and loss. The stage deliberately stops before measuring that by training a Stage 2 model.

## Commands

Run from the repository root. Large results are under `corpus/experiments/campaign-stage1` and earlier results remain intact.

```bash
stage="$(pwd)/corpus/experiments/campaign-stage1"
mkdir -p "$stage"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
.venv/bin/python experiments/physics_informed/shared.py

# The production control launches inside its existing one-GPU allocation.
srun --jobid=245510 --exact -N1 -n1 -c6 --mem=48G --gres=gpu:geforce_gtx_2080_ti:1 \
  env -u LD_LIBRARY_PATH OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -u experiments/ablations/train.py \
  --encoder cnn --predictor mlp --loss ref --seeds 1 --steps 32768 --batch-size 128 \
  --workers 6 --precision 32-true --val-frac 0.1 --name reference --results-root "$stage" \
  --skip-eval --milestones 4096 8192 16384 24576 32768

# Run this on CPU in parallel with training after scoring the two anchors.
.venv/bin/python experiments/physics_informed/checkpoints.py

# Score new candidates in screening and refresh the combined table.
.venv/bin/python experiments/physics_informed/evaluate_stage.py floor
.venv/bin/python experiments/physics_informed/evaluate_stage.py reference_anchor
.venv/bin/python experiments/physics_informed/evaluate_stage.py candidate path/to/model.onnx
.venv/bin/python experiments/physics_informed/evaluate_stage.py blend

# Cache a selected reference export. Use the same export for all three ranges.
# Run each invocation on a separate GPU if available.
for bounds in '0 1000' '1000 2000' '2000 2999'; do
  .venv/bin/python experiments/physics_informed/cache_reference.py --episodes $bounds
done
.venv/bin/python experiments/physics_informed/frozen_data.py
```

Pass both `--checkpoint` and a fresh `--output` to the cache generator when switching to a matched-budget encoder. Pass `--split confirm` to anchor, candidate and blend evaluation only after selection. The pre-campaign historical scripts remain available as `proxy_eval.py` and `action_diagnostic.py`.
