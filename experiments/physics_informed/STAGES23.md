# Stages 2 and 3 · Predictor and encoder screening

All training and evaluation artifacts live under `corpus/experiments/campaign-stages23`. The split, anchors, motion readouts and retrieval implementation come from Stage 1. The 167 screening episodes are the only campaign scores used for selection. The 166 confirmation episodes remain reserved.

## Controlled model differences

| ID | Model |
|---|---|
| R24 | Existing trained 24k reference ONNX, used as a predictor benchmark with its own optimization history |
| P0 | Original residual MLP trained from scratch with the frozen R24 encoder |
| P1 | P0 with the existing temporal action encoder and action-conditioned latent scale and shift |
| P2 | Residual MLP with the current and previous action block and a previous-block presence bit. The first step gets zeros and a zero bit. |
| P3 | Shared residual MLP applied at every environment step, with two raw controls per call and residual scale 1/5. Training averages the same MSE and InfoNCE terms over 25 dense targets. ONNX exposes every fifth prediction. |
| P4 | Shared direct MLP conditioned on a horizon indicator and its masked action prefix, independently at all five horizons |
| P5 | Four-layer causal Transformer, width 128, four heads, feed-forward width 256. It predicts five outputs in parallel with strictly causal attention to action tokens. |
| E0 | Existing 256-D stacked reference CNN at each matching budget |
| E1/E2 | Shared three-channel reference CNN trunk with a 96-D per-frame output. The fusion MLP reads three embeddings, with signed differences appended for E2. |
| E3/E4 | Four-layer, 96-D shared per-frame ViT, 8×8 patches and four heads. Fusion is the same as E1/E2 respectively. |

The concatenation and difference heads use widths 384 and 284 respectively, with the same 256-D output. They have 209,536 and 209,564 parameters. Current and future targets both use the exact same fusion head. The ViT trunk uses the existing per-frame patch encoder, with four layers selected to limit screening cost.

All matched comparisons use FP32, seed 0 and batches of 128. The weighted sampling stream is the reference corpus sampler's episode-balanced stream. P variants train the predictor only, with 25 × latent MSE and full-batch InfoNCE at temperature 0.1. They share a nominal 8,192-step cosine schedule. The E variants use the original reference residual predictor, 25 × latent MSE, InfoNCE, VCReg and temporal VCReg. They share the E0 nominal 32,768-step cosine schedule even when saved at 4,096 or 8,192 steps. Both families use AdamW at 0.001 and weight decay 0.0001. Varying encoder checkpointing only changes memory use. Every objective still sees all 128 examples at once. Vectorized InfoNCE was checked against the reference function.

Throughput differences include architecture, hardware and input pipeline effects. The Stage 3 trainer encodes each distinct frame in a clip once and uses vectorized window loading and loss operations. The pre-existing E0 trainer computes additional diagnostics. Timing comparisons are operational measurements across runs.

## Scoring and selection

Ranking uses the mean of the five green-maze displacement RMSE values. The displacement decoder differences its two decoded positions. The 2,000-draw paired episode bootstrap keeps five horizons and every window of a sampled episode together. A replacement must improve green displacement by at least 0.10 px or 2%, whichever is larger, with the upper 95% confidence bound below zero. Pooled retrieval and action ranking can fall by at most three percentage points, and red displacement can rise by at most 5%. Report lower raw error alongside guard failures. All findings are preliminary with one training seed. Stage 2 step counts concern only predictor updates. Compare P models against P0 at the same budget, with R24 as a separate historical benchmark, and E models against E0 at equal end-to-end budgets.

The ranked CSVs include anchor-normalized blend, mixed and within-environment retrieval, normalized MSE, motion R², action accuracy, physical errors, parameter counts, runtimes, throughput, memory and ONNX size. The horizon CSV also carries encoded and predicted position and velocity, displacement, and wall-clear counts. GPU utilization is sampled every five seconds where a monitor was active. Short initial runs that completed before telemetry started have throughput and peak allocation but no representative utilization percentage.

## Reproduction

`ablation_train.py` rebuilds the reference window stream and verifies the frozen cache's episode and raw action indexing before using it. `training.pt` saves weights, AdamW and cosine schedule states, GPU and CPU RNG state and the source cache checksum. Stage 2 only reads the permitted current latent and action sequence. Extra frames and raw intermediate states provide training targets for P3.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -u experiments/physics_informed/ablation_train.py P2 --steps 4096
.venv/bin/python -u experiments/physics_informed/ablation_train.py E2 --steps 4096

# Extend a selected run while retaining its original nominal schedule and window stream.
stage=corpus/experiments/campaign-stages23
.venv/bin/python -u experiments/physics_informed/ablation_train.py E2 --steps 8192 \
  --resume "$stage/training/E2/seed0/step_04096/training.pt"

# Export and evaluate using a CPU worker.
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .venv/bin/python -u experiments/physics_informed/evaluate_variant.py E2 --steps 4096
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .venv/bin/python experiments/physics_informed/rank.py
```

The dispatcher uses the live allocations, puts E3/E4 onto the first free slots, and keeps CPU checks separate from successive GPU runs. It uses the explicit Slurm step for stopping the running E0 trainer after its 16,384 checkpoint passes the contract check, preserving the parent allocation. It leaves Stage 1 historical evaluations intact.
