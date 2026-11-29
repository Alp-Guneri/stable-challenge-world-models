# Stages 4 and 5 · Signed velocity and environment routing

Both stages warm-start the reference stacked CNN and 256-dimensional residual MLP. At launch, 8,192 was the latest verified reference checkpoint. The absolute path is in the run's initial.txt and every training config records its SHA-256. All models use that exact source even after the 16,384 checkpoint becomes available. A0 and D0 are one training run per seed.

## Training controls

The Stage 3 training loop applies 25 × latent MSE, InfoNCE with temperature 0.1 and weight 1, VCReg and temporal VCReg to full batches of 128 in FP32 with TF32 disabled. It retains the reference episode-balanced sampler and restarts the window stream at the start of this warm phase, using the same sequence across configurations at a given seed. Only IDs 0–2998 enter model training. The checkpoint initializes the encoder and predictor weights. All parameters, including new modules, get fresh AdamW state at additional update zero. The cosine schedule starts at the source checkpoint's nominal step and retains the original 32,768-update duration. A continuation to 8,192 additional updates restores model, optimizer, scheduler and RNG state and continues the sampled stream. The reported budgets are additional updates.

- A1 uses (p[t] − p[t−5]) / 5 and A2 uses p[t] − p[t−1], with x right and y down. Each uses one shared 256→128→2 head and gives equal weight to standardized MSE on the six encoded latents and on the five predicted latents. A3 uses five-step velocity on the six encoded latents only. The overall coefficient is 0.25 for all active heads, so A3 also gives the encoder target a larger share. Both weighted and unweighted terms are logged. The auxiliary head is stored with the optimizer and is outside the exported inference module.
- Target means and standard deviations are per axis over 195,710 valid training times. Positions reuse the development-only Stage 1 frozen cache and the same sprite tracker fills t=5 through t=9 as needed for five-step target history. The one-frame supervision uses intervening frames as training labels.
- D1 concatenates a learned 8-D environment embedding to the residual MLP input. The corresponding first-layer columns start at zero. D2 applies per-environment scale and shift to the predictor's input latent using an identity initialization and preserves the original residual skip. D3 copies the reference predictor into both experts, computes both experts, and selects the appropriate residual using the inferred ID. D3 adds 530,688 predictor parameters. All three use a fixed ID throughout one rollout and reconstruct the original rollout at initialization within FP32 tolerance.
- The routing rule sees only the last input RGB frame and identifies green if at least half of a fixed 8×8 background grid has channel spread ≥20/255. The audit compared this rule to the established environment labels on development frames and 668 screening windows. The environments have distinct backgrounds, so this rule tests explicit routing for the observed scenes. Its accuracy on other palettes is unmeasured.

## Evaluation and selection

The evaluator uses the fixed Stage 1 screening episodes and the original anchors. Rankings cover both pooled 50/50 blend and green displacement averaged over 5, 10, 15, 20 and 25 steps. At each budget and seed, compare with the same A0/D0 control. All-path and adequately sampled wall-clear metrics appear in the horizon table. The paired bootstrap resamples whole episodes, including their windows and horizons, 2,000 times. It reports green and red differences for encoded and predicted position and velocity and predicted displacement, per horizon and across the five horizons on all paths.

Selection requires a blend gain of at least 0.005 and green displacement improvement of at least 0.10 px or 2%, whichever is larger. The paired 95% upper error-difference bound must be below zero. Red displacement can rise at most 5% and pooled action-ranking accuracy can fall at most three percentage points. The direction of a selected gain must also appear in the second seed. The scheduler can extend an initial candidate with weaker but consistent evidence to learn whether the effect persists. The confirmation dataset is reserved and Stage 6 awaits review.

## Reproduction and artifacts

Results are under corpus/experiments/campaign-stages45. Each training directory contains per-seed checkpoints, optimizer state, config, sampled training metrics and ONNX exports. Evaluation writes per-model metrics and held-out error arrays. The combined reports include dual ranks, matched horizon deltas, bootstrap intervals, parameter counts, ONNX size, GPU utilization and runtime.

```bash
stage=corpus/experiments/campaign-stages45
init="$(cat "$stage/initial.txt")"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
.venv/bin/python experiments/physics_informed/prepare45.py

# Run in a GPU allocation.
.venv/bin/python -u experiments/physics_informed/ablation_train.py A1 --initial "$init"
.venv/bin/python -u experiments/physics_informed/ablation_train.py D1 --initial "$init"

# Screen from a CPU node with the Stage 1 anchor CSVs in the new screening folder.
.venv/bin/python -u experiments/physics_informed/evaluate_variant.py A1
.venv/bin/python -u experiments/physics_informed/evaluate_variant.py D1
.venv/bin/python experiments/physics_informed/rank45.py
```
