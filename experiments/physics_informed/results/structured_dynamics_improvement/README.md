# Structured dynamics improvement

These seed-0 experiments test three diagnosed weaknesses in S3. Position prediction contributes little to flat latent MSE, transitions remain inaccurate from encoded states, and forecast errors grow when the predictor is fed its own outputs.

| Run | Dedicated position term | Balanced MSE | Mixed rollout | Direct position |
|---|---|---|---|---|
| T1 | 25 × per-feature position MSE | | | |
| T2 | | Yes | | |
| T3 | | | Yes | |
| T4 | | Yes | Yes | |
| T5 | | | | Yes |
| T6 | | Yes | Yes | Yes |

The [campaign configuration](../../configs/structured_dynamics_improvement.json) and [frozen normalization](../../configs/structured_prediction_balance.json) specify the changes. All runs use S3's 256D structured encoder and predictor, seed 0, AdamW with peak learning rate 0.001 and weight decay 0.0001, a 24,576-update cosine schedule, batch size 128, FP32 with TF32 disabled, and training episodes 0–2,998. The architecture retains the original 16/16/32/192 split, action-dependent affine, state-dependent FiLM at the S3 predictor input, predicted-motion conditioning and the static-environment bypass.

## Losses and initialization

S3 retains its existing auxiliary term \((L_p+L_v)/2\), the global and temporal VCReg on motion and residual features, position-variance hinges, and static-environment consistency and variance terms. T1 adds \(25L_p\) on top of these. On four archived S3 development batches, the new term averaged 0.116 in weighted loss and roughly 0.00240 RMS gradient at the position head. The full flat MSE term averaged 0.669 and 0.00323 respectively. Coefficient 25 was retained.

The balanced variants replace only weighted flat MSE with \(55.96515L_p+6.32043L_v+3.125L_e+5.50242L_r\). Each \(L_b\) is mean squared error across batch, time and features in that component. The unnormalized flat-MSE weights are 1.5625/1.5625/3.125/18.75. The scale \(c=0.699368\) matches the aggregate dynamic MSE magnitude on archived S3, using four batches drawn with seed 4913 from development episodes 0–2,665 and a variance floor of 0.0001. Both latent targets and predictions retain the original gradient flow. The coefficients are fixed.

Mixed training retains the entire ordinary S3 rollout and its loss. It adds 0.5 times the second rollout's prediction terms, using a Bernoulli(0.5) mask per sample and boundary indexed by optimizer update. The mask selects the current encoded state or the preceding mixed prediction. Both paths share the initial transition, action modulation and target encodings. The mixed transition copies the incoming environment encoding; ordinary inference copies the initial encoding at every horizon. Shared representation regularizers are evaluated once. Each update computes nine predictor transitions in place of five.

The direct-position variants keep the same position head and emit its output as position. The motion and residual states retain their original updates and the position head receives the new motion state. Across 32 seed-0 development windows, initial position RMS was 0.0487 with direct prediction and 0.1609 with residual prediction. Latent RMS change at the first horizon was 0.0542 and 0.0482 respectively. Averaged across the rollout, RMS change was 0.0243 and 0.0488.

## Run and verify

From the repository root with the existing environment and corpus available:

```bash
export WM_TRANSITION_CAMPAIGN=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
unset LD_LIBRARY_PATH

# Regenerate the frozen constants using the archived S3 checkpoint.
.venv/bin/python experiments/physics_informed/transition_validation.py --device cuda

# Run on CPU before training.
CUDA_VISIBLE_DEVICES= .venv/bin/python experiments/physics_informed/hybrid_campaign.py --smoke T4
bash experiments/physics_informed/transition_resume_smoke.sh

# Train on a suitable GPU. Substitute T1 through T6 for T4.
.venv/bin/python -u experiments/ablations/train.py \
  --encoder cnn --predictor mlp --candidate T4 --loss ref_nce8x \
  --seeds 1 --first-seed 0 --steps 24576 --batch-size 128 --workers 5 \
  --val-frac 0.1 --precision 32-true --disable-tf32 --skip-eval \
  --name T4 --results-root corpus/experiments/structured_dynamics_improvement/training \
  --milestones 4096 8192 16384 24576

# Run on CPU. The watcher dispatches each ready milestone to Slurm's compute partition.
.venv/bin/python -u experiments/physics_informed/hybrid_campaign.py --watch
.venv/bin/python -u experiments/physics_informed/transition_campaign.py --supervise

# Individual CPU jobs and report rebuild.
CUDA_VISIBLE_DEVICES= .venv/bin/python experiments/physics_informed/hybrid_campaign.py --assess T4 24576
CUDA_VISIBLE_DEVICES= .venv/bin/python experiments/physics_informed/transition_campaign.py --diagnose-final T4
CUDA_VISIBLE_DEVICES= .venv/bin/python experiments/physics_informed/transition_campaign.py --assess-extra T4
.venv/bin/python experiments/physics_informed/transition_report.py
```

After interruption, run the same training command with `--resume-checkpoint` pointing to the newest milestone or `recovery.ckpt`. The trainer restores both optimizer and scheduler states and advances the original sampler. Recovery checkpoints are written every 2,048 updates alongside the immutable evaluation milestones. The CPU smoke test interrupted the T4 training recipe after two updates and verified exact model, optimizer and scheduler equality at update four.

## Results

The [Markdown report](report/findings.md) and [graphical HTML report](report/findings.html) summarize the campaign. Screening uses the existing episode/window manifest and retrieval candidates. The additional episodes were previously inspected. The shortlist includes the strongest final retrieval, the best green displacement among variants within 0.5 percentage points of S3 retrieval and at most 0.35 px full-latent encoded position RMSE, and any models exceeding E6 screening retrieval. Calibration stays frozen. Diagnostic target substitution is offline.

Large artifacts, full logs and raw metrics reside under `corpus/experiments/structured_dynamics_improvement/`. Screening and additional-episode metrics are in `evaluation/`, oracle results and gradient measurements are in `diagnostics/`, and optimizer checkpoints and ONNX exports are in `training/<ID>/cnn-mlp-ref_nce8x/seed0/step_<update>/`. Slurm job IDs, worker PIDs, commands and device telemetry are under `logs/`.
