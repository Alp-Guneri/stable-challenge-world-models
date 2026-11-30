# Round Y reproduction

The fixed episode split uses training episodes 0–2998, 167 screening episodes and 166 confirmation episodes. Both evaluation sets reuse four frozen windows per episode and the original candidate construction. The long cosine schedules deliberately differ from the short controls after matching the starting optimizer settings.

| Run | Base | Changes | Updates |
| --- | --- | --- | ---: |
| Y1 | X4 | 100k cosine duration | 100,000 |
| Y2 | X3 | 16 hard negatives at 4× | 24,576 |
| Y3 | X4 | X8 current-basis paired corruption with 0.5 auxiliary weight and hard-negative InfoNCE in both losses | 24,576 |
| Y4 | X4 | 16 hard negatives at 8× | 24,576 |
| Y5 | X4 | 32 hard negatives at 4× | 24,576 |
| Y6 | X4 | 32 hard negatives at 8× | 24,576 |
| Y7 | X3 | 0.25 spatial head and 0.25 embedding head, each with three equally weighted Huber losses | 24,576 |
| Y8 | X4 | X6 zero-initialized causal prefix correction | 24,576 |

All runs use FP32 with TF32 disabled, seed 0, batch size 128, and the archived CNN and MLP optimizer settings. Their emitted exact configs, checkpoints, and scheduler states live under `corpus/experiments/round_y/training/`. The target schema is 256D and evaluates +5 through +25 in steps of five. X3's archived coefficient for local map MSE is 7.1619625717800846. Y3 reuses X8's archived scale bounds but samples paired donor errors within scene from the active model's current training batch.

Y7 computes forward and backward DIS correspondences between consecutive observed RGB frames, rejects inconsistent matches, and composes five flows through the displaced coordinates. Locally unchanged background is locked at zero. Normalize activity and signed RGB maps by training RMS floors of 0.01 and displacement by the confidence-weighted moving RMS with a one pixel floor. Moving and stationary correspondence weights have separate normalized reductions. Pixel displacement uses x increasing rightwards and y increasing downwards. Both heads supervise the encoded and predicted state at each future boundary, and exported inference follows X3. The motion scale JSON and target audit image are under `corpus/experiments/round_y/motion/`.

From the repository root:

```bash
# Build each of the 24 training-only motion shards, preferably on CPU allocations.
for shard in {0..23}; do
  .venv/bin/python experiments/physics_informed/round_y_flow.py build --shard "$shard"
done
.venv/bin/python experiments/physics_informed/round_y_flow.py calibrate

# Validate a variant and run it in a GPU allocation.
.venv/bin/python experiments/physics_informed/breakthrough_campaign.py validate Y2
.venv/bin/python experiments/physics_informed/breakthrough_campaign.py train Y2 --workers 3

# Evaluate and regenerate the report.
.venv/bin/python experiments/physics_informed/breakthrough_campaign.py screen Y2 --step 24576
.venv/bin/python experiments/physics_informed/breakthrough_campaign.py confirm Y2 --step 24576
OPENBLAS_NUM_THREADS=1 .venv/bin/python experiments/physics_informed/round_y_report.py
```

The foreground audit and false-negative analysis use image-derived observations. Neither changes the hard-negative selection rule. Concurrency records are sustained observations of real training combinations under `corpus/experiments/round_y/logs/concurrency.jsonl`, with workload and node recorded explicitly. Interbatch time includes data loading and trainer overhead.

## Archived control check

| Control | Screening | Confirmation |
| --- | ---: | ---: |
| X3 | 86.38% | 86.69% |
| X4 | 86.65% | 85.12% |

For X4 minus X3, the paired episode bootstrap gives +0.27 percentage points on screening (95% interval −0.75 to +1.35) and −1.57 on confirmation (−2.80 to −0.33). The episode sets support testing the spatial and contrastive hypotheses separately.

## Validation records

The early ONNX exports all passed the official local checker. The Y7 graph has the same operator counts, inputs, outputs and initializer count as the archived X3 graph. The initial gradient file shows the spatial projection and dynamics gradients from every auxiliary loss, along with shared readout gradients for the three embedding losses.

- [Early checks](early_validation.json)
- [Y7 training target audit](y7_training_target_audit.png)
- [Y7 fixed training scales](y7_target_scales.json)
- [Y7 initial gradients](y7_initial_gradients.json)
