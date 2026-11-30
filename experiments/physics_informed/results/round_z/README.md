# Round Z reproduction

The campaign holds the archived Y7 controls fixed. Each model trains independently from scratch with seed 0, batch size 128, IEEE FP32 and the original 24,576-update cosine schedule on training episodes 0–2998. The array of per-variant changes is recorded in [round_z.json](../../configs/round_z.json). Training-only Y7 motion decoders and training-only optical-flow fields use the same construction and frozen normalization as Y7.

| Variant | Dynamics change | Readout and loss |
| --- | --- | --- |
| Z1 | Unrestricted 256D correction of the ordinary rollout from the initial latent, causal action-prefix embedding and horizon embedding. The final projection starts at zero. | Use corrected predictions for global loss and the embedding motion head. Spatial predictions and their losses follow the ordinary rollout. |
| Z2 | Copy 16 static channels at each step. Predict a residual for 16 dynamic channels, conditioning on the complete copied map, modulated dynamics, actions and coordinates. | Concatenate maps for the existing readout and loss. No new consistency coefficient. |
| Z3 | Apply a zero-initialized, bounded backward sampling field to the unmodulated map, then add the existing residual from the same trunk. | Use bilinear GridSample with border padding and align_corners=False. The internal field is in grid cells and is distinct from the Y7 forward image correspondence target. |
| Z4 | Use the 16×16 intermediate feature map. Preserve predictor channels, kernels and depth. | Readout grows from 524,544 to 2,097,408 parameters, including bias. Pool spatial head outputs to 8×8 before the original channel-specific loss parameterizations. |

The initial and subsequent convolutions in the dynamics trunk span seven 3×3 layers, giving a 15-cell nominal receptive field through the longest local path for one transition. GroupNorm mixes statistics over spatial locations. The change from 8×8 to 16×16 increases readout capacity, lowers the size of a grid cell in image pixels, and raises convolutional compute and activation memory.

Use the existing Y7 training motion cache. Its generation and quality checks are documented in [Round Y reproduction](../round_y/README.md). The final diagnostics use only the predeclared screening or confirmation episodes. The wall-clear comparison uses the established mask and the complement includes paths with possible wall contact.

From the repository root:

```bash
.venv/bin/python experiments/physics_informed/breakthrough_campaign.py validate Z1
.venv/bin/python experiments/physics_informed/breakthrough_campaign.py train Z1 --workers 3
.venv/bin/python experiments/physics_informed/breakthrough_campaign.py screen Z1 --step 24576
.venv/bin/python experiments/physics_informed/breakthrough_campaign.py confirm Z1 --step 24576
OPENBLAS_NUM_THREADS=1 .venv/bin/python experiments/physics_informed/round_z_report.py
```

The GPU and evaluation process manifest is `corpus/experiments/round_z/logs/manifest.json`. Training, milestone artifacts and local checker logs are under `corpus/experiments/round_z/`. The [suspension report](suspension_report.md) contains the long-run checkpoint paths and commands for resuming those runs later.

[Markdown findings](findings.md) · [Graphical report](findings.html) · [Validation checks](early_validation.json)

The [startup GPU measurements](gpu_startup.csv) use sustained windows on dedicated devices. Z1 placement used the L40’s prior single-run performance. The startup rates are from different variants and include input and trainer overhead. The [resume parity checks](resume_parity.json) show matching next updates after serialization in the small CPU smoke runs.

The four architecture-diagnostic smoke jobs completed on the fixed screening episodes with their two-update validation weights. Those outputs are pipeline checks only. Trial metrics are published separately when the real milestones finish.
