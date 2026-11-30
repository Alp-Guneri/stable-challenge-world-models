# Hybrid world models, structured dynamics and ensembles

The [live findings report](report/findings.html) contains milestone metrics,
resource telemetry, frozen score estimates and comparisons against F5. The
[campaign configuration](../../configs/hybrid_structured.json) records all
eight training runs, checkpoint points, loss settings and CPU ensemble definitions.
Large artifacts, per-step logs, ONNX files and Slurm logs are under
`corpus/experiments/hybrid_structured/`.

## Matching the F5 control

All training starts from scratch with seed 0. The runner reuses F5's original
2999-episode split, seeded weighted window sampler, three observation frames,
five 5-action blocks, two AdamW optimizers at 0.001 with 0.0001 weight decay,
24,576-update cosine schedules, FP32 with TF32 off, batch 128, and temperature
0.1. Loader worker counts differ with CPU allocations. H4 uses the same model
constructor and initialization as F5 and only changes InfoNCE ×8 to ×16. H5
retains the CNN widths and increases its projection to 512D plus both predictor
hidden widths to 768. The smoke test measures size and CPU runtime before launch.

## Conditioning sites

H1 first applies F5's action affine and then G5's original affine on the
predictor input latent. G5 reads the original latent and the environment derived
from the current permitted RGB observations. H2 keeps G6's original
environment affine at the latent and both post-GELU hidden sites, after F5's
action affine on the latent. Both predictors retain raw action concatenation.

Corrected H3 uses exactly three sites. F5 acts once on the 256D input latent.
The 266-to-512 linear layer is followed by G5's state and environment generator,
adapted to output 512 scales and shifts, then GELU. G5's original source
modulates the latent before its nonlinear predictor, so placing it before
GELU is the corresponding preactivation convention at its required new location.
The second linear and GELU are followed by G6's environment-only affine. Its
table contains only the second site's 512 scales and shifts. The residual
update is added to the unmodulated state. Tests check dimensions, exactly one
use of each site per horizon, identity at initialization, and gradients after
the zero-initialized projections receive their first update.

## Structured representation

S1–S3 use a shared spatial CNN at 16×16 resolution, with eight spatial
softmax maps and normalized x/y coordinates in `[-1,1]`. The 16D position
branch uses the latest permitted frame. The 16D motion branch uses two
adjacent differences with an MLP. The environment branch pools the frame
features to 4×4, averages over the three observations and projects to 32D.
The established stacked CNN yields the 192D residual branch. S2 and S3
apply F5's affine to all 256 dimensions transiently. S3 additionally applies
G5's original input modulation, conditioned on the current unmodulated latent
and the scene derived from RGB. All three use a single trunk. The position head
reads the updated motion, and the original unmodulated 32D environment is
copied exactly at all horizons.

Flat multihorizon MSE and InfoNCE retain coefficients 25 and 8. Reference global
and temporal VCReg operate on the concatenated motion and residual branches.
For bounded position coordinates, global and temporal standard deviation
hinges use floors 0.10 and 0.025 and coefficient 25. The environment uses
within-window consistency (weight 1) and an across-window-mean standard
deviation hinge (floor 0.15, weight 5), without temporal VCReg or a full-rank
covariance constraint. A branch-balanced self-supervised MSE on position and
motion (weight 1) prevents the 192D residual from dominating the structured
prediction objective by dimension alone. No privileged velocity labels enter
training. Physical readouts use existing development episodes and are diagnostic.

## CPU ensembles and contract

Frozen constituents run independently on identical inputs. Direct concatenation
uses unit factors. Equalization makes each branch's embedding RMS norm equal
to the geometric mean across constituents, estimated on development windows
only. The constant factors apply at every horizon. ONNX branch namespaces
are isolated and the graphs share the two contract inputs. The CPU worker
caches each constituent inference across combinations and checks the combined
export against those predictions on fixed real windows. Its official checker
uses CPU execution and reports a machine-specific estimate for the evaluation
workload. The published challenge rules record the single ONNX contract and
data restrictions but leave independently trained ensemble constituents
unaddressed. Organizer eligibility remains unconfirmed.

## Reproduce

Run from the repository root with the existing virtual environment and corpus.
Use the configured Slurm allocations or adjust placement in the configuration
when necessary. GPU launchers wait for their corresponding CPU smoke checks.

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
CUDA_VISIBLE_DEVICES= .venv/bin/python experiments/physics_informed/hybrid_campaign.py --smoke H3
CUDA_VISIBLE_DEVICES= .venv/bin/python experiments/physics_informed/hybrid_ensembles.py
# In the allocation or local GPU process:
.venv/bin/python experiments/physics_informed/hybrid_campaign.py --train-node gpu1902
# On the head node, dispatch immutable milestone checkpoints to CPU workers:
.venv/bin/python experiments/physics_informed/hybrid_campaign.py --watch
CUDA_VISIBLE_DEVICES= .venv/bin/python experiments/physics_informed/hybrid_report.py
```

Milestone checkpoint exports use the existing experiment infrastructure.
Screening uses the established fixed 167 episodes, matched physical probes
and retrieval pools. Score estimates reuse the frozen weakly anchored retrieval
formula and predictive uncertainty. Historical fit uncertainty does not account
for possible transfer error to ensembles or a new architecture family.
