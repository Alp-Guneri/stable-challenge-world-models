# InfoNCE experiments

Experiments on the InfoNCE term of the reference loss. The ablations' loss suite found that InfoNCE accounts for most
of the reference loss's advantage: removing it drops held-out top-1 from 73.0% to 38.8%. Halving or doubling its
weight, or its temperature, moved top-1 by at most about 1 point. All runs here use the reference architecture (CNN
encoder, MLP predictor).

## Weight grid (`--name weights`)

How should the MSE and InfoNCE terms be balanced? Every pair of

- InfoNCE weight 0.5, 2, 4, 8, 16, 32
- MSE weight 25, 12, 6

with everything else as in the reference loss (`ref`: MSE 25, InfoNCE 1 at τ = 0.1, VCReg 1, VCReg within clip 1).

| | InfoNCE 0.5 | InfoNCE 2 | InfoNCE 4 | InfoNCE 8 | InfoNCE 16 | InfoNCE 32 |
|---|---|---|---|---|---|---|
| **MSE 25** | `ref_nce05x` † | `ref_nce2x` † | `ref_nce4x` | `ref_nce8x` | `ref_nce16x` | `ref_nce32x` |
| **MSE 12** | `ref_nce05x_mse12` | `ref_nce2x_mse12` | `ref_nce4x_mse12` | `ref_nce8x_mse12` | `ref_nce16x_mse12` | `ref_nce32x_mse12` |
| **MSE 6** | `ref_nce05x_mse6` | `ref_nce2x_mse6` | `ref_nce4x_mse6` | `ref_nce8x_mse6` | `ref_nce16x_mse6` | `ref_nce32x_mse6` |

† Already trained in the ablations' loss suite, so these two and `ref` (the baseline, InfoNCE 1 at MSE 25) are
linked, not retrained: 16 combinations are new. Each is `cnn-mlp-<preset>`. A decimal weight drops its point in the
name (0.5 → `05`).

The CNN and MLP are optimized with Adam and no gradient clipping, so scaling every weight together changes little.
What the grid varies is the MSE : InfoNCE balance and how strong both are next to VCReg, whose weight stays 1. For
example, MSE 12 + InfoNCE 2 has the same MSE : InfoNCE ratio as MSE 25 + InfoNCE 4, with VCReg relatively twice as
strong.

## Contrastive losses (`--suite contrastive`)

Does a different contrastive loss do better than InfoNCE? On `cnn-mlp`, InfoNCE is swapped for one of two losses from
open stable-pretraining pull requests, with the rest of the reference loss unchanged (MSE 25, VCReg 1, VCReg within
clip 1). Both baselines are reused: `ref` (InfoNCE 1) and `ref_nce8x` (InfoNCE 8, the best weight in the grid above).

| Part | Settings | Presets | New jobs |
|---|---|---|---|
| RINCE ([PR #477](https://github.com/galilai-group/stable-pretraining/pull/477)) | q 0.1, λ 0.01, τ 0.5; weight 0.25, 0.5, 1, 2, 4, 8, 16, 32 | `ref_rince<w>x` | 8 |
| Poly-view PVC, geometric ([PR #482](https://github.com/galilai-group/stable-pretraining/pull/482)) | τ 0.1; views 2–6 × the same 8 weights | `ref_pvc<w>x_v<V>` | 40 |
| Multi-rollout InfoNCE control | τ 0.1; views 3–6 × weight 2, 4, 8 (views 2 = `ref_nce<w>x`) | `ref_nce<w>x_v<V>` | 12 |

**Views.** With V views, the model runs V − 1 rollouts, from the contexts ending at t, t+5, …. The contrastive term
only covers the horizons every rollout predicts, t+5(V−1) to t+25, each with V views (V − 1 predictions + the target).
PVC makes every view of a horizon pick out every other. The control applies one-way InfoNCE to each prediction and its
target only, so it separates the effect of the extra rollouts from the effect of the poly-view loss. The MSE covers
every prediction of every rollout, averaged, and the contrastive term is averaged too, so neither grows with V.
V = 2 is a single rollout, where PVC equals NT-Xent.

The two losses are copied into [models.py](../ablations/models.py) (`rince`, `pvc_geometric`) from the PRs' head
commits, because neither PR is merged. Tested against the PRs' own classes, they give the same values and gradients.
Runs log the trained term as `train/contrastive_trained`; `train/ref/infonce` stays the original InfoNCE on the
evaluator's rollout, for comparison.

## Running it

```bash
# print every sbatch command, submit nothing
.venv/bin/python experiments/infonce/launch.py --name weights --dry-run

# the real run: 16 jobs (3 seeds each, in series), then a report job
.venv/bin/python experiments/infonce/launch.py --name weights

# the contrastive suite: 60 jobs, then a report job
.venv/bin/python experiments/infonce/launch.py --name contrastive --suite contrastive --dry-run
.venv/bin/python experiments/infonce/launch.py --name contrastive --suite contrastive

# re-plot at any time (the panels follow the suite the run was launched with)
.venv/bin/python experiments/infonce/report.py --name weights
.venv/bin/python experiments/infonce/report.py --name contrastive
```

Every flag of [the ablation launcher](../ablations/launch.py) works here (`--seeds`, `--steps`, `--combos`,
`--constraint`, `--time`, `--no-reuse`, ...). `ref`, `ref_nce05x`, `ref_nce2x` and the blend anchors are linked from
`experiments/ablations/results/{main,loss}` only when those runs used the same `--steps` and `--seeds`.

## Results

Each run goes to `results/<name>/`, with the same files as the ablations. The report in `results/<name>/report/` has
`summary.md`, `summary.csv`, `per_run.csv`, `eval_comparison.png`, and:

- **`training_by_loss_cnn-mlp.png`:** key training curves, one column per MSE weight, each with `ref`.
- **`top1_by_horizon_by_loss_cnn-mlp.png`:** held-out top-1 at 5–25 steps ahead, the same layout.

Color is the InfoNCE weight (`ref` is blue) and line style the MSE weight: 25 solid, 12 dashed, 6 dotted. Each
panel has 7 lines: `ref` and the 6 InfoNCE weights.

## Where the code is

Training, evaluation, the loss and the report are shared with the ablations. The loss presets are registered in
[presets.py](../ablations/presets.py) (`INFONCE_PRESETS`, `CONTRASTIVE_PRESETS`), because the shared `train.py`
only accepts presets defined there. The RINCE and PVC losses and the multi-rollout logic are in
[models.py](../ablations/models.py) (`rince`, `pvc_geometric`, `multi_rollout`, used by `loss_terms`). This folder holds the suites and plot styling
([infonce_presets.py](infonce_presets.py)), thin wrappers around the ablation's launcher and report, and the results.
To add an InfoNCE experiment: register its presets next to `INFONCE_PRESETS`, then add a suite, with its panels and
colors, in `infonce_presets.py` (`SUITES`, `SUITE_STYLE`, `SUITE_GROUPS`).
