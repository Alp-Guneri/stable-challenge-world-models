"""Combinations of the InfoNCE experiments: suites, report panels and colors. Plain data, no torch.

Names are the ablation's "<encoder>-<predictor>-<loss>". The loss presets themselves are registered in
experiments/ablations/presets.py (INFONCE_PRESETS, CONTRASTIVE_PRESETS), so that the shared train.py accepts them;
import this module with experiments/ablations on sys.path (launch.py and report.py here do that).
"""

from presets import (CONTRASTIVE_VIEWS, CONTRASTIVE_WEIGHTS, CONTROL_WEIGHTS, MSE_GRID, NCE_GRID, grid_name,
                     multi_nce_name, pvc_name, rince_name)

# ---------------------------------------------------------------------------------------------- suite "weights"
# InfoNCE weight in NCE_GRID x MSE weight in MSE_GRID, everything else as ref, on the reference architecture (CNN
# encoder, MLP predictor).
WEIGHTS = [f"cnn-mlp-{grid_name(n, m)}" for m in MSE_GRID for n in NCE_GRID]

# Report figures: one panel per MSE weight, each with ref as the baseline. Color = InfoNCE weight (ref blue),
# line style = MSE weight (25 solid, 12 dashed, 6 dotted).
WEIGHTS_STYLE = {
    "ref": (1, "-"),
    **{grid_name(n, m): (slot, style) for n, slot in zip(NCE_GRID, (6, 2, 3, 4, 5, 7))
       for m, style in zip(MSE_GRID, ("-", "--", ":"))},
}
WEIGHTS_GROUPS = {f"InfoNCE weight at MSE weight {m}": ["ref"] + [grid_name(n, m) for n in NCE_GRID]
                  for m in MSE_GRID}

# ------------------------------------------------------------------------------------------ suite "contrastive"
# InfoNCE swapped for RINCE (PR #477) or poly-view PVC (PR #482), plus a multi-rollout InfoNCE control; presets.py
# (CONTRASTIVE_PRESETS) has the settings. Baselines: ref (InfoNCE 1) and ref_nce8x (InfoNCE 8).
CONTRASTIVE = (["cnn-mlp-ref", "cnn-mlp-ref_nce8x"]
               + [f"cnn-mlp-{rince_name(w)}" for w in CONTRASTIVE_WEIGHTS]
               + [f"cnn-mlp-{pvc_name(w, v)}" for v in CONTRASTIVE_VIEWS for w in CONTRASTIVE_WEIGHTS]
               + [f"cnn-mlp-{multi_nce_name(w, v)}" for v in CONTRASTIVE_VIEWS for w in CONTROL_WEIGHTS
                  if multi_nce_name(w, v) != "ref_nce8x"])  # views 2, weight 8 is the second baseline

# Report figures. RINCE and PVC: color = weight (0.25 .. 32 -> slots 1 .. 8), solid; the two InfoNCE baselines dotted in
# the color of their weight (1 and 8). Control panels (one per weight): color = views, the views-2 point (= ref_nce<w>x)
# dotted in its weight's color.
_SLOT = dict(zip(CONTRASTIVE_WEIGHTS, range(1, 9)))
_VIEW_SLOT = {3: 1, 4: 2, 5: 3, 6: 8}  # none of these is the slot of a control weight (2, 4, 8 -> 4, 5, 6)
CONTRASTIVE_STYLE = {
    "ref": (_SLOT[1], ":"),
    **{grid_name(w, 25): (_SLOT[w], ":") for w in CONTROL_WEIGHTS},
    **{rince_name(w): (_SLOT[w], "-") for w in CONTRASTIVE_WEIGHTS},
    **{pvc_name(w, v): (_SLOT[w], "-") for v in CONTRASTIVE_VIEWS for w in CONTRASTIVE_WEIGHTS},
    **{multi_nce_name(w, v): (_VIEW_SLOT[v], "-") for v in CONTRASTIVE_VIEWS[1:] for w in CONTROL_WEIGHTS},
}
CONTRASTIVE_GROUPS = {
    "RINCE (τ 0.5) by weight": ["ref", "ref_nce8x"] + [rince_name(w) for w in CONTRASTIVE_WEIGHTS],
    **{f"PVC, {v} views, by weight": ["ref", "ref_nce8x"] + [pvc_name(w, v) for w in CONTRASTIVE_WEIGHTS]
       for v in CONTRASTIVE_VIEWS},
    **{f"InfoNCE control, weight {w}, by views": [multi_nce_name(w, v) for v in CONTRASTIVE_VIEWS]
       for w in CONTROL_WEIGHTS},
}

# ------------------------------------------------------------------------------------------------------ all suites
SUITES = {
    # ref (the baseline) first, then by MSE weight and InfoNCE weight. ref and the grid's points at MSE 25 with InfoNCE
    # 2 and 0.5 (ref_nce2x, ref_nce05x) are already trained in the ablations' loss suite and get linked.
    "weights": ["cnn-mlp-ref"] + WEIGHTS,
    "contrastive": CONTRASTIVE,
}
SUITE_STYLE = {"weights": WEIGHTS_STYLE, "contrastive": CONTRASTIVE_STYLE}
SUITE_GROUPS = {"weights": WEIGHTS_GROUPS, "contrastive": CONTRASTIVE_GROUPS}
# Runs to link finished combinations from: experiments/ablations/results/{main,loss} (ref, ref_nce2x, ref_nce05x, the
# blend anchors), then this experiment's own results/weights (ref_nce4x, ref_nce8x for the contrastive suite).
REUSE_FROM = ["main", "loss", "weights"]
# Kept for older callers: the weights suite's panels and colors.
LOSS_STYLE, LOSS_GROUPS = WEIGHTS_STYLE, WEIGHTS_GROUPS
