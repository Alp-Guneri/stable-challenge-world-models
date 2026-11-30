"""Supplement the campaign evaluator with model-independent screening diagnostics."""
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

from data import SCENES
from proxy_eval import normalize
from shared import SEED, write_json


def retrieval(sim, mask):
    own = np.diag(sim)
    scores = np.where(mask, sim, -np.inf)
    # Ties use target order, matching the campaign's argmax.
    ahead = np.arange(len(sim))[None, :] < np.arange(len(sim))[:, None]
    rank = 1 + ((scores > own[:, None]) | ((scores == own[:, None]) & ahead)).sum(1)
    return rank, own - scores.max(1)


def distances(a, b):
    return np.linalg.norm(a - b, axis=-1) / np.sqrt(a.shape[-1])


def diagnose(output, checksum, split, current, pred, truth, episode, scene, state,
             clear, controls, alternatives, reordered, rollout):
    rows, geometry, spectra, distributions = [], [], [], {}
    rng = np.random.default_rng(SEED)
    n = len(scene)
    different = episode[:, None] != episode[None, :]
    within = scene[:, None] == scene[None, :]
    sampled = rng.random((n, n))
    perturbed = controls + 0.05 * controls.std(axis=(0, 1), keepdims=True) * rng.standard_normal(controls.shape)
    zero = normalize(rollout(np.zeros_like(controls)))
    small = normalize(rollout(perturbed.astype(controls.dtype)))
    prefix = controls.copy()
    prefix[:, 2:] = 0
    prefix_error = distances(pred[:, :2], rollout(prefix)[:, :2])
    u, v = normalize(pred), normalize(truth)
    step_pred = np.diff(np.concatenate((current[:, None], pred), axis=1), axis=1)
    step_true = np.diff(np.concatenate((current[:, None], truth), axis=1), axis=1)
    disp_pred, disp_true = pred - current[:, None], truth - current[:, None]
    pair_cos = np.einsum("nkd,njd->nkj", u, v)
    signed_order = (pair_cos[:, :-1, :-1].diagonal(axis1=1, axis2=2)
                    + pair_cos[:, 1:, 1:].diagonal(axis1=1, axis2=2)
                    - pair_cos[:, :-1, 1:].diagonal(axis1=1, axis2=2)
                    - pair_cos[:, 1:, :-1].diagonal(axis1=1, axis2=2))
    groups = [("pooled", np.ones(n, bool)), *((s, scene == i) for i, s in enumerate(SCENES))]
    for k in range(5):
        sim = u[:, k] @ v[:, k].T
        position, velocity = state[:, k+1, 0], state[:, k+1, 3]
        dp, dv = cdist(position, position), cdist(velocity, velocity)
        # Remove states close in both position and velocity before ranking by state similarity.
        distinct = (dp >= 1) | (dv >= 0.25)
        hard_order = np.argsort(np.where(different & within & distinct, dp / 2 + dv / 0.5, np.inf),
                                axis=1, kind="stable")[:, :20]
        hard = np.zeros((n, n), bool)
        np.put_along_axis(hard, hard_order, True, axis=1)
        hard &= different & within & distinct
        masks = {"pooled": different, "within_env": different & within, "same_episode": ~different & ~np.eye(n, dtype=bool),
                 "hard": hard}
        for size in (32, 128):
            order = np.argsort(np.where(different & within, sampled, np.inf), axis=1)[:, :size-1]
            mask = np.zeros_like(within)
            np.put_along_axis(mask, order, True, axis=1)
            masks[f"fixed{size}"] = mask & different & within
        metrics = {}
        for pool, mask in masks.items():
            rank, margin = retrieval(sim, mask)
            for cutoff in (1, 3, 5):
                metrics[f"{pool}_top{cutoff}"] = (rank <= cutoff).astype(float)
            metrics[f"{pool}_mrr"] = 1 / rank
            metrics[f"{pool}_margin"] = np.where(mask.any(1), margin, np.nan)
            metrics[f"{pool}_candidates"] = mask.sum(1) + 1
        actual_cos = np.diag(sim)
        wrong_cos = np.stack([(a[:, k] * v[:, k]).sum(-1) for a in alternatives])
        metrics.update(
            target_cosine=actual_cos,
            target_distance=distances(pred[:, k], truth[:, k]),
            unit_target_distance=distances(u[:, k], v[:, k]) * np.sqrt(u.shape[-1]),
            unrelated_pairwise_win=(actual_cos > wrong_cos).mean(0),
            unrelated_target_margin=actual_cos - wrong_cos.max(0),
            reordered_target_margin=actual_cos - (reordered[:, k] * v[:, k]).sum(-1),
            temporal_disp_cos=(normalize(disp_pred[:, k]) * normalize(disp_true[:, k])).sum(-1),
            temporal_disp_magnitude_error=np.abs(distances(pred[:, k], current) - distances(truth[:, k], current)),
            temporal_step_cos=(normalize(step_pred[:, k]) * normalize(step_true[:, k])).sum(-1),
            temporal_step_magnitude_error=np.abs(distances(step_pred[:, k], 0) - distances(step_true[:, k], 0)),
            temporal_horizon_top1=(pair_cos[:, k].argmax(1) == k).astype(float),
        )
        if k:
            metrics["temporal_adjacent_order"] = (signed_order[:, k-1] > 0).astype(float)
        if k < 2:
            metrics["prefix_truncation_rmse"] = prefix_error[:, k]
        for key, z in [("reordered", reordered), ("zero", zero), ("small_perturb", small)]:
            metrics[f"sensitivity_{key}"] = 1 - (u[:, k] * z[:, k]).sum(-1)
        metrics["sensitivity_unrelated"] = np.mean([1 - (u[:, k] * z[:, k]).sum(-1) for z in alternatives], axis=0)
        for group, group_mask in groups:
            for paths, path_mask in [("all", np.ones(n, bool)), ("wall_clear", clear[:, k]), ("not_wall_clear", ~clear[:, k])]:
                use = group_mask & path_mask
                if use.sum() < 20 or len(np.unique(episode[use])) < 10:
                    continue
                row = dict(scene=group, paths=paths, horizon=5*(k+1), windows=use.sum(), episodes=len(np.unique(episode[use])))
                for key, values in metrics.items():
                    new = values[use]
                    if np.isfinite(new).any():
                        row[key] = np.nanmean(new)
                for key in ("target_cosine", "target_distance", "unit_target_distance", "pooled_margin"):
                    for q in (0.1, 0.5, 0.9):
                        row[f"{key}_q{int(q*100)}"] = np.quantile(metrics[key][use], q)
                rows.append(row)
        distributions[f"h{5*(k+1)}"] = np.column_stack([metrics[k] for k in
            ("target_cosine", "target_distance", "unit_target_distance", "pooled_margin", "hard_margin")])
    for group, mask in groups:
        z = current[mask].astype(float)
        centered = z - z.mean(0)
        cov = centered.T @ centered / (len(z) - 1)
        eig = np.linalg.eigvalsh(cov).clip(0)[::-1]
        share = eig / max(eig.sum(), 1e-12)
        eig_positive = share[share > 0]
        scale = np.sqrt(np.diag(cov)).clip(1e-10)
        corr = cov / scale[:, None] / scale
        iu = np.triu_indices(z.shape[-1], 1)
        pair = np.triu(np.ones((len(z), len(z)), bool), 1) & (episode[mask, None] != episode[mask][None, :])
        pair &= scene[mask, None] == scene[mask][None, :]
        latent = cdist(normalize(z), normalize(z))
        geo = {"scene": group, "dimension": z.shape[-1],
               "effective_rank_fraction": np.exp(-(eig_positive*np.log(eig_positive)).sum()) / z.shape[-1],
               "leading_eigen_fraction": share[0], "feature_variance": np.diag(cov).mean(),
               "feature_redundancy": np.abs(corr[iu]).mean(),
               "temporal_feature_variance": truth[mask].var(axis=1).mean(),
               "within_environment_distance": latent[pair].mean()}
        if group == "pooled":
            geo["between_environment_distance"] = latent[scene[:, None] != scene[None, :]].mean()
        for k, label in ((0, "position"), (3, "velocity")):
            p = state[mask, 0, k]
            geo[f"latent_{label}_distance_spearman"] = spearmanr(latent[pair], cdist(p, p)[pair]).statistic
        geometry.append(geo)
        spectra.extend((group, i + 1, value, frac) for i, (value, frac) in enumerate(zip(eig, share)))
    pd.DataFrame(rows).to_csv(output / "diagnostics.csv", index=False)
    pd.DataFrame(geometry).to_csv(output / "geometry.csv", index=False)
    pd.DataFrame(spectra, columns=["scene", "component", "eigenvalue", "variance_fraction"]).to_csv(output / "eigenspectrum.csv", index=False)
    np.savez_compressed(output / "distances.npz", episode=episode, scene=scene, **distributions)
    write_json(output / "diagnostic.json", {"sha256": checksum, "split": split, "windows": n})
