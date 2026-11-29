"""Fit image-space dynamics on transitions with conservative clearance from visible walls."""
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, label, map_coordinates

from corpus_loader import load

OUT = Path(__file__).resolve().parents[2] / "corpus/experiments/action-kinematics"
LAGS = tuple(range(-2, 5))
SCENE_BY_LENGTH = {50: "red_wall", 100: "green_maze"}
MARGINS = {"red_wall": (3, 4, 5), "green_maze": (2, 3, 4)}
OFFSETS = np.linspace(0, 1, 33)
FEATURES = ("position", "next_position", "velocity", "next_velocity", "acceleration")


def largest_region(mask):
    components, _ = label(mask)
    counts = np.bincount(components.ravel())
    counts[0] = 0
    return components == counts.argmax()


def visible_open_space(frames, scene):
    sample = frames.astype(np.int16)
    if scene == "red_wall":
        chroma = sample.max(axis=-1) - sample.min(axis=-1)
        yy, xx = np.indices(frames.shape[1:3])
        background = sample[chroma.argmin(axis=0), yy, xx]
        return largest_region(background.max(axis=-1) >= 180)
    dark_blue = np.median(sample[..., 2] - sample[..., 0], axis=0) > 15
    dark_blue[[0, 1, 62, 63], :] = False
    dark_blue[:, [0, 1, 62, 63]] = False
    return largest_region(dark_blue)


def scene_masks(corpus, fit_end):
    masks = {}
    for length, scene in SCENE_BY_LENGTH.items():
        episodes = np.flatnonzero(corpus.lengths[:fit_end] == length)
        indices = np.random.default_rng(135).choice(episodes, size=48, replace=False)
        observed = []
        for i in np.sort(indices):
            frames, _ = corpus.episode(i)
            observed.append(visible_open_space(frames[np.linspace(0, len(frames) - 1, 9, dtype=int)], scene))
        masks[scene] = np.mean(observed, axis=0) > 0.5
    return masks


def signed_distance(open_space):
    inside = distance_transform_edt(open_space) - 0.5
    outside = 0.5 - distance_transform_edt(~open_space)
    return np.where(open_space, inside, outside)


def transition_clearance(position, distance):
    interpolated = position[:-1, None, :] + np.diff(position, axis=0)[:, None, :] * OFFSETS[None, :, None]
    x, y = interpolated.transpose(2, 0, 1)
    return map_coordinates(distance, [y, x], order=1, mode="constant", cval=-100).min(axis=1)


def collect(corpus, by_frame, masks):
    sets = {scene: [] for scene in masks}
    distances = {scene: signed_distance(mask) for scene, mask in masks.items()}
    for episode in range(len(corpus)):
        offset, end = corpus.offsets[episode:episode + 2]
        p, a = by_frame[offset:end, 2:4], np.asarray(corpus.actions[offset:end], dtype=float)
        scene = SCENE_BY_LENGTH[len(p)]
        # Common times for all tested lags. Even diagnostic leads have a following observation.
        t = np.arange(max(1, max(LAGS)), len(p) - 1 + min(0, min(LAGS)))
        d = transition_clearance(p, distances[scene])
        prior, subsequent = p[t] - p[t - 1], p[t + 1] - p[t]
        values = np.stack((p[t], p[t + 1], prior, subsequent, subsequent - prior), axis=1)
        sets[scene].append((episode, np.minimum(d[t - 1], d[t]), values, a[t[:, None] - np.array(LAGS)]))
    return sets


def flatten(entries, margin, start, end):
    chunks = [(episode, values, actions, clearance >= margin)
              for episode, clearance, values, actions in entries if start <= episode < end]
    selected = [(np.full(mask.sum(), eid), values[mask], actions[mask]) for eid, values, actions, mask in chunks]
    eids, vals, acts = (np.concatenate(column) for column in zip(*selected))
    return {"ids": eids, "values": vals, "actions": acts, "candidate": sum(len(row[3]) for row in chunks)}


def r2(actual, predicted):
    return float(1 - np.square(actual - predicted).sum() / np.square(actual - actual.mean()).sum())


def fit(data, axis, lag, kind):
    prior, observed = data["values"][:, 2, axis], data["values"][:, 3, axis]
    action = data["actions"][:, LAGS.index(lag), axis]
    if kind == "persistence_only":
        features = prior[:, None]
    elif kind == "direct_velocity":
        features = action[:, None]
    elif kind == "arx":
        features = np.column_stack((prior, action))
    elif kind == "two_action_taps":
        previous_action = data["actions"][:, LAGS.index(1), axis]
        features = np.column_stack((prior, action, previous_action))
    else:
        raise ValueError(kind)
    return features, observed


def evaluate_fit(train, test, axis, lag, kind, ci=False):
    x, y = fit(train, axis, lag, kind)
    coeff = np.linalg.lstsq(x, y, rcond=None)[0]
    xt, yt = fit(test, axis, lag, kind)
    result = {"coefficients": coeff.tolist(), "r2": r2(yt, xt @ coeff),
              "rmse_px_per_frame": float(np.sqrt(np.mean(np.square(yt - xt @ coeff))))}
    if ci:
        episodes, groups = np.unique(train["ids"], return_inverse=True)
        gram = np.zeros((len(episodes), x.shape[1], x.shape[1]))
        xy = np.zeros((len(episodes), x.shape[1]))
        np.add.at(gram, groups, np.einsum("ni,nj->nij", x, x))
        np.add.at(xy, groups, x * y[:, None])
        rng = np.random.default_rng(31)
        draws = rng.multinomial(len(episodes), np.full(len(episodes), 1 / len(episodes)), size=1500)
        bootstrap = np.linalg.solve((draws @ gram.reshape(len(episodes), -1)).reshape((-1, *gram.shape[1:])),
                                    (draws @ xy)[..., None]).squeeze(-1)
        result["coefficient_ci95"] = np.quantile(bootstrap, [0.025, 0.975], axis=0).T.tolist()
    return result


def correlations(test):
    vals = test["values"]
    result = {}
    for lag_index, lag in enumerate(LAGS):
        actions = test["actions"][:, lag_index]
        result[lag] = {name: [float(np.corrcoef(actions[:, a], vals[:, j, a])[0, 1]) for a in (0, 1)]
                       for j, name in enumerate(FEATURES)}
    cross_axis = {}
    action_now = test["actions"][:, LAGS.index(0)]
    for metric in ("next_velocity", "acceleration"):
        observed = vals[:, FEATURES.index(metric)]
        cross_axis[metric] = np.corrcoef(action_now.T, observed.T)[:2, 2:].tolist()
    return result, cross_axis


def run_fit(entries, margin, fit_end, test_start, end):
    train = flatten(entries, margin, 0, fit_end)
    validate = flatten(entries, margin, fit_end, test_start)
    development = flatten(entries, margin, 0, test_start)
    test = flatten(entries, margin, test_start, end)
    results = {}
    for axis, name in enumerate(("x", "y")):
        scores = {
            lag: {kind: evaluate_fit(train, validate, axis, lag, kind)["r2"]
                  for kind in ("arx", "direct_velocity")}
            for lag in LAGS
        }

        def select(kind):
            return max((lag for lag in LAGS if lag >= 0), key=lambda lag: scores[lag][kind])

        selected_lag = select("arx")
        direct_lag = select("direct_velocity")
        best_fit = evaluate_fit(development, test, axis, selected_lag, "arx", ci=True)
        results[name] = {
            "selected_lag": selected_lag,
            "best_direct_lag": direct_lag,
            "validation_r2_by_lag": scores,
            "held_out_r2_by_lag": {lag: evaluate_fit(development, test, axis, lag, "arx")["r2"] for lag in LAGS},
            "arx": best_fit,
            "instantaneous_arx": best_fit if selected_lag == 0 else evaluate_fit(
                development, test, axis, 0, "arx", ci=True
            ),
            "direct_velocity": evaluate_fit(development, test, axis, direct_lag, "direct_velocity"),
            "persistence_only": evaluate_fit(development, test, axis, 0, "persistence_only"),
            "two_action_taps": evaluate_fit(development, test, axis, 0, "two_action_taps", ci=True),
        }
    signed, cross_axis = correlations(test)
    return {
        "axes": results, "signed_correlations_by_lag": signed, "instant_action_cross_axis_r": cross_axis,
        "split_counts": {
            name: {"episodes_with_transitions": len(np.unique(split["ids"])), "kept": len(split["ids"]),
                   "candidate": split["candidate"]}
            for name, split in (("fit", train), ("validation", validate), ("held_out", test))
        },
    }


def main():
    corpus = load("corpus")
    positions = np.loadtxt(OUT / "positions.csv.gz", delimiter=",", skiprows=1, usecols=(0, 2, 3, 4))
    positions = positions[np.lexsort((positions[:, 1], positions[:, 0]))]
    assert len(positions) == corpus.offsets[-1] and np.isfinite(positions).all()
    assert np.array_equal(positions[:, 0], np.repeat(np.arange(len(corpus)), corpus.lengths))
    test_start = len(corpus) - round(len(corpus) * 0.1)
    fit_end = test_start - round(len(corpus) * 0.1)
    masks = scene_masks(corpus, fit_end)
    np.savez_compressed(OUT / "collision-masks.npz", **masks)
    groups = collect(corpus, positions, masks)
    report = {
        "fit_episode_ids": [0, fit_end - 1], "validation_episode_ids": [fit_end, test_start - 1],
        "held_out_episode_ids": [test_start, len(corpus) - 1],
        "scenes": {},
    }
    for scene, rows in groups.items():
        report["scenes"][scene] = {}
        for margin in MARGINS[scene]:
            result = run_fit(rows, margin, fit_end, test_start, len(corpus))
            report["scenes"][scene][margin] = result
            print(scene, margin, result["split_counts"]["held_out"],
                  [(axis, info["selected_lag"], info["arx"]["coefficients"], info["arx"]["r2"])
                   for axis, info in result["axes"].items()], flush=True)
    (OUT / "dynamics-fit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
