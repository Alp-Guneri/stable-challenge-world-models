"""Estimate image-space positions from sprite colors and compare them with raw actions."""
import gzip
import json
from pathlib import Path

import numpy as np

from corpus_loader import load


OUT = Path(__file__).resolve().parents[2] / "corpus/experiments/action-kinematics"
THRESHOLDS = (12, 30)
LAGS = range(-3, 6)
QUANTITIES = ("current_position", "next_position", "displacement", "acceleration")


def track(frames, rgb_channel, threshold):
    other_channels = [channel for channel in range(3) if channel != rgb_channel]
    chroma = frames[..., rgb_channel].astype(np.int16) - frames[..., other_channels].max(axis=-1)
    weights = np.maximum(chroma - threshold, 0)
    x_mass = weights.sum(axis=1)
    y_mass = weights.sum(axis=2)
    mass = x_mass.sum(axis=1)
    x = x_mass @ np.arange(frames.shape[2])
    y = y_mass @ np.arange(frames.shape[1])
    return np.divide(np.stack((x, y), axis=-1), mass[:, None],
                     out=np.full((len(frames), 2), np.nan), where=mass[:, None] > 0)


def moments(action, value):
    valid = np.isfinite(action) & np.isfinite(value)
    x = np.where(valid, action, 0.0)
    y = np.where(valid, value, 0.0)
    return np.stack((valid.sum(0), x.sum(0), y.sum(0), (x*x).sum(0), (y*y).sum(0), (x*y).sum(0)))


def pearson(stats):
    n, sx, sy, sx2, sy2, sxy = np.moveaxis(stats, -2, 0)
    return (sxy - sx*sy/n) / np.sqrt((sx2 - sx*sx/n) * (sy2 - sy*sy/n))


def paired_lag(a, q, lag):
    if lag > 0:
        return a[:-lag], q[lag:]
    if lag < 0:
        return a[-lag:], q[:lag]
    return a, q


def episode_stats(p, a):
    aligned_action = a[1:-1]
    delta = np.diff(p, axis=0)
    velocity = delta[1:]
    acceleration = np.diff(delta, axis=0)
    candidates = (p[1:-1], p[2:], velocity, acceleration)
    direct = np.stack([moments(aligned_action, q) for q in candidates])
    lagged = np.stack([
        np.stack([moments(*paired_lag(aligned_action, q, lag)) for lag in LAGS])
        for q in (velocity, acceleration)
    ])

    # Same raw action paired with prior and subsequent displacement for a simple dynamics fit.
    previous = delta[:-1]
    valid = np.isfinite(previous).all(axis=1) & np.isfinite(velocity).all(axis=1)
    regressors = np.column_stack((np.ones(len(previous)), previous, aligned_action))[valid]
    response = velocity[valid]
    block_delta = p[5:] - p[:-5]
    block_action = np.lib.stride_tricks.sliding_window_view(a[:-1], 5, axis=0).sum(axis=-1)
    block_stats = moments(block_action, block_delta)
    return direct, lagged, regressors, response, block_stats


def analysis(records, threshold, seed=91):
    results = {}
    for scene, entries in records.items():
        track_index = THRESHOLDS.index(threshold)
        processed = [episode_stats(item[1][track_index], item[2]) for item in entries]
        direct = np.stack([p[0] for p in processed])
        r = pearson(direct.sum(axis=0))
        lagged = pearson(np.sum([p[1] for p in processed], axis=0))

        result = {
            "episodes": len(entries),
            "frames": sum(len(row[2]) for row in entries),
            "tracked_frames": sum(int(np.isfinite(row[1][track_index]).all(axis=1).sum()) for row in entries),
            "aligned_pairs_per_axis": direct[:, 2, 0, :].sum(axis=0).astype(int).tolist(),
            "pearson_r_xy": dict(zip(QUANTITIES, r.tolist())),
            "mean_abs_r": dict(zip(QUANTITIES, np.abs(r).mean(axis=1).tolist())),
            "lag_mean_abs_r": {
                name: dict(zip(LAGS, np.abs(scores).mean(axis=1).tolist()))
                for name, scores in zip(("displacement", "acceleration"), lagged)
            },
            "five_step_action_sum_vs_displacement_r_xy": pearson(np.sum([p[4] for p in processed], axis=0)).tolist(),
        }

        rng = np.random.default_rng(seed)
        counts = rng.multinomial(len(entries), np.full(len(entries), 1/len(entries)), size=1500)
        boot_r = pearson((counts @ direct.reshape(len(entries), -1)).reshape((-1, *direct.shape[1:])))
        boot_mean = np.abs(boot_r).mean(axis=2)
        result["mean_abs_r_ci95"] = dict(zip(QUANTITIES, np.quantile(boot_mean, [0.025, 0.975], axis=0).T.tolist()))
        result["displacement_minus_acceleration_ci95"] = np.quantile(boot_mean[:, 2] - boot_mean[:, 3],
                                                                    [0.025, 0.975]).tolist()

        # Fit on disjoint episodes and report conditional contributions out of sample.
        train_index = set(rng.permutation(len(entries))[: int(0.8 * len(entries))])

        def stack(part):
            group = [entry for idx, entry in enumerate(processed) if (idx in train_index) == part]
            return np.concatenate([p[2] for p in group]), np.concatenate([p[3] for p in group])

        x_train, y_train = stack(True)
        x_test, y_test = stack(False)
        regressions = {}
        for name, columns in {
            "prior_displacement": [0, 1, 2],
            "action": [0, 3, 4],
            "both": [0, 1, 2, 3, 4],
        }.items():
            beta = np.linalg.lstsq(x_train[:, columns], y_train, rcond=None)[0]
            residuals = y_test - x_test[:, columns] @ beta
            r2 = 1 - (residuals**2).sum(axis=0) / ((y_test - y_test.mean(axis=0))**2).sum(axis=0)
            regressions[name] = {"test_r2_xy": r2.tolist(), "coefficients": beta.tolist()}

        result["next_displacement_regression"] = regressions
        results[scene] = result
    return results


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    corpus = load("corpus")
    records = {"red_wall": [], "green_maze": []}
    for eid in range(len(corpus)):
        frames, actions = corpus.episode(eid)
        chroma = frames[0].max(axis=-1) - frames[0].min(axis=-1)
        red = np.median(chroma) < 20
        color = 0 if red else 1
        scene = "red_wall" if red else "green_maze"
        positions = [track(frames, color, threshold) for threshold in THRESHOLDS]
        records[scene].append((eid, positions, actions.astype(float)))
        if (eid + 1) % 400 == 0:
            print(f"Tracked {eid + 1} of {len(corpus)} episodes", flush=True)

    with gzip.open(OUT / "positions.csv.gz", "wt") as f:
        f.write("episode,scene,step,x_pixels,y_pixels,action_x,action_y\n")
        for scene, group in records.items():
            for eid, positions, actions in group:
                for step, (point, action) in enumerate(zip(positions[0], actions)):
                    f.write(f"{eid},{scene},{step},{point[0]:.5f},{point[1]:.5f},{action[0]:.8g},{action[1]:.8g}\n")

    result = {str(threshold): analysis(records, threshold) for threshold in THRESHOLDS}
    (OUT / "correlations.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for threshold, scenes in result.items():
        for scene, stats in scenes.items():
            print(threshold, scene, json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
