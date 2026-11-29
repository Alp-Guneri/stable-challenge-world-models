"""Test longer action histories on a common set of wall-clear transitions."""
import json
from pathlib import Path

import numpy as np

from corpus_loader import load
from fit_dynamics import SCENE_BY_LENGTH, r2, signed_distance, transition_clearance

OUT = Path(__file__).resolve().parents[2] / "corpus/experiments/action-kinematics"
MAX_LAG = 8
MARGINS = {"red_wall": 4, "green_maze": 3}


def collect(corpus, positions, masks):
    data = {scene: [] for scene in masks}
    distance = {scene: signed_distance(mask) for scene, mask in masks.items()}
    for episode in range(len(corpus)):
        start, end = corpus.offsets[episode:episode + 2]
        p = positions[start:end, 2:4]
        actions = np.asarray(corpus.actions[start:end], dtype=float)
        scene = SCENE_BY_LENGTH[len(p)]
        t = np.arange(MAX_LAG, len(p) - 1)
        clearance = transition_clearance(p, distance[scene])
        adjacent = np.minimum(clearance[t - 1], clearance[t])
        full = np.lib.stride_tricks.sliding_window_view(clearance, MAX_LAG + 1).min(axis=1)
        history = actions[t[:, None] - np.arange(MAX_LAG + 1)]
        data[scene].append({
            "episode": episode, "adjacent_clearance": adjacent, "full_history_clearance": full,
            "prior": p[t] - p[t - 1], "target": p[t + 1] - p[t], "history": history,
        })
    return data


def split(data, margin, scope, start, end):
    records = []
    for row in data:
        if start <= row["episode"] < end:
            keep = row[scope] >= margin
            records.append((np.full(keep.sum(), row["episode"]), row["prior"][keep],
                            row["target"][keep], row["history"][keep]))
    return tuple(np.concatenate(column) for column in zip(*records))


def features(data, axis, taps, fraction=None):
    prior = data[1][:, axis]
    history = data[3][:, taps, axis]
    if fraction is None:
        return np.column_stack((prior, history))
    return np.column_stack((prior, fraction * history[:, 0] + (1 - fraction) * history[:, 1]))


def run_model(dev, test, axis, taps, fraction=None):
    x = features(dev, axis, taps, fraction=fraction)
    coefficients = np.linalg.lstsq(x, dev[2][:, axis], rcond=None)[0]
    prediction = features(test, axis, taps, fraction=fraction) @ coefficients
    actual = test[2][:, axis]
    result = {
        "coefficients": coefficients.tolist(), "r2": r2(actual, prediction),
        "rmse_px_per_frame": float(np.sqrt(np.mean((actual - prediction)**2))),
    }
    return result, prediction


def paired_interval(ids, actual, simple, rich):
    episodes, inverse = np.unique(ids, return_inverse=True)
    sufficient = np.column_stack((
        np.bincount(inverse), np.bincount(inverse, weights=actual),
        np.bincount(inverse, weights=actual**2),
        np.bincount(inverse, weights=(actual - simple)**2 - (actual - rich)**2),
    ))
    rng = np.random.default_rng(19)
    draws = rng.multinomial(len(episodes), np.full(len(episodes), 1 / len(episodes)), size=2000)
    n, sums, squares, gain = (draws @ sufficient).T
    return np.quantile(gain / (squares - sums**2 / n), [0.025, 0.975]).tolist()


def evaluate(data, margin, scope, fit_end, test_start, end):
    train = split(data, margin, scope, 0, fit_end)
    validation = split(data, margin, scope, fit_end, test_start)
    dev = split(data, margin, scope, 0, test_start)
    test = split(data, margin, scope, test_start, end)
    results = {"counts": {name: [len(rows[0]), len(np.unique(rows[0]))] for name, rows in
                          (("fit", train), ("validation", validation), ("held_out", test))}, "axes": {}}
    for axis, label in enumerate(("x", "y")):
        tap_results, predictions = {}, {}
        for lag in range(MAX_LAG + 1):
            taps = list(range(lag + 1))
            validation_score = run_model(train, validation, axis, taps)[0]["r2"]
            metrics, predictions[lag] = run_model(dev, test, axis, taps)
            tap_results[lag] = {"validation_r2": validation_score, **metrics}
        selected_lag = max(tap_results, key=lambda lag: tap_results[lag]["validation_r2"])
        for lag in range(2, MAX_LAG + 1):
            tap_results[lag]["r2_gain_over_lag1_ci95"] = paired_interval(
                test[0], test[2][:, axis], predictions[1], predictions[lag],
            )
        constrained = {}
        for name, share in (("40_current_60_previous", 0.4), ("equal_weights", 0.5)):
            val = run_model(train, validation, axis, [0, 1], fraction=share)[0]["r2"]
            scores, _ = run_model(dev, test, axis, [0, 1], fraction=share)
            constrained[name] = {"validation_r2": val, **scores}
        results["axes"][label] = {
            "best_lag_on_validation": selected_lag,
            "by_max_lag": tap_results,
            "previous_action_only": run_model(dev, test, axis, [1])[0],
            "constrained": constrained,
        }
    return results


def main():
    c = load("corpus")
    positions = np.loadtxt(OUT / "positions.csv.gz", delimiter=",", skiprows=1, usecols=(0, 2, 3, 4))
    positions = positions[np.lexsort((positions[:, 1], positions[:, 0]))]
    assert np.array_equal(positions[:, 0], np.repeat(np.arange(len(c)), c.lengths))
    with np.load(OUT / "collision-masks.npz") as masks:
        data = collect(c, positions, masks)
    test_start = len(c) - round(len(c) * 0.1)
    fit_end = test_start - round(len(c) * 0.1)
    output = {}
    for scene, rows in data.items():
        output[scene] = {}
        for scope in ("adjacent_clearance", "full_history_clearance"):
            result = evaluate(rows, MARGINS[scene], scope, fit_end, test_start, len(c))
            output[scene][scope] = result
            print(scene, scope, result["counts"])
            for axis, info in result["axes"].items():
                print(axis, "best validation lag", info["best_lag_on_validation"],
                      "holdout R² by max lag", [round(x["r2"], 7) for x in info["by_max_lag"].values()])
                print("1, 2, 8-lag weights", [info["by_max_lag"][k]["coefficients"] for k in (1, 2, 8)])
                print("constrained", info["constrained"])
    (OUT / "action-history-fit.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
