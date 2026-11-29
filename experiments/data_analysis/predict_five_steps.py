"""Compare five-frame displacement prediction with and without short-horizon state."""
import csv
import gzip
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

from corpus_loader import load
from fit_dynamics import signed_distance, transition_clearance


OUT = Path(__file__).resolve().parents[2] / "corpus/experiments/action-kinematics"
STEP = 5
MARGINS = {"red_wall": 4, "green_maze": 3}
FEATURES = {
    "frames_and_actions": np.arange(16),
    "plus_velocity": np.arange(18),
    "plus_previous_action": np.r_[0:16, 18:20],
    "plus_both": np.arange(20),
}


def collect(corpus, positions, masks):
    scenes = {scene: [] for scene in masks}
    distance = {scene: signed_distance(masks[scene]) for scene in scenes}
    for episode in range(len(corpus)):
        start, end = corpus.offsets[episode:episode + 2]
        p, actions = positions[start:end, 2:4], np.asarray(corpus.actions[start:end], dtype=float)
        t = np.arange(2 * STEP, len(p) - STEP)
        sampled_pixels = corpus.frames[start + 2 * STEP:end - STEP, 4::8, 4::8]
        chroma = np.median(sampled_pixels.max(axis=-1) - sampled_pixels.min(axis=-1), axis=(1, 2))
        maze = chroma >= 20
        assert np.all(maze == maze[0]), "scene appearance changed within an episode"
        scene = "green_maze" if maze[0] else "red_wall"
        history = (p[t - STEP] - p[t - 2 * STEP]) / STEP
        recent = (p[t] - p[t - STEP]) / STEP
        action_block = actions[t[:, None] + np.arange(STEP)].reshape(len(t), -1)
        velocity = p[t] - p[t - 1]
        previous_action = actions[t - 1]
        x = np.column_stack((p[t], history, recent, action_block, velocity, previous_action))
        target = p[t + STEP] - p[t]
        clearance = transition_clearance(p, distance[scene])
        adjacent = np.lib.stride_tricks.sliding_window_view(clearance, STEP + 1)[t - 1].min(axis=1)
        whole = np.lib.stride_tricks.sliding_window_view(clearance, 3 * STEP)[t - 2 * STEP].min(axis=1)
        tags = np.column_stack((np.full(len(t), episode), t, adjacent >= MARGINS[scene], whole >= MARGINS[scene]))
        scenes[scene].append((tags, x, target))
    return {scene: tuple(np.concatenate(column) for column in zip(*rows)) for scene, rows in scenes.items()}


def subset(data, mask):
    return tuple(column[mask] for column in data)


def linear(train, test, columns):
    x = train[1][:, columns]
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 1e-6)
    z = (x - center) / scale
    with_intercept = np.column_stack((np.ones(len(z)), z))
    coefficients = np.linalg.lstsq(with_intercept, train[2], rcond=None)[0]
    zt = (test[1][:, columns] - center) / scale
    return np.column_stack((np.ones(len(zt)), zt)) @ coefficients


def nonlinear(train, validation, test, include_oracle, seed, device):
    torch.manual_seed(seed)
    x = train[1]
    mean, scale = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-6)
    output_mean = train[2].mean(0)
    output_scale = np.maximum(train[2].std(0), 1e-6)

    def arrays(data):
        values = (data[1] - mean) / scale
        if not include_oracle:
            values[:, 16:] = 0
        targets = (data[2] - output_mean) / output_scale
        return (torch.as_tensor(values, device=device, dtype=torch.float32),
                torch.as_tensor(targets, device=device, dtype=torch.float32))

    train_x, train_y = arrays(train)
    val_x, val_y = arrays(validation)
    test_x, _ = arrays(test)
    model = nn.Sequential(nn.Linear(20, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 2)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=35, eta_min=0.0001)
    generator = torch.Generator(device=device).manual_seed(seed)
    best, best_state, best_epoch = float("inf"), None, None
    for epoch in range(1, 36):
        for batch in torch.randperm(len(train_x), device=device, generator=generator).split(1024):
            prediction = model(train_x[batch])
            loss = (prediction - train_y[batch]).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        scheduler.step()
        with torch.no_grad():
            mse = (model(val_x) - val_y).square().mean().item()
        if mse < best:
            best, best_epoch = mse, epoch
            best_state = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
    model.load_state_dict(best_state)
    with torch.no_grad():
        prediction = model(test_x).cpu().numpy() * output_scale + output_mean
    return prediction, best_epoch


def calculate(y, pred):
    squared = (y - pred)**2
    r2_axis = 1 - squared.sum(axis=0) / np.square(y - y.mean(axis=0)).sum(axis=0)
    return {
        "r2_xy": r2_axis.tolist(),
        "rmse_xy": np.sqrt(squared.mean(axis=0)).tolist(),
        "rmse_2d": float(np.sqrt(squared.sum(axis=1).mean())),
        "mean_distance_error": float(np.sqrt(squared.sum(axis=1)).mean()),
    }


def paired_reduction(ids, y, baseline, augmented):
    episodes, inverse = np.unique(ids, return_inverse=True)
    summary = np.column_stack((
        np.bincount(inverse, weights=np.square(y - baseline).sum(axis=1)),
        np.bincount(inverse, weights=np.square(y - augmented).sum(axis=1)),
    ))
    rng = np.random.default_rng(23)
    draws = rng.multinomial(len(episodes), np.full(len(episodes), 1 / len(episodes)), size=2000)
    boot = draws @ summary
    reduction = 1 - np.sqrt(boot[:, 1] / boot[:, 0])
    return np.quantile(reduction, (0.025, 0.975)).tolist()


def describe(data, predictions):
    scores = {name: calculate(data[2], pred) for name, pred in predictions.items()}
    ids = data[0][:, 0].astype(int)
    return {
        "windows": len(ids), "episodes": len(np.unique(ids)), "metrics": scores,
        "paired_rmse_reduction_ci95": paired_reduction(
            ids, data[2], predictions["frames_and_actions"], predictions["plus_both"]
        ),
    }


def main():
    torch.set_num_threads(min(4, len(os.sched_getaffinity(0))))
    device = torch.device("cpu")
    print("MLP device", device, flush=True)
    c = load("corpus")
    p = np.loadtxt(OUT / "positions.csv.gz", delimiter=",", skiprows=1, usecols=(0, 2, 3, 4))
    p = p[np.lexsort((p[:, 1], p[:, 0]))]
    assert np.array_equal(p[:, 0], np.repeat(np.arange(len(c)), c.lengths))
    assert np.isfinite(p).all()
    with np.load(OUT / "collision-masks.npz") as masks:
        scenes = collect(c, p, masks)
    test_start = len(c) - round(len(c) * 0.1)
    validation_start = test_start - round(len(c) * 0.1)
    report = {
        "fit_episode_ids": [0, validation_start - 1], "validation_episode_ids": [validation_start, test_start - 1],
        "held_out_episode_ids": [test_start, len(c) - 1], "scenes": {},
    }
    with gzip.open(OUT / "five-step-predictions.csv.gz", "wt", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["scene", "episode", "t", "wall_clear", "full_history_clear",
                         "actual_dx", "actual_dy", "mlp_frames_dx", "mlp_frames_dy", "mlp_extra_dx", "mlp_extra_dy",
                         "linear_frames_dx", "linear_frames_dy", "linear_extra_dx", "linear_extra_dy"])
        for scene, data in scenes.items():
            ids = data[0][:, 0]
            clear = data[0][:, 2].astype(bool)
            fit = subset(data, ids < validation_start)
            val = subset(data, (ids >= validation_start) & (ids < test_start))
            test = subset(data, ids >= test_start)
            clean_train = subset(data, (ids < test_start) & clear)
            clean_test = subset(data, (ids >= test_start) & clear)

            linear_predictions = {name: linear(clean_train, clean_test, cols) for name, cols in FEATURES.items()}
            print(scene, "wall-clear linear", len(clean_test[0]),
                  {n: round(calculate(clean_test[2], pred)["rmse_2d"], 5) for n, pred in linear_predictions.items()},
                  flush=True)
            mlp_predictions, seeds = {}, {}
            for name in ("frames_and_actions", "plus_both"):
                runs = []
                for seed in (0, 1):
                    pred, epoch = nonlinear(fit, val, test, name == "plus_both", seed, device)
                    runs.append(pred)
                    print(scene, name, "seed", seed, "epoch", epoch,
                          "all-window RMSE", round(calculate(test[2], pred)["rmse_2d"], 4), flush=True)
                mlp_predictions[name] = np.mean(runs, axis=0)
                seeds[name] = [calculate(test[2], run) for run in runs]

            test_clear = test[0][:, 2].astype(bool)
            full_clear = clean_test[0][:, 3].astype(bool)
            report["scenes"][scene] = {
                "clearance_px": MARGINS[scene], "linear_wall_clear": describe(clean_test, linear_predictions),
                "linear_full_history_clear": describe(subset(clean_test, full_clear),
                                                       {n: p[full_clear] for n, p in linear_predictions.items()}),
                "mlp_all": describe(test, mlp_predictions),
                "mlp_wall_clear": describe(subset(test, test_clear),
                                             {n: p[test_clear] for n, p in mlp_predictions.items()}),
                "mlp_seed_metrics": seeds,
            }
            by_window = {tuple(tags[:2].astype(int)): np.r_[b, a] for tags, b, a in
                         zip(clean_test[0], linear_predictions["frames_and_actions"], linear_predictions["plus_both"])}
            for tags, target, base, extra in zip(test[0], test[2], mlp_predictions["frames_and_actions"],
                                                mlp_predictions["plus_both"]):
                clean_linear = by_window.get(tuple(tags[:2].astype(int)), [""] * 4)
                writer.writerow([scene, *tags.astype(int), *target, *base, *extra, *clean_linear])
    (OUT / "five-step-prediction.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
