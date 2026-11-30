"""Measure local metric sampling variability with frozen ONNX exports."""
import argparse
import json
import os

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd

from evaluate_stage import HORIZONS, action_negatives, fit_motion, motion_labels
from action_diagnostic import action_rank
from extract import encoder_graph, infer_clips
from proxy_eval import normalize, retrieval_hits
from proxy_runs import HERE, REPORT, ROOT, STAGE, WORK, sha, submit
from shared import CORPUS, create_split, load, windows_path, write_json

CONFIG = json.loads((HERE / "configs/numerical_calibration.json").read_text())
NUM_WORK = WORK / "numerical"


def panels(corpus, tags, actions):
    split = create_split()["episodes_by_scene"]
    screen_ids = [e for scene in split.values() for e in scene["screen"]]
    screen = (tags[:, 3] == 2) & np.isin(tags[:, 0], screen_ids)
    held = tags[:, 3] == 2
    ids, ep_idx = np.unique(tags[held, 0], return_inverse=True)
    random = np.random.default_rng(CONFIG["extra_window_seed"])
    extra, controls = [], []
    for i, episode in enumerate(ids):
        original = tags[held][ep_idx == i]
        choices = np.setdiff1d(np.arange(10, corpus.lengths[episode]-25), original[:, 1])
        for t in random.choice(choices, 4, replace=False):
            offset = int(corpus.offsets[episode] + t)
            extra.append([episode, t, original[0, 2], 2, offset])
            controls.append(corpus.actions[offset:offset+25].reshape(5, 10))
    return screen, tags[held], actions[held], np.asarray(extra), np.asarray(controls)


def retrieve_fixed(predicted, actual, episode, seed):
    rng = np.random.default_rng(seed)
    n = len(episode)
    sizes = CONFIG["fixed_candidate_sizes"]
    # One nested candidate pool per query, shared by all models and horizons.
    mask = episode[:, None] == episode[None, :]
    random = rng.random((n, n), dtype=np.float32)
    random[mask] = np.inf
    order = np.argpartition(random, sizes[-1]-2, axis=1)[:, :sizes[-1]-1]
    order = np.take_along_axis(order, np.argsort(np.take_along_axis(random, order, axis=1), axis=1), axis=1)
    rows = np.arange(n)[:, None]
    results = {size: [] for size in sizes}
    for k in range(5):
        sim = predicted[:, k] @ actual[:, k].T
        own = np.diag(sim)[:, None]
        neg = sim[rows, order]
        ahead = (neg > own) | ((neg == own) & (order < rows))
        for size in sizes:
            results[size].append(~ahead[:, :size-1].any(1))
    return {size: np.stack(hits, axis=1) for size, hits in results.items()}


def bootstrap(episode, scene, metrics):
    draws = CONFIG["episode_bootstrap_draws"]
    ids, inverse = np.unique(episode, return_inverse=True)
    rng = np.random.default_rng(CONFIG["extra_window_seed"] + 1)
    weights = np.zeros((draws, len(ids)), dtype=np.int16)
    for s in np.unique(scene):
        idx = np.isin(ids, episode[scene == s])
        n = idx.sum()
        weights[:, idx] = rng.multinomial(n, np.full(n, 1/n), size=draws)
    count = weights @ np.bincount(inverse)

    def per_episode(array):
        shape = array.shape[1:]
        flat = array.reshape(len(episode), -1).astype(float)
        sums = np.column_stack([np.bincount(inverse, weights=c) for c in flat.T])
        return (weights @ sums).reshape((draws, *shape))

    out = {}
    for name, measure in metrics.items():
        if name == "nmse":
            err, neg = (per_episode(c) for c in measure)
            out[name] = (err / np.maximum(neg, 1e-12)).mean(1)
        elif name == "motion_r2":
            target, estimate = measure
            valid = np.isfinite(target).all(-1)
            target = np.where(valid[..., None], target, 0)
            err = np.where(valid[..., None], (target-estimate)**2, 0)
            sum_y = per_episode(target)
            sum_y2 = per_episode(target**2)
            n = per_episode(valid)[..., None]
            var = np.maximum(sum_y2 - sum_y**2 / n, 1e-15)
            out[name] = (1 - per_episode(err) / var).mean(axis=(1, 2))
        else:
            sample = per_episode(measure) / count[:, None]
            out[name] = (np.sqrt(sample) if name.endswith("_rmse") else sample).mean(1)
    return out


def session(path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = min(6, len(os.sched_getaffinity(0)))
    opts.inter_op_num_threads = 1
    ort_args = dict(sess_options=opts, providers=["CPUExecutionProvider"])
    full = ort.InferenceSession(str(path), **ort_args)
    try:
        enc = ort.InferenceSession(encoder_graph(onnx.load(path), False), **ort_args)
    except (AssertionError, ort.capi.onnxruntime_pybind11_state.Fail, ort.capi.onnxruntime_pybind11_state.InvalidGraph):
        enc = None
    return full, enc


def run(model, path, evaluation):
    data = load(CORPUS)
    with np.load(windows_path()) as window:
        tags, actions = window["tags"], window["actions"]
    screen, held, held_actions, extra, extra_actions = panels(data, tags, actions)
    full, enc = session(path)
    all_tags = np.vstack([held, extra])
    times = all_tags[:, -1]
    all_actions = np.vstack([held_actions, extra_actions])
    unique, indices = np.unique((times[:, None] + HORIZONS).ravel(), return_inverse=True)
    if enc is None:
        encoded = infer_clips(full, data.frames, unique, np.zeros((len(unique), 5, 10), np.float32))[0][:, 0]
    else:
        encoded = infer_clips(enc, data.frames, unique)[0][:, 0]
    actual = encoded[indices].reshape(len(times), 5, -1)
    predicted = infer_clips(full, data.frames, times, all_actions)[0][:, 1:]
    predicted_unit, actual_unit = normalize(predicted), normalize(actual)
    n = len(held)
    subsets = {"original_all_holdout": np.arange(n), "extra_all_holdout": n + np.arange(n),
               "all_holdout_8_windows": np.arange(n*2)}
    report, draws = [], {}
    for name, idx in subsets.items():
        cohort = all_tags[idx]
        hits = retrieve_fixed(predicted_unit[idx], actual_unit[idx], cohort[:, 0], CONFIG["candidate_pool_seed"])
        for size, hit in hits.items():
            detail = bootstrap(cohort[:, 0], cohort[:, 2], {"top1": hit})["top1"]
            report.append(dict(id=model, panel=name, candidate_count=size, episodes=len(np.unique(cohort[:, 0])),
                               windows=len(cohort), top1=hit.mean(), bootstrap_sd=detail.std(ddof=1)))
            if name == "all_holdout_8_windows" and size == CONFIG["fixed_candidate_sizes"][-1]:
                draws["top1_expanded"] = detail
    screen_idx = np.flatnonzero(screen[tags[:, 3] == 2])
    cohort = held[screen_idx]
    z, truth = predicted[screen_idx], actual[screen_idx]
    u, v = predicted_unit[screen_idx], actual_unit[screen_idx]
    episode, scene = cohort[:, 0], cohort[:, 2]
    hits = np.column_stack([retrieval_hits(u[:, k], v[:, k], episode) for k in range(5)])
    controls = held_actions[screen_idx]
    alternatives = [normalize(infer_clips(full, data.frames, cohort[:, -1], controls[i])[0][:, 1:])
                    for i in action_negatives(scene, episode)]
    ranks, _ = action_rank(u, v, alternatives)
    fit = tags[tags[:, 3] == 0]
    fit_actions = actions[tags[:, 3] == 0]
    selected = np.unique(fit[:, 0], return_index=True)[1]
    fit_times = fit[selected, -1]
    fit_z = infer_clips(full, data.frames, fit_times, fit_actions[selected])[0][:, 1:]
    motion_pred = fit_motion(fit_z, motion_labels(data.frames, fit_times), z)
    targets = motion_labels(data.frames, cohort[:, -1])
    metric_input = dict(top1=hits, nmse=(((z-truth)**2).sum(-1), ((z-np.roll(truth, 1, axis=0))**2).sum(-1)),
                        action_top1=ranks == 1, motion_r2=(targets, motion_pred))
    details = evaluation / "details.npz"
    if details.exists():
        with np.load(details) as cache:
            np.testing.assert_array_equal(cache["episode"], episode)
            metric_input["predicted_velocity_mlp_rmse"] = cache["velocity_squared_error"]
    content = bootstrap(episode, scene, metric_input)
    anchors = [pd.read_csv(STAGE / "evaluation/screen" / key / "metrics.csv").query("paths=='all' and scene=='pooled'")
               [["top1", "motion_r2"]].mean() for key in ("floor", "reference_anchor")]
    lo, hi = anchors
    content["blend"] = sum((content[col] - lo[col])/(hi[col]-lo[col]) for col in lo.index)/2
    draws.update(content)
    expected = pd.read_csv(evaluation / "metrics.csv").query("paths=='all' and scene=='pooled'")
    np.testing.assert_allclose(hits.mean(0), expected.top1, rtol=0, atol=1e-12)
    np.testing.assert_allclose((ranks == 1).mean(0), expected.action_top1, rtol=0, atol=1e-12)
    report.append(dict(id=model, panel="campaign_screen", candidate_count=len(episode)-3, episodes=len(np.unique(episode)),
                       windows=len(episode), top1=hits.mean(), bootstrap_sd=content["top1"].std(ddof=1)))
    output = NUM_WORK / "measurement" / model
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(report).to_csv(output / "windows.csv", index=False)
    np.savez_compressed(output / "draws.npz", **draws)
    write_json(output / "provenance.json", {"id": model, "sha256": sha(path), "campaign_windows_sha256": sha(windows_path()),
                                          "motion_r2": "mean of separate x and y R2, matching campaign"})


def dispatch():
    official = pd.read_csv(REPORT / "official_mapping.csv")
    candidates = pd.read_csv(REPORT / "inventory.csv").set_index("id")
    frozen = json.loads((REPORT / "frozen_selection.json").read_text())
    ids = list(dict.fromkeys([*official.id, *frozen["finalists"], "F2_40000"]))
    jobs = {i: submit(f"measure_{i}", ["--measure-numerical", i, candidates.loc[i, "artifact"],
                                     candidates.loc[i, "screen_evaluation"]]) for i in ids}
    write_json(NUM_WORK / "measurement_jobs.json", jobs)
    print(jobs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", nargs=3)
    args = parser.parse_args()
    if args.run:
        run(args.run[0], ROOT / args.run[1], ROOT / args.run[2])
    else:
        dispatch()
