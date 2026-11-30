"""Separate screening and confirmation evaluation using only development episodes to fit probes."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
from sklearn.linear_model import Ridge

from shared import ANCHORS, CACHE, CORPUS, SEED, STAGE, create_split, load, windows_path, write_json
from action_diagnostic import action_rank, reorder_controls
from data import RESULT, SCENES
from extract import encoder_graph, infer_clips
from probe import Readouts, score
from proxy_eval import motion_xy, normalize, retrieval_hits

HORIZONS = np.arange(1, 6) * 5
MIN_WINDOWS, MIN_EPISODES = 20, 10


def motion_labels(frames, times):
    labels = []
    endpoints = times[:, None] + HORIZONS
    for part in np.array_split(endpoints, max(1, len(endpoints) // 32)):
        labels.append(motion_xy(frames[part.ravel()-5], frames[part.ravel()]).reshape(len(part), 5, 2))
    return np.concatenate(labels)


def action_negatives(scene, episode):
    candidates = np.empty((7,len(episode)), int)
    rng = np.random.default_rng(SEED + 7)
    for s in np.unique(scene):
        where = np.flatnonzero(scene == s)
        offsets = 4 * rng.choice(np.arange(1, len(where)//4), size=7, replace=False)
        for row, offset in enumerate(offsets):
            candidates[row,where] = np.roll(where,offset)
    assert np.all(episode[candidates] != episode)
    return candidates


def fit_motion(train, y, test):
    predictions = []
    for k in range(5):
        mask = np.isfinite(y[:,k]).all(1)
        x = train[mask,k]
        center = x.mean(axis=0)
        scale = x.std(axis=0).clip(min=1e-6)
        ridge = Ridge(alpha=1.0).fit((x-center)/scale, y[mask,k])
        predictions.append(ridge.predict((test[:,k]-center)/scale))
    return np.stack(predictions,axis=1)


def load_cached(model_hash):
    for meta in RESULT.glob("*_checkpoint.json"):
        if json.loads(meta.read_text())["sha256"] == model_hash:
            return CACHE / (meta.name.removesuffix("_checkpoint.json") + ".npz")
    return None


def assess(path, name, split_name, output, frozen_source=None, proxy_diagnostics_only=False, inference=None):
    start = time.monotonic()
    split = create_split()
    episodes = np.concatenate([split["episodes_by_scene"][s][split_name] for s in SCENES])
    with np.load(windows_path()) as w:
        tags, labels, actions, clear = [w[k] for k in ("tags","state","actions","clear")]
    test_rows = np.flatnonzero(np.isin(tags[:,0], episodes))
    fit_rows = np.flatnonzero(tags[:,3] == 0)
    validation_rows = np.flatnonzero(tags[:,3] == 1)
    dev_rows = np.r_[fit_rows,validation_rows]
    assert not np.intersect1d(tags[dev_rows,0], tags[test_rows,0]).size
    ep_ids, _, scene = tags[test_rows,:3].T
    t = tags[:,-1]
    frames = load(CORPUS).frames
    threads = min(6,len(os.sched_getaffinity(0)))
    torch.set_num_threads(2)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    full = ort.InferenceSession(str(path),opts,providers=["CPUExecutionProvider"]) if inference is None else None
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    cached_path = load_cached(hashlib.sha256(frozen_source.read_bytes()).hexdigest() if frozen_source else checksum)
    extraction_start = time.monotonic()

    def rollout(rows, controls):
        if inference is not None:
            return inference(t[rows], controls)
        return infer_clips(full, frames, t[rows], controls)[0]

    if cached_path and cached_path.exists():
        with np.load(cached_path) as cache:
            current_dev = cache["current"][dev_rows]
            selected = np.searchsorted(np.flatnonzero(tags[:,3] == 2), test_rows)
            current = cache["current"][test_rows]
            truth, pred = cache["truth"][selected], cache["rollout"][selected]
        if frozen_source:
            from_encoder = rollout(test_rows,actions[test_rows])
            np.testing.assert_allclose(current,from_encoder[:,0],rtol=2e-4,atol=2e-4)
            pred = from_encoder[:,1:]
    else:
        times = np.r_[t[dev_rows], t[test_rows], (t[test_rows,None]+HORIZONS).ravel()]
        unique, inverse = np.unique(times,return_inverse=True)
        if inference is not None:
            encoded = inference(unique)
        else:
            try:
                enc = ort.InferenceSession(encoder_graph(onnx.load(path),False),opts,providers=["CPUExecutionProvider"])
            except (AssertionError,ort.capi.onnxruntime_pybind11_state.Fail,
                    ort.capi.onnxruntime_pybind11_state.InvalidGraph):
                enc = None
            if enc is None:
                null_actions = np.zeros((len(unique),5,10),np.float32)
                encoded = infer_clips(full,frames,unique,null_actions)[0][:,0]
            else:
                encoded = infer_clips(enc,frames,unique)[0][:,0]
        encoded = encoded[inverse]
        current_dev = encoded[:len(dev_rows)]
        current, truth = np.split(encoded[len(dev_rows):],[len(test_rows)])
        truth = truth.reshape(len(test_rows),5,-1)
        full_pred = rollout(test_rows,actions[test_rows])
        np.testing.assert_allclose(current,full_pred[:,0],rtol=2e-4,atol=2e-4)
        pred = full_pred[:,1:]
    assert all(np.isfinite(z).all() for z in (current_dev,current,truth,pred))
    extraction_seconds = time.monotonic()-extraction_start

    action_start = time.monotonic()
    expected = normalize(truth)
    distractors = action_negatives(scene,ep_ids)
    controls = actions[test_rows]
    normalized_pred = normalize(pred)
    alternatives = [normalize(rollout(test_rows, controls[idx])[:,1:]) for idx in distractors]
    ranks, true_cosine = action_rank(normalized_pred,expected,alternatives)
    shuffled = normalize(rollout(test_rows,reorder_controls(controls))[:,1:])
    beats_order = true_cosine > (shuffled*expected).sum(-1)
    action_seconds = time.monotonic()-action_start
    if proxy_diagnostics_only:
        from proxy_diagnostics import diagnose
        output.mkdir(parents=True, exist_ok=True)
        diagnose(output, checksum, split_name, current, pred, truth, ep_ids, scene,
                 labels[test_rows], clear[test_rows,1:], controls, alternatives, shuffled,
                 lambda actions: rollout(test_rows, actions)[:,1:])
        return

    # Use one deterministic, already sampled window per probe-fit episode for the historical motion target.
    motion_fit = fit_rows[np.unique(tags[fit_rows,0],return_index=True)[1]]
    motion_start = time.monotonic()
    motion_fit_z = rollout(motion_fit,actions[motion_fit])[:,1:]
    motion_target = motion_labels(frames,t[test_rows])
    motion_pred = fit_motion(motion_fit_z,motion_labels(frames,t[motion_fit]),pred)
    motion_seconds = time.monotonic()-motion_start

    probe_start = time.monotonic()
    state_dims = [0,3] # centroid (px) and instantaneous one-step velocity proxy (px/step)
    physical = {method: {key: np.empty((len(test_rows),5,4),np.float32) for key in ("encoded","predicted")}
                for method in ("ridge","mlp")}
    positions_now = {key: np.empty((len(test_rows),2),np.float32) for key in physical}
    selections = {}
    for i,s in enumerate(SCENES):
        fit = (tags[dev_rows,2] == i) & (tags[dev_rows,3] == 0)
        val = (tags[dev_rows,2] == i) & (tags[dev_rows,3] == 1)
        loc = scene == i
        y = labels[dev_rows,0][:,state_dims].reshape(len(dev_rows),4)
        probe = Readouts(current_dev[fit], y[fit], current_dev[val], y[val])
        selections[s] = {"ridge_alpha":probe.alphas,"mlp_epoch":probe.epochs}
        for method,decoded in probe.predict(current[loc]).items():
            positions_now[method][loc] = decoded[:,:2]
        for key,latent in (("encoded",truth),("predicted",pred)):
            for method,decoded in probe.predict(latent[loc].reshape(-1,latent.shape[-1])).items():
                physical[method][key][loc] = decoded.reshape(loc.sum(),5,4)
    probe_seconds = time.monotonic()-probe_start

    rows, retrieval_by_horizon, within_by_horizon = [], [], []
    for k,horizon in enumerate(HORIZONS):
        u,v = normalized_pred[:,k],expected[:,k]
        mixed_hits = retrieval_hits(u,v,ep_ids)
        within_hits = retrieval_hits(u,v,ep_ids,candidate_group=scene)
        retrieval_by_horizon.append(mixed_hits)
        within_by_horizon.append(within_hits)
        own_sq = ((pred[:,k]-truth[:,k])**2).sum(1)
        target_now = labels[test_rows,0,0]
        targets = labels[test_rows,k+1]
        for sid,scene_name in [(-1,"pooled"),*enumerate(SCENES)]:
            loc = np.flatnonzero((scene == sid) if sid >= 0 else np.ones(len(scene),bool))
            negatives = ((pred[loc,k]-np.roll(truth[loc,k],1,axis=0))**2).sum(1)
            independent = ((pred[loc,k]-np.roll(truth[loc,k],4,axis=0))**2).sum(1)
            for paths,mask in (("all",np.ones(len(loc),bool)),("wall_clear",clear[test_rows[loc],k+1])):
                idx = loc[mask]
                n, n_episodes = len(idx),len(np.unique(ep_ids[idx]))
                row = dict(scene=scene_name,paths=paths,horizon=int(horizon),windows=n,episodes=n_episodes,
                           mixed_candidates=len(scene)-3,
                           within_candidates=(len(loc)-3 if sid>=0 else None),
                           sufficient=n>=MIN_WINDOWS and n_episodes>=MIN_EPISODES)
                if row["sufficient"]:
                    valid = idx[np.isfinite(motion_target[idx,k]).all(1)]
                    row.update(top1=mixed_hits[idx].mean(),top1_within=within_hits[idx].mean(),
                               nmse=own_sq[idx].mean()/max(negatives[mask].mean(),1e-12),
                               nmse_other_episode=own_sq[idx].mean()/max(independent[mask].mean(),1e-12),
                               action_top1=(ranks[idx,k] == 1).mean(),action_mrr=(1/ranks[idx,k]).mean(),
                               action_beats_reordered=beats_order[idx,k].mean(),motion_windows=len(valid))
                    if len(valid)>=MIN_WINDOWS and len(np.unique(ep_ids[valid]))>=MIN_EPISODES:
                        row["motion_r2"] = score(motion_target[valid,k],motion_pred[valid,k])["r2"]
                    for method,values in physical.items():
                        for key,decoded in values.items():
                            p = decoded[idx,k,:2]
                            v_hat = decoded[idx,k,2:]
                            row[f"{key}_position_{method}_rmse"] = score(targets[idx,0],p)["rmse_2d"]
                            row[f"{key}_velocity_{method}_rmse"] = score(targets[idx,3],v_hat)["rmse_2d"]
                            row[f"{key}_displacement_{method}_rmse"] = score(
                                targets[idx,0]-target_now[idx],p-positions_now[method][idx])["rmse_2d"]
                rows.append(row)
    output.mkdir(parents=True,exist_ok=True)
    table = pd.DataFrame(rows)
    temporary = output/"metrics.partial"
    table.to_csv(temporary,index=False)
    temporary.replace(output/"metrics.csv")
    decoded_position = physical["mlp"]["predicted"][:,:,:2]
    decoded_velocity = physical["mlp"]["predicted"][:,:,2:]
    actual_position = labels[test_rows,1:,0]
    actual_displacement = actual_position-labels[test_rows,0,0][:,None]
    predicted_displacement = decoded_position-positions_now["mlp"][:,None]
    encoded_position = physical["mlp"]["encoded"][:,:,:2]
    encoded_velocity = physical["mlp"]["encoded"][:,:,2:]
    np.savez_compressed(output/"details.npz",episode=ep_ids,scene=scene,clear=clear[test_rows,1:],
                        retrieval_hits=np.stack(retrieval_by_horizon,axis=1),
                        within_retrieval_hits=np.stack(within_by_horizon,axis=1),
                        position_squared_error=((decoded_position-actual_position)**2).sum(-1),
                        velocity_squared_error=((decoded_velocity-labels[test_rows,1:,3])**2).sum(-1),
                        displacement_squared_error=((predicted_displacement-actual_displacement)**2).sum(-1),
                        encoded_position_squared_error=((encoded_position-actual_position)**2).sum(-1),
                        encoded_velocity_squared_error=((encoded_velocity-labels[test_rows,1:,3])**2).sum(-1))
    meta = {"model":name,"checkpoint":str(path),"sha256":checksum,"split":split_name,"device":"CPU",
            "threads":threads,"cached_latents":bool(cached_path and cached_path.exists()),
            "extraction_seconds":extraction_seconds,"motion_seconds":motion_seconds,
            "action_seconds":action_seconds,"probe_seconds":probe_seconds,"elapsed_seconds":time.monotonic()-start,
            "probe_selections":selections}
    write_json(output/"evaluation.json",meta)
    print(meta,flush=True)


def add_blend(group_dir):
    floor = pd.read_csv(group_dir/"floor/metrics.csv")
    anchor = pd.read_csv(group_dir/"reference_anchor/metrics.csv")
    keys = ["scene","paths","horizon"]
    metrics = ["top1","motion_r2"]
    lo, hi = [table.set_index(keys)[metrics] for table in (floor,anchor)]

    def blend(x, lower, upper):
        span = upper-lower
        return ((x-lower)/span.where(span>0)).mean(axis=1,skipna=False)

    summaries = []
    for path in sorted(group_dir.glob("*/metrics.csv")):
        values = pd.read_csv(path).set_index(keys)
        values["blend_50_50"] = blend(values[metrics],lo,hi)
        values.to_csv(path.with_name("with_blend.csv"))
        groups = ["scene","paths"]
        avg = values.groupby(level=groups).mean(numeric_only=True)
        avg["available_horizons"] = values.groupby(level=groups).top1.count()
        avg["blend_50_50"] = blend(avg[metrics],lo.groupby(level=groups).mean(),hi.groupby(level=groups).mean()).where(
            avg["available_horizons"] == 5)
        avg["model"] = path.parent.name
        summaries.append(avg)
    pd.concat(summaries).to_csv(group_dir/"summary.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("model",nargs="?")
    parser.add_argument("--split",choices=["screen","confirm"],default="screen")
    parser.add_argument("--output-root",type=Path,default=STAGE/"evaluation")
    parser.add_argument("--frozen-source",type=Path)
    parser.add_argument("--proxy-diagnostics-only", action="store_true")
    args = parser.parse_args()
    directory = args.output_root / args.split
    if args.name == "blend":
        add_blend(directory)
    else:
        model = Path(args.model).resolve() if args.model else ANCHORS[args.name]
        assess(model,args.name,args.split,directory/args.name,args.frozen_source,args.proxy_diagnostics_only)
