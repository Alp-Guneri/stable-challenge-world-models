"""Build one shared episode/window manifest and sprite-based diagnostic labels."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt, label, map_coordinates

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from corpus_loader import load

CFG = json.loads((HERE / "config.json").read_text())
CACHE = ROOT / "corpus/experiments/state-diagnostics"
RESULT = HERE / "results"
KIN = ROOT / "corpus/experiments/action-kinematics"
SCENES = ["red_wall", "green_maze"]
TARGETS = ["position", "recent_velocity", "earlier_velocity", "instant_velocity", "previous_action"]


def track(frames, channel):
    others = [i for i in range(3) if i != channel]
    weights = np.maximum(frames[..., channel].astype(np.int16) - frames[..., others].max(-1) - 12, 0)
    x, y = weights.sum(1), weights.sum(2)
    mass = x.sum(1)
    assert np.all(mass > 0)
    return np.round(np.column_stack((x @ np.arange(64), y @ np.arange(64))) / mass[:, None], 5)


def largest(mask):
    regions, _ = label(mask)
    counts = np.bincount(regions.ravel())
    counts[0] = 0
    return regions == counts.argmax()


def mask_from_training(c, scene):
    episodes = np.flatnonzero(c.lengths[:CFG["split_starts"][1]] == [50, 100][scene])
    masks = []
    for e in np.sort(np.random.default_rng(135).choice(episodes, 48, replace=False)):
        f = c.episode(e)[0][np.linspace(0, c.lengths[e] - 1, 9, dtype=int)].astype(np.int16)
        if scene == 0:
            yy, xx = np.indices((64, 64))
            background = f[np.ptp(f, axis=-1).argmin(0), yy, xx]
            mask = background.max(-1) >= 180
        else:
            mask = np.median(f[..., 2] - f[..., 0], axis=0) > 15
            mask[[0, 1, 62, 63]] = False
            mask[:, [0, 1, 62, 63]] = False
        masks.append(largest(mask))
    return np.mean(masks, 0) > 0.5


def clear_segments(p, d, margin):
    seg = p[:-1, None] + np.diff(p, axis=0)[:, None] * np.linspace(0, 1, 33)[None, :, None]
    return map_coordinates(d, seg.transpose(2, 0, 1)[::-1], order=1, mode="constant", cval=-100).min(1) >= margin


def prepare(cache=CACHE, result=RESULT):
    c = load(ROOT / "corpus")
    cache.mkdir(parents=True, exist_ok=True)
    masks = ([np.load(KIN / "collision-masks.npz")[s] for s in SCENES]
             if (KIN / "collision-masks.npz").exists() else [mask_from_training(c, i) for i in range(2)])
    distance = [np.where(m, distance_transform_edt(m)-0.5, 0.5-distance_transform_edt(~m)) for m in masks]
    cached = None
    if (KIN / "positions.csv.gz").exists():
        df = pd.read_csv(KIN / "positions.csv.gz").sort_values(["episode", "step"])
        assert np.array_equal(df.episode, np.repeat(np.arange(len(c)), c.lengths))
        assert np.array_equal(df.step, np.arange(len(df)) - np.repeat(c.offsets[:-1], c.lengths))
        cached = df[["x_pixels", "y_pixels"]].to_numpy()
    rngs = [np.random.default_rng(s) for s in CFG["window_seeds"]]
    rows, state, obs, clear, actions = [], [], [], [], []
    for e in range(len(c)):
        frames, a = c.episode(e)
        scene = int(np.median(np.ptp(frames[0], axis=-1)) >= 20)
        p = cached[c.offsets[e]:c.offsets[e+1]] if cached is not None else track(frames, scene)
        if cached is not None and e % 200 == 0:
            np.testing.assert_allclose(track(frames, scene), p, atol=1.1e-5)
        ok = clear_segments(p, distance[scene], [4, 3][scene])
        split = int(np.searchsorted(CFG["split_starts"], e, side="right") - 1)
        for t in rngs[split].choice(np.arange(10, len(p) - 25), CFG["windows_per_episode"][split], replace=False):
            j = t + np.arange(6)*5
            rows.append((e, t, scene, split, c.offsets[e] + t))
            state.append(np.stack((p[j], (p[j]-p[j-5])/5, (p[j-5]-p[j-10])/5, p[j]-p[j-1], a[j-1]), 1))
            obs.append(p[[t-10,t-5,t]].ravel())
            # State probes require the observed velocity segment clear. Rollouts also clear the whole future path.
            clear.append([ok[t-1:end].all() for end in j])
            actions.append(a[t:t+25].reshape(5,10))
    tags = np.asarray(rows)
    np.savez(cache / "windows.npz", tags=tags, state=np.asarray(state,np.float32), obs=np.asarray(obs,np.float32),
             clear=clear, actions=np.asarray(actions,np.float32))
    if result is None:
        return
    result.mkdir(parents=True, exist_ok=True)
    test=tags[:,3]==2
    np.savez_compressed(result/"test_targets.npz",episode=tags[test,0],step=tags[test,1],scene=tags[test,2],
                        state=np.asarray(state,np.float32)[test],clear=np.asarray(clear)[test],
                        actions=np.asarray(actions,np.float32)[test],positions=np.asarray(obs,np.float32)[test])
    pd.DataFrame(tags,columns=["episode","t","scene","split","absolute_t"]).to_csv(result/"windows.csv.gz",index=False)


if __name__ == "__main__":
    prepare()
