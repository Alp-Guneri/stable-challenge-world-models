"""Classical DIS correspondences composed along image trajectories for Y7."""
import argparse
import json
from functools import lru_cache

import cv2
import numpy as np

from breakthrough_campaign import ROUND_Y
from corpus_loader import episode_split, load
from shared import CORPUS, write_json

CACHE = ROUND_Y/"motion"
SHARDS = 24
GRID = np.stack(np.meshgrid(np.arange(64), np.arange(64)), -1).astype(np.float32)
CALIBRATION = CACHE/"scales.json"


def sample(array, xy):
    return cv2.remap(array, xy, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def pool(image):
    return image.reshape(8, 8, 8, 8, *image.shape[2:]).mean((1, 3))


def consecutive(frames):
    estimator = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    # The finest level is important for small sprites in 64-pixel images.
    estimator.setFinestScale(0)
    gray = [cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in frames]
    displacement, quality = [], []
    for a, b in zip(gray, gray[1:]):
        if np.array_equal(a, b):
            f = np.zeros_like(GRID)
            confidence = np.ones_like(a, dtype=np.float32)
        else:
            f = estimator.calc(a, b, None)
            backward = estimator.calc(b, a, None)
            # Background is fixed in these recordings. DIS interpolates motion
            # into nearby flat regions, so lock locally unchanged pixels in both directions.
            change = np.max(np.abs(frames[len(displacement)+1].astype(np.int16)
                                   - frames[len(displacement)].astype(np.int16)), axis=-1)
            stationary = cv2.dilate((change >= 3).astype(np.uint8), np.ones((11,11), np.uint8)) == 0
            f[stationary] = 0
            backward[stationary] = 0
            landing = GRID + f
            fb = np.linalg.norm(f + sample(backward, landing), axis=-1)
            residual = np.abs(a.astype(np.float32) - sample(b.astype(np.float32), landing))
            valid = ((landing >= 0) & (landing <= 63)).all(-1) & (fb < 1.5) & (residual < 35)
            confidence = valid * np.exp(-fb/1.5-residual/35)
            confidence[stationary] = 1
        displacement.append(f)
        quality.append(confidence)
    return displacement, quality


def compose(displacements, quality):
    coords = GRID.copy()
    confidence = np.ones((64, 64), dtype=np.float32)
    for flow, reliable in zip(displacements, quality):
        confidence = np.minimum(confidence, sample(reliable, coords))
        coords += sample(flow, coords)
        confidence *= ((coords >= 0) & (coords <= 63)).all(-1)
    return coords-GRID, confidence


def summarize(displacement, confidence):
    moving = np.linalg.norm(displacement, axis=-1) >= .65
    result = []
    for mask in (moving, ~moving):
        weight = confidence * mask
        mass = pool(weight)
        flow = pool(displacement * weight[..., None]) / np.maximum(mass[..., None], 1e-6)
        result.extend((flow[..., 0], flow[..., 1], mass))
    return np.stack(result).astype(np.float16)


def episode_fields(frames):
    flow, confidence = consecutive(frames)
    out = np.zeros((len(frames), 6, 8, 8), dtype=np.float16)
    for t in range(len(frames)-5):
        out[t] = summarize(*compose(flow[t:t+5], confidence[t:t+5]))
    return out


def partitions(corpus):
    train, holdout = episode_split(corpus, .1)
    assert len(train) == 2999 and len(holdout) == 333
    return np.array_split(train, SHARDS)


@lru_cache(maxsize=SHARDS)
def read_shard(index):
    return np.load(CACHE/f"flow_{index:02d}.npy", mmap_mode="r")


@lru_cache(maxsize=1)
def boundaries():
    return np.asarray(json.loads(CALIBRATION.read_text())["shard_boundaries"])


def cached_fields(rows):
    shard = np.searchsorted(boundaries()[1:], rows[0], side="right")
    assert rows[-1] < boundaries()[shard+1]
    return read_shard(shard)[rows-boundaries()[shard]].astype(np.float32)


def build(shard):
    cv2.setNumThreads(1)
    CACHE.mkdir(parents=True, exist_ok=True)
    corpus = load(CORPUS)
    episodes = partitions(corpus)[shard]
    start, end = corpus.offsets[episodes[0]], corpus.offsets[episodes[-1]+1]
    path = CACHE/f"flow_{shard:02d}"
    partial = path.with_suffix(".partial.npy")
    out = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float16, shape=(int(end-start), 6, 8, 8))
    for ep in episodes:
        a, b = corpus.offsets[ep:ep+2]-start
        out[a:b] = episode_fields(corpus.episode(ep)[0])
    out.flush()
    del out
    partial.replace(path.with_suffix(".npy"))


def calibrate():
    cv2.setNumThreads(1)
    corpus = load(CORPUS)
    shards = partitions(corpus)
    validate_synthetic()
    totals = np.zeros(4)
    samples = []
    for shard, episodes in enumerate(shards):
        minimum = corpus.offsets[episodes[0]]
        fields = read_shard(shard)
        for ep in episodes[::4]:
            a, b = corpus.offsets[ep:ep+2]
            for t in range(a+10, b-5, 7):
                source, dest = corpus.frames[[t, t+5]]
                diff = (dest.astype(np.float32)-source)/255
                activity, signed = pool(np.abs(diff).mean(-1)), pool(diff)
                flow = fields[t-minimum].astype(np.float32)
                moving = flow[2]
                totals += [np.square(activity).mean(), np.square(signed).mean(),
                           (np.square(flow[:2])*moving).sum(), 2*moving.sum()]
                samples.append((int(ep), int(t), float(activity.max()), flow))
    activity_scale, signed_scale = np.sqrt(totals[:2]/len(samples)).clip(.01)
    flow_scale = max(1., np.sqrt(totals[2]/max(totals[3], 1)))
    quality = audit(corpus, samples)
    assert all(value["active_cell_moving_coverage"] >= .30 for value in quality.values()), quality
    write_json(CALIBRATION, {"activity": float(activity_scale), "signed": float(signed_scale),
                             "flow_pixels": float(flow_scale), "samples": len(samples), "coverage": quality,
                             "training_episodes": [0, 2998],
                             "shard_boundaries": [int(corpus.offsets[eps[0]]) for eps in shards]
                             + [int(corpus.offsets[shards[-1][-1]+1])]})


def validate_synthetic():
    base = np.full((64, 64, 3), 90, dtype=np.uint8)
    cv2.circle(base, (26, 25), 5, (210, 225, 175), -1)
    for dx, dy in ((0, 0), (1, 0), (0, -1), (-1, 1), (2, 1)):
        frames = [cv2.warpAffine(base, np.float32([[1, 0, k*dx], [0, 1, k*dy]]), (64, 64),
                                 borderMode=cv2.BORDER_REPLICATE) for k in range(6)]
        displacement, confidence = compose(*consecutive(frames))
        np.testing.assert_allclose(displacement[23:28, 24:29].mean((0,1)), [5*dx, 5*dy], atol=1.25)
        assert confidence[23:28, 24:29].mean() > .5
        pooled = summarize(displacement, confidence)
        subset = pooled[3:5] if dx == dy == 0 else pooled[:2]
        assert np.isfinite(subset).all()
        if dx == dy == 0:
            assert np.count_nonzero(subset) == 0 and pooled[5].min() == 1


def audit(corpus, samples):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fg_groups = [[], []]
    for ep, t, _, flow in samples:
        first, last = corpus.frames[[t, t+5]]
        subsampled = first[4::8, 4::8]
        group = int((np.ptp(subsampled, axis=-1) >= 20).sum() >= 32)
        diff = pool(np.abs(last.astype(np.float32)-first).mean(-1)/255)
        active = diff >= .05
        # Low net-displacement, visually changing cells may be occluded or moving away.
        count = active.sum()
        reliable = ((flow[2] >= .025) & active).sum()
        fg_groups[group].append((count, reliable, ep, t, diff, flow))
    fig, axes = plt.subplots(2, 7, figsize=(15, 5), layout="constrained")
    results = {}
    for group, (scene, entries) in enumerate(zip(("red_wall", "green_maze"), fg_groups)):
        count, reliable = np.sum([(row[0], row[1]) for row in entries], axis=0)
        results[scene] = {"active_cell_moving_coverage": float(reliable/max(1, count)),
                          "active_cells": int(count), "reliable_active_cells": int(reliable),
                          "mean_moving_confidence_mass": float(np.mean([r[-1][2].mean() for r in entries])),
                          "mean_stationary_confidence_mass": float(np.mean([r[-1][5].mean() for r in entries]))}
        rank = sorted(entries, key=lambda row: float(np.linalg.norm(row[-1][:2], axis=0).max()))
        moving = [row for row in entries if row[1] and row[-1][2].max() > .1]
        vectors = [(r, r[-1][:2].reshape(2, -1)[:, r[-1][2].argmax()]) for r in moving]
        h = max(vectors, key=lambda item: abs(item[1][0])-2*abs(item[1][1]))[0]
        v = max(vectors, key=lambda item: abs(item[1][1])-2*abs(item[1][0]))[0]
        diagonal = max(vectors, key=lambda item: min(abs(item[1])))[0]
        # Visually active transitions with weak correspondence warrant manual inspection.
        uncertain = max(moving, key=lambda row: row[0]-row[1])
        selections = (rank[0], h, v, diagonal, rank[-1], uncertain, moving[len(moving)//2])
        for ax, row, label in zip(axes[group], selections,
                                  ("Stationary", "Horizontal", "Vertical", "Diagonal", "Large", "Weak match", "Typical")):
            _, _, _, t, _, flow = row
            x, y = np.meshgrid(np.arange(8)*8+3.5, np.arange(8)*8+3.5)
            keep = flow[2] >= .06
            ax.imshow(corpus.frames[t])
            ax.quiver(x[keep], y[keep], flow[0][keep], flow[1][keep], color="yellow",
                      angles="xy", scale_units="xy", scale=1)
            ax.set_title(f"{scene} / {label}\nframe {t}", fontsize=8)
            ax.axis("off")
    fig.savefig(CACHE/"target_audit.png", dpi=140)
    plt.close(fig)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("build", "calibrate", "synthetic"))
    parser.add_argument("--shard", type=int)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.task == "build":
        build(args.shard)
    elif args.task == "calibrate":
        calibrate()
    else:
        validate_synthetic()
