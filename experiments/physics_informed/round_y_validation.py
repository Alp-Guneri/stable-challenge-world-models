"""Numerical checks used by the Round Y launch and evaluation entry points."""
import csv

import numpy as np
import torch
from torch.nn import functional as F


def check_hard_negatives(name):
    from breakthrough_models import HARD_SETTINGS, hard_nce

    torch.manual_seed(462)
    k, weight = HARD_SETTINGS[name]
    for n in (5, 38):
        pred, target = torch.randn(2, n, 17, dtype=torch.float64)
        logits = F.normalize(pred, dim=1) @ F.normalize(target, dim=1).T / .1
        expected = []
        for i, row in enumerate(logits):
            negatives = row[torch.arange(n) != i]
            weights = torch.ones_like(negatives)
            weights[negatives.argsort(descending=True)[:k]] = weight
            weights = weights / weights.mean()
            torch.testing.assert_close(weights.mean(), torch.tensor(1., dtype=weights.dtype))
            denominator = row[i].exp() + (weights * negatives.exp()).sum()
            expected.append(denominator.log() - row[i])
        observed, _ = hard_nce(pred, target, k=k, relative_weight=weight)
        torch.testing.assert_close(observed, torch.stack(expected).mean(), rtol=0, atol=1e-12)


def verify_retrieval(target, split):
    with (target/"metrics.csv").open() as stream:
        rows = [row for row in csv.DictReader(stream) if row["scene"] == "pooled" and row["paths"] == "all"]
    from shared import SCENES, create_split

    episodes = 167 if split == "screen" else 166
    expected_episodes = sorted(ep for scene in SCENES for ep in create_split()["episodes_by_scene"][scene][split])
    assert [int(r["horizon"]) for r in rows] == [5, 10, 15, 20, 25]
    assert all(int(r["episodes"]) == episodes and int(r["windows"]) == episodes*4 for r in rows)
    assert all(int(r["mixed_candidates"]) == episodes*4-3 for r in rows)
    with np.load(target/"details.npz") as details:
        hits = details["retrieval_hits"]
        observed, windows = np.unique(details["episode"], return_counts=True)
        np.testing.assert_array_equal(observed, expected_episodes)
        np.testing.assert_array_equal(windows, 4)
    np.testing.assert_allclose(hits.mean(axis=0), [float(row["top1"]) for row in rows])
    return hits


def audit_hard_negatives(artifact, target, name, split):
    """Compare physical proximity of mined and ordinary negatives offline."""
    import onnxruntime as ort
    import pandas as pd
    from breakthrough_models import HARD_SETTINGS
    from extract import infer_clips
    from shared import CORPUS, SCENES, create_split, load, windows_path

    k, _ = HARD_SETTINGS["X4" if name == "Y1" else name]
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(artifact), opts, providers=["CPUExecutionProvider"])
    with np.load(windows_path()) as source:
        tags, actions, state = (source[key] for key in ("tags","actions","state"))
    episodes = create_split()["episodes_by_scene"]
    ids = np.flatnonzero(np.isin(tags[:,0], [ep for scene in SCENES for ep in episodes[scene][split]]))
    frames = load(CORPUS).frames
    t = tags[ids,-1]
    pred = infer_clips(session, frames, t, actions[ids])[0][:,1:]
    ends = (t[:,None]+np.arange(5,26,5)).ravel()
    zeros = np.zeros((len(ends),5,10), dtype=np.float32)
    actual = infer_clips(session, frames, ends, zeros)[0][:,0].reshape(pred.shape)
    rows = []
    for h in range(5):
        p = F.normalize(torch.from_numpy(pred[:,h]), dim=-1)
        q = F.normalize(torch.from_numpy(actual[:,h]), dim=-1)
        similarity = (p@q.T).numpy()
        valid = tags[ids,0,None] != tags[ids,0][None,:]
        ordering = np.argsort(np.where(valid, -similarity, np.inf), axis=1)
        hard = np.zeros_like(valid)
        np.put_along_axis(hard, ordering[:,:k], True, axis=1)
        position = state[ids,h+1,0]
        distance = np.linalg.norm(position[:,None]-position[None,:], axis=-1)
        same_scene = tags[ids,2,None] == tags[ids,2][None,:]
        for label, pairs in (("hard",hard),("ordinary",valid & ~hard)):
            rows.append({"horizon": (h+1)*5, "group": label, "pairs": int(pairs.sum()),
                         "mean_cosine": similarity[pairs].mean(),
                         "same_scene_fraction": same_scene[pairs].mean(),
                         "same_scene_within_1px_fraction": (same_scene & (distance <= 1))[pairs].mean(),
                         "same_scene_within_2px_fraction": (same_scene & (distance <= 2))[pairs].mean()})
    pd.DataFrame(rows).to_csv(target/"hard_negative_proximity.csv", index=False)


def verify_threshold_export(checkpoint, artifact, candidate, target):
    """Verify checkpoint and ONNX outputs coincide at the 90% screening gate."""
    import onnxruntime as ort
    from final_candidates import build_candidate
    from shared import write_json

    torch.set_num_threads(2)
    model = build_candidate(candidate).eval()
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict({k.removeprefix("backbone."): value for k, value in saved["state_dict"].items()
                           if k.startswith("backbone.")})
    generator = torch.Generator().manual_seed(142)
    frames = torch.rand(64, 3, 3, 64, 64, generator=generator)
    actions = torch.randn(64, 5, 10, generator=generator)
    with torch.inference_mode():
        expected = model(frames, actions).numpy()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(artifact), opts, providers=["CPUExecutionProvider"])
    output = session.run(None, {"frames": frames.numpy(), "actions": actions.numpy()})[0]
    np.testing.assert_allclose(expected, output, atol=5e-4, rtol=5e-4)
    write_json(target/"threshold_validation.json", {"updates": saved["global_step"],
               "max_export_deviation": float(np.abs(expected-output).max()),
               "input_shape": list(frames.shape), "output_shape": list(expected.shape)})
