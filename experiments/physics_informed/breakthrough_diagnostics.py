"""Measure internal spatial dynamics and matched structured forecasts."""
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from diagnose_structured import screen_data
from final_candidates import build_candidate
from shared import CORPUS, load, write_json
from structured_diagnostics import diagnose, readout
from variants import reference
from warm_variants import scene_from_frame

STRUCTURED = {"L2", "L3", "L4", "X2", "X4", "X6", "X7", "X8", "Y1", "Y3", "Y4", "Y5", "Y6", "Y8"}
SPATIAL = {"X1", "X2", "X3", "Y2", "Y7"}


@torch.inference_mode()
def internal(checkpoint, name, candidate, target):
    if name not in STRUCTURED | SPATIAL:
        return
    torch.set_num_threads(2)
    if name in STRUCTURED and not (target/"components.csv").exists():
        diagnose(checkpoint, candidate, target)
    model = build_candidate(candidate).eval()
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"]
    model.load_state_dict({k.removeprefix("backbone."): v for k, v in state.items() if k.startswith("backbone.")})
    tags, truth, actions, _, test, dev = screen_data()
    corpus = load(CORPUS)
    offsets = np.arange(-10, 26, 5)

    def batches(indices):
        for ids in np.array_split(indices, max(1, (len(indices)+63)//64)):
            yield ids, reference.to_model_frames(torch.from_numpy(corpus.frames[tags[ids, -1, None] + offsets])), torch.from_numpy(actions[ids])

    spatial_rows = []
    if name in SPATIAL:
        examples = np.concatenate([dev[tags[dev, 2] == group][::max(1, sum(tags[dev, 2] == group)//64)][:64] for group in (0, 1)])
        states, predicted, zero = [], [], []
        for _, frames, action in batches(examples):
            maps, encoded = model.encode(frames)
            _, p = model.predict(encoded[:, 0], maps[:, 0], action, frames[:, 2])
            _, q = model.predict(encoded[:, 0], maps[:, 0], torch.zeros_like(action), frames[:, 2])
            states.append(maps)
            predicted.append(p)
            zero.append(q)
        maps, p, q = map(torch.cat, (states, predicted, zero))
        for k in range(5):
            a = maps[:, k+1]
            centered = a.flatten(1) - a.flatten(1).mean(0)
            energy = torch.linalg.svdvals(centered).square()
            density = energy / energy.sum().clamp_min(1e-12)
            spatial_rows.append(dict(horizon=5*(k+1), shape="32×8×8",
                                     target_rms=float(a.square().mean().sqrt()),
                                     predicted_rms=float(p[:, k].square().mean().sqrt()),
                                     target_variance=float(a.var(0, unbiased=False).mean()),
                                     effective_rank=float((-torch.special.xlogy(density, density).sum()).exp()),
                                     prediction_mse=float((p[:, k]-a).square().mean()),
                                     temporal_mse=float((a-maps[:, k]).square().mean()),
                                     zero_action_difference_mse=float((p[:, k]-q[:, k]).square().mean())))
        pd.DataFrame(spatial_rows).to_csv(target/"spatial_state.csv", index=False)
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 4, figsize=(9, 5), layout="constrained")
        for row, idx in enumerate([0, len(examples)//2]):
            items = [maps[idx, 0], maps[idx, -1], p[idx, -1], (p[idx, -1]-q[idx, -1])]
            for ax, a, label in zip(axes[row], items, ("Current", "Target +25", "Predicted +25", "Action difference")):
                ax.imshow(a.square().mean(0).sqrt(), cmap="magma")
                ax.set_title(label)
                ax.axis("off")
        fig.savefig(target/"spatial_examples.png", dpi=130)
        plt.close(fig)
    if name not in STRUCTURED:
        write_json(target/"internal_diagnostics.json", {"structured": False, "spatial": True})
        return

    dev_p = torch.cat([model.encoder.embed(frames[:, :3])[:, 0, :16] for _, frames, _ in batches(dev)]).numpy()
    fit_p = truth[dev, 0, 0]
    predictions, targets, teachers, starts = [], [], [], []
    for _, frames, action in batches(test):
        scene = scene_from_frame(frames[:, 2])
        if name == "X2":
            maps, z = model.encode(frames)
        else:
            z = model.encode_training(frames)
        predictions.append(model(frames[:, :3], action)[:, 1:, :16])
        targets.append(z[:, 1:, :16])
        starts.append(z[:, 0, :16])
        teacher = []
        for k in range(5):
            block = torch.cat((action[:, k:k+1], torch.zeros_like(action[:, :4])), 1)
            if name == "X2":
                forced = model.predict(z[:, k], maps[:, k], block, frames[:, 2])[0][:, 0]
            elif name in {"X6", "Y8"}:
                # Keep the original initial latent and action prefix for the exported correction.
                base = model.predictor.base(z[:, k], block, scene)[:, :1]
                forced = model.predictor.apply_correction(z[:, 0], base, action, k)[:, 0]
            else:
                forced = model.predictor(z[:, k], block, scene)[:, 0]
            teacher.append(forced[:, :16])
        teachers.append(torch.stack(teacher, 1))
    p, t, teacher, initial = map(torch.cat, (predictions, targets, teachers, starts))
    true_update = t - torch.cat((initial[:, None], t[:, :-1]), 1)
    predicted_update = p - torch.cat((initial[:, None], p[:, :-1]), 1)
    rows = []
    for env, group in zip(("red_wall", "green_maze"), (0, 1)):
        fit = (tags[dev, 2] == group) & (tags[dev, 3] == 0)
        tune = (tags[dev, 2] == group) & (tags[dev, 3] == 1)
        _, decode = readout(dev_p, fit_p, fit, tune)
        mask = tags[test, 2] == group
        for k in range(5):
            actual = truth[test[mask], k+1, 0]
            row = {"scene": env, "horizon": 5*(k+1)}
            for label, array in (("encoded", t), ("autoregressive", p), ("teacher_forced", teacher)):
                error = decode(array[mask, k].numpy()) - actual
                row[f"{label}_position_only_rmse"] = np.sqrt(np.square(error).sum(1).mean())
            x, y = predicted_update[mask, k], true_update[mask, k]
            row["position_update_cosine"] = float(F.cosine_similarity(x, y).mean())
            row["position_update_norm_ratio"] = float(x.norm(dim=1).mean()/y.norm(dim=1).mean().clamp_min(1e-8))
            rows.append(row)
    pd.DataFrame(rows).to_csv(target/"structured_transitions.csv", index=False)
    write_json(target/"internal_diagnostics.json", {"structured": name in STRUCTURED, "spatial": name in SPATIAL})
