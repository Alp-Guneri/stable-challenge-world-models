"""Training-only X3 motion decoders and matched evaluation against image targets."""
import json
from functools import lru_cache

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from round_y_flow import CALIBRATION, cached_fields


def fetch_targets(corpus, t):
    return {"motion_field": torch.from_numpy(cached_fields(t + np.arange(0, 25, 5)))}


def attach_heads(model):
    # Stable-pretraining assigns the auxiliary parameters to the encoder optimizer.
    model.encoder.motion_head_spatial = nn.Sequential(nn.Conv2d(32, 32, 3, padding=1),
                                                       nn.GELU(), nn.Conv2d(32, 6, 1))
    model.encoder.motion_head_embedding = nn.Sequential(nn.Linear(256, 512), nn.GELU(), nn.Linear(512, 384))
    with torch.no_grad():
        model.encoder.motion_head_spatial[-1].bias[0] = -2
        model.encoder.motion_head_embedding[-1].bias[:64] = -2


@lru_cache(maxsize=1)
def scales():
    return json.loads(CALIBRATION.read_text())


def targets(frames):
    delta = frames[:, 3:] - frames[:, 2:-1]
    def pool(value):
        return F.avg_pool2d(value.flatten(0, 1), 8).unflatten(0, delta.shape[:2])
    return pool(delta.abs().mean(2, keepdim=True)), pool(delta)


def decode(model, state, embedding):
    a = model.encoder.motion_head_spatial(state.flatten(0, 1))
    if state.shape[-1] == 16:
        a = F.avg_pool2d(a, 2)
    a = a.unflatten(0, state.shape[:2])
    b = model.encoder.motion_head_embedding(embedding).reshape(*state.shape[:2], 6, 8, 8)
    return a, b


def huber_terms(output, activity, signed, flow):
    scale = scales()
    activity_error = F.huber_loss(F.softplus(output[:, :, :1]), activity/scale["activity"])
    signed_error = F.huber_loss(output[:, :, 1:4], signed/scale["signed"])
    flow_pred = output[:, :, 4:]
    errors, present = [], []
    for offset in (0, 3):
        w = flow[:, :, offset+2:offset+3]
        error = F.huber_loss(flow_pred, flow[:, :, offset:offset+2]/scale["flow_pixels"],
                             reduction="none").mean(2, keepdim=True)
        mass = w.sum(dim=(0, 2, 3, 4))
        errors.append((error*w).sum(dim=(0, 2, 3, 4))/mass.clamp_min(1e-6))
        present.append(mass > 0)
    flow_error = (sum(errors)/sum(v.int() for v in present).clamp_min(1)).mean()
    return activity_error, signed_error, flow_error


def motion_losses(model, batch, frames, maps, predicted_maps, encoded, pred):
    activity, signed = targets(frames)
    terms = {}
    encoded_outputs = decode(model, maps, encoded)
    predicted_outputs = decode(model, predicted_maps, pred)
    for name, actual, prediction in zip(("spatial", "embedding"), encoded_outputs, predicted_outputs):
        channels = (torch.stack(huber_terms(actual, activity, signed, batch["motion_field"]))
                    + torch.stack(huber_terms(prediction, activity, signed, batch["motion_field"])))/2
        terms.update({f"motion_{name}_{key}": value for key, value in zip(("activity", "signed", "flow"), channels)})
        terms[f"motion_{name}"] = channels.sum()
    return terms


@torch.inference_mode()
def evaluate_motion(checkpoint, split, target, variant="Y7"):
    from breakthrough_campaign import folder
    from final_candidates import build_candidate
    from round_y_flow import episode_fields
    from shared import CORPUS, SCENES, create_split, load, windows_path
    from variants import reference
    from sklearn.linear_model import Ridge
    import pandas as pd

    import cv2
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    def restore(name, path):
        model = build_candidate(name).eval()
        state = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
        model.load_state_dict({k.removeprefix("backbone."): v for k,v in state.items() if k.startswith("backbone.")})
        return model

    model = restore(variant, checkpoint)
    control_name = "X3" if variant == "Y7" else "Y7"
    control = restore(control_name, folder(control_name)/"step_24576/training.ckpt")
    corpus = load(CORPUS)
    with np.load(windows_path()) as source:
        tags, actions, physical = (source[key] for key in ("tags", "actions", "state"))
    partitions = create_split()["episodes_by_scene"]
    split_ids = [ep for scene in SCENES for ep in partitions[scene][split]]
    ids = np.flatnonzero(np.isin(tags[:, 0], split_ids))
    offsets = np.arange(-10, 26, 5)
    reports, truth_maps, images = [], [], []
    internal, exported, control_internal, control_exported = [], [], [], []
    flow_cache = {}
    # Held-out fields are computed only here, after training, and kept outside the training cache.
    for chunk in np.array_split(ids, (len(ids)+31)//32):
        index = tags[chunk, -1]
        raw = corpus.frames[index[:, None]+offsets]
        frames = reference.to_model_frames(torch.from_numpy(raw))
        maps, z = model.encode(frames)
        pred, pmap = model.predict(z[:, 0], maps[:, 0], torch.from_numpy(actions[chunk]), frames[:, 2])
        internal.append(maps[:, 0].flatten(1).numpy())
        exported.append(z[:, 0].numpy())
        control_h, control_z = control.encode(frames[:, :3])
        control_internal.append(control_h[:,0].flatten(1).numpy())
        control_exported.append(control_z[:,0].numpy())
        flow = []
        for ep, t in zip(tags[chunk, 0], index):
            if ep not in flow_cache:
                flow_cache[ep] = episode_fields(corpus.episode(ep)[0])
            flow.append(flow_cache[ep][t-corpus.offsets[ep]+np.arange(0, 25, 5)])
        a, s = targets(frames)
        truth_maps.append((a.numpy(), s.numpy(), np.asarray(flow, dtype=np.float32)))
        images.append(raw[:, [2, 3]])
        output = {}
        for label, arguments in (("encoded", (maps[:, 1:], z[:, 1:])), ("predicted", (pmap, pred))):
            for name, value in zip(("spatial", "embedding"), decode(model, *arguments)):
                output[name, label] = value.numpy()
        reports.append(output)

    a, s, flow = [np.concatenate(items) for items in zip(*truth_maps)]
    report = []
    scale = scales()
    for name, label in reports[0]:
        out = np.concatenate([r[name, label] for r in reports])
        for group, scene in enumerate(SCENES):
            selected = tags[ids, 2] == group
            for k in range(5):
                p = out[selected, k]
                row = {"head": name, "state": label, "scene": scene, "horizon": 5*(k+1),
                       "activity_mae": np.abs(np.logaddexp(0, p[:, :1])*scale["activity"]-a[selected,k]).mean(),
                       "signed_rgb_mae": np.abs(p[:,1:4]*scale["signed"]-s[selected,k]).mean()}
                endpoint_sum = weight_sum = 0.
                for offset, kind in ((0,"moving"),(3,"stationary")):
                    weight = flow[selected,k,offset+2]
                    error = np.linalg.norm(p[:,4:]*scale["flow_pixels"]-flow[selected,k,offset:offset+2], axis=1)
                    row[f"{kind}_confidence_mass"] = weight.mean()
                    row[f"{kind}_endpoint_error_px"] = (error*weight).sum()/max(weight.sum(),1e-6)
                    endpoint_sum += (error*weight).sum()
                    weight_sum += weight.sum()
                row["endpoint_error_px"] = endpoint_sum/max(weight_sum,1e-6)
                report.append(row)
    pd.DataFrame(report).to_csv(target/"motion_heads.csv", index=False)
    probe_fit = np.flatnonzero(tags[:,3] == 0)[::8]
    fit_maps, fit_z, fit_control_maps, fit_control_z = [], [], [], []
    for chunk in np.array_split(probe_fit, (len(probe_fit)+63)//64):
        frames = reference.to_model_frames(torch.from_numpy(corpus.frames[tags[chunk,-1,None]+offsets[:3]]))
        h, z = model.encode(frames)
        fit_maps.append(h[:,0].flatten(1).numpy())
        fit_z.append(z[:,0].numpy())
        control_h, control_z = control.encode(frames)
        fit_control_maps.append(control_h[:,0].flatten(1).numpy())
        fit_control_z.append(control_z[:,0].numpy())
    rows = []
    for variant, name, fit, test in ((variant, "spatial", fit_maps, internal), (variant, "embedding", fit_z, exported),
                                     (control_name, "spatial", fit_control_maps, control_internal),
                                     (control_name, "embedding", fit_control_z, control_exported)):
        fit, test = np.concatenate(fit), np.concatenate(test)
        for group, scene in enumerate(SCENES):
            train_mask, test_mask = tags[probe_fit,2] == group, tags[ids,2] == group
            for kind, index in (("position",0), ("velocity",3)):
                reg = Ridge(alpha=1).fit(fit[train_mask], physical[probe_fit[train_mask],0,index])
                error = reg.predict(test[test_mask])-physical[ids[test_mask],0,index]
                rows.append({"variant": variant, "representation": name, "scene": scene, "target": kind,
                             "ridge_rmse": np.sqrt(np.square(error).sum(1).mean())})
    pd.DataFrame(rows).to_csv(target/"motion_representation_probes.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    imgs = np.concatenate(images)
    predicted = np.concatenate([r["embedding","predicted"] for r in reports])
    fig, axes = plt.subplots(2, 8, figsize=(16, 4.8), layout="constrained")
    x, y = np.meshgrid(np.arange(8), np.arange(8))
    for group, scene in enumerate(SCENES):
        choices = np.flatnonzero(tags[ids,2] == group)
        i = choices[flow[choices,0,2].mean((1,2)).argmax()]
        rgb = s[i,0]
        signed_limit = max(abs(rgb).max(), .02)
        activity_max = max(a[i,0,0].max(), .02)
        ax = axes[group]
        for j, image in enumerate(imgs[i]):
            ax[j].imshow(image)
        ax[2].imshow(a[i,0,0], cmap="magma", vmin=0, vmax=activity_max)
        ax[3].imshow(np.logaddexp(0,predicted[i,0,0])*scale["activity"], cmap="magma", vmin=0, vmax=activity_max)
        ax[4].imshow(np.moveaxis(.5+.5*rgb/signed_limit,0,-1).clip(0,1))
        ax[5].imshow(np.moveaxis(.5+.5*predicted[i,0,1:4]*scale["signed"]/signed_limit,0,-1).clip(0,1))
        mask = flow[i,0,2] > .06
        for k, vector in ((6,flow[i,0,:2]), (7,predicted[i,0,4:]*scale["flow_pixels"])):
            ax[k].quiver(x[mask],y[mask],vector[0][mask]/8,vector[1][mask]/8,angles="xy",scale_units="xy",scale=1)
            ax[k].set(xlim=(-.5,7.5),ylim=(7.5,-.5))
        for sub, title in zip(ax, ("Start","End","Activity target","Activity prediction","RGB target",
                                   "RGB prediction","Flow target","Flow prediction")):
            sub.set_title(f"{scene} · {title}", fontsize=8)
            sub.axis("off")
    fig.savefig(target/"motion_targets_predictions.png", dpi=150)
    plt.close(fig)
