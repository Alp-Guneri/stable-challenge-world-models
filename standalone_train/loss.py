"""The training objective: a structured self-supervised loss and noise recovery, per predictor, averaged.

Terms that read a prediction (MSE, InfoNCE, branch balance, dedicated position, noise recovery) are computed for each
predictor and averaged. Terms that read only the encoder's latents (VCReg on v and r, position and environment
hinges, environment consistency) are counted once. Term order matches the original code, since the order of a
floating-point sum changes its result.

Noise recovery: at encoded boundaries 1-4 each sample borrows the detached rollout error of a random same-scene
sample, scaled down to at most the calibrated relative size in corruption.json and applied to p, v, both or
neither; the predictor then takes one step from the noisy state toward the next encoded state.
"""
import json
from pathlib import Path

import torch

from data import to_model_frames
from layers import info_nce, scene_from_frame
from model import PARTS

HERE = Path(__file__).resolve().parent
# Calibrated noise sizes relative to the latent spread, by scene, boundary and part (sha256 5280c614adbd48f8...).
CALIBRATION = json.loads((HERE / "corruption.json").read_text())

# Structured loss weights and floors
POSITION_GLOBAL_STD_FLOOR = 0.1
POSITION_TEMPORAL_STD_FLOOR = 0.025
POSITION_STD_WEIGHT = 25
ENVIRONMENT_STD_FLOOR = 0.15
ENVIRONMENT_STD_WEIGHT = 5
ENVIRONMENT_CONSISTENCY_WEIGHT = 1
STRUCTURED_BALANCE_WEIGHT = 1

POSITION_WEIGHT = 25  # the dedicated position MSE
RECOVERY_MSE_WEIGHTS = tuple(25 * size / sum(PARTS) for size in PARTS)  # 25 x each part's share of the latent
NOISE_WEIGHT = .5
NOISE_SEED = 7311  # per-update seed offset


def std_hinge(x, floor):
    return (floor - (x.var(dim=0, unbiased=False) + 1e-5).sqrt()).relu().mean()


def component_mse(pred, encoded):
    """MSE of the p, v, e and r parts against encoded[:, 1:]."""
    return tuple(part.mean() for part in (pred - encoded[:, 1:]).square().split(PARTS, -1))


def structured_loss(pred, full, vcreg):
    """The weighted structured terms for one rollout [B, 5, 256] against the encoded latents full [B, 6, 256].

    mse, infonce and branch_balance read the prediction; the rest read only the encoder's latents. The encoder terms
    are recomputed for every predictor and only the first predictor's are used. That is redundant, but the original
    code does it, and the creation order of these operations decides the order in which autograd adds the gradients
    into the latents: computing them once elsewhere changes the gradients in the last bits."""
    target = full[:, 1:]
    error = (pred - target).square()
    mse = error.mean()
    infonce = torch.stack([info_nce(a, b) for a, b in zip(pred.unbind(1), target.unbind(1))]).mean()
    p, v, e, r = full.split(PARTS, -1)
    dyn = torch.cat((v, r), -1)
    global_vc = vcreg(dyn.flatten(0, 1))
    temporal_vc = vcreg((dyn - dyn.mean(1, keepdim=True)).flatten(0, 1))
    p_std = std_hinge(p.flatten(0, 1), POSITION_GLOBAL_STD_FLOOR)
    p_temporal_std = std_hinge((p - p.mean(1, keepdim=True)).flatten(0, 1), POSITION_TEMPORAL_STD_FLOOR)
    e_means = e.mean(1)
    e_consistency = (e - e_means[:, None]).square().mean()
    e_std = std_hinge(e_means, ENVIRONMENT_STD_FLOOR)
    branch_mse = error.split(PARTS, -1)
    balance = (branch_mse[0].mean() + branch_mse[1].mean()) / 2
    return {"mse": 25 * mse, "infonce": 8 * infonce, "global_vc": global_vc, "temporal_vc": temporal_vc,
            "position_hinges": POSITION_STD_WEIGHT * (p_std + p_temporal_std),
            "environment_consistency": ENVIRONMENT_CONSISTENCY_WEIGHT * e_consistency,
            "environment_hinge": ENVIRONMENT_STD_WEIGHT * e_std,
            "branch_balance": STRUCTURED_BALANCE_WEIGHT * balance}


def recovery_terms(output, encoded):
    """The prediction terms for one step from noisy boundaries 1-4 toward encoded[:, 1:] (so targets 2-5)."""
    target = encoded[:, 1:]
    parts = component_mse(output, encoded)
    nce = torch.stack([info_nce(a, b) for a, b in zip(output.unbind(1), target.unbind(1))]).mean()
    return {"mse": sum(w * part for w, part in zip(RECOVERY_MSE_WEIGHTS, parts)),
            "infonce": 8 * nce, "branch_balance": (parts[0] + parts[1]) / 2}


def corrupted(predictor, encoded, pred, actions, scene, update):
    """One step of ``predictor`` from noisy encoded states 1-4: ([B, 4, 256], the noise [B, 4, 32])."""
    generator = torch.Generator(device=encoded.device).manual_seed(NOISE_SEED + update)
    # Sample paired vectors in the current basis, separately by scene and forecast boundary.
    error = (pred[:, :4, :32] - encoded[:, 1:5, :32]).detach()
    valid = scene[:, None] == scene[None, :]
    donors = torch.multinomial(valid.float(), 4, replacement=True, generator=generator)
    noise = error[donors, torch.arange(4, device=error.device)[None]].reshape(-1, 4, 2, 16)
    ratios = torch.as_tensor(CALIBRATION["relative_rms"], device=encoded.device, dtype=encoded.dtype)
    with torch.no_grad():
        current = encoded[:, 1:5, :32].reshape_as(noise)
        membership = valid.float() / valid.sum(1, keepdim=True)
        flat = current.flatten(1)
        variance = (membership @ flat.square() - (membership @ flat).square()).clamp_min(0.)
        scale = variance.reshape_as(noise).mean(-1, keepdim=True).sqrt()
        ceiling = CALIBRATION["scale_ceiling_multiple"] * ratios[scene.long(), :4, :, None] * scale.clamp_min(1e-4)
        rms = noise.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-6)
        # One factor per complete paired vector preserves relative feature and component directions.
        noise = (noise * (ceiling/rms).amin(dim=2, keepdim=True).clamp_max(1)).flatten(2)
    modes = torch.randint(4, (len(encoded), 4, 1), device=encoded.device, generator=generator)
    noisy = torch.cat((encoded[:, 1:5, :16] + noise[..., :16] * ((modes & 1) != 0),
                       encoded[:, 1:5, 16:32] + noise[..., 16:] * ((modes & 2) != 0),
                       encoded[:, 1:5, 32:]), -1)
    scale, shift = predictor.action_encoder(actions[:, 1:])
    output = predictor.step(noisy.flatten(0, 1), actions[:, 1:].flatten(0, 1),
                            (noisy*(1+scale)+shift).flatten(0, 1),
                            scene[:, None].expand(-1, 4).flatten()).reshape(len(encoded), 4, 256)
    return output, noise


def spread(preds):
    """How far the predictors are from their mean, relative to the mean prediction's scale."""
    center = preds.mean(0)
    rms = (preds - center).square().mean().sqrt()
    return rms, rms / center.square().mean().sqrt().clamp_min(1e-8)


def training_loss(model, frames, actions, vcreg, update):
    encoded = model.encode_training(frames)
    latest = frames[:, 2]
    preds = model.rollouts(encoded[:, 0], actions, latest)
    prediction_keys = ("mse", "infonce", "branch_balance")
    once, per = None, []
    scene = scene_from_frame(latest)
    for member, pred in zip(model.predictor.members, preds):
        terms = structured_loss(pred, encoded, vcreg)
        if once is None:  # the encoder-only terms, counted once
            once = {k: v for k, v in terms.items() if k not in prediction_keys}
        terms = {k: terms[k] for k in prediction_keys}
        terms["dedicated_position"] = POSITION_WEIGHT * component_mse(pred, encoded)[0]
        output, noise = corrupted(member, encoded, pred, actions, scene, update)
        aux = recovery_terms(output, encoded[:, 1:])
        aux["dedicated_position"] = POSITION_WEIGHT * component_mse(output, encoded[:, 1:])[0]
        terms["noise_recovery"] = NOISE_WEIGHT * sum(aux.values())
        terms["noise_p_rms"] = noise[..., :16].detach().square().mean().sqrt()
        terms["noise_v_rms"] = noise[..., 16:].detach().square().mean().sqrt()
        per.append(terms)
    averaged = {k: torch.stack([t[k] for t in per]).mean() for k in per[0]}
    loss = sum(once.values()) + sum(v for k, v in averaged.items() if not k.startswith("noise_") or k == "noise_recovery")
    with torch.no_grad():
        mean = preds.mean(0)
        logs = {"ensemble/mse": (mean - encoded[:, 1:]).square().mean(),
                "ensemble/infonce": torch.stack([info_nce(mean[:, k], encoded[:, k + 1])
                                                 for k in range(mean.shape[1])]).mean(),
                **{f"ensemble/{name}_mse": value for name, value in zip("pver", component_mse(mean, encoded))}}
        rms, relative = spread(preds.detach().float())
    logs.update({f"mean_over_predictors/{k}": v.detach() for k, v in averaged.items()})
    logs.update({f"once/{k}": v.detach() for k, v in once.items()})
    logs.update(predictor_spread=rms, predictor_spread_relative=relative, loss=loss.detach())
    return loss, logs


def training_forward(self, batch, stage):
    """stable-pretraining's forward hook; ``self`` is the spt.Module holding the model as ``backbone``."""
    frames = to_model_frames(batch["frames"])
    loss, logs = training_loss(self.backbone, frames, batch["actions"], self.vcreg, self.trainer.global_step)
    self.log_dict({f"train/{k}": v.detach() for k, v in logs.items()}, on_step=True, on_epoch=False)
    return {"loss": loss}
