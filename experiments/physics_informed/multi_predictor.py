"""Several predictors over one encoder, and latent-noise recovery, on F5 and X8 (M1-M4).

M1  F5 + latent-noise recovery loss
M2  F5 + latent-noise recovery loss + 5 predictors
M3  F5 + 5 predictors
M4  X8 + 5 predictors (X8 already trains with its own noise recovery loss)

Predictors share the encoder. Each predictor rolls out all five action blocks on its own and the exported model
outputs their mean. Loss terms that read a prediction are computed per predictor and averaged; terms that read only
the encoder's latents are computed once. With one predictor and no noise the loss equals F5's; with one predictor
M4's loss equals X8's (test_multi_predictor.py checks both).

F5 noise recovery follows X8 (breakthrough_models.corrupted) on F5's undivided latent: at boundaries 1-4 each sample
borrows the detached rollout error of a random same-scene sample in the batch (possibly itself, as X8), half the
(sample, boundary) pairs stay clean, and the predictor takes one step from the noisy encoded state toward the next
encoded state. The error is used at its own size: F5 has no T1-style calibration, so X8's cap is not applied.
"""
import types

import torch
from torch import nn

from final_candidates import CandidateModel
from structured_models import PARTS, StructuredPredictor
from variants import BlockPredictor, ablations, reference
from warm_variants import scene_from_frame

MODELS = {  # id: (base model, predictors, noise recovery)
    "M1": ("F5", 1, True),
    "M2": ("F5", 5, True),
    "M3": ("F5", 5, False),
    "M4": ("X8", 5, True),
}
NOISE_WEIGHT = .5
NOISE_SEED = 7311  # X8's per-update seed offset
CLEAN_PROBABILITY = .5
BOUNDARIES = 4  # noisy states at encoded steps 1-4, each predicting the next encoded step


class PredictorEnsemble(nn.Module):
    """Independent predictors. ``rollouts`` stacks their predictions, ``forward`` averages them."""

    def __init__(self, members, structured):
        super().__init__()
        self.members = nn.ModuleList(members)
        self.structured = structured

    def rollouts(self, z, actions, scene=None):
        if self.structured:
            return torch.stack([member(z, actions, scene) for member in self.members])
        return torch.stack([member(z, actions) for member in self.members])

    def forward(self, z, actions, scene=None):
        return self.rollouts(z, actions, scene).mean(0)


class MultiPredictorModel(nn.Module):
    def __init__(self, name, count=None, noise=None):
        super().__init__()
        base, default_count, default_noise = MODELS[name]
        self.candidate = name
        self.base = base
        self.count = default_count if count is None else count
        self.noise = default_noise if noise is None else noise
        if base == "F5":
            # Construct F5 exactly as final_candidates does, so the encoder and first predictor start from F5's
            # initialization at the same seed. Further predictors are new draws (not copies of the first).
            source = CandidateModel("F5")
            members = [source.predictor] + [BlockPredictor("P1") for _ in range(self.count - 1)]
        else:
            from transition_models import build_transition
            source = build_transition("T1")  # X8's architecture (breakthrough_models.build_exploratory)
            members = [source.predictor] + [StructuredPredictor("S3") for _ in range(self.count - 1)]
            for member in members[1:]:
                member.direct_position = source.predictor.direct_position
        self.encoder = source.encoder
        self.predictor = PredictorEnsemble(members, structured=base == "X8")

    def encode_training(self, frames):
        return self.encoder.embed(frames)

    def rollouts(self, current, actions, latest_frame):
        """[predictors, B, 5, D] from the current latent [B, D]."""
        scene = scene_from_frame(latest_frame) if self.predictor.structured else None
        return self.predictor.rollouts(current, actions, scene)

    def forward(self, frames, actions):
        current = self.encoder.embed(frames)
        return torch.cat((current, self.rollouts(current[:, 0], actions, frames[:, -1]).mean(0)), 1)


# ------------------------------------------------------------------------------------------------ noise recovery

def borrowed_noise(errors, scene, update):
    """Donor errors [B, 4, D] from same-scene samples, zeroed for a random half of the (sample, boundary) pairs.

    The donors and the clean mask depend only on the scene labels and the update, so every predictor of a model
    uses the same draws applied to its own errors."""
    generator = torch.Generator(device=errors.device).manual_seed(NOISE_SEED + update)
    valid = scene[:, None] == scene[None, :]
    donors = torch.multinomial(valid.float(), BOUNDARIES, replacement=True, generator=generator)
    noise = errors[donors, torch.arange(BOUNDARIES, device=errors.device)[None]]
    keep = torch.rand((len(errors), BOUNDARIES, 1), device=errors.device, generator=generator) >= CLEAN_PROBABILITY
    return noise * keep, keep


def f5_recovery_step(member, noisy, actions):
    """One F5 predictor step from noisy encoded states 1-4 with action blocks 1-4: [B, 4, D]."""
    b, n, d = noisy.shape
    scale, shift = member.encode_actions(actions)
    output = member.cell(noisy.flatten(0, 1), actions[:, 1:].flatten(0, 1),
                         (scale[:, 1:].flatten(0, 1), shift[:, 1:].flatten(0, 1)))
    return output.reshape(b, n, d)


def f5_prediction_terms(pred, target, weights):
    """The prediction terms of loss_from_embeddings (MSE and InfoNCE, averaged over horizons), unweighted."""
    mse = (pred - target).square().mean()
    nce = sum(reference.info_nce(pred[:, k], target[:, k], weights["tau"]) for k in range(pred.shape[1])) / pred.shape[1]
    return {"mse": mse, "infonce": nce}


# ------------------------------------------------------------------------------------------------------- losses

def spread(preds):
    """How far the predictors are from their mean, relative to the mean prediction's scale."""
    center = preds.mean(0)
    rms = (preds - center).square().mean().sqrt()
    return rms, rms / center.square().mean().sqrt().clamp_min(1e-8)


def f5_loss(module, model, frames, actions, loss_name):
    weights = ablations.LOSS_PRESETS[loss_name]
    if weights.get("views", 2) != 2 or weights.get("contrastive", "infonce") != "infonce" or weights["sigreg"]:
        raise ValueError("multi-predictor F5 models use the plain InfoNCE presets")
    encoded = model.encode_training(frames).float()
    target = encoded[:, 1:]
    preds = model.rollouts(encoded[:, 0], actions, frames[:, 2]).float()
    once = {"vcreg": weights["vcreg"] * module.vcreg(encoded.flatten(0, 1)),
            "vcreg_t": weights["vcreg_t"] * module.vcreg((encoded - encoded.mean(1, keepdim=True)).flatten(0, 1))}
    per = []
    if model.noise:
        scene = scene_from_frame(frames[:, 2])
        update = module.trainer.global_step
    for member, pred in zip(model.predictor.members, preds):
        values = f5_prediction_terms(pred, target, weights)
        terms = {"mse": weights["mse"] * values["mse"], "infonce": weights["infonce"] * values["infonce"]}
        if model.noise:
            noise, keep = borrowed_noise((pred[:, :BOUNDARIES] - encoded[:, 1:BOUNDARIES + 1]).detach(), scene, update)
            output = f5_recovery_step(member, encoded[:, 1:BOUNDARIES + 1] + noise, actions).float()
            recovery = f5_prediction_terms(output, encoded[:, 2:], weights)
            terms["noise_recovery"] = NOISE_WEIGHT * (weights["mse"] * recovery["mse"]
                                                      + weights["infonce"] * recovery["infonce"])
            terms["noise_rms"] = noise.detach().square().mean().sqrt()
            terms["noise_fraction"] = keep.float().mean()
        per.append(terms)
    averaged = {k: torch.stack([t[k] for t in per]).mean() for k in per[0]}
    loss = sum(once.values()) + sum(v for k, v in averaged.items() if k not in ("noise_rms", "noise_fraction"))
    with torch.no_grad():
        # Diagnostics of the exported (averaged) prediction, as loss_from_embeddings logs them for single models.
        _, logs = ablations.loss_from_embeddings(preds.mean(0), target, encoded, module.vcreg, module.sigreg,
                                                 loss_name)
    logs = {f"ensemble/{k}": v for k, v in logs.items()}
    return loss, averaged, once, preds, logs


def x8_loss(module, model, frames, actions, loss_name):
    from breakthrough_models import POSITION_WEIGHT, corrupted
    from structured_models import structured_loss
    from transition_models import component_mse, prediction_terms, weights as transition_weights

    if loss_name != "ref_nce8x":
        raise ValueError("M4 uses X8's fixed structured objective (ref_nce8x)")
    encoded = model.encode_training(frames)
    latest = frames[:, 2]
    preds = model.rollouts(encoded[:, 0], actions, latest)
    prediction_keys = ("mse", "infonce", "branch_balance")
    once, per = None, []
    scene = scene_from_frame(latest)
    for member, pred in zip(model.predictor.members, preds):
        terms = structured_loss(pred, encoded, module.vcreg, return_weighted=True)
        if once is None:
            once = {k: v for k, v in terms.items() if k not in prediction_keys}
        terms = {k: terms[k] for k in prediction_keys}
        terms["dedicated_position"] = POSITION_WEIGHT * component_mse(pred, encoded)[0]
        if model.noise:
            output, noise = corrupted(types.SimpleNamespace(predictor=member), encoded, pred, actions, scene,
                                      module.trainer.global_step)
            aux = prediction_terms(output, encoded[:, 1:], transition_weights("T1"))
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
                "ensemble/infonce": torch.stack([reference.info_nce(mean[:, k], encoded[:, k + 1])
                                                 for k in range(mean.shape[1])]).mean(),
                **{f"ensemble/{name}_mse": value for name, value in zip("pver", component_mse(mean, encoded))}}
    return loss, averaged, once, preds, logs


def training_loss(module, batch, frames, loss_name):
    model = module.backbone
    actions = batch["actions"]
    build = f5_loss if model.base == "F5" else x8_loss
    loss, averaged, once, preds, logs = build(module, model, frames, actions, loss_name)
    with torch.no_grad():
        rms, relative = spread(preds.detach().float())
    logs.update({f"mean_over_predictors/{k}": v.detach() for k, v in averaged.items()})
    logs.update({f"once/{k}": v.detach() for k, v in once.items()})
    logs.update(predictor_spread=rms, predictor_spread_relative=relative, loss=loss.detach())
    return loss, logs
