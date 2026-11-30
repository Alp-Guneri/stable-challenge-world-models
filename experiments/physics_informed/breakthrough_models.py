"""Spatial dynamics, prefix corrections and training losses for the X series."""
import json
from functools import lru_cache

import torch
from torch import nn
from torch.nn import functional as F

from shared import ROOT
from structured_models import PARTS, StructuredEncoder, StructuredPredictor, structured_loss
from transition_models import build_transition, component_mse, prediction_terms, weights
from variants import ablations, reference
from warm_variants import scene_from_frame

SPATIAL_SCALE = ROOT / "corpus/experiments/breakthrough_campaign/validation/X3/spatial_scale.json"
POSITION_WEIGHT = 25
HARD_SETTINGS = {"X4": (16, 4), "X5": (16, 4), "Y2": (16, 4), "Y3": (16, 4),
                 "Y4": (16, 8), "Y5": (32, 4), "Y6": (32, 8), "Y8": (16, 4)}
MOTION_MODELS = {"Y7", "Z1", "Z2", "Z3", "Z4"}
SPATIAL_MODELS = {"X1", "X2", "X3", "Y2"} | MOTION_MODELS
LOCAL_SPATIAL_LOSS = {"X3", "Y2"} | MOTION_MODELS


class SpatialEncoder(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.features = reference.Encoder().conv[:9]
        self.project = nn.Conv2d(128, 32, 1)
        self.readout = nn.Linear(32 * 8 * 8, dim)

    def maps(self, frames):
        windows = torch.stack([frames[:, k:k+3] for k in range(frames.size(1)-2)], 1)
        state = self.project(self.features(windows.reshape(-1, 9, 64, 64) - .5))
        return state.reshape(frames.size(0), -1, 32, 8, 8)

    def embed(self, frames):
        return self.readout(self.maps(frames).flatten(2))


class SpatialDynamics(nn.Module):
    def __init__(self, structured=False):
        super().__init__()
        self.action = reference.ActionEncoder(32)
        self.physical = nn.Linear(64, 16) if structured else None
        xy = torch.linspace(-1, 1, 8)
        self.register_buffer("coords", torch.stack(torch.meshgrid(xy, xy, indexing="xy"))[None])
        self.input = nn.Sequential(nn.Conv2d(44 + 16 * structured, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.GELU())
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.GELU(),
                          nn.Conv2d(64, 64, 3, padding=1), nn.GroupNorm(8, 64))
            for _ in range(2)
        ])
        self.output = nn.Conv2d(64, 32, 3, padding=1)

    def step(self, state, action, scale, shift, physical=None):
        broadcast = lambda value: value[..., None, None].expand(-1, -1, 8, 8)
        parts = [state * (1 + scale[..., None, None]) + shift[..., None, None],
                 broadcast(action), self.coords.expand(state.size(0), -1, -1, -1)]
        if self.physical is not None:
            parts.append(broadcast(self.physical(physical)))
        h = self.input(torch.cat(parts, 1))
        for block in self.blocks:
            h = F.gelu(h + block(h))
        return state + self.output(h)


class SpatialStructuredEncoder(StructuredEncoder):
    def __init__(self):
        super().__init__()
        self.residual = SpatialEncoder(192)

    def embed(self, frames):
        return torch.cat((self.physical(frames), self.residual.embed(frames)), -1)

    def physical(self, frames):
        p, appearance, _ = self.spatial_features(frames)
        v = self.motion(torch.cat((p[:, 1:-1]-p[:, :-2], p[:, 2:]-p[:, 1:-1]), -1))
        e = self.environment((appearance[:, :-2]+appearance[:, 1:-1]+appearance[:, 2:])/3)
        return torch.cat((p[:, 2:], v, e), -1)


class SpatialModel(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.candidate = name
        structured = name == "X2"
        self.encoder = SpatialStructuredEncoder() if structured else SpatialEncoder(256)
        self.predictor = SpatialDynamics(structured)
        if structured:
            self.predictor.vector = StructuredPredictor("S3")
            del self.predictor.vector.residual

    def encode(self, frames):
        if self.candidate == "X2":
            maps = self.encoder.residual.maps(frames)
            physical = self.encoder.physical(frames)
            return maps, torch.cat((physical, self.encoder.residual.readout(maps.flatten(2))), -1)
        maps = self.encoder.maps(frames)
        return maps, self.encoder.readout(maps.flatten(2))

    def predict(self, z, state, actions, frame):
        predictor = self.predictor
        scale, shift = predictor.action(actions)
        vector = getattr(predictor, "vector", None)
        if vector is not None:
            vs, vb = vector.action_encoder(actions)
            scene = scene_from_frame(frame)
        outputs, maps = [], []
        for k, action in enumerate(actions.unbind(1)):
            physical = z[:, :64] if vector is not None else None
            state = predictor.step(state, action, scale[:, k], shift[:, k], physical)
            maps.append(state)
            if vector is None:
                z = self.encoder.readout(state.flatten(1))
            else:
                h = vector.trunk(torch.cat((vector.state_film(z*(1+vs[:, k])+vb[:, k], z, scene), action), -1))
                p, v, e, _ = z.split(PARTS, -1)
                v = v + vector.motion(h)
                p = p + vector.position(torch.cat((h, v), -1))
                z = torch.cat((p, v, e, self.encoder.residual.readout(state.flatten(1))), -1)
            outputs.append(z)
        return torch.stack(outputs, 1), torch.stack(maps, 1)

    def forward(self, frames, actions):
        maps, encoded = self.encode(frames)
        prediction, _ = self.predict(encoded[:, 0], maps[:, 0], actions, frames[:, -1])
        return torch.cat((encoded, prediction), 1)


class PrefixCorrection(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.prefix = nn.Sequential(nn.Linear(75, 256), nn.GELU(), nn.Linear(256, 128))
        self.horizon = nn.Embedding(5, 16)
        self.correct = nn.Sequential(nn.Linear(656, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 224))
        nn.init.zeros_(self.correct[-1].weight)
        nn.init.zeros_(self.correct[-1].bias)
        self.register_buffer("mask", torch.arange(25)[None] < (5 * torch.arange(1, 6))[:, None])

    @property
    def state_film(self):
        return self.base.state_film

    def apply_correction(self, z, base, actions, k=None):
        seq = actions.reshape(-1, 25, 2)
        indices = slice(None) if k is None else slice(k, k+1)
        mask = self.mask[None, indices, :, None].expand(z.size(0), -1, -1, -1)
        prefix = self.prefix(torch.cat((seq[:, None] * mask, mask.to(seq.dtype)), -1).flatten(2))
        horizon = self.horizon.weight[None, indices].expand(z.size(0), -1, -1)
        dp, dv, dr = self.correct(torch.cat((z[:, None].expand_as(base), base, prefix, horizon), -1)).split((16, 16, 192), -1)
        p, v, e, r = base.split(PARTS, -1)
        return torch.cat((p+dp, v+dv, e, r+dr), -1)

    def forward(self, z, actions, scene):
        return self.apply_correction(z, self.base(z, actions, scene), actions)


class SingleAction(StructuredPredictor):
    def __init__(self):
        super().__init__("S3")
        self.action_encoder = nn.Sequential(nn.Linear(2, 64), nn.GELU(), nn.Linear(64, 512))
        nn.init.zeros_(self.action_encoder[-1].weight)
        nn.init.zeros_(self.action_encoder[-1].bias)
        self.trunk[0] = nn.Linear(258, 512)

    def forward(self, z, actions, scene):
        actions = actions.reshape(-1, 25, 2)
        scale, shift = self.action_encoder(actions).chunk(2, -1)
        outputs = []
        for k, action in enumerate(actions.unbind(1)):
            h = self.trunk(torch.cat((self.state_film(z*(1+scale[:, k])+shift[:, k], z, scene), action), -1))
            p, v, e, r = z.split(PARTS, -1)
            v = v + self.motion(h)/5
            z = torch.cat((p+self.position(torch.cat((h, v), -1))/5, v, e, r+self.residual(h)/5), -1)
            if (k+1) % 5 == 0:
                outputs.append(z)
        return torch.stack(outputs, 1)


def build_exploratory(name):
    if name in SPATIAL_MODELS:
        model = SpatialModel(name)
        if name == "Y7":
            from round_y_motion import attach_heads
            attach_heads(model)
        return model
    if name == "X5":
        from final_candidates import CandidateModel
        model = CandidateModel("F5")
    else:
        model = build_transition("T1")
        if name in {"X6", "Y8"}:
            model.predictor = PrefixCorrection(model.predictor)
        if name == "X7":
            model.predictor = SingleAction()
    model.candidate = name
    return model


def hard_nce(pred, target, temperature=.1, *, k=16, relative_weight=4):
    logits = F.normalize(pred, dim=-1) @ F.normalize(target, dim=-1).T / temperature
    n = len(pred)
    positive = torch.arange(n, device=pred.device)
    mask = torch.eye(n, dtype=torch.bool, device=pred.device)
    negatives = logits.masked_fill(mask, -torch.inf)
    if n < 2:
        return logits.sum() * 0, {key: logits.sum() * 0 for key in
                                   ("hard_negative_similarity", "contrastive_margin", "effective_negatives",
                                    "positive_similarity", "ordinary_negative_weight", "hard_negative_weight")}
    count = min(k, n-1)
    selected = negatives.detach().topk(count, dim=1).indices
    normalizer = (n-1) / (n-1 + (relative_weight-1)*count)
    weights = torch.ones_like(logits).scatter_(1, selected, float(relative_weight)) * normalizer
    adjusted = logits + weights.log().masked_fill(mask, 0.)
    probs = (negatives + weights.log()).softmax(-1)
    stats = {"hard_negative_similarity": negatives.gather(1, selected).mean() * temperature,
             "contrastive_margin": (logits.diagonal() - negatives.max(1).values).mean() * temperature,
             "effective_negatives": probs.square().sum(1).reciprocal().mean(),
             "positive_similarity": logits.diagonal().mean() * temperature,
             "ordinary_negative_weight": logits.new_tensor(normalizer),
             "hard_negative_weight": logits.new_tensor(normalizer * relative_weight)}
    return F.cross_entropy(adjusted, positive), stats


@lru_cache(maxsize=1)
def corruption_scale(path):
    return json.loads(path.read_text())


def corrupted(model, encoded, pred, actions, scene, update):
    from breakthrough_corruption import CALIBRATION
    generator = torch.Generator(device=encoded.device).manual_seed(7311 + update)
    # Sample paired vectors in the current basis, separately by scene and forecast boundary.
    error = (pred[:, :4, :32] - encoded[:, 1:5, :32]).detach()
    valid = scene[:, None] == scene[None, :]
    donors = torch.multinomial(valid.float(), 4, replacement=True, generator=generator)
    noise = error[donors, torch.arange(4, device=error.device)[None]].reshape(-1, 4, 2, 16)
    archived = corruption_scale(CALIBRATION)
    ratios = torch.as_tensor(archived["relative_rms"], device=encoded.device, dtype=encoded.dtype)
    with torch.no_grad():
        current = encoded[:, 1:5, :32].reshape_as(noise)
        membership = valid.float() / valid.sum(1, keepdim=True)
        flat = current.flatten(1)
        variance = (membership @ flat.square() - (membership @ flat).square()).clamp_min(0.)
        scale = variance.reshape_as(noise).mean(-1, keepdim=True).sqrt()
        ceiling = archived["scale_ceiling_multiple"] * ratios[scene.long(), :4, :, None] * scale.clamp_min(1e-4)
        rms = noise.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-6)
        # One factor per complete paired vector preserves relative feature and component directions.
        noise = (noise * (ceiling/rms).amin(dim=2, keepdim=True).clamp_max(1)).flatten(2)
    modes = torch.randint(4, (len(encoded), 4, 1), device=encoded.device, generator=generator)
    noisy = torch.cat((encoded[:, 1:5, :16] + noise[..., :16] * ((modes & 1) != 0),
                       encoded[:, 1:5, 16:32] + noise[..., 16:] * ((modes & 2) != 0),
                       encoded[:, 1:5, 32:]), -1)
    predictor = model.predictor
    scale, shift = predictor.action_encoder(actions[:, 1:])
    output = predictor.step(noisy.flatten(0, 1), actions[:, 1:].flatten(0, 1),
                            (noisy*(1+scale)+shift).flatten(0, 1),
                            scene[:, None].expand(-1, 4).flatten()).reshape(len(encoded), 4, 256)
    return output, noise


def loss_terms(module, batch, frames, loss_name):
    model = module.backbone
    name = model.candidate
    actions = batch["actions"]
    latest = frames[:, 2]
    if name in SPATIAL_MODELS:
        maps, encoded = model.encode(frames)
        pred, predicted_maps = model.predict(encoded[:, 0], maps[:, 0], actions, latest)
    else:
        encoded = model.encode_training(frames)
        pred = model.rollout(encoded[:, :1], actions, latest) if name != "X5" else model.predictor(encoded[:, 0], actions)
    if name in SPATIAL_MODELS - {"X2"} or name == "X5":
        loss, logs = ablations.loss_from_embeddings(pred, encoded[:, 1:], encoded, module.vcreg, module.sigreg, loss_name)
        if name in HARD_SETTINGS:
            # Replace the original term while keeping its exact gradient for the other losses.
            original = torch.stack([reference.info_nce(p, t) for p, t in zip(pred.unbind(1), encoded[:, 1:].unbind(1))]).mean()
    else:
        terms = structured_loss(pred, encoded, module.vcreg, return_weighted=True)
        terms["dedicated_position"] = POSITION_WEIGHT * component_mse(pred, encoded)[0]
        loss, logs = sum(terms.values()), terms
        if name in HARD_SETTINGS:
            original = terms["infonce"] / 8
    if name in HARD_SETTINGS:
        k, weight = HARD_SETTINGS[name]
        pairs = [hard_nce(p, t, k=k, relative_weight=weight) for p, t in zip(pred.unbind(1), encoded[:, 1:].unbind(1))]
        hard = torch.stack([value for value, _ in pairs]).mean()
        loss = loss + 8 * (hard - original)
        logs.update({key: torch.stack([stats[key] for _, stats in pairs]).mean() for key in pairs[0][1]})
        logs["hard_infonce"] = hard
    if name in {"X8", "Y3"}:
        output, noise = corrupted(model, encoded, pred, actions, scene_from_frame(latest), module.trainer.global_step)
        aux = prediction_terms(output, encoded[:, 1:], weights("T1"))
        if name == "Y3":
            aux["infonce"] = 8 * torch.stack([
                hard_nce(p, t)[0] for p, t in zip(output.unbind(1), encoded[:, 2:].unbind(1))
            ]).mean()
        aux["dedicated_position"] = POSITION_WEIGHT * component_mse(output, encoded[:, 1:])[0]
        loss = loss + .5 * sum(aux.values())
        logs.update(corruption_loss=sum(aux.values()), corruption_p_rms=noise[..., :16].square().mean().sqrt(),
                    corruption_v_rms=noise[..., 16:].square().mean().sqrt())
    if name in SPATIAL_MODELS:
        spatial_loss = (predicted_maps - maps[:, 1:]).square().mean()
        if name in LOCAL_SPATIAL_LOSS:
            scale = corruption_scale(SPATIAL_SCALE)["coefficient"]
            loss = loss + scale * spatial_loss
        logs.update(spatial_mse=spatial_loss, spatial_rms=maps.square().mean().sqrt(),
                    spatial_variance=maps.var(dim=0, unbiased=False).mean())
    if name in MOTION_MODELS:
        from round_y_motion import motion_losses
        auxiliary = motion_losses(model, batch, frames, maps[:, 1:], predicted_maps, encoded[:, 1:], pred)
        loss = loss + .25 * (auxiliary["motion_spatial"] + auxiliary["motion_embedding"])
        logs.update(auxiliary)
    logs["loss"] = loss
    return loss, logs
