"""Matched S3 variants with training-only balanced and mixed-rollout objectives."""
import json
from functools import lru_cache
from pathlib import Path

import torch

from structured_models import PARTS, StructuredModel, structured_loss
from variants import reference
from warm_variants import scene_from_frame

HERE = Path(__file__).resolve().parent
SETTINGS = json.loads((HERE / "configs/structured_dynamics_improvement.json").read_text())
BALANCE_FILE = HERE / "configs/structured_prediction_balance.json"
PREDICTION_TERMS = ("mse", "infonce", "branch_balance")


def build_transition(name):
    model = StructuredModel("S3")
    model.candidate = name
    model.predictor.direct_position = SETTINGS["models"][name].get("direct", False)
    return model


@lru_cache(maxsize=1)
def balance():
    return json.loads(BALANCE_FILE.read_text())


def component_mse(pred, encoded):
    return tuple(part.mean() for part in (pred - encoded[:, 1:]).square().split(PARTS, -1))


def weights(name):
    if SETTINGS["models"][name].get("balanced"):
        return tuple(balance()["mse_weights"][key] for key in "pver")
    return tuple(25 * size / sum(PARTS) for size in PARTS)


def prediction_terms(pred, encoded, coefficients):
    target = encoded[:, 1:]
    parts = component_mse(pred, encoded)
    nce = torch.stack([reference.info_nce(a, b) for a, b in zip(pred.unbind(1), target.unbind(1))]).mean()
    return {"mse": sum(w * part for w, part in zip(coefficients, parts)),
            "infonce": 8 * nce, "branch_balance": (parts[0] + parts[1]) / 2}


def teacher_mask(encoded, steps, update):
    generator = torch.Generator(device=encoded.device)
    generator.manual_seed(SETTINGS["teacher_seed"] + update)
    return torch.rand((len(encoded), steps - 1), device=encoded.device, generator=generator) < SETTINGS["teacher_probability"]


def rollout_pair(predictor, encoded, actions, scene, mask):
    scale, shift = predictor.action_encoder(actions)

    def step(state, k, block):
        return predictor.step(state, block, state * (1 + scale[:, k]) + shift[:, k], scene)

    ordinary, mixed = [], []
    state = encoded[:, 0]
    for k, block in enumerate(actions.unbind(1)):
        state = step(state, k, block)
        ordinary.append(state)
        if k:
            incoming = torch.where(mask[:, k - 1, None], encoded[:, k], mixed[-1])
            mixed.append(step(incoming, k, block))
        else:
            mixed.append(state)
    return torch.stack(ordinary, 1), torch.stack(mixed, 1)


def transition_loss(model, encoded, actions, latest_frame, vcreg, update):
    name = model.candidate
    config = SETTINGS["models"][name]
    mixed = None
    if config.get("mixed"):
        mask = teacher_mask(encoded, actions.shape[1], update)
        pred, mixed = rollout_pair(model.predictor, encoded, actions, scene_from_frame(latest_frame), mask)
    else:
        pred = model.rollout(encoded[:, :1], actions, latest_frame)
    terms = structured_loss(pred, encoded, vcreg, return_weighted=True)
    parts = component_mse(pred, encoded)
    coefficients = weights(name)
    if config.get("balanced"):
        terms["mse"] = sum(w * part for w, part in zip(coefficients, parts))
    if config.get("position_weight"):
        terms["dedicated_position"] = config["position_weight"] * parts[0]
    if mixed is not None:
        terms.update({f"mixed_{key}": SETTINGS["mixed_weight"] * value
                      for key, value in prediction_terms(mixed, encoded, coefficients).items()})
    total = sum(terms.values())
    logs = {"loss": total, **terms, **{f"{key}_mse": value for key, value in zip("pver", parts)}}
    return total, pred, logs
