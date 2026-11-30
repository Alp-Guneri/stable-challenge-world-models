"""Fit frozen balancing constants on S3 development windows and validate T variants."""
import hashlib
import json

import numpy as np
import torch

from shared import CORPUS, DEV_END, STAGE, load, write_json
from structured_models import PARTS, StructuredModel, structured_loss
from transition_models import BALANCE_FILE, SETTINGS, component_mse, rollout_pair, transition_loss
from variants import reference
from warm_variants import scene_from_frame

ARCHIVED = STAGE.parent / "hybrid_structured/training/S3/cnn-mlp-ref_nce8x/seed0/step_24576/training.ckpt"


@torch.no_grad()
def verify_contract(model, batch, vcreg):
    frames = reference.to_model_frames(batch["frames"])
    actions = batch["actions"]
    baseline = StructuredModel("S3")
    baseline.load_state_dict(model.state_dict())
    original_z = baseline.encode_training(frames)
    z = model.encode_training(frames)
    torch.testing.assert_close(z, original_z, rtol=0, atol=0)
    scene = scene_from_frame(frames[:, 2])
    zero = torch.zeros((len(z), 4), dtype=torch.bool)
    ordinary, mixed = rollout_pair(model.predictor, z, actions, scene, zero)
    native = model.rollout(z[:, :1], actions, frames[:, 2])
    torch.testing.assert_close(ordinary, native, rtol=0, atol=0)
    torch.testing.assert_close(mixed, native, rtol=0, atol=0)
    _, teacher = rollout_pair(model.predictor, z, actions, scene, ~zero)
    scale, shift = model.predictor.action_encoder(actions)
    for k in range(5):
        state = z[:, k]
        y = model.predictor.step(state, actions[:, k], state * (1 + scale[:, k]) + shift[:, k], scene)
        torch.testing.assert_close(teacher[:, k], y, rtol=0, atol=0)
    torch.testing.assert_close(native[..., 32:64], z[:, :1, 32:64].expand_as(native[..., 32:64]), rtol=0, atol=0)
    if not model.predictor.direct_position:
        torch.testing.assert_close(native, baseline.rollout(z[:, :1], actions, frames[:, 2]), rtol=0, atol=0)
    else:
        delta = []
        hook = model.predictor.position.register_forward_hook(lambda _m, _i, y: delta.append(y))
        model.rollout(z[:, :1], actions, frames[:, 2])
        hook.remove()
        torch.testing.assert_close(native[..., :16], torch.stack(delta, 1), rtol=0, atol=0)
        torch.testing.assert_close(native[:, 0, 16:], baseline.rollout(z[:, :1], actions, frames[:, 2])[:, 0, 16:])
        print("initial position outputs", initial_position_comparison(z, native, baseline.rollout(z[:, :1], actions, frames[:, 2])))
    total, pred, terms = transition_loss(model, z, actions, frames[:, 2], vcreg, 0)
    torch.testing.assert_close(pred, native, rtol=0, atol=0)
    assert torch.isfinite(total)
    if model.candidate in ("T1", "T3", "T5"):
        expected = structured_loss(pred, z, vcreg, return_weighted=True)
        for key, value in expected.items():
            torch.testing.assert_close(value, terms[key], rtol=0, atol=0)
        if model.candidate == "T1":
            torch.testing.assert_close(terms["dedicated_position"], 25 * component_mse(pred, z)[0])


def initial_position_comparison(encoded, direct, residual):
    result={}
    for name,pred in (("direct",direct),("residual",residual)):
        pos=pred[...,:16]
        before=torch.cat((encoded[:,:1,:16],pos[:,:-1]),1)
        updates=pos-before
        result[name]={"position_mean":float(pos.mean()),"position_std":float(pos.std(unbiased=False)),
                      "position_rms":float(pos.square().mean().sqrt()),
                      "first_update_rms":float(updates[:,0].square().mean().sqrt()),
                      "all_updates_rms":float(updates.square().mean().sqrt())}
    return result


def calibrate(device):
    from stable_pretraining.losses.utils import VCRegLoss
    from transition_models import build_transition

    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    saved = torch.load(ARCHIVED, map_location="cpu", weights_only=False)
    assert saved["global_step"] == 24576
    state = {k.removeprefix("backbone."): v for k, v in saved["state_dict"].items() if k.startswith("backbone.")}
    model = build_transition("T1").eval().to(device)
    model.load_state_dict(state, strict=True)
    data = reference.Windows(load(CORPUS), np.arange(DEV_END))
    sampler = torch.utils.data.WeightedRandomSampler(data.weights, SETTINGS["development_batches"] * 128,
        replacement=True, generator=torch.Generator().manual_seed(SETTINGS["development_seed"]))
    loader = torch.utils.data.DataLoader(data, batch_size=128, sampler=sampler, num_workers=0)
    encoded, errors, gradient_checks = [], [], []
    param = list(model.predictor.position.parameters())
    for batch in loader:
        frames = reference.to_model_frames(batch["frames"].to(device))
        z = model.encode_training(frames)
        total, pred, terms = transition_loss(model, z, batch["actions"].to(device), frames[:, 2],
                                             VCRegLoss(std_coeff=25, cov_coeff=1), 0)
        for key in ("dedicated_position", "mse", "infonce", "branch_balance"):
            grads = torch.autograd.grad(terms[key], param, retain_graph=True)
            assert all(torch.isfinite(g).all() for g in grads)
            gradient_checks.append({"term": key, "weighted_value": float(terms[key].detach()),
                                    "position_head_rms": float(torch.cat([g.flatten() for g in grads]).square().mean().sqrt())})
        assert torch.isfinite(total)
        encoded.append(z.detach().cpu())
        errors.append(torch.stack(component_mse(pred.detach(), z.detach())).cpu())
    z = torch.cat(encoded).flatten(0, 1).double()
    variances = [float(v.var(0, unbiased=False).mean()) for v in z.split(PARTS, -1)]
    mse = torch.stack(errors).double().mean(0).tolist()
    floored = [max(v, SETTINGS["variance_floor"]) for v in variances]
    dynamic = (0, 1, 3)
    scale = (sum(mse[i] * PARTS[i] / 256 for i in dynamic) /
             (sum(mse[i] / floored[i] for i in dynamic) / 3))
    weights = [25 * scale / (3 * floored[i]) if i in dynamic else 25 * PARTS[i] / 256 for i in range(4)]
    assert abs(sum(weights[i]*mse[i] for i in range(4)) - 25*sum(m*d/256 for m,d in zip(mse,PARTS))) < 1e-8
    digest = hashlib.file_digest(ARCHIVED.open("rb"), "sha256").hexdigest()
    write_json(BALANCE_FILE, dict(archived_checkpoint=str(ARCHIVED.relative_to(CORPUS.parent)), sha256=digest,
        training_step=24576, episodes=[0, DEV_END-1], batch_size=128, batches=len(errors),
        sampler_seed=SETTINGS["development_seed"], variance_floor=SETTINGS["variance_floor"],
        variance=dict(zip("pver", variances)), s3_per_feature_mse=dict(zip("pver", mse)),
        scale=scale, mse_weights=dict(zip("pver", weights)), t1_checks=gradient_checks))
    print(BALANCE_FILE)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--initial-output", action="store_true")
    args=parser.parse_args()
    if args.initial_output:
        from pathlib import Path
        from transition_models import build_transition
        torch.set_num_threads(2)
        torch.manual_seed(0)
        residual=build_transition("T1")
        direct=build_transition("T5")
        direct.load_state_dict(residual.state_dict())
        data=reference.Windows(load(CORPUS),np.arange(DEV_END))
        gen=torch.Generator().manual_seed(SETTINGS["development_seed"])
        indices=torch.multinomial(torch.as_tensor(data.weights),32,replacement=True,generator=gen)
        batch=torch.utils.data.default_collate([data[i] for i in indices])
        frames=reference.to_model_frames(batch["frames"])
        with torch.inference_mode():
            z=residual.encode_training(frames)
            def roll(model):
                return model.rollout(z[:,:1],batch["actions"],frames[:,2])
            result=initial_position_comparison(z,roll(direct),roll(residual))
        path=STAGE.parent/"structured_dynamics_improvement/smoke/initial_position.json"
        path.parent.mkdir(parents=True,exist_ok=True)
        write_json(path,result)
        print(json.dumps(result,indent=2))
    else:
        calibrate(args.device)
