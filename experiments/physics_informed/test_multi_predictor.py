"""Checks for multi_predictor.py, on CPU with random inputs.

    .venv/bin/python experiments/physics_informed/test_multi_predictor.py [--export DIR]

1. One predictor, no noise (M3 with count=1) reproduces F5's initialization and loss exactly.
2. One predictor with noise (M4 with count=1) reproduces X8's initialization and loss exactly.
3. Five predictors start from different weights, the exported output is their mean, the current latent ignores the
   actions, and every prediction is causal in the action blocks.
4. One update of every model gives finite gradients for every parameter.
5. With --export, every model exports to ONNX under 20 MiB (run test_submission.py on the files separately).
"""
import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[0] / "ablations"), str(HERE.parents[1])]

import lewm  # noqa: E402
from stable_pretraining.losses.utils import VCRegLoss  # noqa: E402

from final_candidates import build_candidate, training_forward  # noqa: E402
from multi_predictor import MODELS, MultiPredictorModel  # noqa: E402

LOSS = "ref_nce8x"


def module_for(model, step=3):
    logged = {}
    module = SimpleNamespace(backbone=model, vcreg=VCRegLoss(std_coeff=25, cov_coeff=1), sigreg=lewm.SIGReg(),
                             trainer=SimpleNamespace(global_step=step),
                             log_dict=lambda values, **kw: logged.update(values))
    return module, logged


def batch(seed=0, size=24):
    generator = torch.Generator().manual_seed(seed)
    frames = torch.randint(0, 256, (size, 8, 64, 64, 3), generator=generator, dtype=torch.uint8)
    # Half the samples get a grey background so both scene labels occur (scene_from_frame reads chroma).
    frames[: size // 2] = frames[: size // 2, ..., :1].expand(-1, -1, -1, -1, 3)
    return {"frames": frames, "actions": torch.randn(size, 5, 10, generator=generator)}


def same_parameters(a, b):
    left, right = list(a.state_dict().values()), list(b.state_dict().values())
    return len(left) == len(right) and all(torch.equal(x, y) for x, y in zip(left, right))


def loss_of(model, data):
    module, logged = module_for(model)
    return training_forward(module, data, "train", LOSS)["loss"], logged


def check_matches(base, name):
    torch.manual_seed(0)
    reference = build_candidate(base)
    torch.manual_seed(0)
    single = MultiPredictorModel(name, count=1, noise=MODELS[name][2] if base == "X8" else False)
    single.candidate = name
    assert same_parameters(reference, single), f"{name} with one predictor does not start from {base}'s weights"
    data = batch()
    expected, _ = loss_of(reference, data)
    actual, logged = loss_of(single, data)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
    print(f"{name}, one predictor: initialization and loss equal {base}'s ({actual.item():.6f})")


def check_ensemble(name):
    torch.manual_seed(1)
    model = build_candidate(name)
    members = model.predictor.members
    assert len(members) == MODELS[name][1]
    for i in range(1, len(members)):
        assert not same_parameters(members[0], members[i]) or len(members) == 1
        first = [p for p in members[0].parameters() if p.abs().sum() > 0]
        other = [p for p in members[i].parameters() if p.abs().sum() > 0]
        assert any(not torch.equal(a, b) for a, b in zip(first, other)), f"{name}: predictor {i} copies predictor 0"
    model.eval()
    data = batch(1, 6)
    frames = data["frames"][:, :3].float().div(255).movedim(-1, -3)
    actions = data["actions"]
    with torch.no_grad():
        output = model(frames, actions)
        assert output.shape == (6, 6, 256)
        stacked = model.rollouts(output[:, 0], actions, frames[:, -1])
        torch.testing.assert_close(output[:, 1:], stacked.mean(0))
        torch.testing.assert_close(model(frames, torch.randn_like(actions))[:, 0], output[:, 0])
        for k in range(5):
            changed = actions.clone()
            changed[:, k:] = torch.randn_like(changed[:, k:])
            torch.testing.assert_close(model(frames, changed)[:, :k + 1], output[:, :k + 1])
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for step in range(2):  # the second update exercises the zero-initialized action affines' new weights
        optimizer.zero_grad(set_to_none=True)
        loss, logged = loss_of(model, batch(step + 2))
        assert torch.isfinite(loss)
        loss.backward()
        missing = [n for n, p in model.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
        assert not missing, f"{name}: no finite gradient for {missing[:4]}"
        optimizer.step()
    noise = {k: round(float(v), 4) for k, v in logged.items() if "noise" in k}
    print(f"{name}: {len(members)} distinct predictors, mean output, causal, finite gradients; loss "
          f"{loss.item():.4f}, spread {float(logged['train/predictor_spread_relative']):.4f} {noise}")
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--export", type=Path, help="write each model's ONNX export here")
    args = parser.parse_args()
    torch.set_num_threads(4)
    check_matches("F5", "M3")
    check_matches("X8", "M4")
    models = {name: check_ensemble(name) for name in MODELS}
    if args.export:
        from example_train import export
        args.export.mkdir(parents=True, exist_ok=True)
        for name, model in models.items():
            target = args.export / f"{name}.onnx"
            export(model, target)
            size = target.stat().st_size / 2**20
            assert size <= 20, f"{name} export is {size:.2f} MiB"
            print(f"{name}: ONNX {size:.2f} MiB")


if __name__ == "__main__":
    main()
