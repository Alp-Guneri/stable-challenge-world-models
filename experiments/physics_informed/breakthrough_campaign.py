"""Validate, train and screen breakthrough campaign candidates."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

from shared import ROOT, write_json

ARTIFACTS = ROOT / "corpus/experiments/breakthrough_campaign"
BASES = {"L1": "F5", "L2": "T5", "L3": "T4", "L4": "T1"}
ROUND_Y = ARTIFACTS.parent / "round_y"
Y_RUNS = tuple(f"Y{i}" for i in range(1, 9))
Z_RUNS = ("Z1", "Z2", "Z3", "Z4")
ROUND_Z = ARTIFACTS.parent / "round_z"


def archive(name):
    if name in Z_RUNS:
        return ROUND_Z
    return ROUND_Y if name in Y_RUNS else ARTIFACTS


def candidate(name):
    return "X4" if name == "Y1" else BASES.get(name, name)
RUNS = (*BASES, *(f"X{i}" for i in range(1, 9)))
SHORT = (4096, 8192, 16384, 24576)
LONG = (*SHORT, 32768, 49152, 65536, 81920, 100000)


def milestones(name):
    return LONG if name in (*BASES, "Y1") else SHORT


def folder(name):
    return archive(name) / "training" / name / "cnn-mlp-ref_nce8x/seed0"


def validate(name):
    import torch
    from types import SimpleNamespace
    from corpus_loader import episode_split, load
    from final_candidates import CandidateWindows, build_candidate, training_forward
    from hybrid_campaign import check
    from lewm import SIGReg
    from stable_pretraining.losses.utils import VCRegLoss
    from variants import reference

    torch.set_num_threads(2)
    torch.manual_seed(0)
    duration = milestones(name)[-1]
    target = archive(name) / "validation" / name
    target.mkdir(parents=True, exist_ok=True)
    model = build_candidate(candidate(name))
    corpus = load(ROOT / "corpus")
    episodes, _ = episode_split(corpus, .1)
    batch = next(iter(torch.utils.data.DataLoader(CandidateWindows(corpus, episodes, candidate(name)), batch_size=4)))
    module = SimpleNamespace(backbone=model, vcreg=VCRegLoss(std_coeff=25, cov_coeff=1), sigreg=SIGReg(),
                             trainer=SimpleNamespace(global_step=0), log_dict=lambda *a, **k: None)
    if name == "X3":
        from breakthrough_models import SPATIAL_SCALE
        loader = torch.utils.data.DataLoader(CandidateWindows(corpus, episodes[-64:], name), batch_size=16)
        errors = []
        with torch.no_grad():
            for index, sample in enumerate(loader):
                if index == 4:
                    break
                observations = reference.to_model_frames(sample["frames"])
                maps, latents = model.encode(observations)
                pred, spatial = model.predict(latents[:, 0], maps[:, 0], sample["actions"], observations[:, 2])
                errors.append(torch.stack((25 * (pred-latents[:, 1:]).square().mean(),
                                           (spatial-maps[:, 1:]).square().mean())))
        global_mse, local_mse = torch.stack(errors).mean(0).tolist()
        SPATIAL_SCALE.parent.mkdir(parents=True, exist_ok=True)
        if not SPATIAL_SCALE.exists():
            write_json(SPATIAL_SCALE, dict(coefficient=global_mse/local_mse, weighted_global_mse=global_mse,
                                          raw_spatial_mse=local_mse, batches=len(errors), episode_subset="last 64 training episodes"))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, duration)
    if name == "Y8":
        with torch.no_grad():
            latent = torch.randn(4, 256)
            actions = torch.randn(4, 5, 10)
            scene = torch.tensor([False, True, True, False])
            torch.testing.assert_close(model.predictor(latent, actions, scene),
                                       model.predictor.base(latent, actions, scene), rtol=0, atol=0)
    if name in {"Y2", "Y3", "Y4", "Y5", "Y6", "Y8"}:
        from round_y_validation import check_hard_negatives
        check_hard_negatives(name)
    if name == "Y3":
        import numpy as np
        from breakthrough_corruption import CALIBRATION
        from diagnose_structured import screen_data
        tags, _, _, _, _, dev = screen_data()
        with np.load(CALIBRATION.with_suffix(".npz")) as calibration:
            assert np.array_equal(calibration["development_rows"], dev)
        assert np.isin(tags[dev, 0], episodes).all()
    if name in Z_RUNS:
        from round_z_validation import validate_variant
        validate_variant(model)
    for step in range(2):
        module.trainer.global_step = step
        optimizer.zero_grad(set_to_none=True)
        loss = training_forward(module, batch, "train", "ref_nce8x")["loss"]
        assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        optimizer.step()
        schedule.step()
    path = target / "smoke.pt"
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": schedule.state_dict()}, path)
    model.eval()
    frames = torch.rand(3, 3, 3, 64, 64)
    actions = torch.randn(3, 5, 10)
    with torch.no_grad():
        expected = model(frames, actions)
        assert expected.shape == (3, 6, 256)
        for k in range(5):
            changed = actions.clone()
            changed[:, k:] = torch.randn_like(changed[:, k:])
            torch.testing.assert_close(model(frames, changed)[:, :k+1], expected[:, :k+1])
        if name in {"L2", "L3", "L4", "X2", "X4", "X6", "X7", "X8", "Y1", "Y3", "Y4", "Y5", "Y6", "Y8"}:
            torch.testing.assert_close(expected[:, :, 32:64], expected[:, :1, 32:64].expand(-1, 6, -1))
        restored = build_candidate(candidate(name)).eval()
        state = torch.load(path, weights_only=True)
        restored.load_state_dict(state["model"])
        opt = torch.optim.AdamW(restored.parameters(), lr=.001, weight_decay=.0001)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, duration)
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        assert sched.state_dict() == schedule.state_dict()
        torch.testing.assert_close(expected, restored(frames, actions))
    if name in ("Y7", *Z_RUNS):
        from round_y_motion import motion_losses
        observations = reference.to_model_frames(batch["frames"])
        maps, latent = model.encode(observations)
        predicted, predicted_maps = model.predict(latent[:, 0], maps[:, 0], batch["actions"], observations[:, 2])
        losses = motion_losses(model, batch, observations, maps[:, 1:], predicted_maps, latent[:, 1:], predicted)
        gradients = {}
        for key, value in losses.items():
            if key in ("motion_spatial", "motion_embedding"):
                continue
            params = [next(model.encoder.project.parameters()), model.predictor.output.weight, model.encoder.readout.weight]
            grads = torch.autograd.grad(value, params, retain_graph=True, allow_unused=True)
            assert all(torch.isfinite(g).all() for g in grads if g is not None)
            assert grads[0] is not None and grads[1] is not None
            if key.startswith("motion_embedding"):
                assert grads[2] is not None
            gradients[key] = {"loss": value.item(), "gradient_rms": [
                g.square().mean().sqrt().item() if g is not None else None for g in grads]}
        write_json(target/"auxiliary_gradients.json", gradients)
    artifact = target / "model.onnx"
    reference.export(restored, artifact)
    if name in ("Y7", *Z_RUNS):
        import onnx
        graph = onnx.load(artifact).graph
        assert not any("motion_head" in tensor.name for tensor in graph.initializer)
    results = check(artifact, target)
    write_json(target / "passed.json", {"steps": duration, "parameters": sum(p.numel() for p in model.parameters()),
                                       **results})


def train(name, workers):
    if not (archive(name) / "validation" / name / "passed.json").exists():
        validate(name)
    import torch
    assert torch.cuda.is_available(), "CUDA device required"
    run = folder(name)
    available = sorted(run.glob("step_*/training.ckpt"))
    if (run / "recovery.ckpt").exists():
        available.append(run / "recovery.ckpt")
    resume = []
    if available and not (run / f"step_{milestones(name)[-1]:05d}/training.ckpt").exists():
        checkpoint = max(available, key=lambda p: p.stat().st_mtime)
        resume = ["--resume-checkpoint", str(checkpoint)]
    if (run / f"step_{milestones(name)[-1]:05d}/training.ckpt").exists():
        return
    command = [sys.executable, "-u", "experiments/ablations/train.py", "--encoder", "cnn", "--predictor", "mlp",
               "--candidate", candidate(name), "--name", name, "--steps", str(milestones(name)[-1]),
               "--milestones", *map(str, milestones(name)), "--loss", "ref_nce8x", "--seeds", "1",
               "--workers", str(workers), "--val-frac", ".1", "--batch-size", "128",
               "--precision", "32-true", "--disable-tf32", "--recovery-interval", "2048",
               "--results-root", str(archive(name) / "training"), "--skip-eval", *resume]
    os.execv(sys.executable, command)



def round_z_record_candidate(name, step):
    """Flag intermediate Z checkpoints that exceed the current best screening run."""
    import csv

    if name not in Z_RUNS:
        return False
    scores = []
    for model, update in ((name, step), ("Y8", 24576)):
        path = archive(model)/"evaluation/screen"/f"{model}_{update:05d}"/"metrics.csv"
        if not path.exists():
            return False
        with path.open() as handle:
            rows = [float(row["top1"]) for row in csv.DictReader(handle)
                    if row["scene"] == "pooled" and row["paths"] == "all"]
        if len(rows) != 5:
            return False
        scores.append(sum(rows)/5)
    return scores[0] > scores[1]

def assess(name, step, split):
    from checkpoints import export
    from evaluate_stage import assess as evaluate
    from hybrid_campaign import check
    run = folder(name)
    if name in {"F5", "T1"}:
        source = "campaign-stage6-final" if name == "F5" else "structured_dynamics_improvement"
        run = ARTIFACTS.parent/source/"training"/name/"cnn-mlp-ref_nce8x/seed0"
    artifact = export(run, step, candidate=candidate(name))
    if not (artifact.parent / "submission_passed.json").exists():
        write_json(artifact.parent / "submission_passed.json", check(artifact, artifact.parent))
    tag = f"{name}_{step:05d}"
    target = archive(name) / "evaluation" / split / tag
    if not (target / "evaluation.json").exists():
        evaluate(artifact, tag, split, target)
    if not (target / "diagnostic.json").exists():
        evaluate(artifact, tag, split, target, proxy_diagnostics_only=True)
    if split == "screen" and step == milestones(name)[-1] and not (target/"internal_diagnostics.json").exists():
        from breakthrough_diagnostics import internal
        internal(artifact.parent/"training.ckpt", name, candidate(name), target)
    detailed = step == milestones(name)[-1] or round_z_record_candidate(name, step)
    if name in ("Y7", *Z_RUNS) and detailed:
        from round_y_motion import evaluate_motion
        evaluate_motion(artifact.parent/"training.ckpt", split, target, name)
    if name in Z_RUNS and detailed:
        from round_z_diagnostics import diagnose
        diagnose(artifact.parent/"training.ckpt", name, split, target)
    if name in (*Y_RUNS, *BASES, *Z_RUNS):
        from round_y_validation import audit_hard_negatives, verify_retrieval
        if name in Y_RUNS and name != "Y7" and step == milestones(name)[-1] and not (target/"hard_negative_proximity.csv").exists():
            audit_hard_negatives(artifact, target, name, split)
        values = verify_retrieval(target, split)
        if split == "screen" and values.mean() >= .90:
            from round_y_validation import verify_threshold_export
            verify_threshold_export(artifact.parent/"training.ckpt", artifact, candidate(name), target)
        write_json(target/"assessment_complete.json", {"split": split, "updates": step})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("validate", "train", "screen", "confirm"))
    parser.add_argument("name", choices=(*RUNS, *Y_RUNS, *Z_RUNS, "F5", "T1"))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--step", type=int)
    args = parser.parse_args()
    if args.mode == "validate":
        validate(args.name)
    elif args.mode == "train":
        train(args.name, args.workers)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        assess(args.name, args.step, args.mode)
