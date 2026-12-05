"""Train the structured five-predictor world model and export it to ONNX.

    python train.py --corpus ../corpus --seeds 1 --steps 32768 ...   # every setting is a flag
    python run.py                                                    # the default settings; see run.py

Each seed trains in <results-root>/<name>/seed<N>/ and writes weights.pt, model.onnx, settings.json, config.json,
metrics.csv and done.json; a seed with done.json is skipped. With --milestones, step_<NNNNN>/training.ckpt is kept at
each milestone; with --recovery-interval, recovery.ckpt is rewritten every that many updates. --resume-checkpoint
continues one of those with the same window stream and random state.

Use ``main(argv)`` from Python, or ``run(parse_args(argv))`` to adjust the parsed arguments first.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import random
import shutil
import socket
import sys
import time
from pathlib import Path

import lightning as pl
import numpy as np
import stable_pretraining as spt
import torch
from lightning.pytorch.loggers import CSVLogger
from stable_pretraining.losses.utils import VCRegLoss

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from contract import ACTION_DIM, BATCH, HIST, HORIZON, OPSET, SIZE, SKIP  # noqa: E402
from data import Corpus, RemainingWindows, Windows, episode_split  # noqa: E402
from layers import SIGReg  # noqa: E402
from loss import training_forward  # noqa: E402
from model import WorldModel  # noqa: E402

OPTIM = dict(lr=1e-3, weight_decay=1e-4, schedule="cosine", clip=None)  # both networks: example_train.py's
BUDGET_MIB = 20.0


def optim_config(steps):
    return {group: {"modules": rf"backbone\.{group}$",
                    "optimizer": {"type": "AdamW", "lr": OPTIM["lr"], "weight_decay": OPTIM["weight_decay"]},
                    "scheduler": {"type": "CosineAnnealingLR", "T_max": steps}, "interval": "step", "frequency": 1}
            for group in ("encoder", "predictor")}


def check_budget(model, cap_mib=BUDGET_MIB):
    mib = sum(p.numel() for p in model.parameters()) * 4 / 2**20
    if mib > cap_mib * 0.98:
        raise ValueError(f"float32 weights are {mib:.1f} MiB, too close to the {cap_mib} MiB cap")


def export(model, out: Path) -> None:
    """Export in eval mode with the contract's static shapes."""
    model.eval().to("cpu")
    frames = torch.rand(BATCH, HIST, 3, SIZE, SIZE)
    actions = torch.randn(BATCH, HORIZON, ACTION_DIM * SKIP)
    with torch.no_grad():
        torch.onnx.export(model, (frames, actions), str(out), input_names=["frames", "actions"], output_names=["z"],
                          opset_version=OPSET, dynamo=False)
    print(f"wrote {out}", file=sys.stderr)


class Diagnostics(pl.Callback):
    """Per-step gradient norm of each network (before clipping), seconds per step, and a progress line."""

    def __init__(self, steps, every=500):
        self.steps, self.every, self.t0, self.start = steps, every, None, time.time()

    def on_after_backward(self, trainer, module):
        for group in ("encoder", "predictor"):
            grads = [p.grad.float().norm() for p in getattr(module.backbone, group).parameters() if p.grad is not None]
            if grads:
                module.log(f"train/grad_norm_{group}", torch.stack(grads).norm(), on_step=True, on_epoch=False)

    def on_train_batch_start(self, trainer, module, batch, batch_idx):
        self.t0 = time.perf_counter()

    def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
        module.log("train/step_seconds", time.perf_counter() - self.t0, on_step=True, on_epoch=False)
        step = trainer.global_step
        if step % self.every == 0 or step == self.steps:
            loss = trainer.callback_metrics.get("train/loss")
            print(f"  step {step}/{self.steps}  loss {float(loss) if loss is not None else float('nan'):.4f}  "
                  f"{(time.time() - self.start) / 60:.1f} min", file=sys.stderr, flush=True)


class Milestones(pl.Callback):
    """Full training checkpoints at the milestones, and a rolling recovery checkpoint, with the random state."""

    def __init__(self, directory, steps, start_step=0, recovery_interval=None):
        self.directory = directory
        self.steps = set(steps)
        self.start_step = start_step
        self.recovery_interval = recovery_interval
        self.saved = set()

    def on_save_checkpoint(self, trainer, module, checkpoint):
        checkpoint["campaign_rng"] = {
            "python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        }

    def on_load_checkpoint(self, trainer, module, checkpoint):
        self.resume_rng = checkpoint.get("campaign_rng")

    def on_train_start(self, trainer, module):
        state = getattr(self, "resume_rng", None)
        if state is not None:
            random.setstate(state["python"])
            np.random.set_state(state["numpy"])
            torch.set_rng_state(state["torch"].cpu())
            if state["cuda"]:
                torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])

    def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
        step = trainer.global_step
        if (self.recovery_interval and step > self.start_step
                and step % self.recovery_interval == 0 and step not in self.steps):
            target = self.directory / "recovery.ckpt"
            temporary = target.with_suffix(".partial")
            trainer.save_checkpoint(temporary, weights_only=False)
            os.replace(temporary, target)
        if step not in self.steps or step in self.saved:
            return
        target = self.directory / f"step_{step:05d}"
        target.mkdir(parents=True, exist_ok=True)
        temporary = target / "training.partial"
        trainer.save_checkpoint(temporary, weights_only=False)
        trainer.logger.save()
        shutil.copy(Path(trainer.logger.log_dir) / "metrics.csv", target / "metrics.csv")
        values = {
            name: value.item() if torch.is_tensor(value) else value
            for name, value in trainer.callback_metrics.items()
            if not torch.is_tensor(value) or value.numel() == 1
        }
        (target / "metrics_at_checkpoint.json").write_text(json.dumps(values, indent=2) + "\n")
        os.replace(temporary, target / "training.ckpt")
        self.saved.add(step)


def run_directory(args, seed):
    return args.results_root.resolve() / args.name / f"seed{seed}"


def latest_checkpoint(run_dir):
    """The most recently written milestone or recovery checkpoint of a run, or None."""
    available = sorted(run_dir.glob("step_*/training.ckpt")) + [p for p in [run_dir / "recovery.ckpt"] if p.exists()]
    return max(available, key=lambda p: p.stat().st_mtime) if available else None


def train_seed(args, seed, run_dir, corpus, train_eps):
    pl.seed_everything(seed, workers=True)
    model = WorldModel()
    data = Windows(corpus, train_eps)
    (run_dir / "settings.json").write_text(json.dumps(
        {"seed": seed, "steps": args.steps,
         "nominal_schedule_steps": args.steps, "optimizer": OPTIM, "batch_size": args.batch_size,
         "precision": args.precision, "tf32_disabled": args.disable_tf32,
         "train_episodes": [int(train_eps[0]), int(train_eps[-1])], "host": socket.gethostname(),
         "dataloader_workers": args.workers, "pid": os.getpid()}, indent=2) + "\n")
    counts = {g: sum(p.numel() for p in getattr(model, g).parameters()) for g in ("encoder", "predictor")}
    mib = sum(t.numel() for t in model.state_dict().values()) * 4 / 2**20
    check_budget(model)
    print(f"[seed {seed}] encoder {counts['encoder'] / 1e6:.2f}M, predictor "
          f"{counts['predictor'] / 1e6:.2f}M parameters, ~{mib:.1f} MiB", file=sys.stderr, flush=True)

    module = spt.Module(backbone=model,
                        vcreg=VCRegLoss(std_coeff=25, cov_coeff=1),
                        sigreg=SIGReg(),
                        forward=training_forward,
                        optim=optim_config(args.steps))
    # Per-network gradient clipping settings (stable-pretraining reads these before the Trainer's value): none.
    for group in ("encoder", "predictor"):
        module._optimizer_gradient_clip_val[group] = OPTIM["clip"]
        module._optimizer_gradient_clip_algorithm[group] = "norm"

    generator = torch.Generator().manual_seed(seed)
    resume_step = 0
    if args.resume_checkpoint:
        checkpoint = torch.load(args.resume_checkpoint, map_location="cpu", weights_only=False)
        resume_step = checkpoint["global_step"]
        if not 0 < resume_step < args.steps:
            raise ValueError("resume checkpoint must be within the training budget")
        if len(checkpoint["optimizer_states"]) != 2 or any(
            scheduler_state.get("T_max") != args.steps for scheduler_state in checkpoint["lr_schedulers"]
        ):
            raise ValueError("resume checkpoint does not match the two optimizers and the cosine schedule")
        del checkpoint
    sampler = RemainingWindows(data.weights, args.steps * args.batch_size, generator,
                               resume_step * args.batch_size)
    loader = torch.utils.data.DataLoader(data, batch_size=args.batch_size, sampler=sampler,
                                         num_workers=args.workers, drop_last=True,
                                         persistent_workers=args.workers > 0)
    # stable-pretraining's Manager writes its run folder (logger output, run metadata, a last.ckpt) under its cache
    # dir; point that into this run's folder so nothing lands in ~/.cache.
    step_id = os.environ.get("SLURM_STEP_ID", "local")
    spt.set(cache_dir=str(run_dir / (f"spt_resume_{resume_step:05d}_{step_id}" if resume_step else "spt")))
    log_version = f"logs_resume_{resume_step:05d}_{step_id}" if resume_step and args.recovery_interval else "logs"
    logger = CSVLogger(save_dir=str(run_dir), name="", version=log_version, flush_logs_every_n_steps=500)
    callbacks = [Diagnostics(args.steps)]
    if args.milestones:
        callbacks.append(Milestones(run_dir, args.milestones, resume_step, args.recovery_interval))
    trainer = pl.Trainer(max_steps=args.steps, precision=args.precision, logger=logger, enable_checkpointing=False,
                         log_every_n_steps=args.log_every, enable_progress_bar=False, callbacks=callbacks)
    start = time.time()
    restore = ({"ckpt_path": str(args.resume_checkpoint), "weights_only": False}
               if args.resume_checkpoint else {})
    spt.Manager(trainer=trainer, module=module, data=spt.data.DataModule(train=loader), **restore)()
    seconds = time.time() - start

    shutil.copy(Path(trainer.logger.log_dir) / "metrics.csv", run_dir / "metrics.csv")
    for ckpt_dir in (run_dir / "spt").rglob("checkpoints"):  # optimizer-state checkpoints; weights.pt is kept instead
        shutil.rmtree(ckpt_dir, ignore_errors=True)
    torch.save(model.state_dict(), run_dir / "weights.pt")
    export(model, run_dir / "model.onnx")
    config = {
        "seed": seed, "steps": args.steps, "batch_size": args.batch_size,
        "val_frac": args.val_frac, "resume_step": resume_step,
        "resume_checkpoint": str(args.resume_checkpoint) if resume_step else None,
        "train_episodes": len(train_eps), "precision": args.precision,
        "disable_tf32": args.disable_tf32, "optim": {"encoder": OPTIM, "predictor": OPTIM},
        "parameters": counts, "float32_mib": round(mib, 2),
        "onnx_mib": round(os.path.getsize(run_dir / "model.onnx") / 2**20, 2),
        "train_seconds": round(seconds, 1), "host": socket.gethostname(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch": torch.__version__, "python": platform.python_version(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    return config


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, default=3, help="seeds 0 .. N-1 (or from --first-seed), run in series")
    p.add_argument("--first-seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=32768)
    p.add_argument("--milestones", type=int, nargs="+", default=[],
                   help="steps at which to retain full training checkpoints")
    p.add_argument("--recovery-interval", type=int, default=None,
                   help="rewrite recovery.ckpt every this many updates (needs --milestones)")
    p.add_argument("--resume-checkpoint", type=lambda path: Path(path).resolve(),
                   help="continue a same-schedule run and its deterministic sampled window stream")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--val-frac", type=float, default=0.1, help="the last fraction of episodes, never trained on")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--precision", choices=("32-true", "bf16-mixed", "16-mixed"), default="32-true")
    p.add_argument("--disable-tf32", action="store_true", help="use IEEE float32 kernels on GPUs that support TF32")
    p.add_argument("--log-every", type=int, default=1, help="log the training metrics every N steps")
    p.add_argument("--corpus", type=Path, default=HERE.parent / "corpus",
                   help="directory with train.npz (default: corpus/ next to this folder)")
    p.add_argument("--name", default="default", help="results go to <results-root>/<name>/")
    p.add_argument("--results-root", type=Path, default=HERE / "results")
    return p


def parse_args(argv=None):
    p = build_parser()
    args = p.parse_args(argv)
    if args.resume_checkpoint and args.seeds != 1:
        p.error("--resume-checkpoint continues a single seed")
    if any(not 1 <= step <= args.steps for step in args.milestones):
        p.error("milestones must fall within the training budget")
    return args


def run(args):
    if args.disable_tf32:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    corpus = Corpus(args.corpus)
    train_eps, _ = episode_split(corpus, args.val_frac)
    for seed in range(args.first_seed, args.first_seed + args.seeds):
        run_dir = run_directory(args, seed)
        if (run_dir / "done.json").exists():
            print(f"[seed {seed}] already done, skipping", file=sys.stderr)
            continue
        run_dir.mkdir(parents=True, exist_ok=True)
        config = train_seed(args, seed, run_dir, corpus, train_eps)
        (run_dir / "done.json").write_text(json.dumps({"train_seconds": config["train_seconds"]}) + "\n")


def main(argv=None):
    run(parse_args(argv))


if __name__ == "__main__":
    main()
