"""Train one encoder x predictor x loss combination for several seeds, one after the other, then evaluate and plot.

    .venv/bin/python experiments/ablations/train.py --encoder vit --predictor ar --loss lewm --seeds 3 --name main

Each seed writes <results-root>/<name>/<encoder>-<predictor>-<loss>/seed<k>/ (default results-root:
experiments/ablations/results; see README.md). A seed
whose done.json exists is skipped, so a resubmitted job resumes where it stopped.

Optimizers: one AdamW per network (stable-pretraining assigns parameters by module name), each with the settings of
the model the network comes from (models.OPTIM): learning rate, weight decay, schedule and gradient clipping. The
loss has no optimizer settings of its own.
"""

from __future__ import annotations

import argparse
import fcntl
import itertools
import json
import os
import platform
import random
import shutil
import socket
import subprocess
import sys
import time
from contextlib import nullcontext
from functools import partial
from pathlib import Path

import numpy as np
import lightning as pl
import torch
from lightning.pytorch.loggers import CSVLogger

import stable_pretraining as spt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import models  # noqa: E402  (puts the repo root on sys.path)
from models import ROOT  # noqa: E402

import corpus_loader  # noqa: E402
import example_train  # noqa: E402
import lewm  # noqa: E402
from train_lewm import action_stats  # noqa: E402

RESULTS = HERE / "results"
TRANSITION = tuple(f"T{i}" for i in range(1, 7))


def combo_name(encoder, predictor, loss):
    return f"{encoder}-{predictor}-{loss}"


def scheduler(kind, steps):
    if kind == "cosine":  # example_train.py
        return {"type": "CosineAnnealingLR", "T_max": steps}
    return {"type": "LinearWarmupCosineAnnealingLR", "warmup_steps": max(1, steps // 20), "max_steps": steps}


def optim_config(encoder, predictor, steps, restart_lr=None):
    cfg = {}
    for group, kind in (("encoder", encoder), ("predictor", predictor)):
        o = models.OPTIM[kind]
        cfg[group] = {"modules": rf"backbone\.{group}$",
                      "optimizer": {"type": "AdamW", "lr": restart_lr if restart_lr is not None else o["lr"], "weight_decay": o["weight_decay"]},
                      "scheduler": scheduler(o["schedule"], steps), "interval": "step", "frequency": 1}
    return cfg


def ablation_forward(self, batch, stage, loss_name):
    loss, terms = models.loss_terms(self.backbone, batch, self.vcreg, self.sigreg, loss_name)
    self.log_dict({f"train/{k}": v for k, v in terms.items()}, on_step=True, on_epoch=False)
    return {"loss": loss}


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
    """Publish full training checkpoints for independent CPU export and evaluation."""

    def __init__(self, directory, steps, start_step=0, recovery_interval=None):
        self.directory = directory
        self.steps = set(steps)
        self.start = time.monotonic()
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
        if step % 500 == 0 or step in self.steps:
            elapsed = time.monotonic() - self.start
            info = {"step": step, "start_step": self.start_step, "wall_seconds": elapsed,
                    "steps_per_second": (step - self.start_step) / elapsed,
                    "allocated_mib": torch.cuda.memory_allocated() / 2**20,
                    "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                    "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20}
            with (self.directory / "throughput.jsonl").open("a") as file:
                file.write(json.dumps(info) + "\n")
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


class OnlineThroughput(pl.Callback):
    """Record wall-clock progress and time between batches for the final candidates."""

    def __init__(self, directory):
        self.path = directory / "live-throughput.jsonl"
        self.last_end = None
        self.previous_publish = 0
        self.interbatch = 0
        self.compute = 0
        self.count = 0

    def on_train_batch_start(self, trainer, module, batch, batch_idx):
        self.batch_start = time.monotonic()
        if self.last_end is not None:
            self.interbatch += self.batch_start - self.last_end

    def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
        self.last_end = time.monotonic()
        self.compute += self.last_end - self.batch_start
        self.count += 1
        if self.last_end - self.previous_publish >= 3:
            with self.path.open("a") as log:
                log.write(json.dumps({"epoch_seconds": time.time(), "updates": trainer.global_step,
                                      "pid": os.getpid(), "batches": self.count,
                                      "interbatch_seconds": self.interbatch,
                                      "batch_seconds": self.compute,
                                      "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20}) + "\n")
            self.previous_publish = self.last_end
            self.interbatch = self.compute = self.count = 0


class RemainingWindows(torch.utils.data.WeightedRandomSampler):
    """Skip consumed windows while retaining the epoch length Lightning restored."""

    def __init__(self, weights, total, generator, consumed):
        super().__init__(weights, total, replacement=True, generator=generator)
        self.consumed = consumed

    def __iter__(self):
        return itertools.islice(super().__iter__(), self.consumed, None)

def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        return None


def run_eval(script, args, log_path):
    """Run a repo evaluation script with the venv's python; onnxruntime is forced to CPU when no GPU is visible
    (onnxruntime-gpu crashes on GPU-less nodes). Returns the exit code; output goes to log_path."""
    cmd = [sys.executable, str(HERE / "run_ort.py"), str(ROOT / script), *map(str, args)]
    with open(log_path, "w") as log:
        return subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode


def train_seed(args, seed, run_dir, corpus, train_eps):
    pl.seed_everything(seed, workers=True)
    forward_fn = ablation_forward
    if args.candidate:
        sys.path.insert(0, str(ROOT / "experiments/physics_informed"))
        from final_candidates import CandidateWindows, build_candidate, training_forward
        model = build_candidate(args.candidate)
        data = CandidateWindows(corpus, train_eps, args.candidate)
        forward_fn = training_forward
        candidate_config = {"candidate": args.candidate, "seed": seed, "steps": args.steps,
                            "loss": models.LOSS_PRESETS[args.loss], "nominal_schedule_steps": args.steps,
                            "optimizer": models.REF_OPTIM, "batch_size": args.batch_size,
                            "precision": args.precision, "tf32_disabled": args.disable_tf32,
                            "train_episodes": [int(train_eps[0]), int(train_eps[-1])], "host": socket.gethostname(),
                            "dataloader_workers": args.workers, "pid": os.getpid()}
        filename = "candidate-config.json"
        if args.candidate in TRANSITION:
            from transition_models import SETTINGS, weights
            candidate_config.update(transition=SETTINGS["models"][args.candidate],
                component_weights=dict(zip("pver",weights(args.candidate))), teacher_seed=SETTINGS["teacher_seed"],
                teacher_probability=SETTINGS["teacher_probability"], mixed_weight=SETTINGS["mixed_weight"])
            if args.resume_checkpoint:
                filename = f"candidate-resume-{int(time.time())}.json"
                candidate_config["resume_checkpoint"] = str(args.resume_checkpoint)
        (run_dir / filename).write_text(json.dumps(candidate_config,indent=2)+"\n")
    else:
        model = models.WorldModel(args.encoder, args.predictor)
        data = example_train.Windows(corpus, train_eps)
    if hasattr(model.predictor, "set_action_stats"):  # the AR predictors normalize actions with corpus statistics
        model.predictor.set_action_stats(*action_stats(corpus, train_eps))
    counts = {g: sum(p.numel() for p in getattr(model, g).parameters()) for g in ("encoder", "predictor")}
    mib = sum(t.numel() for t in model.state_dict().values()) * 4 / 2**20
    lewm.check_budget(model)
    print(f"[{run_dir.parent.name} seed {seed}] encoder {counts['encoder'] / 1e6:.2f}M, predictor "
          f"{counts['predictor'] / 1e6:.2f}M parameters, ~{mib:.1f} MiB", file=sys.stderr, flush=True)

    module = spt.Module(backbone=model,
                        vcreg=spt.losses.utils.VCRegLoss(std_coeff=25, cov_coeff=1),
                        sigreg=lewm.SIGReg(),
                        forward=partial(forward_fn, loss_name=args.loss),
                        optim=optim_config(args.encoder, args.predictor,
                                           args.continuation_schedule_steps or args.steps,
                                           args.continuation_lr))
    # Per-network gradient clipping (stable-pretraining reads these before falling back to the Trainer's value).
    # Note LeWM clips the norm of all its gradients together; here each network's gradients are clipped separately.
    for group, kind in (("encoder", args.encoder), ("predictor", args.predictor)):
        module._optimizer_gradient_clip_val[group] = models.OPTIM[kind]["clip"]
        module._optimizer_gradient_clip_algorithm[group] = "norm"

    generator = torch.Generator().manual_seed(seed)
    resume_step = 0
    if args.resume_checkpoint:
        checkpoint = torch.load(args.resume_checkpoint, map_location="cpu", weights_only=False)
        resume_step = checkpoint["global_step"]
        if not 0 < resume_step < args.steps:
            raise ValueError("resume checkpoint must be within the training budget")
        if args.continuation_schedule_steps and args.continuation_schedule_steps != args.steps - resume_step:
            raise ValueError("continuation schedule must span exactly the remaining updates")
        if len(checkpoint["optimizer_states"]) != 2 or any(
            scheduler_state.get("T_max") != (args.continuation_schedule_steps or args.steps)
            for scheduler_state in checkpoint["lr_schedulers"]
        ):
            raise ValueError("resume checkpoint does not match the reference optimizer and cosine schedule")
        del checkpoint
    sampler = RemainingWindows(data.weights, args.steps * args.batch_size, generator,
                               resume_step * args.batch_size)
    loader = torch.utils.data.DataLoader(data, batch_size=args.batch_size, sampler=sampler,
                                         num_workers=args.workers, drop_last=True,
                                         persistent_workers=args.workers > 0)
    precision = args.precision
    # stable-pretraining's Manager writes its run folder (logger output, run metadata, a last.ckpt) under its cache
    # dir; point that into this run's folder so nothing lands in ~/.cache.
    step_id = os.environ.get("SLURM_STEP_ID", "local")
    spt.set(cache_dir=str(run_dir / (f"spt_resume_{resume_step:05d}_{step_id}" if resume_step else "spt")))
    log_version = f"logs_resume_{resume_step:05d}_{step_id}" if resume_step and (args.candidate in TRANSITION or args.recovery_interval) else "logs"
    logger = CSVLogger(save_dir=str(run_dir), name="", version=log_version, flush_logs_every_n_steps=500)
    callbacks = [Diagnostics(args.steps)]
    if args.candidate:
        callbacks.append(OnlineThroughput(run_dir))
    if args.milestones:
        recovery_interval = args.recovery_interval
        if recovery_interval is None and args.candidate in TRANSITION:
            from transition_models import SETTINGS
            recovery_interval = SETTINGS["recovery_interval"]
        callbacks.append(Milestones(run_dir, args.milestones, resume_step, recovery_interval))
    trainer = pl.Trainer(max_steps=args.steps, precision=precision, logger=logger, enable_checkpointing=False,
                         log_every_n_steps=args.log_every, enable_progress_bar=False,
                         callbacks=callbacks)
    start = time.time()
    restore = ({"ckpt_path": str(args.resume_checkpoint), "weights_only": False}
               if args.resume_checkpoint else {})
    spt.Manager(trainer=trainer, module=module, data=spt.data.DataModule(train=loader), **restore)()
    seconds = time.time() - start

    shutil.copy(Path(trainer.logger.log_dir) / "metrics.csv", run_dir / "metrics.csv")
    for ckpt_dir in (run_dir / "spt").rglob("checkpoints"):  # optimizer-state checkpoints; weights.pt is kept instead
        shutil.rmtree(ckpt_dir, ignore_errors=True)
    torch.save(model.state_dict(), run_dir / "weights.pt")
    example_train.export(model, run_dir / "model.onnx")
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    config = {
        "combo": run_dir.parent.name, "encoder": args.encoder, "predictor": args.predictor, "loss": args.loss,
        "seed": seed, "steps": args.steps, "batch_size": args.batch_size, "val_frac": args.val_frac,
        "resume_step": resume_step,
        "resume_checkpoint": str(args.resume_checkpoint) if resume_step else None,
        "continuation_lr": args.continuation_lr,
        "continuation_schedule_steps": args.continuation_schedule_steps,
        "train_episodes": len(train_eps), "precision": precision, "loss_weights": models.LOSS_PRESETS[args.loss],
        "disable_tf32": args.disable_tf32,
        "encoder_config": models.encoder_config(args.encoder),
        "optim": {"encoder": models.OPTIM[args.encoder], "predictor": models.OPTIM[args.predictor]},
        "ref_long": models.REF_LONG, "lewm_long": models.LEWM_LONG,
        "parameters": counts, "float32_mib": round(mib, 2), "onnx_mib": round(os.path.getsize(run_dir / "model.onnx") / 2**20, 2),
        "train_seconds": round(seconds, 1), "host": socket.gethostname(), "gpu": gpu,
        "torch": torch.__version__, "python": platform.python_version(), "git_commit": git_commit(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    return config


def evaluate_seed(args, run_dir):
    onnx = run_dir / "model.onnx"
    codes = {
        "test_submission": run_eval("test_submission.py", [onnx], run_dir / "test_submission.txt"),
        "proxy_eval": run_eval("proxy_eval.py", [onnx, "--corpus", args.corpus, "--val-frac", args.val_frac,
                                                 "--out", run_dir / "proxy.json"], run_dir / "proxy_eval.txt"),
        "action_diagnostic": run_eval("action_diagnostic.py", [onnx, "--corpus", args.corpus,
                                                               "--out", run_dir / "action.json"],
                                      run_dir / "action_diagnostic.txt"),
    }
    print(f"  evaluation exit codes: {codes}", file=sys.stderr, flush=True)
    return codes


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--encoder", choices=models.ENCODERS, required=True)
    p.add_argument("--predictor", choices=models.PREDICTORS, required=True)
    p.add_argument("--loss", choices=models.LOSSES, required=True)
    p.add_argument("--seeds", type=int, default=3, help="seeds 0 .. N-1 (or from --first-seed), run in series")
    p.add_argument("--first-seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=32768)
    p.add_argument("--milestones", type=int, nargs="+", default=[], help="steps at which to retain full training checkpoints")
    p.add_argument("--recovery-interval", type=int, default=None)
    p.add_argument("--resume-checkpoint", type=lambda p: Path(p).resolve(),
                   help="restore a same-schedule reference run and continue its deterministic sampled window stream")
    p.add_argument("--continuation-lr", type=float, default=None,
                   help="initial learning rate for a restarted continuation schedule")
    p.add_argument("--continuation-schedule-steps", type=int, default=None,
                   help="cosine duration after a continuation checkpoint")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--val-frac", type=float, default=0.1, help="held-out episodes, as proxy_eval.py")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--precision", choices=("32-true", "bf16-mixed", "16-mixed"), default="32-true",
                   help="float32 by default, the same on every GPU (ref_long and lewm_long used bf16-mixed)")
    p.add_argument("--disable-tf32", action="store_true",
                   help="use IEEE float32 kernels on GPUs that support TF32")
    p.add_argument("--candidate", choices=("F1","F2","F3","F4","F5","G1","G2","G3","G4","G5","G6","G7",
                                           "H1","H2","H3","H4","H5","S1","S2","S3","T1","T2","T3","T4","T5","T6",*(f"{prefix}{i}" for prefix in ("X", "Y") for i in range(1,9)), "Z1", "Z2", "Z3", "Z4", "W1",
                                           "M1", "M2", "M3", "M4"))
    p.add_argument("--log-every", type=int, default=1, help="log the training metrics every N steps")
    p.add_argument("--corpus", type=Path, default=ROOT / "corpus")
    p.add_argument("--name", default="default", help="results go to <results-root>/<name>/")
    p.add_argument("--results-root", type=Path, default=RESULTS,
                   help="default experiments/ablations/results (experiments/predictor_history uses its own)")
    p.add_argument("--skip-eval", action="store_true", help="skip test_submission / proxy_eval / action_diagnostic")
    args = p.parse_args()
    campaign = args.candidate in ("H1","H2","H3","H4","H5","S1","S2","S3","T1","T2","T3","T4","T5","T6")
    candidate_loss = "ref_nce16x" if args.candidate == "H4" else "ref_nce8x"
    if args.candidate and ((args.encoder,args.predictor,args.loss)!=("cnn","mlp",candidate_loss) or
                           (args.resume_checkpoint and not (args.continuation_schedule_steps or campaign or args.recovery_interval))):
        p.error("final candidates use a scratch reference CNN with the ref_nce8x objective")
    if args.disable_tf32:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    if args.resume_checkpoint and (args.seeds != 1 or
                                   (not args.candidate and ((args.encoder, args.predictor) != ("cnn", "mlp")
                                                            or args.loss not in ("ref", "ref_nce8x")))):
        p.error("--resume-checkpoint supports a single reference CNN run")
    if (args.continuation_schedule_steps is None) != (args.continuation_lr is None):
        p.error("continuation learning rate and schedule steps must be specified together")
    if args.continuation_schedule_steps and not args.resume_checkpoint:
        p.error("continuation requires a checkpoint")
    if any(not 1 <= step <= args.steps for step in args.milestones):
        p.error("milestones must fall within the training budget")

    combo_dir = args.results_root.resolve() / args.name / combo_name(args.encoder, args.predictor, args.loss)
    corpus = corpus_loader.load(args.corpus)
    train_eps, _ = corpus_loader.episode_split(corpus, args.val_frac)
    for seed in range(args.first_seed, args.first_seed + args.seeds):
        run_dir = combo_dir / f"seed{seed}"
        if (run_dir / "done.json").exists():
            print(f"[{combo_dir.name} seed {seed}] already done, skipping", file=sys.stderr)
            continue
        run_dir.mkdir(parents=True, exist_ok=True)
        context = (run_dir/"training.lock").open("a") if args.candidate in TRANSITION or args.recovery_interval else nullcontext()
        with context as lock:
            if lock is not None:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                if (run_dir/"done.json").exists():
                    continue
            config = train_seed(args, seed, run_dir, corpus, train_eps)
            codes = {} if args.skip_eval else evaluate_seed(args, run_dir)
            (run_dir / "done.json").write_text(json.dumps({"eval_exit_codes": codes,
                                                           "train_seconds": config["train_seconds"]}) + "\n")

    import report  # noqa: E402  (after training: matplotlib is not needed before)
    report.combo_report(combo_dir)


if __name__ == "__main__":
    main()
