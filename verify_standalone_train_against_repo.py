"""Check that standalone_train/ trains exactly the M4 of this repository's multi-predictor campaign.

    .venv/bin/python verify_standalone_train_against_repo.py [--work DIR] [--keep]

Each side runs in its own subprocess, because the repository and standalone_train/ both have modules named ``data`` and
``train``. Comparisons are exact (torch.equal / identical strings) unless stated otherwise. Everything runs on CPU.

1. Data: the first sampled windows, fresh and after skipping consumed windows, are identical.
2. Initialization: seed 0 gives the same parameter names, in the same order, with identical values.
3. Loss: on a real batch at update 3, the loss, every logged term and every gradient are identical.
4. Training: 6 updates of batch 8 through each side's train.py (milestones 3 and 6, recovery every 2) give identical
   weights.pt, identical train/loss in metrics.csv and identical ONNX outputs.
5. Resume: from the original's step-3 checkpoint, the original and standalone_train resume to identical weights.
6. Archive: the archived M4 checkpoint has the same state-dict keys as standalone_train's training module, loads
   strictly into its WorldModel, and its export matches the archived model.onnx (to 1e-5).
"""
import argparse
import csv
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
STANDALONE = ROOT / "standalone_train"
ARCHIVE = ROOT / "corpus/experiments/multi_predictor/training/M4/cnn-mlp-ref_nce8x/seed0"
STEP = 3  # the update number the loss check uses (seeds the noise draws)
TRAIN_ARGS = ["--seeds", "1", "--first-seed", "0", "--steps", "6", "--milestones", "3", "6",
              "--recovery-interval", "2", "--batch-size", "8", "--val-frac", ".1", "--precision", "32-true",
              "--disable-tf32", "--workers", "0", "--corpus", str(ROOT / "corpus")]


# ------------------------------------------------------------------------------------------------ one side

def side(name, out):
    """Data, initialization and loss outputs of one side, saved to ``out``."""
    import lightning as pl
    import torch
    from stable_pretraining.losses.utils import VCRegLoss

    torch.set_num_threads(4)
    if name == "original":
        sys.path[:0] = [str(ROOT / "experiments/physics_informed"), str(ROOT / "experiments/ablations"), str(ROOT)]
        import corpus_loader
        import lewm
        from final_candidates import CandidateWindows, build_candidate, training_forward
        from train import RemainingWindows

        corpus = corpus_loader.load(ROOT / "corpus")
        train_eps, _ = corpus_loader.episode_split(corpus, .1)
        windows = CandidateWindows(corpus, train_eps, "M4")
        build = lambda: build_candidate("M4")
        forward = lambda module, batch: training_forward(module, batch, "train", "ref_nce8x")
        sigreg = lewm.SIGReg
    else:
        sys.path[:0] = [str(STANDALONE)]
        from data import Corpus, RemainingWindows, Windows, episode_split
        from layers import SIGReg as sigreg
        from loss import training_forward
        from model import WorldModel as build

        corpus = Corpus(ROOT / "corpus")
        train_eps, _ = episode_split(corpus, .1)
        windows = Windows(corpus, train_eps)
        forward = lambda module, batch: training_forward(module, batch, "train")

    collate = torch.utils.data.default_collate
    batches = {}
    for consumed in (0, 40):
        sampler = RemainingWindows(windows.weights, 64, torch.Generator().manual_seed(0), consumed)
        indices = list(sampler)[:16]
        batches[consumed] = {"indices": torch.tensor(indices), **collate([windows[i] for i in indices])}

    pl.seed_everything(0, workers=True)
    model = build()
    initial = {k: v.clone() for k, v in model.state_dict().items()}

    logged = {}
    module = SimpleNamespace(backbone=model, vcreg=VCRegLoss(std_coeff=25, cov_coeff=1), sigreg=sigreg(),
                             trainer=SimpleNamespace(global_step=STEP), log_dict=lambda values, **kw: logged.update(values))
    loss = forward(module, batches[0])["loss"]
    loss.backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters()}
    torch.save({"batches": batches, "initial": initial, "loss": loss.detach(), "logged": logged, "grads": grads,
                "keys": list(initial)}, out)


# ------------------------------------------------------------------------------------------------ checks

class Report:
    def __init__(self):
        self.failures = 0

    def check(self, label, ok, detail=""):
        self.failures += not ok
        print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f": {detail}" if detail else ""), flush=True)


def tensors_equal(a, b):
    import torch
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def first_difference(a, b):
    import torch
    for k in a:
        if k not in b or not torch.equal(a[k], b[k]):
            return k
    return next(iter(b.keys() - a.keys()), None)


def run_side(name, work):
    out = work / f"side_{name}.pt"
    subprocess.run([sys.executable, __file__, "--side", name, "--out", str(out)], cwd=ROOT, check=True)
    import torch
    return torch.load(out, weights_only=False)


def train_run(script, root, extra=()):
    command = [sys.executable, str(script), *TRAIN_ARGS, "--results-root", str(root), *extra]
    original = script.parent.name == "ablations"
    if original:
        command += ["--name", "M4", "--encoder", "cnn", "--predictor", "mlp", "--loss", "ref_nce8x", "--candidate", "M4",
                    "--skip-eval"]
    log = root.with_suffix(".log")
    root.mkdir(parents=True, exist_ok=True)
    with log.open("w") as stream:
        code = subprocess.run(command, cwd=script.parent, stdout=stream, stderr=subprocess.STDOUT).returncode
    if code:
        raise RuntimeError(f"{' '.join(command)} failed; see {log}")
    # The repository nests runs under <name>/<combo>/; standalone_train uses <name>/ with the default name.
    return root / ("M4/cnn-mlp-ref_nce8x/seed0" if original else "default/seed0")


def losses(run_dir):
    with (run_dir / "metrics.csv").open() as stream:
        return [(row["step"], row["train/loss"]) for row in csv.DictReader(stream) if row.get("train/loss")]


def onnx_outputs(path):
    import numpy as np
    import onnxruntime as ort
    rng = np.random.default_rng(0)
    frames = rng.random((64, 3, 3, 64, 64), dtype=np.float32)
    actions = rng.standard_normal((64, 5, 10), dtype=np.float32)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return session.run(None, {"frames": frames, "actions": actions})[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work", type=Path, help="scratch folder (default: a new temporary folder)")
    parser.add_argument("--keep", action="store_true", help="keep the scratch folder")
    parser.add_argument("--side", choices=("original", "standalone"), help=argparse.SUPPRESS)
    parser.add_argument("--out", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.side:
        return side(args.side, args.out)

    import numpy as np
    import torch

    work = (args.work or Path(tempfile.mkdtemp(prefix="verify_m4_"))).resolve()
    work.mkdir(parents=True, exist_ok=True)
    print(f"scratch: {work}", flush=True)
    report = Report()

    # 1-3: data, initialization, loss and gradients
    original, standalone = run_side("original", work), run_side("standalone", work)
    for consumed in (0, 40):
        report.check(f"data: 16 sampled windows after skipping {consumed}",
                     tensors_equal(original["batches"][consumed], standalone["batches"][consumed]))
    report.check("initialization: parameter names and order", original["keys"] == standalone["keys"],
                 f"{len(original['keys'])} vs {len(standalone['keys'])} tensors")
    report.check("initialization: values at seed 0", tensors_equal(original["initial"], standalone["initial"]),
                 "" if tensors_equal(original["initial"], standalone["initial"])
                 else f"first difference {first_difference(original['initial'], standalone['initial'])}")
    report.check(f"loss at update {STEP}", torch.equal(original["loss"], standalone["loss"]),
                 f"{original['loss'].item():.9f} vs {standalone['loss'].item():.9f}")
    report.check(f"{len(original['logged'])} logged terms", tensors_equal(original["logged"], standalone["logged"]),
                 "" if tensors_equal(original["logged"], standalone["logged"])
                 else f"first difference {first_difference(original['logged'], standalone['logged'])}")
    report.check(f"gradients of {len(original['grads'])} parameters",
                 tensors_equal(original["grads"], standalone["grads"]))

    # 4: end-to-end training
    print("training 6 updates with each train.py (a few minutes on CPU)...", flush=True)
    repo_run = train_run(ROOT / "experiments/ablations/train.py", work / "original")
    new_run = train_run(STANDALONE / "train.py", work / "standalone")
    weights = [torch.load(run / "weights.pt", map_location="cpu") for run in (repo_run, new_run)]
    report.check("training: weights.pt after 6 updates", tensors_equal(*weights))
    report.check("training: train/loss at every step", losses(repo_run) == losses(new_run),
                 f"{len(losses(new_run))} steps, final {losses(new_run)[-1][1] if losses(new_run) else None}")
    for step in (3, 6):
        report.check(f"training: step_{step:05d}/training.ckpt written by both",
                     all((run / f"step_{step:05d}/training.ckpt").exists() for run in (repo_run, new_run)))
    report.check("training: recovery.ckpt written by both", all((run / "recovery.ckpt").exists()
                                                                for run in (repo_run, new_run)))
    a, b = onnx_outputs(repo_run / "model.onnx"), onnx_outputs(new_run / "model.onnx")
    report.check("training: ONNX outputs", np.array_equal(a, b), f"max |diff| {np.abs(a - b).max():.3g}")

    # 5: resume from the original's step-3 checkpoint
    checkpoint = repo_run / "step_00003/training.ckpt"
    resumed = []
    for script, folder in ((ROOT / "experiments/ablations/train.py", "original_resumed"),
                           (STANDALONE / "train.py", "standalone_resumed")):
        resumed.append(train_run(script, work / folder, ["--resume-checkpoint", str(checkpoint)]))
    resumed_weights = [torch.load(run / "weights.pt", map_location="cpu") for run in resumed]
    report.check("resume: original and standalone_train continue step 3 -> 6 identically", tensors_equal(*resumed_weights))
    report.check("resume: (information) resumed equals uninterrupted", True,
                 "yes" if tensors_equal(resumed_weights[1], weights[0]) else "no (as in the original code)")

    # 6: the archived M4 run
    if not (ARCHIVE / "step_32768/training.ckpt").exists():
        report.check("archive: archived M4 checkpoint present", False, str(ARCHIVE))
    else:
        sys.path[:0] = [str(STANDALONE)]
        import train as standalone_train
        from stable_pretraining.losses.utils import VCRegLoss
        import stable_pretraining as spt
        from model import WorldModel

        archived = torch.load(ARCHIVE / "step_32768/training.ckpt", map_location="cpu", weights_only=False)
        model = WorldModel()
        module = spt.Module(backbone=model, vcreg=VCRegLoss(std_coeff=25, cov_coeff=1),
                            sigreg=standalone_train.SIGReg(), forward=standalone_train.training_forward,
                            optim=standalone_train.optim_config(32768))
        report.check("archive: training-module state-dict keys",
                     list(module.state_dict()) == list(archived["state_dict"]))
        module.load_state_dict(archived["state_dict"], strict=True)
        report.check("archive: two optimizers with T_max 32768",
                     len(archived["optimizer_states"]) == 2
                     and all(s["T_max"] == 32768 for s in archived["lr_schedulers"]))
        standalone_train.export(model, work / "archived_reexport.onnx")
        a, b = onnx_outputs(ARCHIVE / "step_32768/model.onnx"), onnx_outputs(work / "archived_reexport.onnx")
        report.check("archive: re-export matches the archived model.onnx", np.allclose(a, b, atol=1e-5, rtol=0),
                     f"max |diff| {np.abs(a - b).max():.3g}")

    print(f"\n{report.failures} failed check(s)")
    if not args.keep and not args.work:
        shutil.rmtree(work, ignore_errors=True)
    sys.exit(1 if report.failures else 0)


if __name__ == "__main__":
    main()
