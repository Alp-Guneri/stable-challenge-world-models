"""Export ready reference checkpoints and run screening away from the training GPU."""
import argparse
import subprocess
import sys
import time
from pathlib import Path

from shared import MILESTONES, REF, ROOT, STAGE, write_json


def export(run, step, candidate=None):
    import csv
    import itertools

    import torch

    sys.path.insert(0, str(ROOT / "experiments/ablations"))
    import models
    from example_train import export as export_onnx

    directory = run / f"step_{step:05d}"
    checkpoint = torch.load(directory / "training.ckpt", map_location="cpu", weights_only=False)
    assert checkpoint["global_step"] == step, checkpoint["global_step"]
    assert len(checkpoint["optimizer_states"]) == 2
    assert all(opt["state"] for opt in checkpoint["optimizer_states"])
    assert len(checkpoint["lr_schedulers"]) == 2
    if candidate is None:
        model = models.WorldModel("cnn", "mlp")
    else:
        from final_candidates import build_candidate
        model = build_candidate(candidate)
    state = {k.removeprefix("backbone."): v for k,v in checkpoint["state_dict"].items() if k.startswith("backbone.")}
    model.load_state_dict(state, strict=True)
    artifact = directory / "model.onnx"
    if not artifact.exists():
        temporary = directory / "model.partial.onnx"
        torch.set_num_threads(2)
        export_onnx(model, temporary)
        temporary.replace(artifact)
    # The trainer already flushed earlier logged rows before publishing the checkpoint.
    if not (directory/"metrics.csv").exists():
        source = run/"logs/metrics.csv"
        if not source.exists():
            active_logs = list((run/"spt").glob("runs/*/*/*/metrics.csv"))
            source = max(active_logs, key=lambda path: path.stat().st_mtime)
        with source.open() as f:
            lines = list(csv.DictReader(f))
        temporary = directory/"metrics.partial"
        with temporary.open("w",newline="") as f:
            fields = lines[0].keys()
            writer = csv.DictWriter(f,fieldnames=fields)
            writer.writeheader()
            writer.writerows(itertools.takewhile(lambda row: int(row["step"]) < step, lines))
        temporary.replace(directory/"metrics.csv")
    write_json(directory/"export.json", {"global_step":step, "optimizer_count":2, "scheduler_count":2,
                                        "training_parameters":sum(p.numel() for p in model.parameters()),
                                        "onnx_bytes":artifact.stat().st_size})
    return artifact


def monitor(steps, wait_seconds, stop_after=None, stop_step=None):
    end = time.monotonic()+wait_seconds
    waiting = set(steps)
    failures = {}
    screening = STAGE/"evaluation/screen"
    while waiting and time.monotonic() < end:
        for step in sorted(waiting):
            name = f"reference_{step:05d}"
            directory = REF/f"step_{step:05d}"
            if not (directory/"training.ckpt").exists():
                continue
            try:
                artifact = export(REF,step)
                check = [sys.executable, str(ROOT/"experiments/ablations/run_ort.py"),
                         str(ROOT/"test_submission.py"), str(artifact)]
                if not (directory/"submission_passed.json").exists():
                    with (directory/"test_submission.log").open("w") as log:
                        subprocess.run(check, stdout=log, stderr=subprocess.STDOUT, check=True)
                    write_json(directory/"submission_passed.json", {"passed": True})
                if step == stop_after and not (directory/"stop_requested.json").exists():
                    subprocess.run(["scancel","--signal=INT",stop_step],check=True)
                    write_json(directory/"stop_requested.json",{"signal":"INT","slurm_step":stop_step})
                cmd = [sys.executable, str(Path(__file__).with_name("evaluate_stage.py"))]
                if not (screening/name/"evaluation.json").exists():
                    subprocess.run(cmd+[name,str(artifact)],check=True)
                if all((screening/a/"evaluation.json").exists() for a in ("floor","reference_anchor")):
                    subprocess.run(cmd+["blend"],check=True)
                failures.pop(step,None)
            except Exception as exc:
                failures[step] = failures.get(step,0)+1
                print(f"Checkpoint {step} attempt {failures[step]} failed: {exc}", flush=True)
                if failures[step] < 3:
                    continue
            waiting.remove(step)
        if waiting:
            time.sleep(10)
    if waiting:
        sys.exit(f"Checkpoints still pending: {sorted(waiting)}")
    if failures:
        sys.exit(f"Checkpoints with failed export or evaluation: {sorted(failures)}")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps",nargs="+",type=int,default=MILESTONES)
    parser.add_argument("--wait-seconds",type=int,default=10500)
    parser.add_argument("--export-only",type=Path,help="export immediately from this run folder instead of watching")
    parser.add_argument("--stop-after",type=int)
    parser.add_argument("--stop-step",help="exact Slurm job.step ID to interrupt after checkpoint verification")
    args=parser.parse_args()
    if args.export_only:
        for step in args.steps:
            export(args.export_only,step)
    else:
        if args.stop_after and (args.stop_after not in args.steps or not args.stop_step or "." not in args.stop_step):
            parser.error("a verified stop requires a monitored step number and an exact Slurm job.step ID")
        monitor(args.steps,args.wait_seconds,args.stop_after,args.stop_step)
