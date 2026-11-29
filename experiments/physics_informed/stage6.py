"""Dispatch the scratch loss controls and screen every available Stage 6 checkpoint."""
from __future__ import annotations

import argparse
import fcntl
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

from shared import ROOT, STAGE, write_json
from dispatch import SLOTS, runner

RUN = STAGE.parent / "campaign-stage6"
LOGS = RUN / "logs"
EVALUATION = RUN / "evaluation"
SCREEN = EVALUATION / "screen"
PRIORITY_STAGE = STAGE.parent / "campaign-stages45" / "selection.json"
STEPS = (4096, 8192, 16384, 24576)
RUNS = {
    "nce8_s0": ("gpu2301", "ref_nce8x", 0),
    "nce8_s1": ("gpu1901", "ref_nce8x", 1),
    "ref_s1": ("gpu2002", "ref", 1),
}
LOWER_IS_BETTER = ("position", "velocity", "displacement")


def run_directory(name):
    _, loss, seed = RUNS[name]
    return RUN / "training" / name / f"cnn-mlp-{loss}" / f"seed{seed}"


def run_command(args):
    return subprocess.run(args, check=True, text=True, capture_output=True, cwd=ROOT, env=slurm_env()).stdout


def slurm_env():
    # Child srun steps attach to existing GPU allocations, not to this CPU dispatch job.
    prefixes = ("SLURM_", "SLURMD_", "SBATCH_", "SRUN_")
    return {key: value for key, value in os.environ.items() if not key.startswith(prefixes)}


def checkpoint_name(name, step):
    return f"{name}_{step:05d}"


def screen_checkpoint(name, step):
    from checkpoints import export
    import onnx

    directory = run_directory(name) / f"step_{step:05d}"
    model = export(run_directory(name), step)
    onnx.checker.check_model(str(model))
    assert model.stat().st_size <= 20 * 2**20
    guard = [sys.executable, "experiments/ablations/run_ort.py", "test_submission.py", str(model)]
    with (directory / "test_submission.log").open("w") as log:
        subprocess.run(guard, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    write_json(directory / "submission_passed.json", {"passed": True, "size_mib": model.stat().st_size / 2**20})
    subprocess.run([sys.executable, "experiments/physics_informed/evaluate_stage.py", checkpoint_name(name, step),
                    str(model), "--split", "screen", "--output-root", str(EVALUATION)], check=True, cwd=ROOT)


def submit_screen(name, step):
    label = checkpoint_name(name, step)
    command = ["env", "OMP_NUM_THREADS=2", "OPENBLAS_NUM_THREADS=2", sys.executable,
               "-u", "experiments/physics_informed/stage6.py", "--screen", name, str(step)]
    output = run_command(["sbatch", "--parsable", "-p", "compute", "-c6", "--mem=14G", "-t", "00:25:00",
                          "-J", f"c6_{label}", "-o", str(LOGS / f"eval-{label}-%j.log"),
                          "--wrap", shlex.join(command)])
    return output.strip().split(";")[0]


def prepare_anchors():
    for anchor in ("floor", "reference_anchor"):
        dest = SCREEN / anchor
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(STAGE / "evaluation/screen" / anchor / "metrics.csv", dest / "metrics.csv")


def compare():
    import pandas as pd
    from evaluate_stage import add_blend

    add_blend(SCREEN)
    preexisting = STAGE / "evaluation/screen/summary.csv"
    historical = pd.read_csv(preexisting).set_index(["model", "scene", "paths"])
    scores = pd.read_csv(SCREEN / "summary.csv").set_index(["model", "scene", "paths"])
    columns = ["blend_50_50", "top1", "top1_within", "action_top1", "nmse", "motion_r2"] + [
        f"predicted_{quantity}_mlp_rmse" for quantity in LOWER_IS_BETTER
    ]
    rows = []
    for step in STEPS:
        for name in RUNS:
            if name == "ref_s1":
                continue
            label = checkpoint_name(name, step)
            control = (f"reference_{step:05d}" if name == "nce8_s0" else checkpoint_name("ref_s1", step))
            reference = historical if name == "nce8_s0" else scores
            for scene in ("pooled", "red_wall", "green_maze"):
                if (label, scene, "all") not in scores.index or (control, scene, "all") not in reference.index:
                    continue
                a, b = scores.loc[(label, scene, "all")], reference.loc[(control, scene, "all")]
                row = {"stage6": label, "control": control, "steps": step, "scene": scene,
                       "matched_schedule": name == "nce8_s1"}
                for metric in columns:
                    row[f"experimental_{metric}"] = a[metric]
                    row[f"control_{metric}"] = b[metric]
                    row[f"delta_{metric}"] = a[metric] - b[metric]
                rows.append(row)
    if rows:
        temporary = RUN / "comparison.partial"
        pd.DataFrame(rows).to_csv(temporary, index=False)
        temporary.replace(RUN / "comparison.csv")


def dispatch():
    LOGS.mkdir(parents=True, exist_ok=True)
    with (RUN / "dispatcher.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare_anchors()
        start = time.monotonic()
        active = {}
        evaluation_jobs = {}
        complete, failed, evaluation_failed = set(), {}, set()
        training_retries = {}
        evaluation_retries = {}
        while True:
            state = {}
            priority_finished = PRIORITY_STAGE.is_file() or not (PRIORITY_STAGE.parent / "queue.json").exists()
            for name, (node, loss, seed) in RUNS.items():
                status = "waiting for GPU"
                if (run_directory(name) / "done.json").exists():
                    status = "training complete"
                elif name in failed:
                    status = failed[name]
                elif not priority_finished:
                    status = "queued behind Stage 4/5"
                elif name in active:
                    process = active[name]
                    code = process.poll()
                    if code is None:
                        status = "Slurm step active"
                    else:
                        del active[name]
                        log = (LOGS / f"{name}.log").read_text()
                        if code == 75 or (code == 1 and "GPU idle check passed" not in log):
                            training_retries[name] = training_retries.get(name, 0) + 1
                            if training_retries[name] <= 5:
                                continue
                        failed[name] = f"trainer exited with code {code}"
                        status = failed[name]
                else:
                    job = SLOTS[node]
                    running = run_command(["squeue", "-h", "-j", str(job), "-t", "RUNNING", "-o", "%i"]).strip()
                    steps = run_command(["squeue", "--steps", "-h", "-j", str(job), "-o", "%i"]).split()
                    if not running:
                        failed[name] = status = "allocation unavailable"
                    elif not any(not step.endswith((".batch", ".extern")) for step in steps):
                        launch = runner(node) + ["--immediate=4", "bash", "experiments/physics_informed/run_stage6.sh",
                                                  str(RUN / "training"), str(LOGS / f"{name}-gpu.csv"),
                                                  "--loss", loss, "--seeds", "1", "--first-seed", str(seed),
                                                  "--name", name]
                        with (LOGS / f"{name}.log").open("a") as log:
                            active[name] = subprocess.Popen(launch, stdout=log, stderr=subprocess.STDOUT,
                                                            cwd=ROOT, env=slurm_env())
                        status = "Slurm step submitted; verifying idle GPU"
                        print(f"{name} -> {node}", flush=True)
                state[name] = {"node": node, "status": status}
                for step in STEPS:
                    key = name, step
                    artifact = run_directory(name) / f"step_{step:05d}/training.ckpt"
                    finished = SCREEN / checkpoint_name(name, step) / "evaluation.json"
                    if finished.exists():
                        if key not in complete:
                            complete.add(key)
                            # Run serially so that summaries can aggregate concurrent CPU evaluations safely.
                            updated = subprocess.run([sys.executable, __file__, "--compare"], cwd=ROOT)
                            if updated.returncode:
                                print(f"Comparison update failed after {name} {step}", flush=True)
                    elif artifact.exists() and key not in evaluation_jobs and key not in evaluation_failed:
                        evaluation_jobs[key] = submit_screen(name, step)
                        print(f"{name} {step} screening -> {evaluation_jobs[key]}", flush=True)

            write_json(RUN / "status.json", {"trainers": state, "evaluations": {
                checkpoint_name(*key): job for key, job in evaluation_jobs.items()},
                "screened": [checkpoint_name(*key) for key in sorted(complete)],
                "screening_failed": [checkpoint_name(*key) for key in sorted(evaluation_failed)],
                "elapsed_seconds": round(time.monotonic() - start, 1)})
            if len(complete) == len(RUNS) * len(STEPS):
                return
            if evaluation_jobs:
                accounting = run_command(["sacct", "-X", "-n", "-P", "-j", ",".join(evaluation_jobs.values()),
                                          "-o", "JobIDRaw,State"])
                for line in accounting.splitlines():
                    job, scheduler_state = line.split("|")
                    if scheduler_state.split()[0] in ("FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY"):
                        key = next(k for k, j in evaluation_jobs.items() if j == job)
                        print(f"Screening failed for {checkpoint_name(*key)}. See Slurm job {job}.", flush=True)
                        evaluation_jobs.pop(key)
                        if evaluation_retries.get(key, 0) == 0:
                            evaluation_retries[key] = 1
                            evaluation_jobs[key] = submit_screen(*key)
                        else:
                            evaluation_failed.add(key)
            if len(complete | evaluation_failed) == len(RUNS) * len(STEPS):
                sys.exit(f"Some Stage 6 checkpoints failed screening: {sorted(evaluation_failed)}")
            if failed and not active and all(entry["status"] != "waiting for GPU" for entry in state.values()):
                sys.exit(f"Some training allocations or runs failed: {failed}")
            time.sleep(10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen", nargs=2, metavar=("RUN", "STEP"))
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    if args.screen:
        name, step = args.screen
        screen_checkpoint(name, int(step))
    elif args.compare:
        compare()
    else:
        dispatch()
