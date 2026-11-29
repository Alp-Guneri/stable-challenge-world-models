"""Verify ONNX milestones and screen final candidates on CPU Slurm workers."""
import argparse
import fcntl
import os
import shlex
import shutil
import subprocess
import sys
import time

from shared import ROOT, STAGE, write_json
from stage6 import RUN as CONTROLS, run_command

RUN = STAGE.parent / "campaign-stage6-final"
LOGS = RUN / "logs"
SCREEN = RUN / "evaluation/screen"
CANDIDATES = ("F1", "F2", "F3", "F4", "F5")
STEPS = (4096, 8192, 16384, 24576)
METRICS = ("blend_50_50", "top1", "top1_within", "nmse", "motion_r2", "action_top1",
           "encoded_position_mlp_rmse", "encoded_velocity_mlp_rmse", "predicted_position_mlp_rmse",
           "predicted_velocity_mlp_rmse", "predicted_displacement_mlp_rmse")


def training_run(name, run=RUN, seed=0):
    return run / "training" / name / "cnn-mlp-ref_nce8x" / f"seed{seed}"


def label(name, step):
    return f"{name}_{step:05d}"


def verify(artifact, directory):
    import onnx

    graph = onnx.load(artifact)
    onnx.checker.check_model(graph)
    assert artifact.stat().st_size <= 20 * 2**20
    assert not any("velocity" in item.name for item in graph.graph.initializer)
    command = [sys.executable, "experiments/ablations/run_ort.py", "test_submission.py", str(artifact)]
    with (directory / "test_submission.log").open("w") as log:
        subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    write_json(directory / "submission_passed.json", {"passed": True, "size_mib": artifact.stat().st_size / 2**20,
                                                      "training_head_excluded": True})


def screen(name, step, run=RUN, seed=0):
    from checkpoints import export

    training = training_run(name, run, seed)
    screening = run / "evaluation/screen"
    directory = training / f"step_{step:05d}"
    with (directory / "screen.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (screening / label(name, step) / "evaluation.json").exists():
            return
        artifact = export(training, step, candidate=name)
        if not (directory / "submission_passed.json").exists():
            verify(artifact, directory)
        subprocess.run([sys.executable, "experiments/physics_informed/evaluate_stage.py", label(name, step), str(artifact),
                        "--split", "screen", "--output-root", str(screening.parent)], check=True, cwd=ROOT)


def atomic_csv(table, path):
    temp = path.with_suffix(".partial")
    table.to_csv(temp, index=False)
    temp.replace(path)


def compare():
    import pandas as pd
    from evaluate_stage import add_blend

    add_blend(SCREEN)
    keys = ["scene", "paths", "horizon"]
    results = []
    comparisons = []
    for step in STEPS:
        for candidate in CANDIDATES:
            name = label(candidate, step)
            path = SCREEN / name / "with_blend.csv"
            if not path.is_file():
                continue
            result = pd.read_csv(path)
            results.append(result.assign(candidate=candidate, step=step))
            controls = [(CONTROLS, "nce8_s0", True, True), (CONTROLS, "ref_s1", True, False),
                        (STAGE, "reference", False, True)]
            for root, control, schedule_matched, seed_matched in controls:
                control_name = label(control, step)
                other = root / "evaluation/screen" / control_name / "with_blend.csv"
                if not other.is_file():
                    continue
                combined = result[keys + list(METRICS)].merge(pd.read_csv(other)[keys + list(METRICS)],
                                                              on=keys, suffixes=("", "_control"))
                for metric in METRICS:
                    combined[f"delta_{metric}"] = combined[metric] - combined[f"{metric}_control"]
                comparisons.append(combined.assign(candidate=candidate, step=step, control=control_name,
                                                    schedule_matched=schedule_matched, seed_matched=seed_matched))
    if results:
        atomic_csv(pd.concat(results), RUN / "horizons.csv")
    if comparisons:
        atomic_csv(pd.concat(comparisons), RUN / "comparison.csv")


def submit(name, step, run, script, prefix):
    tag = label(name, step)
    command = ["env", "CUDA_VISIBLE_DEVICES=", "OMP_NUM_THREADS=2", "OPENBLAS_NUM_THREADS=2",
               sys.executable, "-u", script, "--screen", name, str(step)]
    output = run_command(["sbatch", "--parsable", "-p", "compute", "-c6", "--mem=14G", "-t", "00:35:00",
                          "-J", f"{prefix}_{tag}", "-o", str(run / "logs" / f"eval-{tag}-%j.log"),
                          "--wrap", shlex.join(command)])
    return output.strip().split(";")[0]


def watch(run=RUN, seeds=None, compare_fn=compare, script=__file__, prefix="f6"):
    import json
    from pandas.errors import ParserError

    seeds = dict.fromkeys(CANDIDATES, 0) if seeds is None else seeds
    screening = run / "evaluation/screen"
    screening.mkdir(parents=True, exist_ok=True)
    (run / "logs").mkdir(parents=True, exist_ok=True)
    with (run / "watch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for anchor in ("floor", "reference_anchor"):
            destination = screening / anchor
            destination.mkdir(exist_ok=True)
            shutil.copyfile(STAGE / "evaluation/screen" / anchor / "metrics.csv", destination / "metrics.csv")
        status = run / "screen-status.json"
        attempts = json.loads(status.read_text()).get("attempts", {}) if status.exists() else {}
        pending = [(name, step) for name in seeds for step in STEPS]
        while True:
            complete = []
            failed = []
            try:
                active = run_command(["squeue", "-h", "-u", os.environ["USER"], "-o", "%i"]).split()
            except subprocess.CalledProcessError as error:
                print(f"Slurm status query failed: {error.stderr}", flush=True)
                time.sleep(30)
                continue
            finished_jobs = [history[-1][0] for tag, history in attempts.items()
                             if history and history[-1][0] not in active
                             and not (screening / tag / "evaluation.json").exists()]
            accounting = {}
            if finished_jobs:
                try:
                    raw = run_command(["sacct", "-X", "-n", "-P", "-j", ",".join(finished_jobs), "-o", "JobIDRaw,State"])
                    accounting = {job: state.split()[0] for job, state in (row.split("|") for row in raw.splitlines())}
                except subprocess.CalledProcessError as error:
                    print(f"Slurm accounting query failed: {error.stderr}", flush=True)
            for name, step in pending:
                tag = label(name, step)
                if (screening / tag / "evaluation.json").exists():
                    complete.append(tag)
                    continue
                history = attempts.get(tag, [])
                checkpoint = training_run(name, run, seeds[name]) / f"step_{step:05d}/training.ckpt"
                if not checkpoint.exists():
                    continue
                if history:
                    job_state = accounting.get(history[-1][0])
                    if job_state not in {"FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "PREEMPTED"}:
                        continue
                if len(history) == 2:
                    failed.append(tag)
                    continue
                try:
                    job = submit(name, step, run, script, prefix)
                except subprocess.CalledProcessError as error:
                    print(f"{tag} submission failed: {error.stderr}", flush=True)
                    continue
                attempts.setdefault(tag, []).append([job, time.time()])
                print(f"{tag} submitted as {job}", flush=True)
            write_json(status, {"complete": complete, "failed": failed, "attempts": attempts,
                                "expected": len(pending), "split": "screen"})
            if complete:
                try:
                    compare_fn()
                except (OSError, ParserError, KeyError) as error:
                    # The existing control watcher can be publishing its CSVs concurrently.
                    print(f"Comparison will retry: {error}", flush=True)
                    time.sleep(30)
                    continue
            if len(complete) + len(failed) == len(pending):
                if failed:
                    sys.exit(f"Failed screening: {failed}")
                return
            time.sleep(30)


def smoke():
    import torch
    from example_train import export
    from final_candidates import CandidateModel

    torch.set_num_threads(2)
    torch.manual_seed(0)
    for candidate in CANDIDATES:
        target = RUN / "smoke" / candidate
        target.mkdir(parents=True, exist_ok=True)
        artifact = target / "model.onnx"
        export(CandidateModel(candidate), artifact)
        verify(artifact, target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen", nargs=2, metavar=("CANDIDATE", "STEP"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.screen:
        screen(args.screen[0], int(args.screen[1]))
    elif args.smoke:
        smoke()
    else:
        watch()
