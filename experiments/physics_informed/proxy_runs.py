"""Reuse hash-matched campaign results and dispatch missing CPU evaluations."""
import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

from shared import ROOT, STAGE, windows_path, write_json

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "configs/proxy_calibration.json").read_text())
WORK = STAGE.parent / "proxy_calibration"
REPORT = HERE / "results/proxy_calibration/report"
CONT = STAGE.parent / "campaign-f2-continuation"
CONT_RUN = CONT / "training/F2_continuation/cnn-mlp-ref_nce8x/seed0"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative(path):
    return str(path.relative_to(ROOT))


def evaluation(directory):
    meta = json.loads((directory / "evaluation.json").read_text())
    artifact = Path(meta["checkpoint"])
    if meta["split"] != "screen" or not artifact.is_file() or sha(artifact) != meta["sha256"]:
        raise ValueError(f"invalid screening provenance: {directory}")
    if not (directory / "metrics.csv").exists():
        raise FileNotFoundError(directory / "metrics.csv")
    return artifact, meta


def official_records():
    for row in CONFIG["official"]:
        directory = ((STAGE.parent / f"campaign-{row['stage']}/evaluation/screen" / row["id"])
                     if "stage" in row else WORK / "standardized/screen" / row["id"])
        artifact, meta = evaluation(directory)
        training = artifact.parent.parent
        specification = training / "config.json"
        export_metadata = artifact.with_name("export.json")
        training_checkpoint = artifact.with_name("training.ckpt")
        updates_verified = None
        if specification.is_file():
            cfg = json.loads(specification.read_text())
            if (cfg["seed"], cfg["steps"]) != (row["seed"], row["updates"]):
                raise ValueError(f"unexpected config for {row['id']}")
            if cfg["loss_weights"]["infonce"] != 8 or cfg["train_episodes"] != 2999:
                raise ValueError(f"unexpected loss or split for {row['id']}")
            export = json.loads(export_metadata.read_text())
            updates_verified = export["global_step"]
            if updates_verified != row["updates"] or export["onnx_bytes"] != artifact.stat().st_size:
                raise ValueError(f"unexpected export metadata for {row['id']}")
        yield {**row, "artifact": relative(artifact), "sha256": meta["sha256"],
               "evaluation": relative(directory), "config": relative(specification) if specification.is_file() else "",
               "local_export_step": updates_verified,
               "training_checkpoint": relative(training_checkpoint) if training_checkpoint.is_file() else "",
               "training_checkpoint_sha256": sha(training_checkpoint) if training_checkpoint.is_file() else "",
               "local_identity_evidence": "Repository historical record" if row.get("legacy") else
                   "User supplied identity matched to campaign run configuration and screened file",
               "upload_digest_verified": False, "contaminated": row.get("contaminated", False),
               "screen_training_overlap_episodes": 167 if row.get("contaminated") else 0}


def screen_rows():
    stages = ("stage1", "stages23", "stages45", "stage6", "stage6-final", "stage7", "f2-continuation")
    seen = {}
    for stage in stages:
        base = STAGE.parent / f"campaign-{stage}/evaluation/screen"
        for directory in sorted(base.iterdir()):
            if not (directory / "evaluation.json").is_file():
                continue
            name = directory.name
            if name in {"floor", "reference_anchor"}:
                continue
            try:
                artifact, meta = evaluation(directory)
            except (ValueError, FileNotFoundError) as error:
                print(error, file=sys.stderr)
                continue
            seen.setdefault(name, (directory, artifact, meta["sha256"]))
    for directory in sorted((WORK / "standardized/screen").iterdir()):
        if (directory / "evaluation.json").is_file():
            artifact, meta = evaluation(directory)
            seen[directory.name] = (directory, artifact, meta["sha256"])
    return seen


def evaluate_run(name, artifact, root, split, diagnostics=False):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"}
    env.pop("LD_LIBRARY_PATH", None)
    subprocess.run([sys.executable, str(HERE / "evaluate_stage.py"), name, str(artifact),
                    "--split", split, "--output-root", str(root),
                    *(["--proxy-diagnostics-only"] if diagnostics else [])], cwd=ROOT, env=env, check=True)


def continuation(step):
    sys.path.insert(0, str(HERE))
    from checkpoints import export
    from final_screen import verify

    artifact = export(CONT_RUN, step, candidate="F2")
    if not (artifact.parent / "submission_passed.json").exists():
        verify(artifact, artifact.parent)
    evaluate_run(f"F2_{step}", artifact, WORK / "standardized", "screen")


def submit(name, arguments):
    logs = WORK / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    command = ["env", "-u", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES=", "OMP_NUM_THREADS=2",
               "OPENBLAS_NUM_THREADS=2", sys.executable, "-u", __file__, *arguments]
    job = subprocess.check_output(["sbatch", "--parsable", "-p", "compute", "-c6", "--mem=14G",
                                   "-t", "00:25:00", "-J", f"proxy_{name}", "-o",
                                   str(logs / f"{name}-%j.log"), "--wrap", shlex.join(command)],
                                  text=True, cwd=ROOT).strip()
    return job.split(";")[0]


def dispatch(confirm=False):
    jobs = {}
    if confirm:
        frozen = json.loads((REPORT / "frozen_selection.json").read_text())
        for row in frozen["confirmation"]:
            if sha(ROOT / row["artifact"]) != row["sha256"]:
                raise ValueError(f"selection changed: {row['id']}")
            jobs[row["id"]] = submit(row["id"], ["--confirm-one", row["id"]])
    else:
        official = list(official_records())
        for row in official:
            jobs[row["id"]] = submit(row["id"], ["--diagnose", row["id"], row["artifact"]])
        for step in CONFIG["continuation_steps"][:-1]:
            jobs[f"F2_{step}"] = submit(f"F2_{step}", ["--continuation", str(step)])
        for name, artifact in CONFIG["archived_onnx"].items():
            if (ROOT / artifact).is_file():
                jobs[name] = submit(name, ["--standardize", name, artifact])
        write_json(WORK / "provenance.json", {"windows_sha256": sha(windows_path()), "official": official})
    write_json(WORK / ("confirm_jobs.json" if confirm else "screen_jobs.json"), jobs)
    print(json.dumps(jobs, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dispatch", action="store_true")
    mode.add_argument("--dispatch-confirm", action="store_true")
    mode.add_argument("--diagnose", nargs=2)
    mode.add_argument("--standardize", nargs=2)
    mode.add_argument("--continuation", type=int)
    mode.add_argument("--confirm-one")
    mode.add_argument("--measure-numerical", nargs=3, metavar=("MODEL", "ARTIFACT", "EVALUATION"))
    args = parser.parse_args()
    if args.dispatch or args.dispatch_confirm:
        dispatch(args.dispatch_confirm)
    elif args.diagnose:
        evaluate_run(args.diagnose[0], ROOT / args.diagnose[1], WORK / "diagnostics", "screen", True)
    elif args.standardize:
        evaluate_run(args.standardize[0], ROOT / args.standardize[1], WORK / "standardized", "screen")
    elif args.continuation:
        continuation(args.continuation)
    elif args.measure_numerical:
        from numerical_measurement import run

        name, artifact, evaluation = args.measure_numerical
        run(name, ROOT / artifact, ROOT / evaluation)
    else:
        frozen = json.loads((REPORT / "frozen_selection.json").read_text())
        row = next(row for row in frozen["confirmation"] if row["id"] == args.confirm_one)
        artifact = ROOT / row["artifact"]
        if sha(artifact) != row["sha256"]:
            raise ValueError(f"selection changed: {row['id']}")
        evaluate_run(row["id"], artifact, WORK / "standardized", "confirm")
        if row["id"] in frozen["finalists"]:
            from final_screen import verify

            verify(artifact, WORK / "standardized/confirm" / row["id"])
