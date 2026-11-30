"""Verify and register the long-run checkpoints requested for Round Z."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess

from breakthrough_campaign import BASES, ROOT, ROUND_Z, archive, candidate, folder, milestones
from breakthrough_supervisor import NODES
from shared import write_json

LONG = {"L1": ("gpu2003", "245508_1"), "L2": ("gpu1901", "245508_2.39"),
        "L3": ("gpu2301", "247779.4"), "L4": ("gpu1902", "245508_3.37"),
        "Y1": ("gpu2301", "247779.25")}
LOGS = ROUND_Z/"logs"
MANIFEST = LOGS/"suspensions.json"


def commands(name, checkpoint, config, node):
    workers = config["dataloader_workers"]
    cmd = [str(ROOT/".venv/bin/python"), "-u", "experiments/ablations/train.py",
           "--encoder", "cnn", "--predictor", "mlp", "--candidate", candidate(name),
           "--name", name, "--steps", "100000", "--milestones", *map(str, milestones(name)),
           "--loss", "ref_nce8x", "--seeds", "1", "--workers", str(workers),
           "--val-frac", ".1", "--batch-size", "128", "--precision", "32-true",
           "--disable-tf32", "--recovery-interval", "2048",
           "--results-root", str(archive(name)/"training"), "--skip-eval",
           "--resume-checkpoint", str(checkpoint)]
    prefix = ["env", "-u", "LD_LIBRARY_PATH", "OMP_NUM_THREADS=1", "OPENBLAS_NUM_THREADS=1"]
    allocation, cores, _ = NODES[node]
    srun = ["srun", "--overlap", "--exact", f"--jobid={allocation}", "-N1", "-n1",
            f"-c{cores}", "--mem=32G", "--gres=gpu:1"]
    return [shlex.join(prefix+cmd), shlex.join(srun+prefix+cmd)]


def preserve(name, node, slurm_step, resolution, previous=None):
    import torch

    run = folder(name)
    receipt = LOGS/f"{name}-frozen.json"
    finish = run/"step_100000/training.ckpt"
    if finish.exists():
        source = finish
        status = "completed"
    elif receipt.exists():
        observation = json.loads(receipt.read_text())
        if previous and previous["status"] == "suspended":
            if not previous.get("training_step_released"):
                resolution(slurm_step)
                previous["training_step_released"] = True
            return previous
        assert observation["node"].split(".")[0] == node
        source = ROOT/observation["source"]
        stat = source.stat()
        assert [stat.st_ino,stat.st_mtime_ns,stat.st_size] == observation["signature"]
        status = "suspended"
    else:
        return None
    payload = torch.load(source, map_location="cpu", weights_only=False)
    step = int(payload["global_step"])
    assert payload["state_dict"] and len(payload["optimizer_states"]) == 2
    assert all(o["state"] for o in payload["optimizer_states"])
    schedulers = payload["lr_schedulers"]
    assert len(schedulers) == 2 and all(s["T_max"] == 100000 for s in schedulers)
    config = json.loads((run/"candidate-config.json").read_text())
    assert config["candidate"] == candidate(name) and config["steps"] == 100000
    preserved = run/f"step_{step:05d}"/"training.ckpt"
    preserved.parent.mkdir(parents=True, exist_ok=True)
    if not preserved.exists():
        staged = preserved.with_suffix(".partial")
        shutil.copy2(source, staged)
        with staged.open("rb") as f:
            os.fsync(f.fileno())
        staged.replace(preserved)
    with source.open("rb") as f:
        source_hash = hashlib.file_digest(f,"sha256").hexdigest()
    with preserved.open("rb") as f:
        checkpoint_hash = hashlib.file_digest(f,"sha256").hexdigest()
    assert source_hash == checkpoint_hash
    if status == "suspended":
        assert 0 < step < 100000
        target = preserved.parent/"metrics.csv"
        if not target.exists():
            sources = [p for p in run.rglob("metrics.csv") if not p.parent.name.startswith("step_")]
            if sources:
                latest = max(sources, key=lambda p: p.stat().st_mtime)
                shutil.copy2(latest, preserved.parent/"metrics.csv")
    else:
        assert step == 100000
    torch_keys = sorted(payload.get("campaign_rng", {}))
    resume, resume_allocation = commands(name, preserved, config, node) if status == "suspended" else (None,None)
    return {"experiment": name, "candidate": candidate(name), "status": status, "update": step,
            "checkpoint": str(preserved), "sha256": checkpoint_hash,
            "original_updates": 100000, "job_step": slurm_step, "node": node,
            "gpu": "L40" if node == "gpu2301" else "RTX 2080 Ti",
            "scheduler": [{"class": "CosineAnnealingLR", "T_max": s["T_max"], "eta_min": s["eta_min"],
                           "last_epoch": s["last_epoch"], "lr": o["param_groups"][0]["lr"]}
                          for s,o in zip(schedulers,payload["optimizer_states"])],
            "resume": resume, "resume_on_existing_allocation": resume_allocation,
            "candidate_config": str(run/"candidate-config.json"), "rng": torch_keys,
            "sampled_windows_consumed": step*config["batch_size"],
            "dataloader_prefetch_queue_serialized": False,
            "capture_method": "next published optimizer-boundary recovery" if status == "suspended" else "final checkpoint",
            "training_step_released": status == "completed"}


def stop_step(step):
    # The receipt is written by the train host after SIGSTOP. Sending KILL only
    # to this verified step avoids the manager's SIGTERM-to-requeue handler.
    subprocess.run(["scancel", "--signal=KILL", step], check=True)


def refresh():
    records = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    for name,(node,slurm_step) in LONG.items():
        previous = records.get(name)
        if previous and previous.get("training_step_released"):
            continue
        record = preserve(name,node,slurm_step,stop_step,previous)
        if record is None:
            continue
        records[name] = record
        write_json(MANIFEST, records)
        if record["status"] == "suspended" and not record["training_step_released"]:
            stop_step(slurm_step)
            record["training_step_released"] = True
            write_json(MANIFEST,records)
    return records
