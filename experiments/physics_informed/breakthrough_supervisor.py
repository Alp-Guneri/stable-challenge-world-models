"""Dispatch GPU training and CPU milestone evaluation under active allocations."""
import fcntl
import json
import os
import shlex
import subprocess
import sys
import time

from breakthrough_campaign import ARTIFACTS, ROOT, RUNS, folder, milestones

SCRIPT = ROOT / "experiments/physics_informed/breakthrough_campaign.py"
LOGS = ARTIFACTS / "logs"
NODES = {
    "gpu2003": ("245510", 6, 2), "gpu1901": ("245511", 6, 2),
    "gpu1902": ("245508", 6, 2), "gpu1904": ("245609", 6, 2),
    "gpu2301": ("247779", 8, 3), "braves": (None, 6, 2),
}
INITIAL = {
    "L1": "gpu2003", "L2": "gpu1901", "L3": "gpu2301", "L4": "gpu1902",
    "X1": "gpu1904", "X4": "braves", "X5": "gpu1904", "X2": "gpu2301",
    "X3": "gpu2003", "X6": "braves", "X7": "gpu2301", "X8": "gpu1902",
}
ENV = ["env", "-u", "LD_LIBRARY_PATH", "OMP_NUM_THREADS=1", "OPENBLAS_NUM_THREADS=1"]


def command_on(node, command, *, gpu=False):
    job, cores, _ = NODES[node]
    if job is None:
        return ["env", "CUDA_VISIBLE_DEVICES=0", *command] if gpu else command
    return ["srun", "--overlap", "--exact", "--jobid", job, "-N1", "-n1", "-c", str(cores if gpu else 1),
            "--mem", "32G" if gpu else "128M", *(["--gres=gpu:1"] if gpu else []), *command]


def slots():
    raw = subprocess.check_output(["squeue", "-h", "-u", os.environ["USER"], "-t", "R", "-o", "%N"], text=True)
    return {name for name in NODES if name == "braves" or name in raw.splitlines()}


def ready(name):
    target = ARTIFACTS / "validation" / name
    marker = target / "passed.json"
    if name == "X8":
        calibration = target / "corruption.json"
        return calibration.exists() and marker.exists() and marker.stat().st_mtime >= calibration.stat().st_mtime
    return marker.exists()


def recent(name):
    path = folder(name) / "live-throughput.jsonl"
    if not path.exists():
        return None
    with path.open("rb") as f:
        f.seek(max(0, path.stat().st_size-4096))
        lines = f.read().splitlines()
    for line in reversed(lines):
        try:
            return json.loads(line)
        except ValueError:
            pass
    return None


def cpu_assess(name, step, split):
    cmd = [*ENV, "CUDA_VISIBLE_DEVICES=", sys.executable, "-u", str(SCRIPT), split, name, "--step", str(step)]
    return subprocess.check_output(
        ["sbatch", "--parsable", "-p", "compute", "-c6", "--mem=16G", "-t", "00:40:00",
         "-J", f"bc_{split}_{name}_{step}", "-o", str(LOGS / f"{split}-{name}-{step}.log"),
         "--wrap", shlex.join(cmd)], cwd=ROOT, text=True).strip().split(";")[0]


def log(kind, **values):
    with (LOGS / "dispatch.jsonl").open("a") as f:
        f.write(json.dumps(dict(epoch=time.time(), event=kind, **values)) + "\n")


def monitor():
    LOGS.mkdir(parents=True, exist_ok=True)
    with (LOGS / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()


def run():
    adopted = {"L1", "L2", "L3", "L4", "X1", "X4"}
    start = time.time()
    active = {name: (INITIAL[name], None, start) for name in adopted}
    cpu = {}
    failures = {}
    while True:
        now = time.time()
        available = slots()
        complete = {n for n in RUNS if (folder(n) / f"step_{milestones(n)[-1]:05d}/training.ckpt").exists()}
        for name, (node, proc, launched) in list(active.items()):
            sample = recent(name)
            stale = now - max(launched, sample["epoch_seconds"] if sample else 0) > 360
            exited = proc is not None and proc.poll() is not None
            if name in complete or node not in available or exited or stale:
                active.pop(name)
                if stale and proc is not None and not exited:
                    proc.terminate()
                if (exited or stale) and node in available and name not in complete:
                    failures[name] = failures.get(name, 0) + 1
                log("trainer_exit", name=name, node=node, checkpoint=name in complete,
                    returncode=proc.poll() if proc else None, allocation_ended=node not in available)
        for name in RUNS:
            if name in active or name in complete or not ready(name) or failures.get(name, 0) >= 3:
                continue
            nodes = sorted(available, key=lambda node: (node != INITIAL[name], node != "gpu2301", node))
            for node in nodes:
                residents = [n for n, (nnode, _, _) in active.items() if nnode == node]
                _, _, cap = NODES[node]
                if len(residents) >= cap:
                    continue
                if residents and any(not recent(n) or now-recent(n)["epoch_seconds"] > 60 for n in residents):
                    continue
                workers = 1 if residents else 3
                cmd = command_on(node, [*ENV, sys.executable, "-u", str(SCRIPT), "train", name, "--workers", str(workers)],
                                 gpu=True)
                local_log = LOGS / f"{name}.log"
                with local_log.open("a") as stream:
                    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                            stdin=subprocess.DEVNULL, start_new_session=True)
                active[name] = (node, proc, now)
                log("trainer_start", name=name, node=node, host_pid=proc.pid, command=cmd, co_residents=residents)
                break

        # CPU scheduler failures reopen the milestone for a bounded retry.
        if cpu:
            raw = subprocess.check_output(["squeue", "-h", "-u", os.environ["USER"], "-o", "%i"], text=True)
            queued = set(raw.split())
            for key, (job, launched) in list(cpu.items()):
                if job not in queued and now-launched > 30:
                    cpu.pop(key)
        previous = {}
        for name in RUNS:
            for step in milestones(name):
                if (folder(name) / f"step_{step:05d}/training.ckpt").exists():
                    previous[name, step] = "screen"
        results = ARTIFACTS / "evaluation/screen"
        for name in complete:
            step = milestones(name)[-1]
            path = results / f"{name}_{step:05d}/metrics.csv"
            if path.exists():
                import csv
                with path.open() as f:
                    hits = [float(r["top1"]) for r in csv.DictReader(f) if r["scene"] == "pooled" and r["paths"] == "all"]
                if hits and sum(hits)/len(hits) > .8551:
                    previous[name, step, "confirm"] = "confirm"
        for key, split in previous.items():
            name, step, *_ = key
            target = ARTIFACTS / "evaluation" / split / f"{name}_{step:05d}/diagnostic.json"
            attempts = failures.get(key, 0)
            if key in cpu or target.exists() or attempts >= 3 or len(cpu) >= 6:
                continue
            job = cpu_assess(name, step, split)
            failures[key] = attempts+1
            cpu[key] = (job, now)
            log("evaluation_start", name=name, step=step, job=job, split=split)
        if len(complete) == len(RUNS) and not cpu and all(
            (ARTIFACTS / "evaluation" / split / f"{key[0]}_{key[1]:05d}/diagnostic.json").exists()
            for key, split in previous.items()
        ):
            return
        time.sleep(20)


if __name__ == "__main__":
    monitor()
