"""Monitor Round Y without taking ownership of the existing long training runs."""
import csv
import fcntl
import json
import os
import shlex
import socket
import subprocess
import sys
import time

from breakthrough_campaign import ARTIFACTS, ROOT, ROUND_Y, Y_RUNS, archive, candidate, folder, milestones
from breakthrough_supervisor import ENV, NODES, SCRIPT, command_on, recent, slots


LOGS = ROUND_Y/"logs"
PLACEMENT = {"Y1": "gpu2301", "Y2": "gpu1904", "Y3": "braves", "Y4": "gpu2003",
             "Y5": "gpu1901", "Y6": "gpu1902", "Y7": "gpu1904", "Y8": "gpu2301"}
ORDER = ("Y1", "Y2", "Y3", "Y4", "Y5", "Y6", "Y8", "Y7")
LONG_RUNS = {"L1": "gpu2003", "L2": "gpu1901", "L3": "gpu2301", "L4": "gpu1902"}


def event(kind, **fields):
    with (LOGS/"dispatch.jsonl").open("a") as stream:
        stream.write(json.dumps({"time": time.time(), "event": kind, **fields})+"\n")


def launch(name, node, peers):
    cores = NODES[node][1]
    workers = min(3, max(1, cores//(len(peers)+1)-1))
    command = command_on(node, [*ENV, sys.executable, "-u", str(SCRIPT), "train", name,
                                "--workers", str(workers)], gpu=True)
    with (LOGS/f"{name}.log").open("a") as log:
        process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL, start_new_session=True)
    event("train_started", name=name, node=node, launcher=process.pid, peers=peers, command=command)
    return process


def assess(name, step, split):
    command = [*ENV, "CUDA_VISIBLE_DEVICES=", sys.executable, "-u", str(SCRIPT), split, name, "--step", str(step)]
    return subprocess.check_output(
        ["sbatch", "--parsable", "-p", "compute", "-c6", "--mem=16G", "-t", "00:40:00",
         "-J", f"ry_{split}_{name}_{step}", "-o", str(LOGS/f"{split}-{name}-{step}-%j.log"),
         "--wrap", shlex.join(command)], cwd=ROOT, text=True).strip().split(";")[0]


def locked(name):
    path = folder(name)/"training.lock"
    if not path.exists():
        return False
    with path.open("r+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False


def scored(name, step, split):
    target = archive(name)/"evaluation"/split/f"{name}_{step:05d}"
    marker = "assessment_complete.json" if name in Y_RUNS else "diagnostic.json"
    return (target/marker).exists()


def passed90(name, step):
    path = archive(name)/"evaluation/screen"/f"{name}_{step:05d}"/"metrics.csv"
    if path.exists():
        with path.open() as stream:
            values = [float(r["top1"]) for r in csv.DictReader(stream) if r["scene"] == "pooled" and r["paths"] == "all"]
        return len(values) == 5 and sum(values)/5 >= .9
    return False


def checkpoint(name, step):
    return folder(name)/f"step_{step:05d}/training.ckpt"


def run():
    trainers = {}
    nodes = {}
    assessments = {}
    attempts = {}
    job_disappeared = {}
    prior = LOGS/"dispatch.jsonl"
    if prior.exists():
        for line in prior.read_text().splitlines():
            entry = json.loads(line)
            if entry["event"] == "train_started":
                nodes[entry["name"]] = entry["node"]
            if entry["event"] == "evaluation_started":
                assessments[entry["name"], entry["step"], entry["split"]] = entry["job"]
    previous_report = None
    while True:
        now = time.time()
        try:
            available = slots()
            queued = set(subprocess.check_output(["squeue", "-h", "-u", os.environ["USER"], "-o", "%i"],
                                                 text=True).split())
        except subprocess.CalledProcessError as exc:
            event("allocation_poll_failed", exit_code=exc.returncode)
            time.sleep(20)
            continue
        for key, job in list(assessments.items()):
            if job in queued:
                job_disappeared.pop(key, None)
                continue
            first_missing = job_disappeared.setdefault(key, now)
            if scored(*key) or now-first_missing >= 60:
                assessments.pop(key)
                job_disappeared.pop(key)
        complete = {name for name in (*Y_RUNS, *LONG_RUNS) if checkpoint(name, milestones(name)[-1]).exists()}
        residents = {node: [] for node in available}
        status = {}
        for name in (*LONG_RUNS, *ORDER):
            node = nodes.get(name, LONG_RUNS.get(name))
            latest = recent(name)
            live = name not in complete and locked(name)
            trainer = trainers.get(name)
            starting = trainer is not None and trainer.poll() is None
            if (live or starting) and node in residents:
                residents[node].append(name)
            if trainer is not None and trainer.poll() is not None:
                trainers.pop(name)
                if not live and name not in complete:
                    attempts[name] = attempts.get(name, 0)+1
                    event("trainer_exited", name=name, node=node, exit_code=trainer.returncode)
            checkpoints = sorted(folder(name).glob("step_*/training.ckpt"))
            recovery = folder(name)/"recovery.ckpt"
            saved = [*checkpoints, *([recovery] if recovery.exists() else [])]
            status[name] = {
                "candidate": candidate(name), "node": node,
                "allocation": NODES[node][0] if node else None,
                "gpu_device": {"gpu2301": "L40", "braves": "RTX 5060 Ti"}.get(node, "RTX 2080 Ti") if node else None,
                "pid": latest["pid"] if latest else None, "updates": latest["updates"] if latest else 0,
                "budget": milestones(name)[-1],
                "latest_checkpoint": str(max(saved, key=lambda item: item.stat().st_mtime)) if saved else None,
                "status": "complete" if name in complete else "running" if live else "starting" if starting else "waiting",
                "evaluation": {split: [step for step in milestones(name) if scored(name, step, split)]
                               for split in ("screen", "confirm")},
            }

        for name in ORDER:
            if (status[name]["status"] != "waiting" or attempts.get(name, 0) >= 3
                    or not (ROUND_Y/"validation"/name/"passed.json").exists()):
                continue
            proposed = sorted(available, key=lambda node: (node != PLACEMENT[name], len(residents[node]), node))
            for node in proposed:
                peers = residents[node]
                if len(peers) >= NODES[node][2]:
                    continue
                if any(not recent(peer) or now-recent(peer)["epoch_seconds"] > 35 for peer in peers):
                    continue
                trainers[name] = launch(name, node, peers[:])
                nodes[name] = node
                peers.append(name)
                status[name].update(status="starting", node=node, allocation=NODES[node][0])
                break

        work = [(name, step, "screen") for name in ORDER for step in milestones(name)
                if checkpoint(name, step).exists()]
        work += [(name, 24576, "confirm") for name in ("X3", "X4", "F5", "T1")]
        work += [(name, milestones(name)[-1], "confirm") for name in (*ORDER, *LONG_RUNS) if name in complete]
        long_screen = [(name, step, "screen") for name in LONG_RUNS for step in milestones(name)
                       if checkpoint(name, step).exists()]
        work += [(name, step, "confirm") for name, step, split in (*work, *long_screen) if split == "screen"
                 and scored(name, step, "screen") and passed90(name, step)]
        for key in dict.fromkeys(work):
            if len(assessments) >= 5:
                break
            if key in assessments or scored(*key) or attempts.get(key, 0) >= 3:
                continue
            try:
                job = assess(*key)
            except subprocess.CalledProcessError as exc:
                event("evaluation_submit_failed", key=key, returncode=exc.returncode)
                break
            assessments[key] = job
            attempts[key] = attempts.get(key, 0)+1
            event("evaluation_started", name=key[0], step=key[1], split=key[2], job=job)
        manifest = {"host": socket.gethostname(), "updated": now, "runs": status,
                    "evaluations": [{"model": n, "updates": s, "split": p, "job": j}
                                    for (n, s, p), j in assessments.items()]}
        pending = LOGS/"manifest.partial"
        pending.write_text(json.dumps(manifest, indent=2)+"\n")
        pending.replace(LOGS/"manifest.json")
        scored_keys = tuple(sorted(k for k in set((*work, *long_screen)) if scored(*k)))
        if scored_keys != previous_report:
            with (LOGS/"report.log").open("a") as log:
                result = subprocess.run([sys.executable, str(SCRIPT.with_name("round_y_report.py"))],
                                        cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode == 0:
                previous_report = scored_keys
        if len(complete) == 12 and all(scored(*key) for key in (*work, *long_screen)):
            event("round_complete")
            return
        time.sleep(20)


if __name__ == "__main__":
    LOGS.mkdir(parents=True, exist_ok=True)
    with (LOGS/"supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
