"""Launch validated Round Z runs and complete their local evaluations."""
import fcntl
import json
import os
import shlex
import subprocess
import sys
import time

from breakthrough_campaign import ROOT, ROUND_Z, Z_RUNS, archive, folder, milestones, round_z_record_candidate
from breakthrough_supervisor import ENV, NODES, SCRIPT, command_on, recent, slots
from round_y_supervisor import locked
from round_z_suspensions import LOGS, LONG, refresh
from shared import write_json

PREFERRED = {"Z1": "gpu2301", "Z2": "braves", "Z3": "gpu1902", "Z4": "gpu1904"}


def event(kind, **values):
    with (LOGS/"dispatch.jsonl").open("a") as log:
        log.write(json.dumps({"time": time.time(), "event": kind, **values})+"\n")


def evaluated(name, step, split):
    d = archive(name)/"evaluation"/split/f"{name}_{step:05d}"
    return (d/("assessment_complete.json" if name in Z_RUNS else "diagnostic.json")).exists()


def start(name, node):
    workers = 3
    command = command_on(node, [*ENV, sys.executable, "-u", str(SCRIPT), "train", name, "--workers", str(workers)],
                         gpu=True)
    with (LOGS/f"{name}.log").open("a") as log:
        process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL, start_new_session=True)
    event("train_started", model=name, node=node, launcher=process.pid, command=command)
    return process


def assess(name, step, split):
    cmd = [*ENV, "CUDA_VISIBLE_DEVICES=", sys.executable, "-u", str(SCRIPT), split, name, "--step", str(step)]
    return subprocess.check_output(
        ["sbatch","--parsable","-p","compute","-c6","--mem=20G","-t","01:00:00","-J",
         f"rz_{split}_{name}_{step}","-o",str(LOGS/f"{split}-{name}-{step}-%j.log"),"--wrap",shlex.join(cmd)],
        cwd=ROOT, text=True).strip().split(";")[0]


def run():
    trainers, selected, jobs, failures, submitted = {}, {}, {}, {}, {}
    log = LOGS/"dispatch.jsonl"
    if log.exists():
        for line in log.read_text().splitlines():
            entry = json.loads(line)
            if entry["event"] == "train_started":
                selected[entry["model"]] = entry["node"]
            if entry["event"] == "evaluation_started":
                key = (entry["model"], entry["step"], entry["split"])
                jobs[key] = entry["job"]
                submitted[key] = entry["time"]
    prior_report = ()
    while True:
        long_runs = refresh()
        available = slots()
        complete, occupied, status = set(), set(), {}
        for name in Z_RUNS:
            final = folder(name)/"step_24576/training.ckpt"
            proc = trainers.get(name)
            live = locked(name)
            if final.exists():
                complete.add(name)
            elif proc is not None and proc.poll() is not None:
                if not live:
                    failures[name] = failures.get(name,0)+1
                    event("train_exited", model=name, returncode=proc.returncode)
                trainers.pop(name)
            if name not in complete and (live or name in trainers):
                occupied.add(selected[name])
            sample = recent(name) or {}
            status[name] = {"node": selected.get(name), "pid": sample.get("pid"),
                            "updates": 24576 if name in complete else sample.get("updates",0),
                            "status": "complete" if name in complete else "running" if live else
                                      "starting" if name in trainers else "waiting",
                            "checkpoints": sorted(str(p) for p in folder(name).glob("step_*/training.ckpt")),
                            "evaluations": {split: [s for s in milestones(name) if evaluated(name,s,split)]
                                            for split in ("screen","confirm")}}
        suspended = len(long_runs) == len(LONG) and all(r["training_step_released"] for r in long_runs.values())
        for name in Z_RUNS:
            if not suspended or status[name]["status"] != "waiting" or failures.get(name,0)>=3:
                continue
            if not (ROUND_Z/"validation"/name/"passed.json").exists():
                continue
            preferred = PREFERRED[name]
            reserved = {PREFERRED[z] for z in Z_RUNS if z != name and status[z]["status"] == "waiting"}
            backups = sorted(available-occupied-reserved)
            node = preferred if preferred in available-occupied else next(iter(backups), None)
            if node is None:
                continue
            trainers[name] = start(name,node)
            selected[name] = node
            occupied.add(node)
            status[name].update(node=node,status="starting")
        for name,data in status.items():
            if data["node"]:
                data["allocation"] = NODES[data["node"]][0]
                data["gpu"] = {"gpu2301":"L40","braves":"RTX 5060 Ti"}.get(data["node"],"RTX 2080 Ti")
        queued = set(subprocess.check_output(["squeue","-h","-u",os.environ["USER"],"-o","%i"],text=True).split())
        now = time.time()
        jobs = {key:job for key,job in jobs.items() if job in queued or now-submitted[key]<90}
        work = [(name,step,"screen") for name in Z_RUNS for step in milestones(name)
                if (folder(name)/f"step_{step:05d}/training.ckpt").exists()]
        work += [(name, step, "confirm") for name, step, split in work.copy()
                 if step != 24576 and evaluated(name,step,split) and round_z_record_candidate(name,step)]
        work += [(name,24576,"confirm") for name in complete]
        work += [(name,record["update"],"screen") for name,record in long_runs.items()]
        work += [(name,record["update"],"confirm") for name,record in long_runs.items()
                 if record["status"] == "completed"]
        for key in work:
            if len(jobs)>=5:
                break
            if key in jobs or evaluated(*key) or failures.get(key,0)>=3:
                continue
            jobs[key] = assess(*key)
            submitted[key] = now
            failures[key] = failures.get(key,0)+1
            event("evaluation_started",model=key[0],step=key[1],split=key[2],job=jobs[key])
        write_json(LOGS/"manifest.json", {"updated": now, "suspensions": long_runs, "runs": status,
                                         "evaluations": [{"model":k[0],"step":k[1],"split":k[2],"job":j}
                                                         for k,j in jobs.items()]})
        done = tuple(sorted(key for key in set(work) if evaluated(*key)))
        if done != prior_report:
            report = ROOT/"experiments/physics_informed/round_z_report.py"
            if report.exists():
                with (LOGS/"report.log").open("a") as log:
                    result = subprocess.run([sys.executable,str(report)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                if result.returncode == 0:
                    prior_report = done
        if len(complete)==len(Z_RUNS) and suspended and all(evaluated(*key) for key in work) and prior_report == done:
            event("campaign_complete")
            return
        time.sleep(15)


if __name__ == "__main__":
    LOGS.mkdir(parents=True,exist_ok=True)
    with (LOGS/"supervisor.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
