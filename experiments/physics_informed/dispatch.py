"""Dispatch initial and selected follow-up ablations on the existing Slurm steps and braves."""
import collections
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

from shared import REF, ROOT, STAGE, write_json

RUNS=STAGE.parent/"campaign-stages23"
LOGS=RUNS/"logs"
PYTHON=str(ROOT/".venv/bin/python")
SLOTS={"gpu1901":245511,"gpu1902":245508,"gpu1904":245609,"gpu2002":245611,"braves":None,"gpu2003":245510,
       "gpu2301":245607}
FIRST={"gpu1901":"P0","gpu1902":"P1","gpu1904":"E1","gpu2002":"E2","braves":"E3"}
INITIAL=[f"P{i}" for i in range(6)]+[f"E{i}" for i in range(1,5)]
EVAL=RUNS/"evaluation"
REFERENCE_STEP="245510.2"


def training_file(variant,step):
    return RUNS/"training"/variant/"seed0"/f"step_{step:05d}"/"training.json"


def gpu_resource(node):
    return "nvidia_l40" if node=="gpu2301" else "geforce_gtx_2080_ti"


def runner(node):
    if node=="braves":
        return []
    cpus=8 if node=="gpu2301" else 6
    return ["srun",f"--jobid={SLOTS[node]}","--exact","-N1","-n1",f"-c{cpus}","--mem=48G",
            f"--gres=gpu:{gpu_resource(node)}:1"]


def train(node,variant,step,previous=None,microbatch=0):
    command=runner(node)+["bash","experiments/physics_informed/run_variant.sh",variant,"--steps",str(step),
                          "--microbatch",str(microbatch)]
    if previous:
        command.extend(["--resume",str(previous)])
    log=LOGS/f"{variant}-{step:05d}-{node}.log"
    print(f"{node} -> {variant} at {step} updates",flush=True)
    with log.open("a") as file:
        proc=subprocess.Popen(command,stdout=file,stderr=subprocess.STDOUT,cwd=ROOT)
    return proc,log


def eval_job(variant,step):
    command=["env","OMP_NUM_THREADS=2","OPENBLAS_NUM_THREADS=2",PYTHON,"-u",
             "experiments/physics_informed/evaluate_variant.py",variant,"--steps",str(step)]
    name=f"{variant}_{step:05d}"
    args=["sbatch","--parsable","-p","compute","-c6","--mem=16G","-t","0:35:00",
          "--job-name",f"c23_{name}","-o",str(LOGS/f"eval-{name}-%j.log"),"--wrap",shlex.join(command)]
    result=subprocess.run(args,check=True,capture_output=True,text=True,cwd=ROOT).stdout.strip().split(";")[0]
    print(f"CPU evaluation {name} -> {result}",flush=True)
    return result


def gpu_monitor(node):
    if node=="braves":
        prefix=[]
    else:
        prefix=["srun",f"--jobid={SLOTS[node]}","--overlap","-N1","-n1","-c1","--mem=256M",
                f"--gres=gpu:{gpu_resource(node)}:1"]
    cmd='nvidia-smi -i "${CUDA_VISIBLE_DEVICES:-0}" --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv -l 5'
    with (LOGS/f"utilization-{node}.csv").open("w") as file:
        return subprocess.Popen(prefix+["bash","-c",cmd],stdout=file,stderr=subprocess.DEVNULL,cwd=ROOT)


def live_reference():
    check=subprocess.run(["scontrol","show","step","-o",REFERENCE_STEP],capture_output=True,text=True)
    return check.returncode==0 and "State=RUNNING" in check.stdout


def harvest_eval(jobs):
    waiting=list(jobs.values())
    if not waiting:
        return {}
    info=subprocess.run(["sacct","-n","-P","-X","-j",",".join(waiting),"-o","JobIDRaw,State"],check=True,
                        capture_output=True,text=True).stdout.splitlines()
    return {line.split("|")[0]:line.split("|")[1].strip() for line in info if "|" in line}


def run():
    queue=collections.deque((v,4096,None,0) for v in ("E4","P3","P4","P5"))
    active={n:(v,4096,None,LOGS/f"{v}.log",None,0) for n,v in FIRST.items()}
    done=set()
    failed={}
    evaluation_jobs={("P2",4096):os.environ["CAMPAIGN_P2_EVAL_JOB"]}
    attempts=collections.Counter()
    finished_seen={}
    evaluated=set()
    monitors=[gpu_monitor(n) for n in SLOTS if n!="gpu2003"]
    since=time.monotonic()
    referee_stopped=False
    followup_decided=False
    required={(v,4096) for v in INITIAL+["E0"]}
    try:
        while True:
            policy=RUNS/"reference_policy.json"
            keep_reference=policy.is_file() and json.loads(policy.read_text())["mode"]=="continue"
            for node,(v,step,proc,log,previous,microbatch) in list(active.items()):
                train_end=training_file(v,step)
                if train_end.exists():
                    done.add((v,step))
                    del active[node]
                elif ((proc is not None and proc.poll() is not None)
                     or (proc is None and log.is_file() and
                         ("Traceback (most recent call last)" in log.read_text()[-12000:]
                          or "Exited with exit code" in log.read_text()[-12000:]))):
                    # Other nodes can observe the atomic NFS publication after step exit.
                    key=(v,step)
                    if proc is not None and proc.returncode==0:
                        first=finished_seen.setdefault(key,time.monotonic())
                        if time.monotonic()-first < 60:
                            continue
                    note=log.read_text()[-12000:]
                    del active[node]
                    if "out of memory" in note.lower() and v.startswith("E") and microbatch==0:
                        queue.appendleft((v,step,previous,128))
                        print(f"Retrying {v} with frame activation checkpointing after GPU OOM",flush=True)
                    elif attempts[(v,step)]<1:
                        attempts[(v,step)]+=1
                        queue.appendleft((v,step,previous,microbatch))
                        print(f"Retrying {v} after a failed launch/training attempt",flush=True)
                    else:
                        failed[(v,step)]=str(log)
            done.add(("P2",4096))
            for step in (4096,8192,16384):
                if (REF/f"step_{step:05d}"/"submission_passed.json").exists():
                    done.add(("E0",step))
            stopped_file=REF/"step_16384"/"stop_requested.json"
            if stopped_file.exists() and not referee_stopped and not keep_reference:
                if live_reference() and time.time()-stopped_file.stat().st_mtime>90:
                    subprocess.run(["scancel",REFERENCE_STEP],check=False)
                if not live_reference():
                    referee_stopped=True
                    write_json(RUNS/"reference_released.json",{"released":time.time(),"last_requested_checkpoint":16384,
                                                            "allocation":245510,"step":REFERENCE_STEP})
                    print("Reference step ended after verified 16384 checkpoint; gpu2003 available",flush=True)
            for node in SLOTS:
                if node in active or (node=="gpu2003" and not referee_stopped) or not queue:
                    continue
                v,step,previous,microbatch=queue.popleft()
                proc,log=train(node,v,step,previous,microbatch)
                active[node]=(v,step,proc,log,previous,microbatch)
            for v,step in sorted(done):
                if (v,step) not in evaluation_jobs and (v,step) not in evaluated and (v,step) not in failed:
                    evaluation_jobs[(v,step)]=eval_job(v,step)
            states=harvest_eval(evaluation_jobs)
            for key,job in list(evaluation_jobs.items()):
                prefix=f"{key[0]}_{key[1]:05d}"
                path=EVAL/"screen"/prefix/"evaluation.json"
                if path.exists():
                    evaluated.add(key)
                    del evaluation_jobs[key]
                elif states.get(job,"").split()[0:1] in [["FAILED"],["CANCELLED"],["TIMEOUT"],["OUT_OF_MEMORY"]]:
                    del evaluation_jobs[key]
                    if attempts[(key,"eval")]<1:
                        attempts[(key,"eval")]+=1
                        evaluation_jobs[key]=eval_job(*key)
                    else:
                        failed[key]=f"CPU evaluation {job}"
            if required.issubset(evaluated|failed.keys()) and not followup_decided:
                cmd=[PYTHON,"experiments/physics_informed/rank.py","--initial"]
                subprocess.run(cmd,check=True,cwd=ROOT)
                recommendations=json.loads((RUNS/"initial_selection.json").read_text())
                for variant in recommendations["extensions"]:
                    prior=training_file(variant,4096).with_name("training.pt")
                    queue.append((variant,8192,prior,0))
                followup_decided=True
            write_json(RUNS/"queue_status.json",{"pending":[list(x[:2]) for x in queue],
                "active":{n:list(x[:2]) for n,x in active.items()},
                "completed_training":[list(x) for x in sorted(done)],
                "evaluated":[list(x) for x in sorted(evaluated)],
                "evaluation_jobs":{f"{v}_{s:05d}":j for (v,s),j in evaluation_jobs.items()},
                "failed":{f"{v}_{s:05d}":r for (v,s),r in failed.items()},
                "reference_released":referee_stopped,"seconds":time.monotonic()-since})
            if followup_decided and not queue and not active and not evaluation_jobs and (referee_stopped or keep_reference):
                break
            time.sleep(10)
    finally:
        for process in monitors:
            process.terminate()
    subprocess.run([PYTHON,"experiments/physics_informed/rank.py"],check=True,cwd=ROOT)


if __name__=="__main__":
    run()
