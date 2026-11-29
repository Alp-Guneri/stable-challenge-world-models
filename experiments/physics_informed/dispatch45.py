"""Run Stage 4/5 in the active GPU allocations, with CPU evaluation in separate jobs."""
from collections import deque
import json
import shlex
import subprocess
import time

from dispatch import SLOTS, runner
from shared import ROOT, STAGE, write_json
from warm_variants import IDS

RUN=STAGE.parent/"campaign-stages45"
LOGS=RUN/"logs"
SCREEN=RUN/"evaluation/screen"
PYTHON=str(ROOT/".venv/bin/python")
FIRST={"gpu1901":"A0","gpu1902":"A1","gpu1904":"A2","gpu2002":"D1","braves":"D2"}


def name(key):
    variant,budget,seed=key
    return f"{variant}_{budget:05d}"+(f"_seed{seed}" if seed else "")


def checkpoint(key):
    variant,budget,seed=key
    return RUN/"training"/variant/f"seed{seed}"/f"step_{budget:05d}"


def submit_evaluation(key):
    variant,budget,seed=key
    cmd=["env","OMP_NUM_THREADS=2","OPENBLAS_NUM_THREADS=2",PYTHON,"-u","experiments/physics_informed/evaluate_variant.py",
         variant,"--steps",str(budget),"--seed",str(seed)]
    submitted=subprocess.run(["sbatch","--parsable","-p","compute","-c6","--mem=14G","-t","0:25:00",
                              "-J",f"c45_{name(key)}","-o",str(LOGS/f"eval-{name(key)}-%j.log"),"--wrap",shlex.join(cmd)],
                             capture_output=True,text=True,check=True,cwd=ROOT).stdout.strip().split(";")[0]
    print(f"{name(key)} CPU screening {submitted}",flush=True)
    return submitted


def launch(node,key,attempt):
    variant,budget,seed=key
    args=runner(node)+["bash","experiments/physics_informed/run_variant.sh",variant,"--steps",str(budget),
                       "--seed",str(seed),"--initial",(RUN/"initial.txt").read_text().strip()]
    if budget>4096:
        args.extend(["--resume",str(checkpoint((variant,4096,seed))/"training.pt")])
    log=LOGS/f"{name(key)}-{node}-attempt{attempt}.log"
    with log.open("a") as file:
        proc=subprocess.Popen(args,stdout=file,stderr=subprocess.STDOUT,cwd=ROOT)
    print(f"{node} -> {name(key)}",flush=True)
    return proc,log


def run():
    assert (SCREEN/"floor/metrics.csv").is_file() and (SCREEN/"reference_anchor/metrics.csv").is_file()
    active={slot:((variant,4096,0),None,LOGS/f"{variant}.log") for slot,variant in FIRST.items()}
    queue=deque((v,4096,0) for v in ("D3","A3"))
    completed=set()
    evaluations={}
    scored=set()
    failed={}
    attempt={}
    exited={}
    evaluated_initially=False
    began=time.monotonic()
    initial=set((v,4096,0) for v in IDS)
    while True:
        for slot,(key,proc,log) in list(active.items()):
            if (checkpoint(key)/"training.json").is_file():
                completed.add(key)
                del active[slot]
                continue
            ended=proc is not None and proc.poll() is not None
            detected=proc is None and log.exists() and ("Traceback (most recent call last)" in log.read_text()[-5000:]
                                                        or "Exited with exit code" in log.read_text()[-5000:])
            if ended or detected:
                deadline=exited.setdefault(key,time.monotonic()+30)
                if time.monotonic()<deadline:
                    continue
                del active[slot]
                if attempt.get(key,0)<1:
                    queue.appendleft(key)
                    attempt[key]=1
                    exited.pop(key,None)
                else:
                    failed[name(key)]=str(log)
        if queue:
            for slot in SLOTS:
                if not queue:
                    break
                if slot in active or (slot=="gpu2003" and not (RUN/"reference-stopped.txt").exists()):
                    continue
                key=queue.popleft()
                proc,log=launch(slot,key,attempt.get(key,0))
                active[slot]=(key,proc,log)
        for key in sorted(completed):
            if key not in scored and key not in evaluations and name(key) not in failed:
                evaluations[key]=submit_evaluation(key)
        if evaluations:
            status=subprocess.run(["sacct","-X","-n","-P","-j",",".join(evaluations.values()),"-o","JobIDRaw,State"],
                                  capture_output=True,text=True,check=True).stdout.splitlines()
            states={line.split("|")[0]:line.split("|")[1].strip() for line in status if "|" in line}
            for key,job in list(evaluations.items()):
                if (SCREEN/name(key)/"evaluation.json").is_file():
                    scored.add(key)
                    del evaluations[key]
                elif states.get(job,"").split()[0:1] in [["FAILED"],["CANCELLED"],["TIMEOUT"],["OUT_OF_MEMORY"]]:
                    if attempt.get(("eval",key),0)<1:
                        attempt[("eval",key)]=1
                        evaluations[key]=submit_evaluation(key)
                    else:
                        failed[name(key)]=f"CPU evaluation {job}"
                        del evaluations[key]
        if not evaluated_initially and all(k in scored or name(k) in failed for k in initial):
            subprocess.run([PYTHON,"experiments/physics_informed/rank45.py","--plan"],check=True,cwd=ROOT)
            plan=json.loads((RUN/"followups.json").read_text())
            queue.extend(tuple(k) for k in plan["jobs"])
            evaluated_initially=True
        write_json(RUN/"queue.json",{"elapsed_seconds":time.monotonic()-began,"active":{n:name(x[0]) for n,x in active.items()},
                   "pending":[name(k) for k in queue],"evaluations":{name(k):j for k,j in evaluations.items()},
                   "screened":[name(k) for k in sorted(scored)],"failed":failed,"initial_complete":evaluated_initially})
        if evaluated_initially and not queue and not active and not evaluations:
            break
        time.sleep(8)
    subprocess.run([PYTHON,"experiments/physics_informed/rank45.py"],check=True,cwd=ROOT)


if __name__=="__main__":
    run()
