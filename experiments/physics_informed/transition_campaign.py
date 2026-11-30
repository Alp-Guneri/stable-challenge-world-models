"""Coordinate resumable T-series training and post-checkpoint CPU assessments."""
import argparse
import fcntl
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

os.environ["WM_TRANSITION_CAMPAIGN"] = "1"

from hybrid_campaign import CONFIG, LOGS, NAMES, REPORT, ROOT, SMOKES, STEPS, WORK, cpu_job, folder
from shared import write_json

HERE = Path(__file__).resolve().parent
FINAL = STEPS[-1]
PYTHON = [sys.executable, "-u"]
FAILURES = {"FAILED","CANCELLED","TIMEOUT","OUT_OF_MEMORY","NODE_FAIL","PREEMPTED","BOOT_FAIL","DEADLINE"}


def launch(host, override=None):
    allocation=CONFIG["allocation"][host]
    attempt=f"{host}-{override}-{int(time.time())}" if override else host
    env=["env","-u","LD_LIBRARY_PATH","WM_TRANSITION_CAMPAIGN=1","OMP_NUM_THREADS=2","OPENBLAS_NUM_THREADS=2"]
    command=[*env,*PYTHON,str(HERE/"hybrid_campaign.py"),"--train-node",host]
    if override:
        command.extend(["--model-override",override])
    if allocation["job"]:
        cpus=sum(t[1] for t in allocation["models"])
        command=["srun",f"--jobid={allocation['job']}","--exact","--immediate=30","-N1","-n1",
                 f"-c{cpus}","--mem=48G","--gres=gpu:1",*command]
    with (LOGS/f"runner-{attempt}.log").open("a") as log:
        p=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                           start_new_session=True)
    return dict(host=host,model=override,pid=p.pid,launched=time.time(),command=shlex.join(command))


def assess_extra(model):
    from evaluate_stage import assess
    from transition_report import SCREEN
    from hybrid_report import meta
    if model=="S3":
        artifact=Path(meta(SCREEN[model]/"evaluation.json")["checkpoint"])
    else:
        artifact=folder(model)/f"step_{FINAL}"/"model.onnx"
    target=WORK/"evaluation/confirm"/f"{model}_{FINAL}"
    if not (target/"evaluation.json").is_file():
        assess(artifact,f"{model}_{FINAL}","confirm",target)
    if not (target/"diagnostic.json").is_file():
        assess(artifact,f"{model}_{FINAL}","confirm",target,proxy_diagnostics_only=True)


def diagnose_final(model):
    import torch
    from diagnose_structured import infer, RAW
    from analyze_structured_failure import analyze
    from structured_gradient_diagnostics import run
    torch.set_num_threads(2)
    output=RAW/model
    if not (output/"provenance.json").is_file():
        infer(model)
    if not (output/"replay.json").is_file():
        analyze(model)
    if not (output/"gradient_provenance.json").is_file():
        run(model,"cpu")


def archive_position():
    import numpy as np
    from analyze_structured_failure import position_readouts, position_errors
    from diagnose_structured import screen_data, sha
    from transition_report import ARCHIVE
    tag,state,_,_,test,dev=screen_data()
    data=np.load(ARCHIVE/"S3/latent.npz")
    targets=state[dev,0][:,[0,3]].reshape(len(dev),4)
    episode,_,scene=tag[test,:3].T
    probes=position_readouts(data["x_dev"],targets,tag,dev)
    output=WORK/"diagnostics/S3"
    output.mkdir(parents=True,exist_ok=True)
    values={k:position_errors(probes,data[k],state[test],scene) for k in ("A0","B1","B2_p","B2_v","truth")}
    np.savez_compressed(output/"position_readout_errors.npz",episode=episode,scene=scene,encoded=values.pop("truth"),**values)
    write_json(output/"position_readout_provenance.json",dict(source=str(ARCHIVE/"S3/latent.npz"),
              cache_sha256=sha(ARCHIVE/"S3/latent.npz")))


def slurm_status(jobs):
    if not jobs:
        return {}
    output=subprocess.run(["sacct","-X","-n","-P","-j",",".join(jobs),"-o","JobIDRaw,State"],
                          capture_output=True,text=True,check=True).stdout
    return {i:s.split()[0] for i,s in (line.split("|") for line in output.splitlines())}


def lock_available(run):
    run.mkdir(parents=True,exist_ok=True)
    with (run/"training.lock").open("a") as handle:
        try:
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return False
    return True


def recover(state):
    from hybrid_report import meta
    active_nodes=set()
    failed=[]
    for host,allocation in CONFIG["allocation"].items():
        node=meta(LOGS/f"{host}-training.json")
        if node.get("pending"):
            active_nodes.add(host)
        failed.extend((name,host) for name,code in node.get("results",{}).items()
                      if code not in (0,"smoke failed") and not (folder(name)/"done.json").is_file())
    for name in NAMES:
        last=meta(LOGS/f"{name}-launch.json")
        host=last.get("host")
        if not host or (folder(name)/"done.json").is_file():
            continue
        if last.get("job") is not None:
            status=subprocess.run(["scontrol","show","step",f"{last['job']}.{last['slurm_step']}"],
                                  capture_output=True,text=True).stdout
            alive="State=RUNNING" in status
        else:
            process=Path(f"/proc/{last['pid']}/cmdline")
            try:
                alive=b"experiments/ablations/train.py" in process.read_bytes()
            except FileNotFoundError:
                alive=False
        if alive:
            active_nodes.add(host)
        else:
            failed.append((name,host))
    for name,old_host in dict(failed).items():
        target=folder(name)
        attempts=state.get(name,[])
        if len(attempts)>=2 or not lock_available(target):
            continue
        if attempts and time.time()-attempts[-1]["launched"]<180:
            continue
        if (target/f"step_{FINAL}"/"training.ckpt").is_file():
            continue  # immutable final milestone is sufficient for screening
        if not (SMOKES/name/"passed.json").is_file():
            continue
        available=[]
        for host,allocation in CONFIG["allocation"].items():
            if host in active_nodes or host==old_host:
                continue
            if host=="braves":
                available.append(host)
                continue
            q=subprocess.run(["squeue","-h","-j",allocation["job"],"-o","%T|%L"],
                             capture_output=True,text=True).stdout.strip().split("|")
            if len(q)!=2 or q[0]!="RUNNING":
                continue
            days, _, clock = q[1].rpartition("-")
            duration=sum(int(part)*60**i for i,part in enumerate(reversed(clock.split(":")))) + int(days or 0)*86400
            if duration>900:
                available.append(host)
        if available:
            host=available[0]
            item=launch(host,name)
            state[name]=[*attempts,item]
            active_nodes.add(host)
            print(f"Recovering {name} on {host} from its newest checkpoint",flush=True)
    return state


def supervise():
    from hybrid_report import meta
    from transition_report import EXTRA, OUT, render, shortlist, summarize
    LOGS.mkdir(parents=True,exist_ok=True)
    with (LOGS/"post-training.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        dispatch_path=LOGS/"post-training-jobs.json"
        recovery_path=LOGS/"recovery-jobs.json"
        jobs=meta(dispatch_path)
        recovery=meta(recovery_path)
        selected=meta(LOGS/"extra-shortlist.json").get("models",[])
        last_render=0
        for attempt in range(300):
            active=slurm_status([v[-1] for v in jobs.values()])
            recovery=recover(recovery)
            write_json(recovery_path,recovery)
            tasks={}
            finals=[n for n in NAMES if (WORK/"evaluation/screen"/f"{n}_{FINAL}"/"diagnostic.json").is_file()]
            for n in finals:
                tasks[f"diagnostics_{n}"]=(n,"--diagnose-final",WORK/"diagnostics"/n/"gradient_provenance.json")
            if len(finals)==len(NAMES) and not selected:
                selected=shortlist(summarize()[0])
                write_json(LOGS/"extra-shortlist.json",dict(models=selected,rule="best retrieval; best green displacement within 0.5 pp S3 retrieval and <=0.35 px MLP encoding; all models exceeding E6 screening retrieval"))
            if selected:
                for n in ["S3",*selected]:
                    target=EXTRA[n] if n in EXTRA else WORK/"evaluation/confirm"/f"{n}_{FINAL}"
                    tasks[f"additional_{n}"]=(n,"--assess-extra",target/"diagnostic.json")
            for key,(name,flag,done) in tasks.items():
                if done.exists():
                    continue
                attempts=jobs.get(key,[])
                if len(attempts)>=2 or attempts and active.get(attempts[-1]) not in FAILURES:
                    continue
                job=cpu_job(f"wm_{key}",[*PYTHON,__file__,flag,name],cpus=6,time_limit="00:55:00")
                jobs[key]=[*attempts,job]
                print(f"Scheduled {key} as {job}",flush=True)
                write_json(dispatch_path,jobs)
            if time.monotonic()-last_render>180:
                try:
                    render()
                except (OSError,KeyError,ValueError) as error:
                    print(f"Report will retry: {error}",flush=True)
                last_render=time.monotonic()
            evaluation=meta(LOGS/"evaluation_status.json")
            if selected and all(done.exists() for _,_,done in tasks.values()) and evaluation:
                render()
                write_json(OUT/"completion.json",dict(screening=evaluation,extra=selected,
                           final_diagnostics=len(finals)))
                return
            time.sleep(30)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--supervise",action="store_true")
    mode.add_argument("--archive-position",action="store_true")
    mode.add_argument("--launch",choices=tuple(CONFIG["allocation"]))
    mode.add_argument("--assess-extra",choices=("S3",*NAMES))
    mode.add_argument("--diagnose-final",choices=NAMES)
    args=parser.parse_args()
    if args.supervise:
        supervise()
    elif args.archive_position:
        archive_position()
    elif args.assess_extra:
        assess_extra(args.assess_extra)
    elif args.diagnose_final:
        diagnose_final(args.diagnose_final)
    else:
        LOGS.mkdir(parents=True,exist_ok=True)
        print(launch(args.launch))
