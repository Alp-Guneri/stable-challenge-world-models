"""Launch the matched hybrid runs and evaluate their immutable milestones on CPU."""
import argparse
import fcntl
import json
import os
import re
import shlex
import socket
import subprocess
import sys
import time
from pathlib import Path

from shared import ROOT, STAGE, write_json

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE/"configs/hybrid_structured.json").read_text())
WORK = STAGE.parent/"hybrid_structured"
REPORT = HERE/"results/hybrid_structured"
if os.getenv("WM_TRANSITION_CAMPAIGN") == "1":
    transition = json.loads((HERE/"configs/structured_dynamics_improvement.json").read_text())
    CONFIG = {**CONFIG, "models": {k: {**v, "loss": "ref_nce8x", "dim": 256}
                                  for k, v in transition["models"].items()}, "allocation": transition["allocation"]}
    WORK = STAGE.parent/"structured_dynamics_improvement"
    REPORT = HERE/"results/structured_dynamics_improvement"
LOGS = WORK/"logs"
SMOKES = WORK/"smoke"
NAMES = tuple(CONFIG["models"])
STEPS = CONFIG["training"]["checkpoints"]


def folder(name):
    loss = CONFIG["models"][name]["loss"]
    return WORK/"training"/name/f"cnn-mlp-{loss}/seed0"


def smoke(name):
    import copy
    import torch
    from torch.utils.data import DataLoader
    from final_candidates import CandidateWindows, build_candidate, training_forward
    from variants import ablations, reference
    from warm_variants import scene_from_frame
    from corpus_loader import episode_split, load
    from stable_pretraining.losses.utils import VCRegLoss
    from lewm import SIGReg
    from types import SimpleNamespace

    torch.set_num_threads(2)
    torch.manual_seed(0)
    model = build_candidate(name)
    if name == "H4":
        torch.manual_seed(0)
        f5 = build_candidate("F5")
        assert model.state_dict().keys() == f5.state_dict().keys()
        for a, b in zip(model.state_dict().values(), f5.state_dict().values()):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        w4, w5 = (ablations.LOSS_PRESETS[key] for key in ("ref_nce16x","ref_nce8x"))
        assert w4 == {**w5, "infonce": 16}
    z = torch.rand(3, CONFIG["models"][name]["dim"])
    actions = torch.randn(3, 5, 10)
    scenes = torch.tensor([False,True,False])
    if name in {"H1","H2","H3"}:
        branch = model.predictor
        reference_net = branch.f5.cell
        expected, state = [], z
        for block in actions.unbind(1):
            state = reference_net(state, block)
            expected.append(state)
        torch.testing.assert_close(branch(z,actions,scenes),torch.stack(expected,1),atol=0,rtol=0)
        if name == "H3":
            assert not hasattr(branch, "environment_input")
            assert branch.state_film.generator[0].in_features == 257
            assert branch.state_film.generator[-1].out_features == 1024
            assert branch.environment_hidden.weight.shape == (2,1024)
            calls = {}
            def record(key):
                def hook(module, inputs, output):
                    calls[key] = calls.get(key, 0) + 1
                return hook
            mods = {"action_encoder":branch.f5.encode_actions,"state_film":branch.state_film,
                    "hidden_environment":branch.environment_hidden}
            handles = [module.register_forward_hook(record(key)) for key,module in mods.items()]
            branch(z,actions,scenes)
            for h in handles:
                h.remove()
            assert calls == {"action_encoder":1,"state_film":5,"hidden_environment":5},calls
    if name.startswith(("S","T")):
        branch = model.predictor
        h = []
        v = []
        hooks = [branch.position.register_forward_pre_hook(lambda m,x: h.append(x[0])),
                 branch.motion.register_forward_hook(lambda m,x,y: v.append(y))]
        rolled = branch(z,actions,scenes)
        for hook in hooks:
            hook.remove()
        before = torch.cat((z[:,None],rolled[:,:-1]),1)
        for k in range(5):
            torch.testing.assert_close(h[k][:,-16:],before[:,k,16:32]+v[k])
        torch.testing.assert_close(rolled[...,32:64],z[:,None,32:64].expand_as(rolled[...,32:64]),atol=0,rtol=0)
        if name in {"S2","S3"}:
            plain = copy.deepcopy(branch)
            plain.action_encoder = None
            plain.state_film = None
            torch.testing.assert_close(rolled,plain(z,actions,scenes),atol=0,rtol=0)
    corpus=load(ROOT/"corpus")
    train,_=episode_split(corpus,.1)
    windows=CandidateWindows(corpus, train, name)
    batch=next(iter(DataLoader(windows,batch_size=4,shuffle=True,num_workers=0)))
    module=SimpleNamespace(backbone=model,vcreg=VCRegLoss(std_coeff=25,cov_coeff=1),sigreg=SIGReg(),log_dict=lambda *a,**k:None)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=24576)
    if name.startswith("T"):
        from transition_validation import verify_contract
        module.trainer = SimpleNamespace(global_step=0)
        verify_contract(model, batch, module.vcreg)
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        loss=training_forward(module,batch,"train",CONFIG["models"][name]["loss"])["loss"]
        assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        opt.step()
        scheduler.step()
    if name == "H3":
        for branch in (model.predictor.f5.encode_actions.temporal, model.predictor.state_film.generator[0],
                       model.predictor.environment_hidden):
            assert all(p.grad.abs().sum() > 0 for p in branch.parameters())
    if name.startswith(("S","T")):
        for branch in (model.encoder.spatial,model.encoder.motion,model.encoder.environment,model.encoder.residual,
                       model.predictor.position,model.predictor.motion,model.predictor.residual):
            assert any(p.grad.abs().sum() > 0 for p in branch.parameters())
    target=SMOKES/name
    target.mkdir(parents=True,exist_ok=True)
    frames=torch.rand(3,3,3,64,64)
    expected = model.eval()(frames,actions)
    assert expected.shape == (3,6,CONFIG["models"][name]["dim"])
    for k in range(5):
        changed=actions.clone()
        changed[:,k:]=torch.randn_like(changed[:,k:])
        torch.testing.assert_close(expected[:,:k+1],model(frames,changed)[:,:k+1])
    storage=target/"smoke.pt"
    torch.save({"model":model.state_dict(),"optimizer":opt.state_dict(),"scheduler":scheduler.state_dict()},storage)
    restored=build_candidate(name)
    state=torch.load(storage,map_location="cpu",weights_only=True)
    restored.load_state_dict(state["model"],strict=True)
    restored_opt = torch.optim.AdamW(restored.parameters())
    restored_sched = torch.optim.lr_scheduler.CosineAnnealingLR(restored_opt,T_max=24576)
    restored_opt.load_state_dict(state["optimizer"])
    restored_sched.load_state_dict(state["scheduler"])
    assert restored_sched.get_last_lr() == scheduler.get_last_lr()
    assert restored_sched.last_epoch == scheduler.last_epoch
    torch.testing.assert_close(restored.eval()(frames,actions), expected)
    artifact=target/"model.onnx"
    reference.export(restored,artifact)
    metrics=check(artifact,target)
    write_json(target/"passed.json",dict(candidate=name,parameters=sum(p.numel() for p in model.parameters()),
                                        smoke_batch=4, **metrics))


def check(artifact, target):
    import onnx
    onnx.checker.check_model(str(artifact))
    env={**os.environ,"CUDA_VISIBLE_DEVICES":"","OMP_NUM_THREADS":"2","OPENBLAS_NUM_THREADS":"2"}
    env.pop("LD_LIBRARY_PATH",None)
    launcher=[sys.executable,"experiments/ablations/run_ort.py","test_submission.py",str(artifact)]
    p=subprocess.run(launcher,cwd=ROOT,env=env,check=True,capture_output=True,text=True)
    (target/"test_submission.log").write_text(p.stdout+p.stderr)
    if "on CPUExecutionProvider" not in p.stdout:
        raise RuntimeError("checker failed to use CPU")
    rate=float(re.search(r"([\d,]+) samples/s on CPUExecutionProvider",p.stdout)[1].replace(",",""))
    from evaluate import SUITE_SAMPLES, MAX_INFERENCE_SECONDS
    estimated=SUITE_SAMPLES/rate
    if estimated > MAX_INFERENCE_SECONDS:
        raise RuntimeError(f"{artifact} exceeds measured CPU budget ({estimated:.1f}s)")
    return dict(onnx_mib=artifact.stat().st_size/2**20,cpu_estimated_seconds=estimated,contract_passed=True)


def train_command(name,workers):
    return [sys.executable,"-u","experiments/ablations/train.py","--encoder","cnn","--predictor","mlp","--candidate",name,
            "--loss",CONFIG["models"][name]["loss"],"--seeds","1","--first-seed","0","--steps","24576","--batch-size","128",
            "--workers",str(workers),"--val-frac","0.1","--precision","32-true","--disable-tf32","--skip-eval",
            "--name",name,"--results-root",str(WORK/"training"),"--milestones",*map(str,STEPS)]


def train_node(node, model_override=None):
    assert socket.gethostname().split(".")[0] == node
    LOGS.mkdir(parents=True,exist_ok=True)
    cpus=sorted(os.sched_getaffinity(0))
    env={**os.environ,"OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","PYTHONUNBUFFERED":"1"}
    env.pop("LD_LIBRARY_PATH",None)
    device=os.environ.get("CUDA_VISIBLE_DEVICES","0")
    query=["nvidia-smi","-i",device]
    active=subprocess.run([*query,"--query-compute-apps=pid","--format=csv,noheader"],capture_output=True,text=True,check=True)
    if active.stdout.strip():
        raise SystemExit(f"Conflicting GPU compute processes on {node}: {active.stdout}")
    telemetry=(LOGS/f"{node}-gpu.csv").open("a")
    tracker=subprocess.Popen([*query,"--query-gpu=timestamp,name,utilization.gpu,memory.used,memory.total",
                              "--format=csv,noheader,nounits","-l","10"],stdout=telemetry,stderr=subprocess.STDOUT)
    pending={}
    offset=0
    tasks = CONFIG["allocation"][node]["models"]
    if model_override:
        _, cores, workers = tasks[0]
        tasks = [(model_override,cores,workers)]
    for name,n,workers in tasks:
        slots=cpus[offset:offset+n]
        assert len(slots)==n
        offset+=n
        pending[name]=(slots,workers)
    procs={}
    logs={}
    results={}
    job=os.environ.get("SLURM_JOB_ID")
    step=os.environ.get("SLURM_STEP_ID")
    try:
        while pending or procs:
            for name,(slots,workers) in list(pending.items()):
                if not (SMOKES/name/"passed.json").exists():
                    if (SMOKES/name/"failed.json").exists():
                        results[name]="smoke failed"
                        pending.pop(name)
                    continue
                if (folder(name)/"done.json").exists():
                    results[name]=0
                    pending.pop(name)
                    continue
                command=["taskset","-c",",".join(map(str,slots)),*train_command(name,workers)]
                if model_override and name.startswith("T"):
                    candidates=[folder(name)/f"step_{k:05d}/training.ckpt" for k in STEPS[:-1]]
                    candidates.append(folder(name)/"recovery.ckpt")
                    available=[path for path in candidates if path.is_file()]
                    if available:
                        newest=max(available,key=lambda p:p.stat().st_mtime)
                        command.extend(["--resume-checkpoint",str(newest)])
                logs[name]=(LOGS/f"{name}.log").open("a")
                p=subprocess.Popen(command,cwd=ROOT,env=env,stdout=logs[name],stderr=subprocess.STDOUT)
                procs[name]=p
                pending.pop(name)
                write_json(LOGS/f"{name}-launch.json",dict(pid=p.pid,host=node,job=job,slurm_step=step,
                                                          cpus=slots,command=command,started=time.time()))
            for name,p in list(procs.items()):
                if p.poll() is not None:
                    results[name]=p.returncode
                    procs.pop(name)
                    logs.pop(name).close()
            write_json(LOGS/f"{node}-training.json",dict(results=results,pending=list(pending),running=list(procs)))
            time.sleep(5)
    finally:
        tracker.terminate()
        telemetry.close()


def cpu_job(name, command, cpus=6, time_limit="00:35:00"):
    LOGS.mkdir(parents=True,exist_ok=True)
    env=["env","-u","LD_LIBRARY_PATH","CUDA_VISIBLE_DEVICES=","OMP_NUM_THREADS=2","OPENBLAS_NUM_THREADS=2"]
    return subprocess.check_output(["sbatch","--parsable","-p","compute",f"-c{cpus}","--mem=16G","-t",time_limit,
                                    "-J",name,"-o",str(LOGS/f"{name}-%j.log"),"--wrap",shlex.join(env+command)],
                                   cwd=ROOT,text=True).strip().split(";")[0]


def assess(name,step):
    from checkpoints import export
    from evaluate_stage import assess as evaluate
    run=folder(name)
    artifact=export(run,step,candidate=name)
    contract=artifact.parent/"submission_passed.json"
    if not contract.is_file():
        write_json(contract,check(artifact,artifact.parent))
    tag=f"{name}_{step:05d}"
    target=WORK/"evaluation/screen"/tag
    if not (target/"evaluation.json").is_file():
        evaluate(artifact,tag,"screen",target)
    if not (target/"diagnostic.json").is_file():
        evaluate(artifact,tag,"screen",target,proxy_diagnostics_only=True)
    if (name.startswith("S") or name.startswith("T") and step==STEPS[-1]) and not (target/"heatmaps.png").is_file():
        from structured_diagnostics import diagnose
        diagnose(artifact.parent/"training.ckpt",name,target)


def watch():
    LOGS.mkdir(parents=True,exist_ok=True)
    state=LOGS/"evaluation_jobs.json"
    with (LOGS/"evaluation-watch.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        previous=json.loads(state.read_text()) if state.is_file() else {}
        jobs={k:[v] if isinstance(v,str) else v for k,v in previous.items()}
        failures={"FAILED","CANCELLED","TIMEOUT","OUT_OF_MEMORY","NODE_FAIL","PREEMPTED","BOOT_FAIL"}
        for attempt in range(1440):
            latest=[v[-1] for v in jobs.values()]
            accounting={}
            if latest:
                info=subprocess.run(["sacct","-X","-n","-P","-j",",".join(latest),"-o","JobIDRaw,State"],
                                    capture_output=True,text=True,check=False)
                accounting={job:status.split()[0] for job,status in (s.split("|") for s in info.stdout.splitlines())}
            finished=0
            unresolved=[]
            for n in NAMES:
                for step in STEPS:
                    key=f"{n}_{step:05d}"
                    if not (folder(n)/f"step_{step:05d}/training.ckpt").exists():
                        continue
                    attempts=jobs.get(key,[])
                    status=accounting.get(attempts[-1]) if attempts else None
                    if status=="COMPLETED" or status in failures and len(attempts)>=2:
                        finished+=1
                        if status!="COMPLETED":
                            unresolved.append(key)
                        continue
                    if not attempts or status in failures:
                        try:
                            job=cpu_job(f"hyb_eval_{key}",[sys.executable,"-u",__file__,"--assess",n,str(step)])
                        except subprocess.CalledProcessError as error:
                            print(f"Could not dispatch {key}: {error}",flush=True)
                            continue
                        jobs[key]=[*attempts,job]
                        print(f"Screen {key} dispatched to CPU job {job}",flush=True)
                        write_json(state,jobs)
            if finished==len(NAMES)*len(STEPS):
                write_json(LOGS/"evaluation_status.json",{"finished":finished,"unresolved":unresolved})
                return
            time.sleep(20)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke",choices=NAMES)
    mode.add_argument("--train-node",choices=CONFIG["allocation"])
    mode.add_argument("--assess",nargs=2)
    mode.add_argument("--watch",action="store_true")
    parser.add_argument("--model-override",choices=NAMES)
    args=parser.parse_args()
    if args.smoke:
        try:
            smoke(args.smoke)
        except Exception as error:
            path=SMOKES/args.smoke
            path.mkdir(parents=True,exist_ok=True)
            write_json(path/"failed.json",{"error":str(error)})
            raise
    elif args.train_node:
        train_node(args.train_node,args.model_override)
    elif args.assess:
        assess(args.assess[0],int(args.assess[1]))
    else:
        watch()
