"""Run one resumable W1 trainer and assess its published checkpoints."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT/"corpus/experiments/w1"
RUN = ARCHIVE/"training/W1/cnn-mlp-ref_nce8x/seed0"
REPORT = ROOT/"experiments/physics_informed/results/w1/report"
SETTINGS = json.loads((Path(__file__).parent/"configs/w1.json").read_text())
STEPS = SETTINGS["training"]["milestones"]
FINAL = SETTINGS["training"]["updates"]


def checkpoint(step):
    return RUN/f"step_{step:05d}/training.ckpt"


def result(step):
    return ARCHIVE/"evaluation"/f"step_{step:05d}"


def train_command(resume=None, validation_root=None):
    train=SETTINGS["training"]
    return [
        sys.executable,"-u",str(ROOT/"experiments/ablations/train.py"),
        "--encoder","cnn","--predictor","mlp","--loss","ref_nce8x","--candidate","W1","--name","W1",
        "--steps",str(FINAL if validation_root is None else 4),
        "--milestones",*map(str, STEPS if validation_root is None else [2,4]),
        "--seeds","1","--first-seed",str(train["seed"]),
        "--batch-size",str(train["batch_size"] if validation_root is None else 4),
        "--precision",train["precision"],"--disable-tf32",
        "--workers",str(4 if validation_root is None else 0),"--val-frac","0.1",
        "--recovery-interval",str(train["recovery_checkpoint_interval"] if validation_root is None else 1),
        "--log-every",str(5 if validation_root is None else 1),
        "--results-root",str(validation_root or ARCHIVE/"training"),"--skip-eval",
        *(["--resume-checkpoint",str(resume)] if resume else []),
    ]


def environment(cpu=False):
    env=os.environ.copy()
    env.pop("LD_LIBRARY_PATH",None)
    env.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
    if cpu:
        env.update(CUDA_VISIBLE_DEVICES="",WM_ORT_THREADS="2")
    return env


def resume_point():
    available=list(RUN.glob("step_*/training.ckpt"))
    recovery=RUN/"recovery.ckpt"
    if recovery.exists():
        available.append(recovery)
    return max(available,key=lambda p:p.stat().st_mtime) if available else None


def train_command_on(node,resume):
    command=train_command(resume)
    if node=="braves":
        return command
    if node=="gpu1904":
        return ["srun","--jobid=245609","--overlap","--exact","-N1","-n1","-c6","--gres=gpu:1",*command]
    raise ValueError(f"Unknown W1 training slot {node}")


def evaluate(step):
    import torch
    from checkpoint_evaluate import Evaluation, claim, score, speed_score, CALIBRATION_RANGE
    from checkpoint_submission import verify
    from checkpoints import export
    from checkpoint_inventory import graph_signature
    from master_inventory import sha
    from shared import write_json
    import onnx

    path=checkpoint(step)
    if not path.is_file():
        raise FileNotFoundError(path)
    out=result(step)
    out.mkdir(parents=True,exist_ok=True)
    with claim(out/"evaluation.lock") as acquired:
        if not acquired or (out/"result.json").exists():
            return
        torch.set_num_threads(2)
        artifact=export(RUN,step,"W1")
        graph,enc=graph_signature(onnx.load(artifact))
        digest=sha(artifact)
        row=dict(model="W1",architecture_family="conventional_vector",architecture_id="W1",campaign="w1",
                 seed=0,updates=step,coverage="held_out_both",official_model="",checkpoint_id=graph[:20],
                 basis="milestone_onnx",native_path=str(path),native_sha256=sha(path),onnx_path=str(artifact),
                 onnx_sha256=digest,onnx_bytes=artifact.stat().st_size,encoder_signature=enc,
                 inference_signature=graph,candidate_config_path=str(RUN/"candidate-config.json"),
                 config_path=str(RUN/"config.json"))
        e=Evaluation("cpu")
        if not (out/"a.json").exists():
            e.stage_a(row,out)
        primary=json.loads((out/"a.json").read_text())
        assert primary["onnx_sha256"]==digest and primary["window_sha256"]==e.window_hash
        if not (out/"b.json").exists():
            e.stage_b(row,out)
        secondary=json.loads((out/"b.json").read_text())
        assert all(secondary[f"{split}_teacher_nmse"] is not None for split in ("screen","confirm")), secondary["teacher_status"]
        checks=verify(row|primary,output=out)
        if not checks.get("eligible"):
            raise ValueError(f"Local submission checks failed: {checks}")
        scores={}
        for key in ("encoded_temporal_variance_ratio","predicted_temporal_variance_ratio","speed_rmse","velocity_rmse",
                    "teacher_nmse","autoregressive_nmse","displacement_rmse","retrieval",
                    "encoded_effective_rank","encoded_collapse_fraction","encoded_top1_variance"):
            x=(primary|secondary)
            scores[key]=(x[f"screen_{key}"]+x[f"confirm_{key}"])/2
        low,high=CALIBRATION_RANGE
        ratio=scores["encoded_temporal_variance_ratio"]
        scores.update(estimated_official_score=score(ratio),speed_based_score=speed_score(scores["speed_rmse"]),
                      extrapolation="below range" if ratio<low else "above range" if ratio>high else "in range")
        for split in ("screen","confirm"):
            scores[f"{split}_speed_based_score"]=speed_score(secondary[f"{split}_speed_rmse"])
        write_json(out/"result.json",row|primary|secondary|scores|{"checks":checks})
        print(f"W1 step {step} evaluated and verified",flush=True)


def report():
    from w1_report import render
    render()


def supervise(node):
    from shared import write_json

    logs=ARCHIVE/"logs"
    logs.mkdir(parents=True,exist_ok=True)
    with (logs/"supervisor.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        trainer=None
        attempts=0
        evaluations={}
        failed={}
        last_report=()
        while True:
            finished=checkpoint(FINAL).exists()
            if trainer is not None and trainer.poll() is not None:
                print(f"Trainer exited {trainer.returncode}",flush=True)
                trainer=None
            if not finished and trainer is None:
                if attempts>=3:
                    raise RuntimeError("W1 trainer failed three times; inspect train.log and saved checkpoints")
                resume=resume_point()
                command=train_command_on(node,resume)
                with (logs/"train.log").open("a") as log:
                    print(f"Launch {attempts+1}, resume={resume}",file=log,flush=True)
                    trainer=subprocess.Popen(command,cwd=ROOT,env=environment(),stdout=log,stderr=subprocess.STDOUT)
                attempts+=1
                print(f"Training started on {node}, launcher PID {trainer.pid}",flush=True)
            for step,child in list(evaluations.items()):
                if child.poll() is not None:
                    evaluations.pop(step)
                    if child.returncode:
                        failed[step]=failed.get(step,0)+1
                        print(f"Evaluation {step}: exit {child.returncode}, attempt {failed[step]}",flush=True)
            done=tuple(step for step in STEPS if (result(step)/"result.json").exists())
            if done!=last_report:
                with (logs/"report.log").open("a") as log:
                    subprocess.run([sys.executable,"-u",__file__,"report"],cwd=ROOT,env=environment(True),
                                   stdout=log,stderr=subprocess.STDOUT)
                last_report=done
            if not evaluations:
                pending=[step for step in STEPS if checkpoint(step).exists() and step not in done and failed.get(step,0)<3]
                if pending:
                    step=pending[0]
                    with (logs/f"evaluation-{step:05d}.log").open("a") as log:
                        cmd=[sys.executable,"-u",__file__,"evaluate",str(step)]
                        evaluations[step]=subprocess.Popen(cmd,cwd=ROOT,env=environment(True),
                                                           stdout=log,stderr=subprocess.STDOUT)
            write_json(logs/"manifest.json",{"node":node,"trainer_pid":trainer.pid if trainer else None,
                      "checkpoints":[str(checkpoint(s)) for s in STEPS if checkpoint(s).exists()],
                      "evaluated":list(done),"evaluating":list(evaluations),"failures":failed,
                      "complete":len(done)==len(STEPS),"updated_unix":time.time()})
            if len(done)==len(STEPS) and trainer is None:
                return
            if finished and trainer is None and not evaluations and failed:
                raise RuntimeError(f"W1 training complete with individual evaluation failures: {failed}")
            time.sleep(15)


def validate_resume():
    import torch
    from shared import write_json

    smoke=ARCHIVE/"validation"
    source=smoke/"training"
    destination=smoke/"resumed"
    relative=Path("W1/cnn-mlp-ref_nce8x/seed0")
    first=source/relative/"step_00002/training.ckpt"
    command=train_command(validation_root=source)
    subprocess.run(command,cwd=ROOT,env=environment(),check=True)
    subprocess.run(train_command(resume=first,validation_root=destination),cwd=ROOT,env=environment(),check=True)
    payloads=[torch.load(p/relative/"step_00004/training.ckpt",map_location="cpu",weights_only=False)
              for p in (source,destination)]
    assert all(p["global_step"]==4 and len(p["optimizer_states"])==2 for p in payloads)
    assert payloads[0]["lr_schedulers"]==payloads[1]["lr_schedulers"]
    assert torch.equal(payloads[0]["campaign_rng"]["cuda"][0],payloads[1]["campaign_rng"]["cuda"][0])
    deltas={}
    for key,value in payloads[0]["state_dict"].items():
        matched=payloads[1]["state_dict"][key]
        torch.testing.assert_close(value,matched,rtol=1e-7,atol=1e-8)
        deltas[key]=float((value.to(float)-matched.to(float)).abs().max())
    for a,b in zip(*(p["optimizer_states"] for p in payloads)):
        assert a["param_groups"]==b["param_groups"] and a["state"].keys()==b["state"].keys()
        for key,fields in a["state"].items():
            for field,value in fields.items():
                torch.testing.assert_close(value,b["state"][key][field],rtol=1e-5,atol=1e-7)
    write_json(smoke/"resume.json",{"checkpoint":str(first),"matched_update":4,"max_model_delta":max(deltas.values()),
                                  "optimizer_scheduler_and_cuda_rng_match":True})
    print("W1 same-schedule resume matched uninterrupted weights, optimizer, scheduler and CUDA RNG.",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    p=sub.add_parser("supervise")
    p.add_argument("--node",choices=("braves","gpu1904"),required=True)
    p=sub.add_parser("evaluate")
    p.add_argument("step",type=int,choices=STEPS)
    sub.add_parser("report")
    sub.add_parser("validate-resume")
    options=parser.parse_args()
    if options.command=="supervise":
        supervise(options.node)
    elif options.command=="evaluate":
        evaluate(options.step)
    elif options.command=="validate-resume":
        validate_resume()
    else:
        report()
