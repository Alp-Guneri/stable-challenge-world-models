"""Train controlled ablations against the Stage 1 corpus and deterministic window stream."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
import socket
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from shared import CORPUS,HOLDOUT_START,STAGE,load,write_json
from frozen_data import SOURCE,open_cache
from variants import encoder_model,predictor,reference
from warm_variants import IDS as WARM_IDS, create_model, scene_from_frame
from stable_pretraining.losses.utils import VCRegLoss

RUNS=STAGE.parent/"campaign-stages23"
WARM_RUNS=STAGE.parent/"campaign-stages45"
BATCH=128
SCHEDULE={"P":8192,"E":32768,"A":32768,"D":32768}
STRIDES=np.arange(-10,26,5)


def nce(prediction,target):
    prediction,target=[F.normalize(x,dim=-1).transpose(0,1) for x in (prediction,target)]
    logits=(prediction@target.transpose(1,2))/0.1
    diagonal=torch.arange(BATCH,device=logits.device).repeat(len(logits))
    return F.cross_entropy(logits.flatten(0,1),diagonal)


def train(args):
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    device=torch.device("cuda")
    family=args.variant[0]
    warm=args.variant in WARM_IDS
    run=(WARM_RUNS if warm else RUNS)/"training"/args.variant/f"seed{args.seed}"
    milestone=run/f"step_{args.steps:05d}"
    if (milestone/"training.json").is_file():
        print(f"{args.variant} already completed at {args.steps} updates",flush=True)
        return
    run.mkdir(parents=True,exist_ok=True)
    c=load(CORPUS)
    windows=reference.Windows(c,np.arange(HOLDOUT_START))
    generator=torch.Generator().manual_seed(args.seed)
    sample=torch.multinomial(torch.as_tensor(windows.weights),SCHEDULE[family]*BATCH,replacement=True,
                             generator=generator).reshape(-1,BATCH).numpy()
    cache_hash=None
    initial_hash=None
    initial_step=0
    head=None
    velocity=None
    velocity_stats=None
    if family=="P":
        cache=open_cache()
        cache_hash=json.loads((SOURCE/"verified.json").read_text())["sha256"]
        legal=np.flatnonzero(cache["steps_remaining"]>=25)
        np.testing.assert_array_equal(cache["absolute_index"][legal],windows.index.sum(axis=1))
        latent=torch.from_numpy(cache["latent"]).to(device)
        controls=torch.from_numpy(cache["action"]).to(device)
        sample=torch.from_numpy(legal[sample]).to(device)
        del cache
        model=predictor(args.variant).to(device)
        modules=[model]
    else:
        if warm:
            initial=torch.load(args.initial,map_location="cpu",weights_only=False)
            initial_hash=hashlib.sha256(args.initial.read_bytes()).hexdigest()
            initial_step=initial["global_step"]
            state={k.removeprefix("backbone."):v for k,v in initial["state_dict"].items() if k.startswith("backbone.")}
            model=create_model(args.variant,state).to(device)
            if args.variant.startswith("D"):
                base=create_model("A0",state).to(device).eval()
                generator_check=torch.Generator().manual_seed(87)
                test_actions=torch.rand(4,5,10,generator=generator_check).to(device)
                test_frames=torch.zeros(4,3,3,64,64,device=device)
                test_frames[2:,:,1]=1
                with torch.no_grad():
                    torch.testing.assert_close(base(test_frames,test_actions),model(test_frames,test_actions),
                                               atol=2e-5,rtol=1e-5)
                print("Warm-start rollout parity passed for both environments",flush=True)
                del base
            del initial,state
        else:
            model=encoder_model(args.variant,args.microbatch).to(device)
        modules=[model.encoder,model.predictor]
        if warm and args.variant in ("A1","A2","A3"):
            head=torch.nn.Sequential(torch.nn.Linear(256,128),torch.nn.GELU(),
                                     torch.nn.Linear(128,2)).to(device)
            modules.append(head)
            kind="one" if args.variant=="A2" else "mean"
            with np.load(WARM_RUNS/"velocity-targets.npz") as labels:
                velocity=torch.from_numpy(labels[kind]).to(device)
                velocity_stats=labels[f"{kind}_stats"].tolist()
        offsets=windows.index.sum(axis=1)[sample]
        regularize=VCRegLoss(std_coeff=25,cov_coeff=1).to(device)
    optimizer=torch.optim.AdamW([{"params":m.parameters()} for m in modules],lr=1e-3,weight_decay=1e-4,
                                fused=False)
    if warm:
        import math
        schedule=torch.optim.lr_scheduler.LambdaLR(
            optimizer,lambda additional: (1+math.cos(math.pi*(initial_step+additional)/SCHEDULE[family]))/2)
    else:
        schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=SCHEDULE[family])
    start_step=0
    if args.resume:
        saved=torch.load(args.resume,map_location="cpu",weights_only=False)
        assert saved["variant"]==args.variant and saved["seed"]==args.seed and saved["schedule_steps"]==SCHEDULE[family]
        assert saved["cache_sha256"]==cache_hash
        assert not warm or saved["initial_sha256"]==initial_hash
        model.load_state_dict(saved["model"])
        if head is not None:
            head.load_state_dict(saved["velocity_head"])
        optimizer.load_state_dict(saved["optimizer"])
        schedule.load_state_dict(saved["scheduler"])
        start_step=saved["step"]
        torch.set_rng_state(saved["cpu_rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"])
    assert start_step<args.steps<=SCHEDULE[family]
    metadata={"variant":args.variant,"seed":args.seed,"steps":args.steps,"start_step":start_step,
              "schedule_steps":SCHEDULE[family],"batch_size":BATCH,"learning_rate":1e-3,"weight_decay":1e-4,
              "precision":"fp32 (TF32 disabled)","fit_episodes":[0,HOLDOUT_START-1],"host":socket.gethostname(),
              "gpu":torch.cuda.get_device_name(),"gpu_total_mib":torch.cuda.get_device_properties(0).total_memory/2**20,
              "visible_devices":os.environ.get("CUDA_VISIBLE_DEVICES"),"microbatch_encoder":args.microbatch,
              "parameters":sum(p.numel() for p in model.parameters()),"cache_sha256":cache_hash,
              "target_steps":list(range(1,26)) if args.variant=="P3" else [5,10,15,20,25]}
    if warm:
        metadata.update(initial_checkpoint=str(args.initial),initial_sha256=initial_hash,initial_step=initial_step,
                        optimizer_initialized="fresh AdamW for all parameters; restore state for extensions",
                        velocity_stats=velocity_stats,velocity_head_parameters=sum(p.numel() for p in head.parameters()) if head else 0,
                        velocity_weight=0.25 if head else 0)
    config_path=run/f"config_{args.steps:05d}.json"
    config_attempt=run/f".{config_path.name}.{os.getpid()}"
    write_json(config_attempt,metadata)
    print(metadata,flush=True)
    action_grid=torch.arange(25,device=device)
    dense=torch.arange(1,26,device=device)
    target_steps=dense if args.variant=="P3" else dense[4::5]
    torch.cuda.reset_peak_memory_stats()
    wall_start=time.monotonic()
    metrics=run/f"metrics_{args.steps:05d}.csv"
    metrics_attempt=run/f".{metrics.name}.{os.getpid()}"
    with metrics_attempt.open("w",newline="") as log:
        writer=csv.writer(log)
        writer.writerow(["step","loss","mse","infonce","vcreg","vcreg_t","learning_rate","elapsed_seconds",
                         "steps_per_second","peak_allocated_mib","peak_reserved_mib","velocity_mse","velocity_weighted"])
        for update in range(start_step,args.steps):
            if family=="P":
                rows=sample[update]
                z0=latent[rows]
                actions=controls[rows[:,None]+action_grid].reshape(BATCH,5,10)
                target=latent[rows[:,None]+target_steps]
                pred=model(z0,actions)
                collapse=temporal=pred.new_zeros(())
            else:
                rows=offsets[update]
                frames=torch.from_numpy(np.asarray(c.frames[rows[:,None]+STRIDES])).to(device)
                frames=reference.to_model_frames(frames)
                actions=torch.from_numpy(np.asarray(c.actions[rows[:,None]+np.arange(25)]).reshape(BATCH,5,10)).to(device)
                embedding=model.encoder.embed(frames)
                target=embedding[:,1:]
                if warm and family=="D":
                    pred=model.rollout(embedding[:,:1],actions,scene_from_frame(frames[:,2]))
                else:
                    pred=model.rollout(embedding[:,:1],actions)
                collapse=regularize(embedding.flatten(0,1))
                temporal=regularize((embedding-embedding.mean(1,keepdim=True)).flatten(0,1))
            mse=F.mse_loss(pred,target)
            contrast=nce(pred,target)
            loss=25*mse+contrast+collapse+temporal
            velocity_loss=loss.new_zeros(())
            if head is not None:
                targets=velocity[rows[:,None]+np.arange(0,26,5)]
                velocity_loss=F.mse_loss(head(embedding),targets)
                if args.variant!="A3":
                    velocity_loss=(velocity_loss+F.mse_loss(head(pred),targets[:,1:]))/2
            loss=loss+.25*velocity_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            schedule.step()
            step=update+1
            if step%25==0 or step==start_step+1 or step==args.steps:
                values=[float(v.detach()) for v in (loss,mse,contrast,collapse,temporal)]
                if not np.isfinite(values).all():
                    raise RuntimeError(f"Nonfinite objective at step {step}")
                elapsed=time.monotonic()-wall_start
                writer.writerow([step,*values,schedule.get_last_lr()[0],elapsed,(step-start_step)/elapsed,
                                 torch.cuda.max_memory_allocated()/2**20,torch.cuda.max_memory_reserved()/2**20,
                                 velocity_loss.item(),.25*velocity_loss.item()])
                log.flush()
                if step%250==0 or step==start_step+1 or step==args.steps:
                    print(f"{args.variant} step {step}/{args.steps} loss {values[0]:.4f}, {(step-start_step)/elapsed:.2f} steps/s, "
                          f"peak {torch.cuda.max_memory_allocated()/2**20:.0f} MiB",flush=True)
    milestone.mkdir(exist_ok=True)
    temp=milestone/"training.partial"
    torch.save({"model":model.state_dict(),"velocity_head":head.state_dict() if head else None,
                "optimizer":optimizer.state_dict(),"scheduler":schedule.state_dict(),
                "cpu_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state(),"step":args.steps,**metadata},temp)
    temp.replace(milestone/"training.pt")
    config_attempt.replace(config_path)
    metrics_attempt.replace(metrics)
    write_json(milestone/"training.json",{**metadata,"seconds":elapsed,"steps_per_second":(args.steps-start_step)/elapsed,
               "peak_allocated_mib":torch.cuda.max_memory_allocated()/2**20,
               "peak_reserved_mib":torch.cuda.max_memory_reserved()/2**20})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant",choices=[f"P{i}" for i in range(6)]+[f"E{i}" for i in range(1,5)]+list(WARM_IDS))
    parser.add_argument("--steps",type=int,default=4096)
    parser.add_argument("--seed",type=int,default=0)
    parser.add_argument("--microbatch",type=int,default=0)
    parser.add_argument("--resume",type=Path)
    parser.add_argument("--initial",type=Path,help="verified reference training checkpoint for Stage 4/5")
    args=parser.parse_args()
    if (args.variant in WARM_IDS) != bool(args.initial):
        parser.error("--initial is required only for Stage 4/5 variants")
    root = WARM_RUNS if args.variant in WARM_IDS else RUNS
    lock_directory = root/"training"/args.variant/f"seed{args.seed}"
    lock_directory.mkdir(parents=True,exist_ok=True)
    with (lock_directory/f".step_{args.steps:05d}.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        lock.seek(0)
        if lock.read().strip() != "complete":
            train(args)
            lock.write("complete\n")
            lock.flush()
            os.fsync(lock.fileno())
