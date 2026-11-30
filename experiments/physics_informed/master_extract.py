"""Cache matched ONNX predictions, targets and action controls without updating weights."""
import argparse
import csv
import os
import time

import numpy as np
import onnx
import onnxruntime as ort

from master_inventory import WORK, REPORT, sha
from shared import CORPUS, ROOT, SCENES, write_json, create_split, load, windows_path
from evaluate_stage import action_negatives, motion_labels
from action_diagnostic import reorder_controls
from extract import encoder_graph, infer_clips
from evaluate import to_input

H = np.arange(5,26,5)
TOPOLOGY = ROOT/"experiments/physics_informed/configs/episode_split.json"


def manifest():
    with (REPORT/"checkpoint_manifest.csv").open() as f:
        return list(csv.DictReader(f))


def split_rows(tags):
    config=create_split()["episodes_by_scene"]
    return {split:np.flatnonzero(np.isin(tags[:,0],[e for scene in SCENES for e in config[scene][split]]))
            for split in ("screen","confirm")}


def unique_episodes(tags, partition):
    rows=np.flatnonzero(tags[:,3]==partition)
    return rows[np.unique(tags[rows,0],return_index=True)[1]]


def prepare_targets():
    """Only image-derived auxiliary targets. Episode medians are diagnostic labels."""
    out=WORK/"targets.npz"
    if out.exists():
        return
    with np.load(windows_path()) as f:
        tags=f["tags"]
    corpus=load(CORPUS)
    backgrounds=[]
    for e in range(len(corpus)):
        x=corpus.episode(e)[0]
        median=np.median(x[::4],axis=0).astype(np.float32)/255
        backgrounds.append(median.reshape(8,8,8,8,3).mean((1,3)).reshape(-1))
    rows=np.concatenate([unique_episodes(tags,0),unique_episodes(tags,1),*split_rows(tags).values()])
    motion=motion_labels(corpus.frames,tags[rows,-1])
    partial=out.with_suffix(".partial")
    with partial.open("wb") as f:
        np.savez_compressed(f,background=np.stack(backgrounds),motion=motion,motion_rows=rows,
                            windows_sha256=sha(windows_path()))
    partial.replace(out)


def extract(record):
    name=record["model"]
    out=WORK/"raw"/name
    out.mkdir(parents=True,exist_ok=True)
    asset=ROOT/record["onnx_path"]
    digest=sha(asset)
    window_hash=sha(windows_path())
    assert digest==record["onnx_sha256"] and window_hash==record["window_file_sha256"],name
    if (out/"extraction.json").exists() and (out/"latents.npz").exists():
        import json
        m=json.loads((out/"extraction.json").read_text())
        assert m["onnx_sha256"]==digest and m["window_sha256"]==window_hash
        return
    with np.load(windows_path()) as f:
        tags,actions=f["tags"],f["actions"]
    selected=split_rows(tags)
    dev=np.r_[unique_episodes(tags,0),unique_episodes(tags,1)]
    held=np.concatenate(list(selected.values()))
    assert len(dev)==2999 and not np.intersect1d(tags[dev,0],tags[held,0]).size
    corpus=load(CORPUS)
    frames=corpus.frames
    t=tags[:,-1]
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=min(4,len(os.sched_getaffinity(0)))
    opts.inter_op_num_threads=1
    provider=["CPUExecutionProvider"]
    full=ort.InferenceSession(str(asset),opts,providers=provider)
    try:
        encoder=ort.InferenceSession(encoder_graph(onnx.load(asset),False),opts,providers=provider)
    except (AssertionError,ort.capi.onnxruntime_pybind11_state.Fail,ort.capi.onnxruntime_pybind11_state.InvalidGraph):
        encoder=None
    start=time.monotonic()
    future=t[held,None]+H
    times,inverse=np.unique(np.r_[t,future.ravel()],return_inverse=True)
    zeros=np.zeros((len(times),5,10),np.float32) if encoder is None else None
    enc=infer_clips(encoder or full,frames,times,zeros)[0][:,0][inverse]
    dim=int(record["exported_latent_dimension"])
    arrays={"encoded_current":enc[:len(t)],"held_rows":held,"development_rollout_rows":dev,
            "development_rollout":infer_clips(full,frames,t[dev],actions[dev])[0][:,1:],
            "encoded_targets":enc[len(t):].reshape(len(held),5,dim)}
    for split,rows in selected.items():
        controls=actions[rows]
        swaps=action_negatives(tags[rows,2],tags[rows,0])
        result=infer_clips(full,frames,t[rows],controls)[0]
        np.testing.assert_allclose(result[:,0],enc[rows],rtol=2e-4,atol=2e-4)
        arrays[f"{split}_rows"]=rows
        arrays[f"{split}_forecast"]=result[:,1:]
        arrays[f"{split}_distractor_indices"]=swaps
        # Keep all control predictions for action rank and later offset analyses.
        arrays[f"{split}_shuffled"]=np.stack([infer_clips(full,frames,t[rows],controls[i])[0][:,1:] for i in swaps])
        arrays[f"{split}_reordered"]=infer_clips(full,frames,t[rows],reorder_controls(controls))[0][:,1:]
    assert all(np.isfinite(value).all() for value in arrays.values())
    probe=selected["screen"][:64]
    feed={"frames":to_input(frames[t[probe,None]+[-10,-5,0]]),"actions":actions[probe]}
    perf=[]
    for i in range(10):
        then=time.perf_counter()
        full.run(None,feed)
        if i>=2: perf.append(time.perf_counter()-then)
    partial=out/"latents.partial"
    with partial.open("wb") as f: np.savez_compressed(f,**arrays)
    partial.replace(out/"latents.npz")
    write_json(out/"extraction.json",dict(model=name,onnx_sha256=digest,window_sha256=window_hash,
        topology_sha256=sha(TOPOLOGY),threads=opts.intra_op_num_threads,provider="CPUExecutionProvider",
        cpu_batch64_latency_ms=float(1000*np.median(perf)),cpu_latency_samples_seconds=perf,
        cpu_hostname=os.uname().nodename,minutes=(time.monotonic()-start)/60,
        screen_windows=len(selected["screen"]),confirm_windows=len(selected["confirm"]),
        development_fit_rollout_windows=len(unique_episodes(tags,0)),
        development_validation_rollout_windows=len(unique_episodes(tags,1))))
    print(name,"extraction complete",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("index",nargs="?",type=int)
    p.add_argument("--targets",action="store_true")
    args=p.parse_args()
    if args.targets: prepare_targets()
    else: extract(manifest()[args.index])
