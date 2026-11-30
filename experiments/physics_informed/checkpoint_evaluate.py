"""Resumable two-stage evaluation under the frozen master protocol."""
import argparse
import csv
import fcntl
import json
import os
import time
from contextlib import contextmanager

import numpy as np
import onnx
import onnxruntime as ort

from checkpoint_inventory import REPORT, WORK
from master_compute import pair_ids, spectrum, temporal_geometry
from master_extract import H, split_rows, unique_episodes
from master_inventory import WORK as MASTER_WORK, sha
from shared import CORPUS, load, windows_path, write_json
from extract import encoder_graph, infer_clips

CALIBRATION_RANGE = (.6921,.7789)
METRIC_KEYS = dict(
    encoded_temporal_variance_ratio="pooled__mean__temporal_variance_ratio__encoded",
    predicted_temporal_variance_ratio="pooled__mean__temporal_variance_ratio__predicted",
    speed_rmse="pooled__mean__speed_rmse__predicted__predicted_fit__mlp",
    velocity_rmse="pooled__mean__velocity_rmse__predicted__predicted_fit__mlp",
    teacher_nmse="pooled__mean__teacher_forced_target_variance_nmse",
    autoregressive_nmse="pooled__mean__target_variance_nmse",
    displacement_rmse="pooled__mean__displacement_rmse__predicted__encoded_fit__mlp",
    retrieval="pooled__mean__cross_episode_top1",
    h25_encoded_velocity_distance="pooled__h25__latent_velocity_distance_spearman__encoded",
    h25_predicted_velocity_distance="pooled__h25__latent_velocity_distance_spearman__predicted",
)


def score(ratio):
    return 3.546888078 - 3.487421932 * ratio


def speed_score(speed):
    return 3.439150037 - 4.081487678 * speed


def atomic_npz(path, **arrays):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(f"{path.name}.{os.getpid()}.partial")
    with temp.open("wb") as f:
        np.savez(f,**arrays)
    temp.replace(path)


@contextmanager
def claim(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("a") as f:
        try:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield True


class Evaluation:
    def __init__(self, device):
        self.device=device
        self.source=windows_path()
        self.window_hash=sha(self.source)
        with np.load(self.source) as z:
            self.tags,self.state,self.actions=[z[k] for k in ("tags","state","actions")]
        self.t=self.tags[:,-1]
        self.splits=split_rows(self.tags)
        self.held=np.concatenate(list(self.splits.values()))
        self.dev=np.r_[unique_episodes(self.tags,0),unique_episodes(self.tags,1)]
        assert [len(ids) for ids in self.splits.values()]==[668,664]
        assert len(self.dev)==2999 and not np.intersect1d(self.tags[self.dev,0],self.tags[self.held,0]).size
        self.opts=ort.SessionOptions()
        self.opts.intra_op_num_threads=int(os.environ.get("WM_ORT_THREADS","2"))
        self.opts.inter_op_num_threads=1
        self.opts.log_severity_level=3
        self.providers=["CPUExecutionProvider"]
        if device=="cuda":
            ort.preload_dlls()
            self.providers.insert(0,("CUDAExecutionProvider",{"use_tf32":0,"cudnn_conv_algo_search":"HEURISTIC"}))
        self.frames=load(CORPUS).frames

    def session(self,path):
        s=ort.InferenceSession(path,self.opts,providers=self.providers)
        if self.device=="cuda" and s.get_providers()[0]!="CUDAExecutionProvider":
            raise RuntimeError("CUDA provider unavailable")
        return s

    def cached_master(self,row):
        if not row["official_model"]:
            return None
        work=MASTER_WORK/"raw"/row["official_model"]
        meta=json.loads((work/"extraction.json").read_text())
        assert meta["onnx_sha256"]==row["onnx_sha256"] and meta["window_sha256"]==self.window_hash
        return work

    def master_metrics(self,master,primary):
        import pandas as pd
        from master_report import column
        from shared import SCENES
        table=pd.read_csv(master/"metrics.csv",keep_default_na=False)
        available={column(r):r.value for r in table.itertuples()}
        stats={}
        horizon_metrics={"speed_rmse","velocity_rmse","teacher_nmse","autoregressive_nmse","displacement_rmse","retrieval"}
        for split in self.splits:
            for env in ("pooled",*SCENES):
                prefix=split if env=="pooled" else f"{split}_{env}"
                for alias,key in METRIC_KEYS.items():
                    part=key.replace("pooled__",f"{env}__",1)
                    horizons=("mean",*[f"h{h:02}" for h in H]) if alias in horizon_metrics else ("mean",)
                    for h in horizons:
                        lookup=part.replace("__mean__",f"__{h}__")
                        value=available.get(f"{split}__{lookup}","")
                        stats[f"{prefix}_{alias}"+(f"_{h}" if h!="mean" else "")]=None if value=="" else float(value)
            np.testing.assert_allclose(stats[f"{split}_encoded_temporal_variance_ratio"],
                                       primary[f"{split}_encoded_temporal_variance_ratio"],atol=1e-7,rtol=1e-7)
        stats["source_b"]="master cache matched by ONNX and window SHA-256"
        stats["teacher_status"]=str(json.loads((master/"checks.json").read_text())["teacher_forcing"])
        return stats

    def stage_a(self,row,out):
        start=time.monotonic()
        if not row["onnx_path"]:
            from checkpoint_recovery import materialize
            row=row|materialize(row)
        from pathlib import Path
        assert sha(Path(row["onnx_path"]))==row["onnx_sha256"]
        key=row["encoder_signature"] or row["onnx_sha256"]
        shared=WORK/"encoders"/self.window_hash[:16]/f"{key}.npz"
        if not shared.exists():
            master=self.cached_master(row)
            if master:
                with np.load(master/"latents.npz") as raw:
                    assert np.array_equal(raw["held_rows"],self.held)
                    current,target=raw["encoded_current"],raw["encoded_targets"]
            else:
                model=onnx.load(row["onnx_path"])
                try:
                    session=self.session(encoder_graph(model,False))
                except (AssertionError,KeyError,ort.capi.onnxruntime_pybind11_state.InvalidGraph,
                        ort.capi.onnxruntime_pybind11_state.Fail):
                    session=None
                times,inverse=np.unique(np.r_[self.t,(self.t[self.held,None]+H).ravel()],return_inverse=True)
                if session:
                    encoded=infer_clips(session,self.frames,times)[0][:,0]
                else:
                    full=self.session(row["onnx_path"])
                    zeros=np.zeros((len(times),5,10),np.float32)
                    encoded=infer_clips(full,self.frames,times,zeros)[0][:,0]
                encoded=encoded[inverse]
                current=encoded[:len(self.t)]
                target=encoded[len(self.t):].reshape(len(self.held),5,-1)
            if not np.isfinite(target).all() or not np.isfinite(current).all():
                raise ValueError("Nonfinite exported embeddings")
            atomic_npz(shared,current=current,target=target,held=self.held,window_sha256=self.window_hash)
        with np.load(shared) as archive:
            assert archive["window_sha256"].item()==self.window_hash and np.array_equal(archive["held"],self.held)
            target=archive["target"]
        results=dict(onnx_path=row["onnx_path"],onnx_sha256=row["onnx_sha256"],basis=row["basis"],
                     encoder_signature=key,export_signature=row.get("export_signature",row["inference_signature"]),
                     latent_dim=target.shape[-1],onnx_bytes=int(row["onnx_bytes"]),encoder_cache=str(shared),window_sha256=self.window_hash)
        for split,ids in self.splits.items():
            values=target[np.isin(self.held,ids)]
            temporal,ratio,rank=temporal_geometry(values)
            cov,eigen,erank,_=spectrum(values.reshape(-1,values.shape[-1]))
            stats=dict(encoded_temporal_variance_ratio=ratio,encoded_temporal_rank=rank,
                       encoded_feature_variance=np.diag(cov).mean(),encoded_effective_rank=erank,
                       encoded_collapse_fraction=(np.sqrt(np.diag(cov).clip(0))<.01).mean(),
                       encoded_top1_variance=eigen[0],encoded_temporal_feature_variance=temporal,
                       estimated_official_score=score(ratio))
            for name,value in stats.items():
                results[f"{split}_{name}"]=float(value) if np.isfinite(value) else None
        results["seconds_a"]=time.monotonic()-start
        write_json(out/"a.json",results)

    def stage_b(self,row,out):
        from checkpoint_metrics import compute
        from pathlib import Path
        start=time.monotonic()
        a=json.loads((out/"a.json").read_text())
        assert a["window_sha256"]==self.window_hash
        master=self.cached_master(row)
        if master:
            stats=self.master_metrics(master,a)
        else:
            assert sha(Path(a["onnx_path"]))==a["onnx_sha256"]
            with np.load(a["encoder_cache"]) as f:
                current,truth=f["current"],f["target"]
            pred_cache=out/"forecasts.npz"
            if not pred_cache.exists():
                s=self.session(a["onnx_path"])
                rows=np.r_[self.dev,self.held]
                forecast=infer_clips(s,self.frames,self.t[rows],self.actions[rows])[0]
                np.testing.assert_allclose(forecast[:,0],current[rows],rtol=.004,atol=.001)
                atomic_npz(pred_cache,dev=forecast[:len(self.dev),1:],held=forecast[len(self.dev):,1:],
                           onnx_sha256=a["onnx_sha256"],window_sha256=self.window_hash)
            with np.load(pred_cache) as f:
                assert f["onnx_sha256"].item()==a["onnx_sha256"] and f["window_sha256"].item()==self.window_hash
                dev,pred=f["dev"],f["held"]
            stats=compute(self,row|a,current,truth,dev,pred,out)
            stats["source_b"]="matched inference export and fixed master window/probe definitions"
        stats["seconds_b"]=time.monotonic()-start
        write_json(out/"b.json",stats)

    def stage_teacher(self,row,out):
        from checkpoint_metrics import refresh_teacher
        refresh_teacher(self,row,out)

    def stage_master(self,row,out):
        a=json.loads((out/"a.json").read_text())
        b=json.loads((out/"b.json").read_text())
        write_json(out/"b.json",b|self.master_metrics(self.cached_master(row),a))


def run(stage, device, checkpoint=None):
    with (REPORT/"checkpoint_inventory_initial.csv").open() as f:
        rows=list(csv.DictReader(f))
    if checkpoint:
        rows=[r for r in rows if checkpoint in {r["checkpoint_id"],r["model"],r["official_model"]}]
        if not rows: raise ValueError(f"Unknown checkpoint {checkpoint}")
    def priority(row):
        out=WORK/"raw"/row["checkpoint_id"]
        if stage=="b":
            if not (out/"a.json").exists(): return 1e5
            a=json.loads((out/"a.json").read_text())
            ratios=[a.get(f"{split}_encoded_temporal_variance_ratio") for split in ("screen","confirm")]
            average=np.mean(ratios) if all(x is not None for x in ratios) else 10
            # Inspect competitive, in-range held-out models first. All remaining rows follow.
            return float(average)+10*(row["coverage"]!="held_out_both")+5*(not CALIBRATION_RANGE[0]<=average<=CALIBRATION_RANGE[1])
        return (row["official_model"]=="",row["onnx_path"]=="",row["coverage"]!="held_out_both")
    rows.sort(key=priority)
    evaluator=Evaluation(device)
    sample=f"{stage}-{device}-{os.uname().nodename}-{os.getpid()}"
    print(sample,flush=True)
    for row in rows:
        out=WORK/"raw"/row["checkpoint_id"]
        lock_stage="b" if stage in ("teacher","master") else stage
        with claim(out/f"{lock_stage}.lock") as acquired:
            if not acquired or (out/f"{stage}.json").exists() or (out/f"{stage}_failure.json").exists():
                continue
            if stage=="b" and not (out/"a.json").exists():
                continue
            if stage=="teacher" and (not (out/"b.json").exists() or row["official_model"]):
                continue
            if stage=="master" and (not row["official_model"] or not (out/"b.json").exists()):
                continue
            try:
                getattr(evaluator,f"stage_{stage}")(row,out)
                print(row["model"],row["updates"],row["checkpoint_id"],"done",flush=True)
            except Exception as exc:
                import traceback
                traceback.print_exc()
                write_json(out/f"{stage}_failure.json",dict(error=f"{type(exc).__name__}: {exc}",worker=sample))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("a","b","teacher","master"))
    parser.add_argument("--device",default="cpu",choices=("cpu","cuda"))
    parser.add_argument("--checkpoint")
    args=parser.parse_args()
    run(args.stage,args.device,args.checkpoint)
