"""Supporting metrics on the same windows and with the same readouts as the master dataset."""
import numpy as np
import torch

from checkpoint_evaluate import atomic_npz
from master_compute import pair_ids, physical_probes, temporal_geometry
from master_teacher import teacher, legacy_onnx_teacher
from proxy_diagnostics import retrieval
from proxy_eval import normalize


def teacher_forecast(evaluator, row, current, truth, forecast):
    from pathlib import Path
    saved = dict(held_rows=evaluator.held, encoded_current=current, encoded_targets=truth)
    batches={}
    for split,ids in evaluator.splits.items():
        mask=np.isin(evaluator.held,ids)
        saved[f"{split}_forecast"]=forecast[mask]
        batches[split]=(ids,truth[mask],forecast[mask])
    native=dict(row,training_checkpoint=row["native_path"],training_checkpoint_sha256=row["native_sha256"],
                spatial=str(row["architecture_family"]=="persistent_spatial_cnn"),
                structured=str(row["architecture_family"]=="structured_vector"),
                optimizer_updates=row["updates"],exported_latent_dimension=row["latent_dim"])
    error="No architecture-specific teacher-forced replay matching the exported recurrence"
    if row["architecture_family"]!="persistent_spatial_cnn" and row["architecture_id"] not in {"X6","Y8","W1"}:
        try:
            result=legacy_onnx_teacher(native,saved)
            return result,"Matched exact ONNX transition slices to the autoregressive forecast and first transition"
        except (AssertionError,RuntimeError,ValueError,AttributeError,KeyError,TypeError,StopIteration) as exc:
            error=f"{error}: {type(exc).__name__}: {str(exc)[:240]}"
    if row["native_path"] and row["campaign"]!="historical_training_cache":
        try:
            values={}
            module=None
            if row["native_path"].endswith(".pt"):
                from checkpoint_recovery import load_model
                module=load_model(row)
            for split,(indices,goal,pred) in batches.items():
                forced,reason=teacher(native,evaluator.frames,evaluator.t[indices],evaluator.actions[indices],
                                      current[indices],goal,pred,module=module)
                if forced is None:
                    raise ValueError(reason)
                values[split]=forced
            return values,"Matched native teacher forcing against export and first transition"
        except (AssertionError,RuntimeError,ValueError,AttributeError,KeyError,TypeError) as exc:
            error=f"{error}: {type(exc).__name__}: {str(exc)[:240]}"
    return {},error


def refresh_teacher(e, row, out):
    import json
    from shared import SCENES, write_json
    primary=json.loads((out/"a.json").read_text())
    metrics=json.loads((out/"b.json").read_text())
    if row["official_model"] or metrics.get("teacher_rechecked")==2:
        return
    if all(metrics.get(f"{split}_teacher_nmse") is not None for split in e.splits):
        return
    with np.load(primary["encoder_cache"]) as f:
        current,truth=f["current"],f["target"]
    with np.load(out/"forecasts.npz") as f:
        p=f["held"]
    values,reason=teacher_forecast(e,row|primary,current,truth,p)
    for split,prediction in values.items():
        t=truth[np.isin(e.held,e.splits[split])]
        scene=e.tags[e.splits[split],2]
        for env in ("pooled",*SCENES):
            use=np.ones(len(t),dtype=bool) if env=="pooled" else scene==SCENES.index(env)
            goal=t[use]
            mse=np.square(prediction[use]-goal).mean((0,2))
            var=np.square(goal-goal.mean(0)).mean((0,2))
            result=mse/np.maximum(var,1e-12)
            prefix=split if env=="pooled" else f"{split}_{env}"
            metrics[f"{prefix}_teacher_nmse"]=float(result.mean())
            metrics.update({f"{prefix}_teacher_nmse_h{h*5:02}":float(x) for h,x in enumerate(result,1)})
    if values:
        atomic_npz(out/"teacher_forecasts.npz",**values)
    metrics.update(teacher_status=reason,teacher_rechecked=2)
    write_json(out/"b.json",metrics)


def compute(e, row, current, truth, dev, pred, out):
    from scipy.stats import spearmanr
    from shared import SCENES
    torch.set_num_threads(1)
    fits=physical_probes(current,dev,e.dev,e.tags,e.state)
    forced,status=teacher_forecast(e,row,current,truth,pred)
    metrics={"teacher_status":status}
    saved={}
    for split,ids in e.splits.items():
        indices=np.isin(e.held,ids)
        p,t=pred[indices],truth[indices]
        scene=e.tags[ids,2]
        episodes=e.tags[ids,0]
        positions=e.state[ids,1:,0]
        velocities=e.state[ids,1:,3]
        displacement=positions-e.state[ids,0:1,0]
        pos_est=np.empty_like(positions)
        vel_est=np.empty_like(velocities)
        for g,(encoded_fit,predicted_fit) in fits.items():
            mask=scene==g
            data=p[mask].reshape(-1,p.shape[-1])
            q=encoded_fit.predict(data)["mlp"].reshape(-1,5,4)
            start=encoded_fit.predict(current[ids[mask]])["mlp"]
            v=predicted_fit.predict(data)["mlp"].reshape(-1,5,4)
            pos_est[mask]=q[:,:,:2]-start[:,None,:2]
            vel_est[mask]=v[:,:,2:]
        saved[f"{split}_predicted_fit_velocity_mlp"]=vel_est
        saved[f"{split}_encoded_fit_displacement_mlp"]=pos_est
        if split in forced:
            saved[f"{split}_teacher_forecast"]=forced[split]
        u,v=normalize(p),normalize(t)
        allowed=episodes[:,None]!=episodes[None,:]
        hit=np.stack([retrieval(u[:,k]@v[:,k].T,allowed)[0]==1 for k in range(5)],1)
        saved[f"{split}_retrieval_hits"]=hit
        for env in ("pooled",*SCENES):
            take=np.ones(len(ids),dtype=bool) if env=="pooled" else scene==SCENES.index(env)
            prefix=split if env=="pooled" else f"{split}_{env}"
            var=np.square(t[take]-t[take].mean(0)).mean((0,2))
            nrmse=np.square(p[take]-t[take]).mean((0,2))/np.maximum(var,1e-12)
            speed=np.linalg.norm(velocities[take],axis=-1)
            speed_hat=np.linalg.norm(vel_est[take],axis=-1)
            values=dict(speed_rmse=np.sqrt(np.square(speed-speed_hat).mean(0)),
                        velocity_rmse=np.sqrt(np.square(velocities[take]-vel_est[take]).sum(-1).mean(0)),
                        displacement_rmse=np.sqrt(np.square(displacement[take]-pos_est[take]).sum(-1).mean(0)),
                        autoregressive_nmse=nrmse,retrieval=hit[take].mean(0))
            if split in forced:
                values["teacher_nmse"]=np.square(forced[split][take]-t[take]).mean((0,2))/np.maximum(var,1e-12)
            else:
                metrics[f"{prefix}_teacher_nmse"]=None
            for key,value in values.items():
                metrics[f"{prefix}_{key}"]=float(value.mean())
                for h,scalar in enumerate(value,1):
                    metrics[f"{prefix}_{key}_h{5*h:02}"]=float(scalar)
            metrics[f"{prefix}_predicted_temporal_variance_ratio"]=float(temporal_geometry(p[take])[1])
            i,j=pair_ids(episodes[take]).T
            dy=np.linalg.norm(velocities[take][:,-1][i]-velocities[take][:,-1][j],axis=1)
            for label,z in (("predicted",u),("encoded",v)):
                unit=z[take][:,-1]
                dx=np.linalg.norm(unit[i]-unit[j],axis=1)
                rho=spearmanr(dx,dy).statistic if np.ptp(dx)>0 and np.ptp(dy)>0 else np.nan
                metrics[f"{prefix}_h25_{label}_velocity_distance"]=float(rho) if np.isfinite(rho) else None
    atomic_npz(out/"readouts.npz",**saved)
    return metrics
