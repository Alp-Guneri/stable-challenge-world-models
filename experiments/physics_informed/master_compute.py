"""Calculate fixed-protocol, score-blind metrics from reusable ONNX outputs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge

from evaluate_stage import action_negatives, fit_motion
from master_extract import H, manifest, split_rows, unique_episodes
from master_inventory import ROOT, WORK, sha
from master_teacher import teacher
from probe import Readouts
from proxy_diagnostics import retrieval
from proxy_eval import normalize
from shared import CORPUS, SCENES, SEED, load, windows_path, write_json
from action_diagnostic import action_rank

DRAW=400
TOPICS=("representation","physical","predictive","retrieval")


def r2(y,p):
    keep=np.isfinite(y).all(1)&np.isfinite(p).all(1)
    y,p=y[keep],p[keep]
    if len(y)<3: return np.nan
    denominator=((y-y.mean(0))**2).sum(0)
    if (denominator<=1e-12).any(): return np.nan
    return float((1-((p-y)**2).sum(0)/denominator).mean())


def spectrum(z):
    z=z.astype(np.float64)
    centered=z-z.mean(0)
    cov=(centered.T@centered)/(len(z)-1)
    eigen=np.linalg.eigvalsh(cov).clip(0)[::-1]
    total=eigen.sum()
    share=eigen/total if total>0 else np.zeros_like(eigen)
    nonzero=share[share>0]
    rank=np.exp(-(nonzero*np.log(nonzero)).sum()) if total>0 else np.nan
    participation=1/np.square(share).sum() if total>0 else np.nan
    return cov,share,rank,participation


def temporal_geometry(x):
    centered = (x - x.mean(1, keepdims=True)).reshape(-1, x.shape[-1])
    covariance, _, effective_rank, _ = spectrum(centered)
    total = spectrum(x.reshape(-1, x.shape[-1]))[0]
    temporal = np.diag(covariance).mean()
    return temporal, temporal / np.diag(total).mean(), effective_rank


def geometry(z, pairs, labels):
    cov,share,rank,pr=spectrum(z)
    dims=z.shape[-1]
    ii=np.triu_indices(dims,1)
    sd=np.sqrt(np.diag(cov).clip(0))
    divisor=(sd[:,None]*sd[None,:])[ii]
    corr=np.divide(cov[ii],divisor,out=np.zeros_like(divisor),where=divisor>0)
    i,j=pairs.T
    norm=np.linalg.norm(z,axis=1)
    unit=normalize(z)
    distance=np.linalg.norm(unit[i]-unit[j],axis=1)
    result=dict(mean_latent_norm=norm.mean(),std_latent_norm=norm.std(ddof=1),
        mean_feature_variance=np.diag(cov).mean(),min_feature_sd=sd.min(),
        collapsed_feature_fraction=(sd<.01).mean(),effective_rank=rank,normalized_effective_rank=rank/dims,
        participation_ratio=pr,normalized_participation_ratio=pr/dims,
        leading_variance_fraction=share[0],top10_variance_fraction=share[:10].sum(),
        offdiag_covariance_rms=np.sqrt(np.square(cov[ii]).mean()),offdiag_correlation_rms=np.sqrt(np.square(corr).mean()),
        cross_trajectory_cosine=np.sum(unit[i]*unit[j],axis=1).mean(),
        uniformity=np.log(np.exp(-2*distance**2).mean()))
    for label,values in labels.items():
        d=np.linalg.norm(values[i]-values[j],axis=1)
        result[f"latent_{label}_distance_spearman"]=spearmanr(distance,d).statistic if np.ptp(distance)>0 and np.ptp(d)>0 else np.nan
    return result


def pair_ids(episode):
    i,j=np.triu_indices(len(episode),1)
    valid=np.flatnonzero(episode[i]!=episode[j])
    pick=np.random.default_rng(SEED).choice(valid,min(4096,len(valid)),False)
    return np.column_stack((i[pick],j[pick]))


def weights(episode,scene):
    ids,inverse=np.unique(episode,return_inverse=True)
    count=np.bincount(inverse)
    samples=np.empty((DRAW,len(ids)),dtype=np.int16)
    rng=np.random.default_rng(SEED+21)
    for s in np.unique(scene):
        mask=np.isin(ids,episode[scene==s])
        n=mask.sum()
        samples[:,mask]=rng.multinomial(n,np.full(n,1/n),size=DRAW)
    return samples,inverse,samples@count


def interval(values,bootstrap,sqrt=False):
    w,i,n=bootstrap
    if not np.all(np.isfinite(values)): return np.nan,np.nan
    sums=np.bincount(i,weights=values)
    sample=(w@sums)/n
    return np.quantile(np.sqrt(sample) if sqrt else sample,[.025,.975])


def physical_probes(current, dev_rollout, dev, tags, state):
    fits={}
    for scene in range(len(SCENES)):
        def selection(part): return (tags[:,2]==scene)&(tags[:,3]==part)
        y=state[:,0][:,[0,3]].reshape(len(tags),4)
        fit,val=selection(0),selection(1)
        encoded=Readouts(current[fit],y[fit],current[val],y[val])
        # Fit a separate, shared-over-horizons readout on one fixed window per development episode.
        fit,val=fit[dev],val[dev]
        goal=state[dev,1:][:,:,[0,3]].reshape(len(dev),5,4)
        predicted=Readouts(dev_rollout[fit].reshape(-1,current.shape[-1]),goal[fit].reshape(-1,4),
                           dev_rollout[val].reshape(-1,current.shape[-1]),goal[val].reshape(-1,4))
        fits[scene]=encoded,predicted
    return fits


def probes(current, dev_rollout, dev, tags, state, background):
    fits=physical_probes(current, dev_rollout, dev, tags, state)
    fr,vr=unique_episodes(tags,0),unique_episodes(tags,1)
    encoding=np.eye(len(SCENES),dtype=np.float32)[tags[:,2]]
    classifier=Readouts(current[fr],encoding[fr],current[vr],encoding[vr])
    linear=Ridge(alpha=1).fit(current[fr],background[tags[fr,0]])
    fit,val=tags[dev,3]==0,tags[dev,3]==1
    dim=current.shape[-1]
    pred_classes=Readouts(dev_rollout[fit].reshape(-1,dim),np.repeat(encoding[dev[fit]],5,axis=0),
                         dev_rollout[val].reshape(-1,dim),np.repeat(encoding[dev[val]],5,axis=0))
    pred_geometry=Ridge(alpha=1).fit(dev_rollout[fit].reshape(-1,dim),
                                     np.repeat(background[tags[dev[fit],0]],5,axis=0))
    return fits,{"encoded_fit":(classifier,linear),"predicted_fit":(pred_classes,pred_geometry)}


def run(record):
    torch.set_num_threads(2)
    name=record["model"]
    work=WORK/"raw"/name
    meta=json.loads((work/"extraction.json").read_text())
    assert meta["onnx_sha256"]==record["onnx_sha256"]==sha(ROOT/record["onnx_path"])
    assert meta["window_sha256"]==sha(windows_path())
    target_cache=WORK/"targets.npz"
    with np.load(target_cache) as t:
        background,motion,motion_rows=[t[k] for k in ("background","motion","motion_rows")]
        assert t["windows_sha256"].item()==meta["window_sha256"]
    motion_index={row:i for i,row in enumerate(motion_rows)}
    with np.load(windows_path()) as source:
        tags,state,actions,clear=[source[k] for k in ("tags","state","actions","clear")]
    frames=load(CORPUS).frames
    with np.load(work/"latents.npz") as source:
        data={k:source[k] for k in source.files}
    current=data["encoded_current"]
    dev=data["development_rollout_rows"]
    assert np.array_equal(dev,np.r_[unique_episodes(tags,0),unique_episodes(tags,1)])
    selected=split_rows(tags)
    assert np.array_equal(np.r_[*selected.values()],data["held_rows"])
    pred_dev=data["development_rollout"]
    fitted,auxiliary_probes=probes(current,pred_dev,dev,tags,state,background)
    fit_motion_model=tags[dev,3]==0
    development_motion=motion[[motion_index[i] for i in dev]][fit_motion_model]
    output, archived_checks, replay, raw_metrics = [], [], {}, {}
    for split,ids in selected.items():
        assert np.array_equal(data[f"{split}_rows"],ids)
        assert np.array_equal(data[f"{split}_distractor_indices"],action_negatives(tags[ids,2],tags[ids,0]))
        episode,scene=tags[ids,0],tags[ids,2]
        n=len(ids)
        assert n==(668 if split=="screen" else 664)
        assert np.all(np.unique(episode,return_counts=True)[1]==4)
        ix=np.searchsorted(np.sort(data["held_rows"]),ids)
        lookup=np.argsort(data["held_rows"])
        truth=data["encoded_targets"][lookup[ix]]
        forecast=data[f"{split}_forecast"]
        initial=current[ids]
        action_alt=data[f"{split}_shuffled"]
        reordered=data[f"{split}_reordered"]
        motion_target=motion[[motion_index[i] for i in ids]]
        try:
            forced,reason=teacher(record,frames,tags[ids,-1],actions[ids],initial,truth,forecast)
        except (AssertionError,RuntimeError,KeyError,AttributeError) as e:
            forced,reason=None,f"Native ONNX parity/adapter unavailable: {type(e).__name__}: {str(e)[:220]}"
        replay[split]=reason
        if forced is not None: raw_metrics[f"{split}_teacher_forecast"]=forced
        z={"encoded":truth,"predicted":forecast}
        physical={}
        for label,lat in z.items():
            for kind in ("encoded_fit","predicted_fit"):
                if label=="encoded" and kind=="predicted_fit": continue
                for method in ("ridge","mlp"):
                    decoded=np.empty((n,5,4),np.float32); start=np.empty((n,4),np.float32)
                    for g,(encoded_probe,predicted_probe) in fitted.items():
                        mask=scene==g
                        probe=encoded_probe if kind=="encoded_fit" else predicted_probe
                        decoded[mask]=probe.predict(lat[mask].reshape(-1,lat.shape[-1]))[method].reshape(-1,5,4)
                        start[mask]=encoded_probe.predict(initial[mask])[method]
                    physical[label,kind,method]=decoded,start
                    raw_metrics[f"{split}_{label}_{kind}_{method}"]=decoded
                    raw_metrics[f"{split}_{label}_{kind}_{method}_initial"]=start
        env_and_background={}
        for label,lat in z.items():
            x=lat.reshape(-1,lat.shape[-1])
            for fit,(classifier,geometry_probe) in auxiliary_probes.items():
                if label=="encoded" and fit=="predicted_fit": continue
                env_and_background[label,fit]=classifier.predict(x),geometry_probe.predict(x).reshape(n,5,-1)
        u,v=normalize(forecast),normalize(truth)
        wrong=normalize(action_alt)
        ranks,cos=action_rank(u,v,list(wrong))
        legacy_motion=fit_motion(pred_dev[fit_motion_model],development_motion,forecast)
        raw_metrics[f"{split}_historical_motion_readout"]=legacy_motion
        different=episode[:,None]!=episode[None,:]
        within=scene[:,None]==scene[None,:]
        pred_step=np.diff(np.concatenate((initial[:,None],forecast),1),axis=1)
        true_step=np.diff(np.concatenate((initial[:,None],truth),1),axis=1)
        rank_by_horizon={}
        for k in range(5):
            sim=u[:,k]@v[:,k].T
            rank,margin=retrieval(sim,different)
            within_rank,w_margin=retrieval(sim,different&within)
            alt=[retrieval(a[:,k]@v[:,k].T,different)[0]==1 for a in wrong]
            rr=retrieval(normalize(reordered[:,k])@v[:,k].T,different)[0]
            rank_by_horizon[k]=(rank,margin,within_rank,w_margin,np.mean(alt,axis=0),rr)
            raw_metrics[f"{split}_retrieval_h{H[k]}"]=np.column_stack((rank,margin,within_rank,w_margin))
        for s in (-1,*range(len(SCENES))):
            env="pooled" if s==-1 else SCENES[s]
            take=np.ones(n,dtype=bool) if s==-1 else scene==s
            count=int(take.sum())
            n_ep=int(len(np.unique(episode[take])))
            boot=weights(episode[take],scene[take])
            pairs=pair_ids(episode[take])
            raw_metrics[f"{split}_{env}_pairs"]=ids[take][pairs]
            def emit(category,metric,horizon,value,space="",fit="",probe="",counts=None,ci=None):
                e=int(counts) if counts is not None else count
                output.append(dict(model=name,split=split,environment=env,horizon=horizon,category=category,
                    metric=metric,representation=space,probe_fit=fit,probe=probe,value=value,
                    n_windows=count,n_episodes=n_ep,n_observations=e,
                    ci95_low=ci[0] if ci is not None else np.nan,ci95_high=ci[1] if ci is not None else np.nan))
            for label,lat in z.items():
                x=lat[take]
                temporal, ratio, erank = temporal_geometry(x)
                a,b=np.triu_indices(5,1)
                cosine=np.sum(normalize(x[:,a])*normalize(x[:,b]),axis=-1).mean()
                for metric,value in dict(temporal_feature_variance=temporal,temporal_variance_ratio=ratio,
                                         temporal_effective_rank=erank,within_trajectory_cosine=cosine).items():
                    emit("representation",metric,0,value,label,counts=x.shape[0]*x.shape[1] if metric!="within_trajectory_cosine" else len(x)*len(a))
            for k,h in enumerate(H):
                target=state[ids[take],k+1]
                y0=state[ids[take],0,0]
                dp=target[:,0]-y0
                velocity=target[:,3]
                positions=target[:,0]
                for label,lat in z.items():
                    stats=geometry(lat[take,k],pairs,dict(position=positions,velocity=velocity))
                    for metric,value in stats.items():
                        pairwise=metric.endswith("spearman") or metric in ("cross_trajectory_cosine","uniformity")
                        emit("representation",metric,h,value,label,counts=len(pairs) if pairwise else None)
                p,t=forecast[take,k],truth[take,k]
                error=((p-t)**2).mean(1)
                retrieval_data=rank_by_horizon[k]
                rank,margin,within_rank,w_margin,shuffled,rr=[a[take] for a in retrieval_data]
                for pool,r,m in (("cross_episode",rank,margin),("within_environment",within_rank,w_margin)):
                    for limit in (1,5,10):
                        v_rank=(r<=limit).astype(float)
                        emit("retrieval",f"{pool}_top{limit}",h,v_rank.mean(),ci=interval(v_rank,boot) if limit==1 else None)
                    emit("retrieval",f"{pool}_mrr",h,(1/r).mean())
                    emit("retrieval",f"{pool}_positive_margin",h,m.mean())
                    candidates=len(episode)-3 if pool=="cross_episode" else float(np.mean([np.sum(scene==g)-3 for g in scene[take]]))
                    emit("retrieval",f"{pool}_candidate_count",h,candidates)
                legacy=((p-np.roll(t,1,axis=0))**2).mean()
                variance=((t-t.mean(0))**2).mean()
                emit("representation","alignment",h,float(error.mean()*p.shape[-1]),"paired")
                values=dict(raw_prediction_mse=error.mean(), historical_rolled_target_nmse=error.mean()/max(legacy,1e-12),
                       target_variance_nmse=error.mean()/max(variance,1e-12),prediction_cosine=cos[take,k].mean(),
                       action_ranking_top1=(ranks[take,k]==1).mean(),action_ranking_mrr=(1/ranks[take,k]).mean(),
                       shuffled_action_retrieval=shuffled.mean(),reordered_action_retrieval=(rr==1).mean(),
                       action_sensitivity_gap=(rank==1).mean()-shuffled.mean(),
                       latent_update_magnitude_ratio=np.linalg.norm(pred_step[take,k],axis=-1).mean()/max(np.linalg.norm(true_step[take,k],axis=-1).mean(),1e-12),
                       latent_update_cosine=(normalize(pred_step[take,k])*normalize(true_step[take,k])).sum(1).mean(),
                       historical_motion_r2=r2(motion_target[take,k],legacy_motion[take,k]))
                if forced is not None:
                    tf=((forced[take,k]-t)**2).mean(1)
                    values.update(teacher_forced_mse=tf.mean(),teacher_forced_target_variance_nmse=tf.mean()/max(variance,1e-12))
                else:
                    values.update(teacher_forced_mse=np.nan,teacher_forced_target_variance_nmse=np.nan)
                for metric,value in values.items():
                    valid=int(np.isfinite(motion_target[take,k]).all(1).sum()) if metric=="historical_motion_r2" else None
                    emit("predictive",metric,h,value,counts=valid,
                         ci=interval(error,boot) if metric=="raw_prediction_mse" else None)
                for (label,kind,method),(decoded,start) in physical.items():
                    pp=decoded[take,k,:2]; vv=decoded[take,k,2:]
                    difference=pp-start[take,:2]
                    last=decoded[take,k-1,:2] if k else start[take,:2]
                    true_motion=positions-state[ids[take],k,0]
                    measured_motion=pp-last
                    speed,estimated_speed=np.linalg.norm(velocity,axis=1),np.linalg.norm(vv,axis=1)
                    valid=np.linalg.norm(true_motion,axis=1)>1e-6
                    for metric,target_value,estimate in (("position",positions,pp),("velocity",velocity,vv),("displacement",dp,difference),("motion",true_motion,measured_motion)):
                        sq=((target_value-estimate)**2).sum(1)
                        emit("physical",metric+"_rmse",h,np.sqrt(sq.mean()),label,kind,method,ci=interval(sq,boot,True))
                        emit("physical",metric+"_r2",h,r2(target_value,estimate),label,kind,method)
                    emit("physical","speed_rmse",h,np.sqrt(np.mean((speed-estimated_speed)**2)),label,kind,method)
                    emit("physical","motion_direction_cosine",h,(normalize(true_motion[valid])*normalize(measured_motion[valid])).sum(1).mean()
                         if valid.any() else np.nan,label,kind,method,counts=int(valid.sum()))
                for (label,kind),(classes,bg) in env_and_background.items():
                    for method,y in classes.items():
                        hit=y.reshape(n,5,-1)[take,k].argmax(1)==scene[take]
                        emit("physical","environment_accuracy",h,hit.mean(),label,kind,method)
                    sq=((bg[take,k]-background[episode[take]])**2).mean(1)
                    emit("physical","static_geometry_rmse",h,np.sqrt(sq.mean()),label,kind,"ridge")
    table=pd.DataFrame(output)
    aggregate=[]
    group_keys=["model","split","environment","category","metric","representation","probe_fit","probe"]
    for _,group in table[table.horizon>0].groupby(group_keys,sort=False):
        rows=group.sort_values("horizon")
        assert list(rows.horizon)==list(H)
        rec=rows.iloc[0].to_dict()
        rec.update(horizon=0,ci95_low=np.nan,ci95_high=np.nan,n_observations=int(rows.n_observations.sum()))
        average=rows.value.mean() if rows.value.notna().all() else np.nan
        aggregate.append(rec | {"value":average})
        if rec["metric"] in ("cross_episode_top1","within_environment_top1"):
            aggregate.append(rec | {"metric":"late_"+rec["metric"],"value":rows.value.iloc[-2:].mean(),
                                    "n_observations":int(rows.n_observations.iloc[-2:].sum())})
        if rec["metric"] in ("historical_rolled_target_nmse","target_variance_nmse","position_rmse",
                             "velocity_rmse","displacement_rmse"):
            aggregate.append(rec | {"metric":rec["metric"]+"_growth_per_step","category":"predictive",
                                    "value":np.polyfit(H,rows.value,1)[0] if rows.value.notna().all() else np.nan})
    table=pd.concat([table,pd.DataFrame(aggregate)],ignore_index=True)
    assert not table.duplicated(group_keys+["horizon"]).any()
    # Hold-out comparisons against archived metrics that used the exact same definition.
    old=ROOT/record["archived_screen"]
    old_metrics=pd.read_csv(old/"metrics.csv").query("paths=='all'")
    mapping={"top1":("cross_episode_top1","","",""),"top1_within":("within_environment_top1","","",""),
             "nmse":("historical_rolled_target_nmse","","",""),"action_mrr":("action_ranking_mrr","","",""),
             "action_top1":("action_ranking_top1","","",""),"motion_r2":("historical_motion_r2","","","")}
    for space in ("encoded","predicted"):
        for probe in ("ridge","mlp"):
            for task in ("position","velocity","displacement"):
                mapping[f"{space}_{task}_{probe}_rmse"]=(f"{task}_rmse",space,"encoded_fit",probe)
    for key,(metric,space,fit,probe) in mapping.items():
        if key not in old_metrics: continue
        selection=table.query("split=='screen' and metric==@metric and representation==@space and probe_fit==@fit and probe==@probe")
        match=selection.merge(old_metrics,left_on=["environment","horizon"],right_on=["scene","horizon"])
        delta=float(abs(match["value"]-match[key]).max())
        if not np.isfinite(delta): delta=None
        tolerance=3e-5 if key in ("top1","top1_within","action_top1","action_mrr") else .025
        archived_checks.append({"metric":key,"rows":len(match),"maximum_absolute_delta":delta,
                                "tolerance":tolerance,"verified":delta is not None and delta<=tolerance})
    temp=work/"metrics.partial"
    table.to_csv(temp,index=False);temp.replace(work/"metrics.csv")
    with (work/"readouts.npz").open("wb") as f: np.savez_compressed(f,**raw_metrics)
    write_json(work/"checks.json",{"teacher_forcing":replay,"archived_comparison":archived_checks,
                                 "raw_rows":len(table),"nonfinite_metrics":int((~np.isfinite(table.value)).sum()),
                                 "probe_fit_and_validation_episodes_disjoint":True,
                                 "encoded_probe_selection":{SCENES[g]:dict(ridge=p.alphas,mlp=p.epochs) for g,(p,_) in fitted.items()},
                                 "predicted_probe_selection":{SCENES[g]:dict(ridge=p.alphas,mlp=p.epochs) for g,(_,p) in fitted.items()}})
    print(name,"metrics complete",len(table),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("index",type=int)
    run(manifest()[p.parse_args().index])
