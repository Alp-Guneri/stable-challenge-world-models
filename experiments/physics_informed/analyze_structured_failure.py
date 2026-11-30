"""Score offline interventions with campaign probes and fixed screening candidates."""
import argparse
import json

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import distance_transform_edt
from sklearn.linear_model import LogisticRegression

from diagnose_structured import RAW, COMPONENTS, HORIZONS, TRANSITION, screen_data, paths, sha
from data import KIN, clear_segments
from probe import Readouts
from proxy_eval import normalize, retrieval_hits
from shared import SCENES, windows_path, write_json
from structured_diagnostics import features, readout


def strata(ep, scene, clear, contact):
    for label, mask in [("pooled",np.ones(len(ep),bool)),*((s,scene==i) for i,s in enumerate(SCENES))]:
        for j,k in enumerate(HORIZONS):
            for subset,sel in [("all",mask),("wall_clear",mask&clear[:,j]),("not_wall_clear",mask&~clear[:,j]),
                               ("last_block_near_wall",mask&contact[:,j])]:
                episodes=np.unique(ep[sel]).size
                yield j,sel,dict(scene=label,paths=subset,horizon=k,windows=int(sel.sum()),episodes=episodes,
                                 sufficient=bool(sel.sum()>=20 and episodes>=10))


def wall_proximity(times,scene):
    with np.load(KIN/"collision-masks.npz") as f:
        masks=[f[s] for s in SCENES]
    frame=pd.read_csv(KIN/"positions.csv.gz",usecols=["x_pixels","y_pixels"]).to_numpy()
    result=np.zeros((len(times),5),bool)
    for i,mask in enumerate(masks):
        d=np.where(mask,distance_transform_edt(mask)-.5,.5-distance_transform_edt(~mask))
        for row in np.flatnonzero(scene==i):
            good=clear_segments(frame[times[row]:times[row]+26],d,[4,3][i])
            result[row]=(~good.reshape(5,5)).any(1)
    return result


def paired(rows,ep,groups):
    output=[]
    for scene_idx,label in [(-1,"pooled"),*enumerate(SCENES)]:
        subset=groups==scene_idx if scene_idx>=0 else np.ones(len(ep),bool)
        ids,idx=np.unique(ep[subset],return_inverse=True)
        counts=np.bincount(idx)
        w=np.random.default_rng(599).multinomial(len(ids),np.full(len(ids),1/len(ids)),size=2000)
        def boot(a):
            sums=np.column_stack([np.bincount(idx,weights=col) for col in a[subset].T])
            return np.sqrt(w@sums/(w@counts)[:,None])
        for name,metrics in rows.items():
            for metric,a in metrics.items():
                if name=="A0":
                    continue
                b=rows["A0"][metric]
                dif=boot(a)-boot(b)
                point=np.sqrt(a[subset].mean(0))-np.sqrt(b[subset].mean(0))
                for j,k in enumerate([*HORIZONS,0]):
                    z=dif[:,j] if k else dif.mean(1)
                    lo,hi=np.quantile(z,[.025,.975])
                    output.append(dict(intervention=name,scene=label,horizon=k,metric=metric,
                                       delta=point[j] if k else point.mean(),ci_low=lo,ci_high=hi,episodes=len(ids)))
    return output


def hits(pred,target,ep):
    return np.column_stack([retrieval_hits(normalize(p),normalize(t),ep) for p,t in
                            zip(pred.swapaxes(0,1),target.swapaxes(0,1))])


def physical(model,z,fit_y,val_y,tag,dev,scene):
    regressions={}
    for i in range(2):
        fit=(tag[dev,2]==i)&(tag[dev,3]==0)
        val=(tag[dev,2]==i)&(tag[dev,3]==1)
        regressions[i]=model(z[fit],fit_y[fit],z[val],val_y[val])
    return regressions


def decode(probes,x,scene):
    output={}
    for i,probe in probes.items():
        loc=scene==i
        flat=x[loc].reshape(-1,x.shape[-1])
        for name,z in probe.predict(flat).items():
            output.setdefault(name,np.empty((*x.shape[:-1],z.shape[-1]),np.float32))[loc]=z.reshape(*x[loc].shape[:-1],-1)
    return output


def errors(dec,now,state):
    pos=state[:,1:,0]
    vel=state[:,1:,3]
    return dict(position=((dec[...,:2]-pos)**2).sum(-1),
                velocity=((dec[...,2:4]-vel)**2).sum(-1),
                displacement=((dec[...,:2]-now[:,None,:2]-(pos-state[:,:1,0]))**2).sum(-1))


def position_readouts(x,targets,tag,dev):
    probes={}
    for i in range(2):
        fit=(tag[dev,2]==i)&(tag[dev,3]==0)
        val=(tag[dev,2]==i)&(tag[dev,3]==1)
        _,probes[i]=readout(x[:,:16],targets,fit,val)
    return probes


def position_errors(probes,states,labels,scene):
    output=np.empty(states.shape[:-1],np.float32)
    for i,probe in probes.items():
        mask=scene==i
        decoded=probe(states[mask,:,:16].reshape(-1,16)).reshape(-1,5,4)[...,:2]
        output[mask]=((decoded-labels[mask,1:,0])**2).sum(-1)
    return output


def analyze(name):
    torch.set_num_threads(2)
    folder=RAW/name
    tag,state,_,clear,test,dev=screen_data()
    provenance=json.loads((folder/"provenance.json").read_text())
    assert provenance["windows_sha256"]==sha(windows_path())
    ep,_,scene,_,times=tag[test].T
    data=np.load(folder/"latent.npz")
    x,current,t,y=[data[k] for k in ("x_dev","current","truth","A0")]
    targets=state[dev,0][:,[0,3]].reshape(len(dev),4)
    labels=state[test]
    groups=list(strata(ep,scene,clear[test,1:],wall_proximity(times,scene)))
    base=physical(Readouts,x,targets,targets,tag,dev,scene)
    now=decode(base,current,scene)
    truth=decode(base,t,scene)
    yhat=decode(base,y,scene)
    original=pd.read_csv(paths(name)[1]/"metrics.csv")
    with np.load(paths(name)[1]/"details.npz") as old:
        np.testing.assert_array_equal(ep,old["episode"])
        if "retrieval_hits" in old:
            np.testing.assert_array_equal(hits(y,t,ep),old["retrieval_hits"])
        for k,signal in errors(yhat["mlp"],now["mlp"],labels).items():
            np.testing.assert_allclose(np.sqrt(signal.mean(0)),np.sqrt(old[f"{k}_squared_error"].mean(0)),atol=.006,rtol=.001)
    # Original component ridge uses a single validation-selected alpha across x/y position and velocity.
    position_only=position_readouts(x,targets,tag,dev) if name!="F5" else {}
    paired_items={"full_mlp":{},"position_ridge":{}}
    modes=[k for k in data.files if k.startswith(("A","B"))]
    results,component_change=[],[]
    encoded_position_error=position_errors(position_only,t,labels,scene) if position_only else None
    for mode in modes:
        p=data[mode]
        fit=yhat if mode=="A0" else decode(base,p,scene)
        root_errors=errors(fit["mlp"],now["mlp"],labels)
        paired_items["full_mlp"][mode]=root_errors
        if position_only:
            decoded=np.empty((len(t),5,4),np.float32)
            p_now=np.empty((len(t),4),np.float32)
            for i,probe in position_only.items():
                m=scene==i
                decoded[m]=probe(p[m,:,:16].reshape(-1,16)).reshape(-1,5,4)
                p_now[m]=probe(current[m,:16])
            p_errors=errors(decoded,p_now,labels)
            paired_items["position_ridge"][mode]={k:v for k,v in p_errors.items() if k!="velocity"}
        retrieval=hits(p,t,ep)
        for j,sel,meta in groups:
            if not meta["sufficient"]:
                continue
            row=dict(intervention=mode,**meta,top1=retrieval[sel,j].mean(),
                     latent_mse=((p[sel,j]-t[sel,j])**2).mean())
            for method,dec in fit.items():
                for k,v in errors(dec,now[method],labels).items():
                    row[f"{k}_{method}_rmse"]=np.sqrt(v[sel,j].mean())
            if position_only:
                row["encoded_target_position_only_ridge_rmse"]=np.sqrt(encoded_position_error[sel,j].mean())
                for k,v in paired_items["position_ridge"][mode].items():
                    row[f"{k}_position_only_ridge_rmse"]=np.sqrt(v[sel,j].mean())
                for k,s in COMPONENTS.items():
                    component_change.append(dict(intervention=mode,component=k,**meta,
                        mse_per_feature=((p[sel,j,s]-t[sel,j,s])**2).mean()))
            results.append(row)
    pd.DataFrame(results).to_csv(folder/"interventions.csv",index=False)
    pd.DataFrame(component_change).to_csv(folder/"intervention_component_error.csv",index=False)
    intervals=[dict(probe=n,**r) for n,errors_ in paired_items.items() if errors_ for r in paired(errors_,ep,scene)]
    pd.DataFrame(intervals).to_csv(folder/"paired_intervals.csv",index=False)
    if position_only:
        temporary=folder/"position_readout_errors.partial.npz"
        np.savez_compressed(temporary,episode=ep,scene=scene,encoded=encoded_position_error,
                            **{mode:values["position"] for mode,values in paired_items["position_ridge"].items()})
        temporary.replace(folder/"position_readout_errors.npz")
        component_analysis(folder,x,current,t,y,tag,dev,targets,labels,ep,scene,data)
    replay=pd.DataFrame(results).query("intervention=='A0' and paths=='all' and scene=='pooled'")
    archived=original.query("paths=='all' and scene=='pooled'")
    np.testing.assert_allclose(replay.top1,archived.top1,atol=1e-12)
    write_json(folder/"replay.json",{"top1":float(replay.top1.mean()),"estimated_official":float(-.03438+1.37758*replay.top1.mean()),
              "maximum_mlp_rmse_difference":max(float(np.max(np.abs(replay[f"{m}_mlp_rmse"].to_numpy()-
                  archived[f"predicted_{m}_mlp_rmse"].to_numpy()))) for m in ("position","velocity","displacement")),
              "windows":len(ep),"episodes":len(np.unique(ep)),"retrieval_candidates":len(ep)-3})


def component_analysis(folder,x,current,t,y,tag,dev,targets,labels,ep,scene,data):
    from transition_models import weights
    name=folder.name
    prediction_weights=dict(zip(COMPONENTS, weights(name))) if name in TRANSITION else {
        k:25*(s.stop-s.start)/256 for k,s in COMPONENTS.items()}
    applied_weights={**prediction_weights,"p":prediction_weights["p"]+.5+25*(name=="T1"),"v":prediction_weights["v"]+.5}
    dims={k:np.arange(256)[s] for k,s in COMPONENTS.items()}
    masks={**dims,"pv":np.arange(32),"full":np.arange(256),
           **{f"without_{k}":np.setdiff1d(np.arange(256),v) for k,v in dims.items()}}
    d5=5*labels[:,1:,1]
    train_y=np.column_stack((targets,5*screen_data()[1][dev,0,1])).astype(np.float32)
    outputs,scales,logits,sens=[],[],[],[]
    fit_mask=tag[dev,3]==0
    rows=np.arange(len(ep))
    yn,tn=normalize(y),normalize(t)
    eligible=(ep[:,None]!=ep[None,:])
    hard=np.column_stack([np.where(eligible,yn[:,j]@tn[:,j].T,-np.inf).argmax(1) for j in range(5)])
    for mask,ind in masks.items():
        if mask.startswith("without"):
            # The same ridge family is fitted on retained features, with no predictor edits.
            class RidgeOnly:
                def __init__(self,xx,yy,vx,vy):
                    self.predictor=readout(np.r_[xx,vx],np.r_[yy,vy],np.arange(len(xx)),
                                           np.arange(len(xx),len(xx)+len(vx)))[1]
                def predict(self,xx):
                    return {"ridge":self.predictor(xx)}
            factory=RidgeOnly
        else:
            factory=Readouts
        probes=physical(factory,x[:,ind],train_y,train_y,tag,dev,scene)
        origin=decode(probes,current[:,ind],scene)
        enc=decode(probes,t[:,:,ind],scene)
        pred=decode(probes,y[:,:,ind],scene)
        env=LogisticRegression(max_iter=300).fit(x[fit_mask][:,ind],tag[dev[fit_mask],2])
        top=hits(y[:,:,ind],t[:,:,ind],ep)
        prev=np.concatenate((current[:,None],t[:,:-1]),1)
        prev_pred=np.concatenate((current[:,None],y[:,:-1]),1)
        for i,label in [(-1,"pooled"),*enumerate(SCENES)]:
            loc=scene==i if i>=0 else np.ones(len(ep),bool)
            for j,k in enumerate(HORIZONS):
                row=dict(readout=mask,scene=label,horizon=k,top1=top[loc,j].mean())
                for phase,z,raw in [("encoded",enc,t),("predicted",pred,y)]:
                    for method,a in z.items():
                        vals=errors(a,origin[method],labels)
                        vals["five_step_displacement"]=((a[...,4:]-d5)**2).sum(-1)
                        row.update({f"{phase}_{method}_{key}_rmse":np.sqrt(v[loc,j].mean()) for key,v in vals.items()})
                    row[f"{phase}_environment_accuracy"]=(env.predict(raw[loc,j][:,ind])==scene[loc]).mean()
                outputs.append(row)
                if mask not in COMPONENTS:
                    continue
                a,b=t[loc,j][:,ind],y[loc,j][:,ind]
                other=np.roll(a,4,axis=0)
                sq=((a-b)**2).sum(-1)
                denom=((a-other)**2).sum(-1).mean()
                total=((t[loc,j]-y[loc,j])**2).sum(-1).mean()
                da=a-prev[loc,j][:,ind]
                db=b-prev_pred[loc,j][:,ind]
                entry=dict(component=mask,scene=label,horizon=k,mse_sum=sq.mean(),mse_per_feature=sq.mean()/len(ind),
                           weighted_flat_mse=25*sq.mean()/256,
                           weighted_training_mse=prediction_weights[mask]*sq.mean()/len(ind),
                           weighted_training_mse_with_branch_terms=applied_weights[mask]*sq.mean()/len(ind),
                           mse_share=sq.mean()/max(total,1e-12),
                           other_episode_target_normalized_mse=sq.mean()/denom if denom>1e-12 else np.nan,
                           cosine=(normalize(a)*normalize(b)).sum(-1).mean(),
                           change_mse=((da-db)**2).mean(),change_cosine=(normalize(da)*normalize(db)).sum(-1).mean(),
                           target_change_rms=np.sqrt((da**2).mean()),predicted_change_rms=np.sqrt((db**2).mean()),
                           update_norm_ratio=np.linalg.norm(db,axis=-1).mean()/max(np.linalg.norm(da,axis=-1).mean(),1e-12),
                           outside_unit_bounds=float((np.abs(b)>1).mean()) if mask=="p" else np.nan)
                for phase,z,full in [("encoded",a,t),("predicted",b,y)]:
                    entry.update({f"{phase}_{q}":value for q,value in features(z).items()})
                    norm=(z*z).sum(-1).mean()
                    entry.update({f"{phase}_mean_abs":np.abs(z).mean(),f"{phase}_mean_feature_sd":z.std(0).mean(),
                                  f"{phase}_squared_norm":norm,f"{phase}_norm_share":norm/(full[loc,j]**2).sum(-1).mean()})
                scales.append(entry)
                pos=(yn[loc,j][:,ind]*tn[loc,j][:,ind]).sum(-1)
                hard_neg=(yn[loc,j][:,ind]*tn[hard[loc,j],j][:,ind]).sum(-1)
                mean_neg=((yn[loc,j][:,ind]@tn[:,j][:,ind].T)*eligible[loc]).sum(1)/eligible[loc].sum(1)
                logits.append(dict(component=mask,scene=label,horizon=k,positive=pos.mean(),
                                   mean_negative=mean_neg.mean(),hard_negative=hard_neg.mean(),hard_margin=(pos-hard_neg).mean()))
    for j,k in enumerate(HORIZONS):
        for i,label in [(-1,"pooled"),*enumerate(SCENES)]:
            loc=scene==i if i>=0 else np.ones(len(ep),bool)
            sens.append(dict(scene=label,horizon=k,**{key[5:]:data[key][loc,j].mean() for key in data.files if key.startswith("sens_")}))
    for name,values in [("component_probes",outputs),("component_scales",scales),("contrastive_geometry",logits),("position_sensitivity",sens)]:
        pd.DataFrame(values).to_csv(folder/f"{name}.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",choices=("F5","S1","S2","S3",*TRANSITION))
    analyze(parser.parse_args().model)
