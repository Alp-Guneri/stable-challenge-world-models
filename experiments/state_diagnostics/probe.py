"""Fit supervised readouts on frozen arrays, and decode matched true and rolled-out latents."""
import argparse
import json

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from torch import nn

from data import CACHE, CFG, RESULT, SCENES, TARGETS
from proxy_eval import normalize, retrieval_hits, metrics


class Readouts:
    """One ridge per target pair. A shared residual MLP uses per-target validation stopping."""
    def __init__(self, x, y, val_x, val_y):
        self.center = x.mean(0)
        self.scale = np.maximum(x.std(0), 1e-5)
        self.ycenter = y.mean(0)
        self.yscale = np.maximum(y.std(0), 1e-5)
        x, val_x = self.features(x), self.features(val_x)
        y, val_y = [(z-self.ycenter)/self.yscale for z in (y,val_y)]
        solutions, scores = [], []
        for alpha in CFG["ridge_alpha"]:
            m = Ridge(alpha=alpha, solver="cholesky").fit(x.astype(float),y)
            solutions.append(np.vstack((m.coef_.T,m.intercept_)).astype(np.float32))
            scores.append(((m.predict(val_x)-val_y)**2).reshape(len(val_x),-1,2).mean((0,2)))
        selected = np.argmin(scores,axis=0)
        self.coef = np.column_stack([solutions[i][:,2*j:2*j+2] for j,i in enumerate(selected)])
        self.alphas = np.array(CFG["ridge_alpha"])[selected].tolist()
        torch.manual_seed(CFG["probe_seed"])
        width=CFG["mlp_width"]
        self.net=nn.Sequential(nn.Linear(x.shape[1],width),nn.SiLU(),nn.Linear(width,width),nn.SiLU(),
                               nn.Linear(width,y.shape[1]))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        opt=torch.optim.AdamW(self.net.parameters(),lr=0.002,weight_decay=0.0001)
        x=torch.from_numpy(x)
        vy=torch.from_numpy(val_y-self.linear(val_x))
        vx=torch.from_numpy(val_x)
        residual=torch.from_numpy(y-self.linear(x.numpy()))
        self.states={}
        checkpoints=CFG["mlp_epochs"]
        scores=[]
        for epoch in range(1,max(checkpoints)+1):
            for idx in torch.randperm(len(x)).split(256):
                loss=(self.net(x[idx])-residual[idx]).square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            if epoch in checkpoints:
                with torch.no_grad():
                    err=(self.net(vx)-vy).square().reshape(len(vx),-1,2).mean((0,2))
                scores.append(err.numpy())
                self.states[epoch]={k:v.detach().clone() for k,v in self.net.state_dict().items()}
        self.epochs=np.asarray(checkpoints)[np.argmin(scores,axis=0)].tolist()

    def features(self,x):
        return np.asarray((x-self.center)/self.scale,dtype=np.float32)

    def linear(self,x):
        return x @ self.coef[:-1]+self.coef[-1]

    def predict(self,x):
        x=self.features(x)
        ridge=self.linear(x)
        nonlinear=ridge.copy()
        with torch.no_grad():
            for epoch in set(self.epochs):
                self.net.load_state_dict(self.states[epoch])
                cols=np.repeat(np.array(self.epochs)==epoch,2)
                nonlinear[:,cols]+=self.net(torch.from_numpy(x)).numpy()[:,cols]
        return {name:v*self.yscale+self.ycenter for name,v in (("ridge",ridge),("mlp",nonlinear))}


def score(y,p):
    squared=np.square((p-y).astype(float))
    rmse=np.sqrt(squared.mean(0))
    denom=np.square(y.astype(float)-y.mean(0)).sum(0)
    r2=1-squared.sum(0)/np.maximum(denom,1e-15)
    if len(y)<3:
        r2[:]=np.nan
    return dict(rmse_x=rmse[0],rmse_y=rmse[1],rmse_2d=np.linalg.norm(rmse),r2_x=r2[0],r2_y=r2[1],r2=r2.mean())


def retrieval(z,truth,ids,scene,clear):
    out=[]
    for k in range(5):
        pred,target=z[:,k],truth[:,k]
        u,v_norm=normalize(pred),normalize(target)
        mixed=retrieval_hits(u,v_norm,ids)
        within=retrieval_hits(u,v_norm,ids,candidate_group=scene)
        assert np.all(within[mixed])
        pooled_negative=((pred-np.roll(target,1,axis=0))**2).sum(1)
        for i,sc in enumerate(SCENES):
            loc=scene==i
            e=ids[loc]
            p,v=pred[loc],target[loc]
            hits=within[loc]
            own=((p-v)**2).sum(1)
            rolled=((p-np.roll(v,1,axis=0))**2).sum(1)
            shift=CFG["windows_per_episode"][2]
            assert np.all(np.roll(e,shift)!=e)
            between=((p-np.roll(v,shift,axis=0))**2).sum(1)
            _,nmse=metrics(p,v,e)
            np.testing.assert_allclose(own.mean()/rolled.mean(),nmse)
            for paths,mask in [("all",np.ones(len(e),bool)),("clear",clear[loc,k+1])]:
                if not mask.any():
                    continue
                out.append(dict(scene=sc,paths=paths,horizon=(k+1)*5,windows=mask.sum(),episodes=len(np.unique(e[mask])),
                                pool_mixed=len(ids)-shift+1,pool_within=len(e)-shift+1,
                                top1_mixed=mixed[loc][mask].mean(),top1_within=hits[mask].mean(),
                                nmse_mixed=own[mask].mean()/pooled_negative[loc][mask].mean(),
                                nmse_within=own[mask].mean()/rolled[mask].mean(),
                                nmse_between_episodes=own[mask].mean()/between[mask].mean()))
    return out


def run(name):
    torch.set_num_threads(2)
    w=np.load(CACHE/"windows.npz")
    tags,state,obs,acts,clear=[w[k] for k in ("tags","state","obs","actions","clear")]
    ids,scenes,split=tags[:,0],tags[:,2],tags[:,3]
    test=split==2
    z=None
    if name in ("positions","privileged"):
        x=obs
    else:
        z=np.load(CACHE/("perframe.npz" if name=="perframe_context" else name+".npz"))
        x=z["context" if name=="perframe_context" else "current"]
    direct_x=np.column_stack((x,acts[:,0]))
    if name=="privileged":
        direct_x=np.column_stack((direct_x,state[:,0,3:].reshape(len(x),4)))
    rows,settings,raw=[],[],{}
    if z is not None and name!="perframe_context":
        rollout,truth=z["rollout"],z["truth"]
        retrieval_rows=retrieval(rollout,truth,ids[test],scenes[test],clear[test])
        pd.DataFrame(retrieval_rows).to_csv(RESULT/f"{name}_retrieval.csv",index=False)

    for i,scene in enumerate(SCENES):
        loc=scenes==i
        tr,va,te=[loc & (split==j) for j in range(3)]
        test_local=loc[test]
        def record(task,method,target,horizon,y,p,cm):
            key=f"{scene}/{task}/{method}/{target}/{horizon}"
            raw[key]=p
            for paths,mask in [("all",np.ones(len(p),bool)),("clear",cm)]:
                if mask.any():
                    rows.append(dict(scene=scene,task=task,method=method,target=target,horizon=horizon,
                                     paths=paths,windows=mask.sum(),episodes=len(np.unique(ids[te][mask])),
                                     **score(y[mask],p[mask])))
        if name=="positions":
            record("state","finite_difference","instant_velocity",0,state[te,0,3],
                   (obs[te,4:]-obs[te,2:4])/5,clear[te,0])
        if name!="privileged":
            y=state[:,0].reshape(len(x),-1)
            m=Readouts(x[tr],y[tr],x[va],y[va])
            settings.append(dict(scene=scene,task="state",ridge_alpha=m.alphas,mlp_epoch=m.epochs))
            for method,p in m.predict(x[te]).items():
                for j,target in enumerate(TARGETS):
                    record("state",method,target,0,state[te,0,j],p[:,2*j:2*j+2],clear[te,0])
            if z is not None and name!="perframe_context":
                for k in range(5):
                    for source,v in [("rollout",rollout),("future_encoder",truth)]:
                        for method,p in m.predict(v[test_local,k]).items():
                            for j in (0,1,3):
                                record(source,method,TARGETS[j],(k+1)*5,state[te,k+1,j],p[:,2*j:2*j+2],clear[te,k+1])
        dy=state[:,1,0]-state[:,0,0]
        m=Readouts(direct_x[tr],dy[tr],direct_x[va],dy[va])
        settings.append(dict(scene=scene,task="direct",ridge_alpha=m.alphas,mlp_epoch=m.epochs))
        for method,p in m.predict(direct_x[te]).items():
            record("direct",method,"displacement",5,dy[te],p,clear[te,1])
    pd.DataFrame(rows).to_csv(RESULT/f"{name}_physical.csv",index=False)
    (RESULT/f"{name}_selection.json").write_text(json.dumps(settings,indent=2)+"\n")
    np.savez_compressed(RESULT/f"{name}_predictions.npz",**raw)
    print(name,"complete",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("name",choices=list(CFG["models"])+["positions","privileged","perframe_context"])
    run(parser.parse_args().name)
