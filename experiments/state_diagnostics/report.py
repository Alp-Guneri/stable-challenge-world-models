"""Assemble seed-level metrics, paired episode bootstrap intervals and scientific figures."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data import CACHE, CFG, RESULT, SCENES, KIN

GROUPS = {
    "Three positions": ["positions"],
    "Reference CNN": ["reference_s0", "reference_s1"],
    "Strong CNN": ["strong"],
    "Per-frame ViT z0": ["perframe"],
    "Per-frame ViT history": ["perframe_context"],
    "Reference + motion head": ["motion_s0","motion_s1"],
    "Strong + motion head": ["strong_motion"],
    "Privileged": ["privileged"],
}
NAMES = {m:g for g, items in GROUPS.items() for m in items}
COLORS = dict(zip(GROUPS,["#181818","#0069aa","#dd6e12","#74429e","#399377","#569acc","#b13e39","#746450"]))


def collect():
    phys, retrieval = [], []
    for name,g in NAMES.items():
        p=pd.read_csv(RESULT/f"{name}_physical.csv").assign(model=name,group=g)
        # With one or two surviving paths, axis-wise goodness-of-fit is uninformative.
        p.loc[p.windows<3,["r2","r2_x","r2_y"]]=np.nan
        phys.append(p)
        path=RESULT/f"{name}_retrieval.csv"
        if path.exists():
            retrieval.append(pd.read_csv(path).assign(model=name,group=g))
    p,r=pd.concat(phys),pd.concat(retrieval)
    p.to_csv(RESULT/"physical.csv",index=False)
    r.to_csv(RESULT/"retrieval.csv",index=False)
    return p,r


def bootstrap():
    w=np.load(CACHE/"windows.npz")
    tags=w["tags"]
    pred={n:np.load(RESULT/f"{n}_predictions.npz") for n in NAMES}
    out=[]
    for i,scene in enumerate(SCENES):
        mask=(tags[:,3]==2)&(tags[:,2]==i)
        ids=tags[mask,0]
        state=w["state"][mask]
        for paths,eligible in [("all",np.ones(len(ids),bool)),("clear",w["clear"][mask,0])]:
            e,inverse=np.unique(ids[eligible],return_inverse=True)
            counts=np.bincount(inverse)
            draws=np.random.default_rng(CFG["bootstrap_seed"]).multinomial(len(e),np.full(len(e),1/len(e)),CFG["bootstrap_draws"])
            norm=draws@counts
            def rmse_series(group,task,method,target,horizon):
                j=0 if target=="position" else 3
                y=state[:,horizon//5,j]
                if target=="displacement":
                    y=state[:,1,0]-state[:,0,0]
                values=[]
                for name in GROUPS[group]:
                    est=pred[name][f"{scene}/{task}/{method}/{target}/{horizon}"]
                    err=((est[eligible]-y[eligible])**2).sum(1)
                    sse=np.bincount(inverse,weights=err)
                    values.append(np.r_[np.sqrt(sse.sum()/counts.sum()),np.sqrt((draws@sse)/norm)])
                return np.mean(values,0)
            def add(a,b,op,task,target,horizon):
                q=np.quantile(op[1:],[.025,.975])
                out.append(dict(scene=scene,paths=paths,task=task,target=target,horizon=horizon,a=a,b=b,
                                rmse_difference=op[0],ci_low=q[0],ci_high=q[1],episodes=len(e),windows=eligible.sum()))
            for target in ("position","instant_velocity"):
                for a,b in [("Reference CNN","Three positions"),("Strong CNN","Three positions"),
                            ("Strong CNN","Reference CNN"),("Reference CNN","Per-frame ViT z0"),
                            ("Reference CNN","Per-frame ViT history"),("Per-frame ViT history","Three positions"),
                            ("Per-frame ViT history","Per-frame ViT z0"),
                            ("Reference + motion head","Reference CNN"),("Strong + motion head","Strong CNN")]:
                    def val(group):
                        return rmse_series(group,"state","mlp",target,0)
                    add(a,b,val(a)-val(b),"state",target,0)
                for a in list(GROUPS)[:-1]:
                    delta=rmse_series(a,"state","mlp",target,0)-rmse_series(a,"state","ridge",target,0)
                    add(a+" MLP",a+" ridge",delta,"probe type",target,0)
            if paths=="all":
                for g in ("Reference CNN","Strong CNN","Per-frame ViT z0","Reference + motion head","Strong + motion head"):
                    for horizon in (5,25):
                        for target in ("position","instant_velocity"):
                            delta=(rmse_series(g,"rollout","mlp",target,horizon)-
                                   rmse_series(g,"future_encoder","mlp",target,horizon))
                            add(g+" rollout",g+" encoded future",delta,"rollout gap",target,horizon)
                for g in GROUPS:
                    if g!="Three positions":
                        delta=(rmse_series(g,"direct","mlp","displacement",5)-
                               rmse_series("Three positions","direct","mlp","displacement",5))
                        add(g,"Three positions",delta,"direct","displacement",5)
    pd.DataFrame(out).to_csv(RESULT/"paired_intervals.csv",index=False)


def figures(p,r):
    state=p[(p.task=="state")&(p.paths=="all")&(p.method!="finite_difference")]
    groups=list(GROUPS)[:-1]
    fig,axes=plt.subplots(2,2,figsize=(12,7.8),layout="constrained",sharey=True)
    for row,scene in enumerate(SCENES):
        for col,target in enumerate(("position","instant_velocity")):
            ax=axes[row,col]
            data=state[(state.scene==scene)&(state.target==target)]
            for j,g in enumerate(groups):
                for method,marker,off in [("ridge","o",-.12),("mlp","s",.12)]:
                    z=data[(data.group==g)&(data.method==method)]
                    vals=z.rmse_2d.to_numpy()
                    ax.scatter(vals,np.full(len(vals),j+off),color=COLORS[g],alpha=.4,s=20)
                    ax.scatter(vals.mean(),j+off,marker=marker,facecolors=COLORS[g] if method=="mlp" else "white",
                               edgecolor=COLORS[g],s=50,zorder=4,label=method if j==0 else None)
            if col==1:
                fd=p[(p.scene==scene)&(p.paths=="all")&(p.method=="finite_difference")].rmse_2d.iloc[0]
                ax.axvline(fd,c="#666",linestyle=":",label="Finite difference")
            ax.set(title=f"{scene.replace('_',' ')} · {target.replace('_',' ')}",xlabel="2D RMSE (px)" if col==0 else "2D RMSE (px/step)")
            ax.set_yticks(range(len(groups)),groups)
            ax.grid(axis="x",alpha=.2)
            ax.legend(fontsize=8)
    axes[0,0].invert_yaxis()
    fig.savefig(RESULT/"state_probes.png",dpi=165); plt.close(fig)
    fig,axes=plt.subplots(2,4,figsize=(15,7.1),layout="constrained")
    for i,sc in enumerate(SCENES):
        for g in ["Reference CNN","Strong CNN","Per-frame ViT z0","Reference + motion head","Strong + motion head"]:
            v=r[(r.group==g)&(r.scene==sc)&(r.paths=="all")].groupby("horizon").mean(numeric_only=True)
            for col,key in enumerate(("top1_within","nmse_between_episodes")):
                axes[i,col].plot(v.index,v[key]*(100 if col==0 else 1),".-",color=COLORS[g],label=g)
            for col,target in [(2,"position"),(3,"instant_velocity")]:
                for source,style in [("rollout","-"),("future_encoder",":")]:
                    vals=p[(p.group==g)&(p.scene==sc)&(p.paths=="all")&(p.task==source)&(p.method=="mlp")&
                           (p.target==target)].groupby("horizon").rmse_2d.mean()
                    axes[i,col].plot(vals.index,vals,style,color=COLORS[g],lw=1.6)
        for j,title in enumerate(["Within-scene top-1 (%)","Within-scene NMSE¹","Position RMSE (px)","Velocity RMSE (px/step)"]):
            axes[i,j].set(title=title if i==0 else "",xlabel="Environment steps",xticks=[5,10,15,20,25])
            axes[i,j].grid(alpha=.2)
        axes[i,0].set_ylabel(sc.replace("_"," "))
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="outside lower center",ncol=5,fontsize=9)
    fig.suptitle("Solid = rollout   ·   Dotted = encoding of observed future   ·   ¹Different-episode normalization",fontsize=12)
    fig.savefig(RESULT/"horizons.png",dpi=165); plt.close(fig)


def comparison(p,r):
    rows=[]
    for (group,scene),f in p[p.paths=="all"].groupby(["group","scene"],sort=False):
        row=dict(group=group,scene=scene,seeds=f.model.nunique())
        for target in ["position","recent_velocity","earlier_velocity","instant_velocity","previous_action"]:
            for method in ["ridge","mlp"]:
                q=f[(f.task=="state")&(f.target==target)&(f.method==method)]
                for metric in ("rmse_2d","r2"):
                    row[f"{target}_{method}_{metric}"]=q[metric].mean()
        row["direct_5_rmse"]=f[(f.task=="direct")&(f.method=="mlp")].rmse_2d.mean()
        for horizon in (5,25):
            v=r[(r.group==group)&(r.scene==scene)&(r.paths=="all")&(r.horizon==horizon)]
            row[f"within_top1_{horizon}"]=v.top1_within.mean()
            for target in ("position","instant_velocity"):
                row[f"rollout_{target}_{horizon}_rmse"]=f[(f.task=="rollout")&(f.method=="mlp")&
                                                           (f.target==target)&(f.horizon==horizon)].rmse_2d.mean()
        rows.append(row)
    pd.DataFrame(rows).to_csv(RESULT/"comparison.csv",index=False)


def decoded_displacement():
    # Difference two outputs of the same frozen position probe. Neither endpoint uses a true position.
    w=np.load(RESULT/"test_targets.npz")
    rows=[]
    for name in CFG["models"]:
        with np.load(RESULT/f"{name}_predictions.npz") as pred:
            for i,scene in enumerate(SCENES):
                loc=w["scene"]==i
                y=w["state"][loc,1,0]-w["state"][loc,0,0]
                key=f"{scene}/state/mlp/position/0"
                now=pred[key]
                for kind,estimate in [("rollout",pred[f"{scene}/rollout/mlp/position/5"]-now),
                                      ("observed_future",pred[f"{scene}/future_encoder/mlp/position/5"]-now),
                                      ("direct",pred[f"{scene}/direct/mlp/displacement/5"])]:
                    for path,m in [("all",np.ones(len(y),bool)),("clear",w["clear"][loc,1])]:
                        rows.append(dict(model=name,group=NAMES[name],scene=scene,source=kind,paths=path,
                                         windows=m.sum(),rmse_2d=np.sqrt(((estimate[m]-y[m])**2).sum(1).mean())))
    pd.DataFrame(rows).to_csv(RESULT/"decoded_displacement.csv",index=False)


def previous_baseline():
    file=KIN/"five-step-predictions.csv.gz"
    if not file.exists():
        return
    old=pd.read_csv(file)
    w=pd.read_csv(RESULT/"windows.csv.gz").query("split == 2")
    df=w.merge(old,on=["episode","t"],how="left",validate="one_to_one")
    assert len(df)==1332 and df.mlp_frames_dx.notna().all()
    results=[]
    for (scene,paths),group in [( (s,k),g if k=="all" else g[g.wall_clear==1])
                                for s,g in df.groupby("scene_y") for k in ("all","clear")]:
        y=group[["actual_dx","actual_dy"]].to_numpy()
        for source in ("mlp_frames","mlp_extra","linear_frames","linear_extra"):
            pred=group[[source+"_dx",source+"_dy"]].to_numpy()
            if np.isfinite(pred).all():
                results.append(dict(scene=scene,paths=paths,source=source,windows=len(y),
                                    rmse_2d=np.sqrt(((y-pred)**2).sum(1).mean())))
    pd.DataFrame(results).to_csv(RESULT/"previous_displacement_matched.csv",index=False)


if __name__=="__main__":
    p,r=collect()
    comparison(p,r)
    bootstrap()
    decoded_displacement()
    previous_baseline()
    figures(p,r)
