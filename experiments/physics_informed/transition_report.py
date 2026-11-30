"""Summarize matched transition experiments and paired physical diagnostics."""
import hashlib
import os
import shutil
from functools import lru_cache
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hybrid_campaign import LOGS, NAMES, REPORT, ROOT, SMOKES, STEPS, WORK, folder
from hybrid_report import FIELDS, live, meta, records, uncertainty
from numerical_measurement import bootstrap
from paired import paired_intervals
from proxy_runs import REPORT as PROXY
from shared import STAGE, write_json

OUT = REPORT / "report"
HISTORY = STAGE.parent / "hybrid_structured"
ARCHIVE = STAGE.parent / "structured_diagnostics"
FINAL = STEPS[-1]
DIAGNOSTIC_TABLES = ("interventions", "paired_intervals", "component_probes", "component_scales",
                     "contrastive_geometry", "position_sensitivity", "gradient_norms", "development_losses")
SCREEN = {"F5": STAGE.parent / "campaign-stage6-final/evaluation/screen/F5_24576",
          "E6_direct": HISTORY / "evaluation/screen/E6_direct",
          **{n:HISTORY / "evaluation/screen" / f"{n}_24576" for n in ("S1","S2","S3")}}
EXTRA = {"F5": STAGE.parent / "proxy_calibration/standardized/confirm/F5_24576",
         "E6_direct": HISTORY / "evaluation/confirm/E6_direct",
         "S3":WORK / "evaluation/confirm/S3_24576"}


def diagnostics(name):
    return (WORK/"diagnostics" if name in NAMES else ARCHIVE) / name


def position_cache(name):
    return WORK/"diagnostics"/name/"position_readout_errors.npz"


def locations(split):
    if split == "screen":
        yield from ((n,FINAL if n!="E6_direct" else None,p) for n,p in SCREEN.items())
        for n in ("S3","F5"):
            for step in STEPS[:-1]:
                yield n,step,SCREEN[n].parent/f"{n}_{step:05d}"
        for n in NAMES:
            for step in STEPS:
                yield n,step,WORK/"evaluation/screen"/f"{n}_{step:05d}"
    else:
        yield from ((n,FINAL if n!="E6_direct" else None,p) for n,p in EXTRA.items())
        for n in NAMES:
            yield n,FINAL,WORK/"evaluation/confirm"/f"{n}_{FINAL}"


def summarize():
    anchor=meta(PROXY/"frozen_selection.json")["normalizers"]
    estimate=uncertainty()
    summary, horizon, geometry = [], [], []
    for split in ("screen","confirm"):
        for n, step, path in locations(split):
            evaluation=meta(path/"evaluation.json")
            if not evaluation:
                continue
            table=pd.read_csv(path/"metrics.csv")
            horizon.append(table.assign(model=n,updates=step,split=split))
            all_paths=table.query("paths=='all'")
            pooled=all_paths.query("scene=='pooled'").sort_values("horizon")
            values=pooled[FIELDS].mean().to_dict()
            values["blend_50_50"]=np.mean([(values[f]-anchor[f][0])/(anchor[f][1]-anchor[f][0])
                                           for f in ("top1","motion_r2")])
            values["late_top1"]=pooled.query("horizon>=20").top1.mean()
            for env in ("red_wall","green_maze"):
                scoped=all_paths[all_paths.scene==env]
                values[env+"_top1"]=scoped.top1.mean()
                values[env+"_displacement_rmse"]=scoped.predicted_displacement_mlp_rmse.mean()
            for k in (5,25):
                values[f"position_plus{k}_full_mlp"]=pooled.loc[pooled.horizon==k,"predicted_position_mlp_rmse"].iloc[0]
            values.update(estimate(values["top1"],path/"details.npz") if split=="screen" else {})
            artifact=Path(evaluation["checkpoint"])
            contract=meta(artifact.parent/"submission_passed.json")
            export=meta(artifact.parent/"export.json")
            progress=records(folder(n)/"throughput.jsonl") if n in NAMES else []
            milestone=next((i for i in reversed(progress) if i["step"]==step),{})
            end=meta(artifact.parent.parent/"done.json")
            values.update(model=n,updates=step,split=split,onnx_mib=artifact.stat().st_size/2**20,
                          artifact=str(artifact),onnx_sha256=evaluation["sha256"],parameters=export.get("training_parameters"),
                          cpu_estimated_seconds=contract.get("cpu_estimated_seconds"),contract_passed=contract.get("contract_passed"),
                          training_minutes=milestone.get("wall_seconds",end.get("train_seconds",np.nan))/60,
                          tag=str(path),steps_per_second=milestone.get("steps_per_second",np.nan),
                          peak_allocated_mib=milestone.get("peak_allocated_mib",np.nan),
                          peak_reserved_mib=milestone.get("peak_reserved_mib",np.nan))
            if step == FINAL and split == "screen":
                d=diagnostics(n)
                if (d/"replay.json").is_file() and (d/"interventions.csv").is_file() and n!="F5":
                    x=pd.read_csv(d/"interventions.csv").query("scene=='pooled' and paths=='all'")
                    for mode in ("A0","B1","B2_p","B2_v"):
                        t=x[x.intervention==mode].set_index("horizon")
                        for k in (5,25):
                            values[f"{mode}_position_plus{k}_position_ridge"]=t.loc[k,"position_position_only_ridge_rmse"]
                    if position_cache(n).is_file():
                        with np.load(position_cache(n)) as z:
                            values["encoded_position_position_ridge"]=np.sqrt(z["encoded"].mean(0)).mean()
                    else:
                        p=pd.read_csv(d/"component_probes.csv").query("readout=='p' and scene=='pooled'")
                        values["encoded_position_position_ridge"]=p.encoded_ridge_position_rmse.mean()
                    comp=pd.read_csv(d/"component_scales.csv").query("component=='p' and scene=='pooled'")
                    values["position_update_cosine"]=comp.change_cosine.mean()
                    values["position_update_norm_ratio"]=comp.update_norm_ratio.mean()
            summary.append(values)
            for file in ("geometry.csv","diagnostics.csv"):
                if (path/file).is_file():
                    geometry.append((file,pd.read_csv(path/file).assign(model=n,updates=step,split=split)))
    return pd.DataFrame(summary), horizon, geometry


@lru_cache(maxsize=1)
def archived_f5_hits():
    from analyze_structured_failure import hits
    from diagnose_structured import screen_data
    tags,_,_,_,test,_=screen_data()
    episode,_,scene=tags[test,:3].T
    with np.load(ARCHIVE/"F5/latent.npz") as z:
        result=hits(z["A0"],z["truth"],episode)
    report=pd.read_csv(SCREEN["F5"]/"metrics.csv").query("scene=='pooled' and paths=='all'").sort_values("horizon")
    np.testing.assert_allclose(result.mean(0),report.top1,atol=1e-12)
    return episode,scene,result


def paired(rows):
    table=[]
    for split in ("screen","confirm"):
        scoped=rows[rows.split==split]
        finals=scoped[scoped.updates==FINAL].set_index("model")
        for n in NAMES:
            if n not in finals.index:
                continue
            a=Path(finals.loc[n,"tag"])
            for ref in ("S3","F5","E6_direct"):
                reference=scoped[(scoped.model==ref)&((scoped.updates==FINAL)|scoped.updates.isna())]
                if reference.empty:
                    continue
                b=Path(reference.iloc[0].tag)
                with np.load(a/"details.npz") as x,np.load(b/"details.npz") as y:
                    np.testing.assert_array_equal(x["episode"],y["episode"])
                    np.testing.assert_array_equal(x["scene"],y["scene"])
                    if "retrieval_hits" in y:
                        original=y["retrieval_hits"]
                    elif ref=="F5" and split=="screen":
                        episode,scene,original=archived_f5_hits()
                        np.testing.assert_array_equal(episode,y["episode"])
                        np.testing.assert_array_equal(scene,y["scene"])
                    else:
                        raise FileNotFoundError(f"Missing retrieval hits in {b}")
                    diff=x["retrieval_hits"].astype(float)-original.astype(float)
                    samples=bootstrap(x["episode"],x["scene"],{"top1":diff})["top1"]
                lo,hi=np.quantile(samples,[.025,.975])
                table.append(dict(model=n,control=ref,split=split,scene="pooled",paths="all",horizon=0,
                                  metric="top1",delta=diff.mean(),ci_low=lo,ci_high=hi))
                table.extend(dict(model=n,control=ref,split=split,**row) for row in paired_intervals(a,b,include_pooled=True))
                if ref=="S3" and split=="screen" and position_cache(n).is_file() and position_cache(ref).is_file():
                    table.extend(position_intervals(n,ref))
    return pd.DataFrame(table)


def position_intervals(name,reference):
    with np.load(position_cache(name)) as a,np.load(position_cache(reference)) as b:
        np.testing.assert_array_equal(a["episode"],b["episode"])
        out=[]
        for scene,label in ((None,"pooled"),(0,"red_wall"),(1,"green_maze")):
            mask=a["scene"]==scene if scene is not None else np.ones(len(a["scene"]),bool)
            keys=("encoded","A0","B1")
            # Share episode draws across all models, terms and horizons for this group.
            measure={f"{side}_{key}_{k}_rmse":z[key][mask,k,None]
                     for side,z in (("x",a),("y",b)) for key in keys for k in range(5)}
            draws=bootstrap(a["episode"][mask],a["scene"][mask],measure)
            for key in keys:
                for k in range(5):
                    x=f"x_{key}_{k}_rmse"
                    y=f"y_{key}_{k}_rmse"
                    lo,hi=np.quantile(draws[x]-draws[y],[.025,.975])
                    delta=np.sqrt(measure[x].mean())-np.sqrt(measure[y].mean())
                    out.append(dict(model=name,control=reference,split="screen",scene=label,paths="all",
                                    horizon=5*(k+1),metric=f"position_only_ridge_{key}_rmse",
                                    delta=float(delta),ci_low=lo,ci_high=hi))
        return out


def shortlist(frame):
    final=frame.query("split=='screen' and updates==@FINAL and model in @NAMES").copy()
    if len(final)!=len(NAMES):
        return []
    base=frame.query("split=='screen' and model=='S3' and updates==@FINAL").iloc[0]
    suite=frame.query("split=='screen' and model=='E6_direct'").iloc[0]
    best=final.nlargest(1,"top1").model.tolist()
    acceptable=final[(final.top1>=base.top1-.005)&(final.encoded_position_mlp_rmse<=.35)]
    physical=acceptable.nsmallest(1,"green_maze_displacement_rmse").model.tolist()
    new_best=final[final.top1>suite.top1].model.tolist()
    return list(dict.fromkeys([*best,*physical,*new_best]))


def figures(rows, horizons, intervention, gradients):
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    candidates=rows.query("split=='screen' and model in @NAMES")
    if not candidates.empty:
        fig,ax=plt.subplots(figsize=(7.8,4.2),layout="constrained")
        for n,t in candidates.groupby("model"):
            t=t.sort_values("updates")
            ax.plot(t.updates,100*t.top1,marker="o",label=n)
        for label,color in (("S3","#323746"),("F5","#b45a2a"),("E6_direct","#335946")):
            control=rows.query("split=='screen' and model==@label")
            t=control[(control.updates==FINAL)|control.updates.isna()]
            if len(t):
                ax.axhline(100*t.top1.iloc[0],linestyle="--",lw=1,color=color,label=label)
            if label=="S3":
                curve=control.sort_values("updates")
                ax.plot(curve.updates,100*curve.top1,color=color,linestyle=":",lw=1)
        ax.set(xlabel="Optimizer updates",ylabel="Screening retrieval Top-1 (%)")
        ax.legend(ncol=3)
        fig.savefig(OUT/"retrieval_learning.png",dpi=155)
        plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True,layout="constrained")
    for ax,scene in zip(axes,("red_wall","green_maze")):
        t=horizons.query("split=='screen' and paths=='all' and scene==@scene")
        t=t[(t.updates==FINAL)|t.updates.isna()]
        for n,g in t.groupby("model"):
            ax.plot(g.horizon,g.predicted_displacement_mlp_rmse,label=n,marker=".")
        ax.set(title=scene.replace("_"," ").title(),xlabel="Forecast horizon (environment steps)")
    axes[0].set_ylabel("Decoded displacement RMSE (px)")
    axes[1].legend(ncol=2,fontsize=8)
    fig.savefig(OUT/"physical_horizons.png",dpi=155)
    plt.close(fig)
    if not intervention.empty:
        nrows=(len(NAMES)+1+3)//4
        fig,axes=plt.subplots(nrows,4,figsize=(12,3*nrows),sharex=True,sharey=True,layout="constrained")
        for ax,n in zip(axes.flat,("S3",*NAMES)):
            data=intervention.query("model==@n and scene=='pooled' and paths=='all'")
            for treatment,label in (("A0","Autoregressive"),("B1","Whole-state teacher forcing"),
                                    ("B2_p","Incoming position"),("B2_v","Incoming motion")):
                t=data[data.intervention==treatment]
                ax.plot(t.horizon,t.position_position_only_ridge_rmse,label=label,marker=".")
            ax.set_title(n)
            ax.set_xlabel("Horizon")
        axes.flat[len(NAMES)+1].set_axis_off()
        handles,labels=axes.flat[0].get_legend_handles_labels()
        axes.flat[len(NAMES)+1].legend(handles,labels,loc="center",fontsize=8)
        for ax in axes[:,0]:
            ax.set_ylabel("Position-only ridge RMSE (px)")
        fig.savefig(OUT/"teacher_forcing.png",dpi=155)
        plt.close(fig)
    g=gradients.query("group=='position_head'") if not gradients.empty else pd.DataFrame()
    terms=["mse_p","mse_v","mse_r","dedicated_position","infonce","mixed_mse","mixed_infonce"]
    if not g.empty:
        gradient_axes=g[g.term.isin(terms)].groupby(["model","term"]).grad_rms.mean().unstack()
        gradient_axes=gradient_axes.reindex(columns=[t for t in terms if t in gradient_axes.columns])
        fig,ax=plt.subplots(figsize=(9.4,4.5),layout="constrained")
        gradient_axes.replace(0,np.nan).plot(kind="bar",logy=True,ax=ax,width=.82)
        ax.set(xlabel="Model",ylabel="Position-head gradient RMS",title="Weighted terms on matched development batches")
        ax.legend(ncol=4,fontsize=8)
        fig.savefig(OUT/"position_head_gradients.png",dpi=155)
        plt.close(fig)
    loss=[]
    for n in NAMES:
        path=folder(n)
        files=list(path.glob("logs*/metrics.csv"))
        files.extend(path.glob("step_*/metrics.csv"))
        files.extend(path.glob("metrics.csv"))
        for csv in sorted(files,key=lambda p:p.stat().st_mtime):
            t=pd.read_csv(csv)
            if "train/loss" not in t:
                continue
            t=t.dropna(subset=["train/loss"]).assign(model=n)
            loss.append(t[["model","step","train/loss","train/mse","train/infonce"]])
    if loss:
        t=pd.concat(loss).drop_duplicates(["model","step"],keep="last")
        t["bin"]=t.step//256
        display=t.groupby(["model","bin"],as_index=False).mean(numeric_only=True)
        display.to_csv(OUT/"loss_curve_values.csv",index=False)
        fig,axes=plt.subplots(1,3,figsize=(11.5,3.6),layout="constrained")
        for ax,metric in zip(axes,("loss","mse","infonce")):
            for n,g in display.groupby("model"):
                ax.plot(g.step,g[f"train/{metric}"],label=n)
            ax.set(xlabel="Optimizer updates",ylabel=f"Weighted {metric}")
        axes[-1].legend(ncol=2)
        fig.savefig(OUT/"loss_curves.png",dpi=155)
        plt.close(fig)


def training_records():
    rows,telemetry=[],[]
    for n in NAMES:
        p=folder(n)
        launch=meta(LOGS/f"{n}-launch.json")
        smoke=meta(SMOKES/n/"passed.json")
        progress=records(p/"throughput.jsonl")
        last=progress[-1] if progress else {}
        rows.append(dict(model=n,host=launch.get("host"),job=launch.get("job"),slurm_step=launch.get("slurm_step"),
                         smoke_passed=smoke.get("contract_passed"),done=(p/"done.json").is_file(),**last))
    for p in LOGS.glob("*-gpu.csv"):
        tab=pd.read_csv(p,names=("time","gpu","utilization","used_mib","total_mib"),skipinitialspace=True)
        tab["node"]=p.stem.removesuffix("-gpu")
        telemetry.append(tab)
    summary=pd.DataFrame(rows)
    summary.to_csv(OUT/"training_progress.csv",index=False)
    if telemetry:
        tab=pd.concat(telemetry,ignore_index=True)
        tab.to_csv(OUT/"gpu_telemetry.csv",index=False)
        active=tab[tab.used_mib>350]
        gpu=active.groupby(["node","gpu"]).agg(samples=("utilization","size"),gpu_median=("utilization","median"),
                                              vram_median_mib=("used_mib","median"),vram_peak_mib=("used_mib","max")).reset_index()
        gpu.to_csv(OUT/"gpu_utilization.csv",index=False)
    return summary


def rows_text(final):
    headers=("Model","Updates","Top-1","Official estimate [95% PI]","Encoded pos.","+5 pos.","+25 pos.",
             "Velocity RMSE","Green disp.","Red disp.","ONNX MiB","Training min.")
    values=[]
    def number(row,key,digits=3,scale=1):
        return f"{row[key]*scale:.{digits}f}" if pd.notna(row.get(key)) else "—"
    for _,r in final.iterrows():
        score=f"{number(r,'estimated_official',4)} [{number(r,'low95',3)}, {number(r,'high95',3)}]"
        if bool(r.get("extrapolation",False)):
            score+="*"
        values.append((r.model,number(r,"updates",0),number(r,"top1",2,100)+"%",score,
                       number(r,"encoded_position_mlp_rmse"),number(r,"position_plus5_full_mlp"),
                       number(r,"position_plus25_full_mlp"),number(r,"predicted_velocity_mlp_rmse"),
                       number(r,"green_maze_displacement_rmse"),number(r,"red_wall_displacement_rmse"),
                       number(r,"onnx_mib",2),number(r,"training_minutes",1)))
    return headers,values


def position_table(final):
    headers=("Model","Encoded (mean)","Autoregressive +5","Autoregressive +25",
             "Teacher-forced +25","Position repaired +25","Motion repaired +25","Update cosine","Update norm ratio")
    keys=("encoded_position_position_ridge","A0_position_plus5_position_ridge","A0_position_plus25_position_ridge",
          "B1_position_plus25_position_ridge","B2_p_position_plus25_position_ridge","B2_v_position_plus25_position_ridge",
          "position_update_cosine","position_update_norm_ratio")
    values=[]
    for _,r in final[final.model.isin(("S3",*NAMES))].iterrows():
        if pd.notna(r.get(keys[0])):
            values.append((r.model,*(f"{r[k]:.3f}" if pd.notna(r.get(k)) else "—" for k in keys)))
    return headers,values


def findings(final, paired_stats, extra):
    complete=final.set_index("model")
    if not set(NAMES).issubset(complete.index):
        return ["Final results are pending. The milestone tables contain every completed screening evaluation."]
    if "A0_position_plus25_position_ridge" not in complete or complete.loc[list(NAMES),"A0_position_plus25_position_ridge"].isna().any():
        return ["All final screens are available. The matched position probes and offline interventions are still processing."]
    s=complete.loc["S3"]
    best=complete.loc[list(NAMES)].top1.idxmax()
    f=complete.loc[best]
    physical=complete.loc[list(NAMES)].green_maze_displacement_rmse.idxmin()
    t1,t2,t3,t4,t5,t6=(complete.loc[n] for n in NAMES)
    def tail(row):
        return row.A0_position_plus25_position_ridge-row.B1_position_plus25_position_ridge
    def compact(row):
        return f"{row.A0_position_plus5_position_ridge:.2f} px at +5 and {row.A0_position_plus25_position_ridge:.2f} px at +25"
    context=[
        f"T1’s stronger position term yielded {compact(t1)}. Archived S3 yielded {compact(s)} with the same probe protocol. T1 preserved full-latent encoded position ({t1.encoded_position_mlp_rmse:.3f} px versus {s.encoded_position_mlp_rmse:.3f} px), while its position component alone decoded at {t1.encoded_position_position_ridge:.3f} px versus {s.encoded_position_position_ridge:.3f} px for S3.",
        f"T2 reached {100*t2.top1:.2f}% retrieval and {t2.encoded_position_position_ridge:.3f} px position-only encoded RMSE. S3 reached {100*s.top1:.2f}% and {s.encoded_position_position_ridge:.3f} px.",
        f"The pooled +25 autoregressive minus teacher-forced position gap was {tail(s):.2f} px for S3 and {tail(t3):.2f} px for T3. Teacher-forced +25 error was {s.B1_position_plus25_position_ridge:.2f} px and {t3.B1_position_plus25_position_ridge:.2f} px, respectively.",
        f"Direct prediction alone (T5) yielded {compact(t5)}. T4 and T6, which share the balanced and mixed objectives, yielded {t4.A0_position_plus25_position_ridge:.2f} and {t6.A0_position_plus25_position_ridge:.2f} px at +25.",
        f"T4’s +25 position error was {t4.A0_position_plus25_position_ridge:.2f} px, compared with {t2.A0_position_plus25_position_ridge:.2f} px for balance alone and {t3.A0_position_plus25_position_ridge:.2f} px for mixed rollout alone.",
        f"T4 and T6 reached {100*t4.top1:.2f}% and {100*t6.top1:.2f}% retrieval. The best retrieval among the new runs was {best} at {100*f.top1:.2f}%. The best green displacement was {physical} at {complete.loc[physical,'green_maze_displacement_rmse']:.2f} px."
    ]
    if not paired_stats.empty:
        match=paired_stats.query("model==@best and split=='screen' and control=='E6_direct' and metric=='top1'")
        if len(match):
            r=match.iloc[0]
            context.append(f"Against E6 direct, {best} differed by {r.delta*100:+.2f} percentage points in screening retrieval (paired episode bootstrap 95% CI {r.ci_low*100:+.2f} to {r.ci_high*100:+.2f}).")
        match=paired_stats.query("model=='T1' and split=='screen' and control=='S3' and horizon==0 and paths=='all' and metric=='predicted_displacement_mlp_rmse'")
        env={r.scene:r for r in match.itertuples()}
        if {"red_wall","green_maze"}<=env.keys():
            difference=lambda scene: f"{env[scene].delta:+.2f} px (95% CI {env[scene].ci_low:+.2f} to {env[scene].ci_high:+.2f})"
            context.append(f"T1’s paired displacement changes against S3 were {difference('green_maze')} in green maze and {difference('red_wall')} in red wall.")
    picked=extra[extra.model.isin(NAMES)] if len(extra) else extra
    if len(picked):
        leader=picked.nlargest(1,"top1").iloc[0]
        extra_f5=extra[extra.model=="F5"].iloc[0]
        extra_ensemble=extra[extra.model=="E6_direct"].iloc[0]
        context.append(f"On the previously inspected additional episodes, {leader.model} led the evaluated new models at {leader.top1*100:.2f}% retrieval. F5 reached {extra_f5.top1*100:.2f}% and E6 direct reached {extra_ensemble.top1*100:.2f}%.")
    context.append(f"F5’s best known official score is 1.139752. The best new screening estimate is {f.estimated_official:.4f} (approximate 95% prediction interval {f.low95:.3f}–{f.high95:.3f}). The fit uses seven official models and carries extra transfer uncertainty for structured architectures.")
    def wins_both_splits(name):
        if paired_stats.empty:
            return False
        evidence=paired_stats.query("model==@name and control=='E6_direct' and metric=='top1'")
        return len(evidence)==2 and bool((evidence.ci_low>0).all())
    dual=[n for n in NAMES if wins_both_splits(n)
          and complete.loc[n,"green_maze_displacement_rmse"]<=complete.loc["F5","green_maze_displacement_rmse"]
          and complete.loc[n,"red_wall_displacement_rmse"]<=complete.loc["F5","red_wall_displacement_rmse"]]
    if dual:
        context.append(f"{', '.join(dual)} merits consideration for the remaining submission. This is single-seed local evidence, and numerical calibration remains uncertain for structured models.")
    else:
        context.append("Preserve F5’s official result and the remaining submission. The campaign provides insufficient evidence of a reproducible retrieval improvement over E6 alongside F5-level physical forecasting.")
    return context


def research_priorities(final):
    if len(final[final.model.isin(NAMES)])!=len(NAMES) or "B1_position_plus25_position_ridge" not in final:
        return []
    t=final.set_index("model")
    if t.loc[list(NAMES),"B1_position_plus25_position_ridge"].isna().any():
        return []
    return [
        ("Replicate the dedicated position term across seeds",
         "Test whether position-transition gains reproduce while retaining retrieval and position encoding.",
         f"T1 reduced +5/+25 position-only forecasting error to {t.loc['T1','A0_position_plus5_position_ridge']:.2f}/{t.loc['T1','A0_position_plus25_position_ridge']:.2f} px. S3 gave {t.loc['S3','A0_position_plus5_position_ridge']:.2f}/{t.loc['S3','A0_position_plus25_position_ridge']:.2f} px."),
        ("Test a smaller dedicated position coefficient or stop-gradient on its target, one change at a time",
         "Keep the predictor’s direct position gradient while limiting changes to the encoded position component.",
         f"T1 preserved full-latent position accuracy yet increased position-only encoded RMSE to {t.loc['T1','encoded_position_position_ridge']:.2f} px. Balanced T4 reached {t.loc['T4','encoded_position_position_ridge']:.2f} px on the same readout."),
        ("Isolate the incoming-state repair signal in the green maze",
         "Test whether targeted training on motion or position corruption lowers rollout drift while preserving single-transition accuracy.",
         f"For T1, +25 position error was {t.loc['T1','A0_position_plus25_position_ridge']:.2f} px autoregressively and {t.loc['T1','B1_position_plus25_position_ridge']:.2f} px with whole-state teacher forcing. The per-environment incoming-position and incoming-motion results show where the remaining gap arises.")
    ]


def write_provenance(rows):
    core=("experiments/ablations/train.py","experiments/physics_informed/final_candidates.py",
          "experiments/physics_informed/structured_models.py","experiments/physics_informed/transition_models.py",
          "experiments/physics_informed/configs/structured_prediction_balance.json",
          "experiments/physics_informed/configs/structured_dynamics_improvement.json")
    report_data={}
    for n in NAMES:
        p=folder(n)
        report_data[n]={"launch":meta(LOGS/f"{n}-launch.json"),"training":meta(p/"candidate-config.json"),
                        "smoke":meta(SMOKES/n/"passed.json")}
        files=rows.query("split=='screen' and model==@n")
        report_data[n]["artifacts"]=[dict(update=int(r.updates),path=r.artifact,sha256=r.onnx_sha256)
                                      for r in files.itertuples()]
        diagnostic=meta(diagnostics(n)/"provenance.json")
        if diagnostic:
            report_data[n]["final_frozen_diagnostic"]=diagnostic
    write_json(OUT/"provenance.json",dict(runs=report_data,source_sha256={
        name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in core}))


def render():
    OUT.mkdir(parents=True,exist_ok=True)
    progress=training_records()
    live()
    rows,horizon,geometry=summarize()
    rows.to_csv(OUT/"summary.csv",index=False)
    horizons=pd.concat(horizon,ignore_index=True)
    horizons.to_csv(OUT/"horizons.csv",index=False)
    for file in {name for name,_ in geometry}:
        pd.concat([table for name,table in geometry if name==file],ignore_index=True).to_csv(OUT/f"screening_{file}",index=False)
    combined={}
    for table in DIAGNOSTIC_TABLES:
        paths=[(n,diagnostics(n)/f"{table}.csv") for n in ("S3",*NAMES)]
        items=[pd.read_csv(p).assign(model=n) for n,p in paths if p.is_file()]
        combined[table]=pd.concat(items,ignore_index=True) if items else pd.DataFrame()
        if len(items):
            combined[table].to_csv(OUT/f"{table}.csv",index=False)
    for n in NAMES:
        path=WORK/"evaluation/screen"/f"{n}_{FINAL}"/"heatmaps.png"
        if path.is_file():
            shutil.copyfile(path,OUT/f"{n}_heatmaps.png")
    write_provenance(rows)
    gradients=combined["gradient_norms"]
    if not gradients.empty:
        g=gradients.query("group=='position_head'").groupby(["model","term"]).grad_rms.mean().unstack()
        g["position_to_residual_mse_gradient_rms"]=g.mse_p/g.mse_r
        g.to_csv(OUT/"position_head_gradients.csv")
    losses=combined["development_losses"]
    if not losses.empty:
        values=losses.groupby(["model","term"]).weighted_value.mean().unstack()
        values[[f"mse_{b}" for b in "pver"]].div(values["mse"],axis=0).to_csv(OUT/"component_mse_shares.csv")
        values.to_csv(OUT/"weighted_development_losses.csv")
    paired_stats=paired(rows)
    paired_stats.to_csv(OUT/"model_paired_comparisons.csv",index=False)
    final=rows[(rows.split=="screen")&((rows.updates==FINAL)|rows.updates.isna())].sort_values("top1",ascending=False)
    extra=rows.query("split=='confirm'").sort_values("top1",ascending=False)
    final.to_csv(OUT/"final_ranking.csv",index=False)
    matched_fields=["top1","blend_50_50","action_top1","nmse","encoded_position_mlp_rmse",
                    "green_maze_displacement_rmse","red_wall_displacement_rmse"]
    candidates=rows.query("split=='screen' and model in @NAMES")
    control=rows.query("split=='screen' and model=='S3'").set_index("updates")
    deltas=[{"model":r.model,"updates":int(r.updates),
             **{f"delta_{f}":r[f]-control.loc[r.updates,f] for f in matched_fields}}
             for _,r in candidates.iterrows() if r.updates in control.index]
    pd.DataFrame(deltas).to_csv(OUT/"matched_milestone_differences.csv",index=False)
    extra.to_csv(OUT/"additional_episodes.csv",index=False)
    figures(rows,horizons,combined["interventions"],gradients)
    headers,data=rows_text(final)
    position_headers,position_rows=position_table(final)
    bullets=findings(final,paired_stats,extra)
    priorities=research_priorities(final)
    priority_columns=("Proposed experiment","Hypothesis","Evidence")
    notes=[
        "All physical metrics in the main table use the standardized full-latent MLP readout. The second table uses a development-fitted position-only ridge readout per model and environment, reused for encoded targets and predicted latents. Position and displacement are in pixels. Velocity is in pixels per environment step. Displacement and encoded-position columns average the five horizon-specific 2D RMSEs.",
        "Official estimates use the frozen weakly anchored retrieval calibration. Its seven-model leave-one-out RMSE was 0.02273. The intervals describe proxy-to-official prediction uncertainty. An asterisk marks retrieval outside the calibration range.",
        "All six runs use seed 0, batch 128 and the original S3 FP32 schedule. Mixed-rollout runs share encoded targets, the action transform and the first transition, and perform four additional predictor transitions per update.",
        "The additional episodes were examined previously. Offline oracle and teacher-forced results are diagnostic and have no official-score estimates.",
        "The legacy F5 screening bundle stores physical error arrays but lacks retrieval hit flags. We reconstructed the hit flags from its archived rollout and reproduced every recorded horizon rate before pairing. Bootstrap comparisons keep the retrieval candidate pools fixed."
    ]
    markdown=["# Structured dynamics improvement","",*bullets,"","## Final screening","",
              "| "+" | ".join(headers)+" |","|"+":---|"+"---:|"*(len(headers)-1),
              *["| "+" | ".join(str(v) for v in row)+" |" for row in data],""]
    if (OUT/"sustained_compute.csv").is_file():
        sustained=pd.read_csv(OUT/"sustained_compute.csv")
        notes.append("A sustained two-minute sample measured "+", ".join(
            f"{r.models} {r.aggregate_updates_per_second:.2f} updates/s on {r.node}" for r in sustained.itertuples())+
            ". Full traces record sampled GPU utilization, VRAM and inter-batch waiting.")
    markdown.extend([item for note in notes for item in (note,"")])
    if position_rows:
        markdown.extend(["## Structured position readout","",
                         "| "+" | ".join(position_headers)+" |",
                         "|"+":---|"+"---:|"*(len(position_headers)-1),
                         *["| "+" | ".join(str(v) for v in row)+" |" for row in position_rows],""])
    if priorities:
        markdown.extend(["## Proposed follow-up experiments","",
                         "| "+" | ".join(priority_columns)+" |","|:---|:---|:---|",
                         *["| "+" | ".join(row)+" |" for row in priorities],""])
    markdown.extend(["## Figures",""])
    for image,label in (("retrieval_learning.png","Retrieval learning curves"),("physical_horizons.png","Displacement by horizon and environment"),
                        ("teacher_forcing.png","Rollout interventions"),("position_head_gradients.png","Weighted position-head gradients"),("loss_curves.png","Training loss curves")):
        if (OUT/image).is_file():
            markdown.extend([f"![{label}]({image})",""])
    markdown.extend(["## Data and reproduction","",
        "[Milestone results](summary.csv) · [Horizon and environment metrics](horizons.csv) · [Paired comparisons](model_paired_comparisons.csv) · [Matched S3 milestones](matched_milestone_differences.csv) · [Additional episodes](additional_episodes.csv) · [Throughput](training_progress.csv) · [Commands](../README.md)",""])
    (OUT/"findings.md").write_text("\n".join(markdown[:2]+[item for bullet in bullets for item in (bullet,"")]+markdown[2+len(bullets):]))
    from html import escape
    cells=lambda xs,tag:"".join(f"<{tag}>{escape(str(v))}</{tag}>" for v in xs)
    def html_table(columns, entries):
        body="".join("<tr>"+cells(row,"td")+"</tr>" for row in entries)
        return "<table><thead><tr>"+cells(columns,"th")+"</tr></thead><tbody>"+body+"</tbody></table>"
    table=html_table(headers,data)
    position_html=('<h2>Structured position readout</h2><div class="scroll">'+
                   html_table(position_headers,position_rows)+"</div>") if position_rows else ""
    imgs="".join(f'<figure><img src="{p.name}" alt="{p.stem.replace("_"," ")}"><figcaption>{p.stem.replace("_"," ").title()}</figcaption></figure>'
                 for p in [OUT/name for name in ("retrieval_learning.png","physical_horizons.png","teacher_forcing.png","position_head_gradients.png","loss_curves.png")] if p.is_file())
    text="".join(f"<p>{escape(p)}</p>" for p in bullets)
    methodology="".join(f"<p>{escape(p)}</p>" for p in notes)
    priority_html=('<h2>Proposed follow-up experiments</h2><div class="scroll">'+
                   html_table(priority_columns,priorities)+"</div>") if priorities else ""
    (OUT/"findings.html").write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Structured dynamics improvement</title><style>
body{{font:16px/1.6 system-ui,sans-serif;background:#f5f6f2;color:#20312d;margin:0}}
main{{margin:auto;max-width:1280px;padding:3rem 1.4rem}} h1{{font-size:clamp(2rem,4vw,4rem);line-height:1.08}}
h2{{margin-top:2rem}} p{{max-width:76ch}} .scroll{{overflow-x:auto}}
table{{width:100%;border-collapse:collapse;background:white;font-variant-numeric:tabular-nums}} td,th{{padding:.45rem;border-bottom:1px solid #d4ddd6;text-align:right;white-space:nowrap}}
td:first-child,th:first-child{{text-align:left}} th{{background:#dceae2}}
figure{{margin:1rem 0;padding:1rem;background:white;border-radius:.7rem}} img{{max-width:100%;height:auto}}
a{{color:#126846}}
</style><main><h1>Structured dynamics improvement</h1>{text}<h2>Final screening</h2><div class="scroll">{table}</div>
{position_html}{priority_html}<h2>Learning and forecasting</h2>{imgs}<h2>Method</h2>{methodology}
<p><a href="findings.md">Markdown</a> · <a href="summary.csv">Milestones</a> · <a href="horizons.csv">Horizon metrics</a> ·
<a href="model_paired_comparisons.csv">Paired comparisons</a> · <a href="additional_episodes.csv">Additional episodes</a></p></main></html>""")
    write_json(OUT/"status.json",dict(training_done=int(progress.done.sum()),milestones=int(len(rows.query("split=='screen' and model in @NAMES"))),
               final_diagnostics=sum((diagnostics(n)/"replay.json").is_file() for n in NAMES),shortlist=shortlist(rows)))


if __name__=="__main__":
    assert os.getenv("WM_TRANSITION_CAMPAIGN")=="1"
    render()
