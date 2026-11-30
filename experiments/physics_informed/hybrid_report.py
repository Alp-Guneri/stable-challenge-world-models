"""Generate live and final reports for the hybrid and ensemble campaign."""
import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from hybrid_campaign import CONFIG, LOGS, NAMES, REPORT, STEPS, WORK, folder
from numerical_calibration import Measurement, NUM_WORK
from numerical_measurement import bootstrap
from proxy_runs import REPORT as PROXY
from shared import STAGE, write_json

OUT = REPORT/"report"
FIELDS = ["top1","top1_within","motion_r2","nmse","action_top1","action_mrr",
          "encoded_position_mlp_rmse","encoded_velocity_mlp_rmse","predicted_position_mlp_rmse",
          "predicted_velocity_mlp_rmse","predicted_displacement_mlp_rmse"]
CONTROLS = {"F5":"campaign-stage6-final","G5":"campaign-stage7","G6":"campaign-stage7","G2":"campaign-stage7",
            "F4":"campaign-stage6-final","nce8_s0":"campaign-stage6"}
MATCH = {"H1":["G5"],"H2":["G6"],"H3":["H1","H2","G5","G6"],"H4":["F5"],"H5":["F5"],
         "S1":["nce8_s0"],"S2":["S1"],"S3":["S2","G5"]}


def meta(path):
    for attempt in range(3):
        try:
            return json.loads(path.read_text())
        except FileNotFoundError:
            return {}
        except OSError as error:
            if error.errno not in (116,521) or attempt==2:
                raise
            # The shared filesystem may momentarily return a stale handle during an atomic replace.
            time.sleep(.1)


def records(path):
    rows=[]
    if path.is_file():
        for line in path.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # a concurrent training write may be mid-line
    return rows


def live():
    data=[]
    all_gpu={}
    traces={}
    for node in CONFIG["allocation"]:
        path=LOGS/f"{node}-gpu.csv"
        if path.is_file() and path.stat().st_size:
            gpu=pd.read_csv(path,header=None,names=["time","gpu","utilization","vram_mib","total_mib"])
            gpu["node"]=node
            all_gpu[node]=gpu
    for name in NAMES:
        launch=meta(LOGS/f"{name}-launch.json")
        run=folder(name)
        recent=records(run/"live-throughput.jsonl")
        traces[name]=recent
        cfg=meta(run/"config.json")
        host=launch.get("host")
        node_state=meta(LOGS/f"{host}-training.json") if host else {}
        step=recent[-1]["updates"] if recent else 0
        if (run/f"step_{STEPS[-1]:05d}"/"training.ckpt").is_file():
            step=STEPS[-1]
        rate=float("nan")
        loader_overhead=float("nan")
        elapsed=float("nan")
        if recent:
            end=recent[-1]["epoch_seconds"]
            if step<STEPS[-1] and node_state.get("results",{}).get(name) is None:
                window=[x for x in recent if x["epoch_seconds"]>=end-125]
            else:
                window=recent
            start=window[0]
            elapsed=end-recent[0]["epoch_seconds"]
            if end>start["epoch_seconds"]:
                rate=(step-start["updates"])/(end-start["epoch_seconds"])
            compute=sum(x["batch_seconds"] for x in window)
            interbatch=sum(x["interbatch_seconds"] for x in window)
            loader_overhead=interbatch/max(interbatch+compute,1e-12)
        if name in node_state.get("results",{}):
            state="complete" if node_state["results"][name]==0 else f"failed ({node_state['results'][name]})"
        else:
            state="training" if recent else "starting" if launch else "waiting"
        data.append(dict(model=name,node=host,slurm_job=launch.get("job"),step_id=launch.get("slurm_step"),
                         pid=launch.get("pid"),cpus=" ".join(map(str,launch.get("cpus",[]))),status=state,
                         updates=step,updates_per_second=rate,interbatch_fraction=loader_overhead,
                         peak_allocation_mib=max((x["peak_allocated_mib"] for x in recent),default=np.nan),
                         training_minutes=cfg.get("train_seconds",elapsed)/60,
                         eta_minutes=(STEPS[-1]-step)/rate/60 if rate>0 else np.nan))
    progress=pd.DataFrame(data)
    progress.to_csv(OUT/"progress.csv",index=False)
    pd.DataFrame([dict(node=k,gpu=v.gpu.iloc[-1],mean_recent_utilization=v.utilization.tail(12).mean(),
                       current_vram_mib=v.vram_mib.iloc[-1],peak_vram_mib=v.vram_mib.max(),
                       vram_total_mib=v.total_mib.iloc[-1],aggregate_updates_per_second=progress.loc[
                           (progress.node==k)&(progress.status=="training"),"updates_per_second"].sum())
                  for k,v in all_gpu.items()]).to_csv(OUT/"gpu_summary.csv",index=False)
    if all_gpu:
        pd.concat(all_gpu.values(),ignore_index=True).to_csv(OUT/"gpu_telemetry.csv",index=False)
    sustained=[]
    for node,allocation in CONFIG["allocation"].items():
        active=[traces[row[0]] for row in allocation["models"]]
        if any(len(trace)<2 for trace in active) or node not in all_gpu:
            continue
        start=max(trace[0]["epoch_seconds"] for trace in active)+60
        end=start+120
        if min(trace[-1]["epoch_seconds"] for trace in active)<end:
            continue
        rates=[]
        for trace in active:
            times=[r["epoch_seconds"] for r in trace]
            first,last=np.interp([start,end],times,[r["updates"] for r in trace])
            rates.append((last-first)/120)
        timeline=pd.to_datetime(all_gpu[node].time).dt.tz_localize("America/New_York").map(lambda t:t.timestamp())
        samples=all_gpu[node][(timeline>=start)&(timeline<=end)]
        sustained.append(dict(node=node,gpu=all_gpu[node].gpu.iloc[0],start_epoch=start,
                              models="+".join(row[0] for row in allocation["models"]),
                              aggregate_updates_per_second=sum(rates),
                              utilization_mean=samples.utilization.mean(),peak_vram_mib=samples.vram_mib.max(),
                              samples=len(samples)))
    if sustained:
        pd.DataFrame(sustained).to_csv(OUT/"sustained_compute.csv",index=False)
    return progress


def extra_episodes():
    paths={p.name:p for p in (WORK/"evaluation/confirm").glob("*") if (p/"evaluation.json").is_file()}
    if not paths:
        return pd.DataFrame()
    base=STAGE.parent/"proxy_calibration/standardized/confirm/F5_24576"
    paths["F5_24576"]=base
    with np.load(base/"details.npz") as cached:
        base_draws=bootstrap(cached["episode"],cached["scene"],{"top1":cached["retrieval_hits"]})["top1"]
    rows=[]
    for tag,path in paths.items():
        df=pd.read_csv(path/"metrics.csv").query("paths=='all'")
        pooled=df.query("scene=='pooled'")
        with np.load(path/"details.npz") as cached:
            drawn=bootstrap(cached["episode"],cached["scene"],{"top1":cached["retrieval_hits"]})["top1"]
        lo,hi=np.quantile(drawn-base_draws,[.025,.975])
        rows.append(dict(model=tag,top1=pooled.top1.mean(),late_top1=pooled.query("horizon>=20").top1.mean(),
                         action_top1=pooled.action_top1.mean(),delta_retrieval_low95=lo,delta_retrieval_high95=hi,
                         green_displacement=df.query("scene=='green_maze'").predicted_displacement_mlp_rmse.mean(),
                         red_displacement=df.query("scene=='red_wall'").predicted_displacement_mlp_rmse.mean()))
    result=pd.DataFrame(rows)
    result.to_csv(OUT/"additional_episodes.csv",index=False)
    return result


def leading_ensemble_difference():
    comparisons=[]
    for split in ("screen","confirm"):
        base=WORK/"evaluation"/split
        a=base/"E6_direct"/"details.npz"
        b=base/"E1_direct"/"details.npz"
        if not all((path.parent/"evaluation.json").is_file() for path in (a,b)):
            continue
        with np.load(a) as x,np.load(b) as y:
            np.testing.assert_array_equal(x["episode"],y["episode"])
            np.testing.assert_array_equal(x["scene"],y["scene"])
            diff=x["retrieval_hits"].astype(float)-y["retrieval_hits"]
            draw=bootstrap(x["episode"],x["scene"],{"top1":diff})["top1"]
        lo,hi=np.quantile(draw,[.025,.975])
        comparisons.append(dict(split=split,top1_difference=diff.mean(),low95=lo,high95=hi))
    evidence=pd.DataFrame(comparisons)
    if not evidence.empty:
        evidence.to_csv(OUT/"ensemble_E6_vs_E1.csv",index=False)
    return evidence


def uncertainty():
    """Reuse the frozen 7-model fit. Do not fit it to any campaign data."""
    data=meta(PROXY/"numerical/calibration_fits.json")["fits"]["anchor_soft_top1"]
    coefficient=np.array(data["coefficients"])
    center=data["standardization_center"][0]
    spread=data["standardization_scale"][0]
    cov=np.asarray(data["prediction_design_covariance"])
    typical=pd.read_csv(PROXY/"numerical/typical_metric_covariance.csv",index_col=0)
    observed=pd.read_csv(PROXY/"calibration_features.csv",usecols=["id","top1"]).set_index("id")
    observed=observed.loc[meta(PROXY/"numerical/calibration_fits.json")["training_population"],"top1"]
    df=data["prediction_df"]
    from numerical_calibration import CONFIG as NUM_CONFIG
    engine=Measurement.__new__(Measurement)
    seed=NUM_CONFIG["interval_seed"]
    engine.samples=np.random.default_rng(seed).uniform(size=8192)
    engine.normal=np.random.default_rng(seed+1).normal(size=8192)
    engine.t_cache={}
    with np.load(NUM_WORK/"measurement/F5_24576/draws.npz") as d:
        baseline=d["top1"]
    def estimate(top1,detail):
        vector=np.array([1,(top1-center)/spread])
        t_scale=data["residual_scale"]*np.sqrt(1+vector@cov@vector)
        noise=typical.loc["top1","top1"]**.5
        paired=[np.nan,np.nan]
        if detail.is_file():
            with np.load(detail) as x:
                if "retrieval_hits" in x:
                    draws=bootstrap(x["episode"],x["scene"],{"top1":x["retrieval_hits"]})["top1"]
                    noise=draws.std(ddof=1)
                    paired=np.quantile(draws-baseline,[.025,.975])
        es=-.03438+1.37758*top1
        lo95,lo80,hi80,hi95,sd=engine.interval(es,t_scale,df,noise*abs(coefficient[1]/spread))
        return dict(estimated_official=es,prediction_sd=sd,low80=lo80,high80=hi80,low95=lo95,high95=hi95,
                    retrieval_difference_low95=paired[0],retrieval_difference_high95=paired[1],
                    extrapolation=not observed.min()<=top1<=observed.max())
    return estimate


def evaluation_tables(progress):
    root=WORK/"evaluation/screen"
    progress=progress.set_index("model")
    anchor=meta(PROXY/"frozen_selection.json")["normalizers"]
    rows,horizons,geometry,probes,components=[],[],[],[],[]
    if root.is_dir():
        paths={p.name:p for p in root.iterdir() if (p/"evaluation.json").is_file()}
    else:
        paths={}
    for name,stage in CONTROLS.items():
        for step in STEPS:
            tag=f"{name}_{step:05d}"
            p=STAGE.parent/stage/"evaluation/screen"/tag
            if (p/"metrics.csv").is_file():
                paths[tag]=p
    estimate=uncertainty()
    for tag,path in sorted(paths.items()):
        model=tag.split("_")[0] if not tag.startswith("nce8_") else "nce8_s0"
        step=0 if tag.endswith(("direct","equalized")) else int(tag.rsplit("_",1)[1])
        table=pd.read_csv(path/"metrics.csv")
        horizons.append(table.assign(model=tag,architecture=model,updates=step))
        subset=table.query("paths=='all'")
        pooled=subset.query("scene=='pooled'")
        score=pooled[FIELDS].mean().to_dict()
        score["blend_50_50"]=np.mean([(score[c]-anchor[c][0])/(anchor[c][1]-anchor[c][0]) for c in ["top1","motion_r2"]])
        score["late_top1"]=pooled.query("horizon>=20").top1.mean()
        for scene in ("red_wall","green_maze"):
            scene_data=subset[subset.scene==scene]
            score[scene+"_top1"]=scene_data.top1.mean()
            score[scene+"_displacement_rmse"]=scene_data.predicted_displacement_mlp_rmse.mean()
        score.update(estimate(score["top1"],path/"details.npz"))
        artifact_meta=meta(path/"evaluation.json")
        artifact=Path(artifact_meta["checkpoint"]) if artifact_meta else None
        contract=meta(artifact.parent/"submission_passed.json") if artifact else {}
        export=meta(artifact.parent/"export.json") if artifact else {}
        params=export.get("training_parameters")
        if params is None and contract.get("constituents"):
            params=sum(meta((STAGE.parent/CONTROLS[m]/"training"/m/"cnn-mlp-ref_nce8x"/
                             f"seed{1 if m=='G2' else 0}"/"step_24576/export.json")).get("training_parameters",0)
                       for m in contract["constituents"])
        duration=np.nan
        if model in NAMES:
            milestone=next((r for r in records(folder(model)/"throughput.jsonl") if r["step"]==step),{})
            duration=milestone.get("wall_seconds",np.nan)/60
        score.update(model=tag,architecture=model,updates=step,parameters=params,
                     onnx_mib=artifact.stat().st_size/2**20 if artifact and artifact.is_file() else np.nan,
                     cpu_estimated_seconds=contract.get("cpu_estimated_seconds"),training_minutes=duration,
                     artifact=str(artifact) if artifact else None,sha256=artifact_meta.get("sha256"),
                     transfer_warning=model.startswith(("S","E")),contract_passed=contract.get("contract_passed",contract.get("passed")))
        rows.append(score)
        for file,output in (("geometry.csv",geometry),("components.csv",components),("component_probes.csv",probes)):
            if (path/file).is_file():
                output.append(pd.read_csv(path/file).assign(model=tag))
        if (path/"heatmaps.png").is_file():
            shutil.copyfile(path/"heatmaps.png",OUT/f"{tag}-heatmaps.png")
    frame=pd.DataFrame(rows)
    frame.to_csv(OUT/"summary.csv",index=False)
    for key, values in (("horizons",horizons),("geometry",geometry),("structured_components",components),
                         ("structured_probes",probes)):
        if values:
            pd.concat(values,ignore_index=True).to_csv(OUT/f"{key}.csv",index=False)
    final=frame[(frame.updates==STEPS[-1])|(frame.updates==0)].set_index("model")
    contrasts=[]
    fields=["top1","late_top1","action_top1","blend_50_50","nmse","green_maze_displacement_rmse","red_wall_displacement_rmse"]
    for tag,r in final.iterrows():
        model=r.architecture
        if model in CONTROLS:
            continue
        alternatives=CONFIG["ensemble"][model] if model in CONFIG["ensemble"] else MATCH[model]
        for ref in dict.fromkeys(["F5",*alternatives]):
            control=f"{ref}_24576"
            if control in final.index:
                contrasts.append({"model":tag,"control":control,**{k:r[k]-final.loc[control,k] for k in fields}})
    pd.DataFrame(contrasts).to_csv(OUT/"matched_comparisons.csv",index=False)
    return frame,final.reset_index()


def loss_curves():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    groups=[]
    for name in NAMES:
        file=folder(name)/"logs/metrics.csv"
        if not file.is_file():
            continue
        try:
            trace=pd.read_csv(file,on_bad_lines="skip")
        except pd.errors.EmptyDataError:
            continue
        metrics=[c for c in trace if c.startswith("train/") and
                 not c.startswith(("train/grad_norm","train/step_seconds"))]
        sample=trace[["step",*metrics]].dropna(how="all",subset=metrics).iloc[::128].copy()
        groups.append(sample.assign(model=name))
    if not groups:
        return False
    data=pd.concat(groups,ignore_index=True)
    data.to_csv(OUT/"loss_curves.csv",index=False)
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout="constrained")
    for ax,metric in zip(axes,["train/loss","train/mse","train/ref/infonce"]):
        for name,trace in data.groupby("model"):
            col=metric if trace[metric].notna().any() else "train/infonce"
            ax.plot(trace.step,trace[col],label=name,alpha=.8)
        ax.set_title(metric.replace("train/",""))
        ax.set_xlabel("Optimizer updates")
        ax.grid(alpha=.15)
    axes[0].legend(ncols=2,fontsize=8)
    fig.savefig(OUT/"loss_curves.png",dpi=125)
    plt.close(fig)
    return True


def horizon_plot(latest):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    all_horizons=pd.read_csv(OUT/"horizons.csv")
    candidates=latest[~latest.architecture.isin(CONTROLS)].sort_values("top1",ascending=False)
    shortlist=["F5_24576",*candidates.model.head(4)]
    if len(shortlist)==1:
        return False
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout="constrained")
    for row,(scene,title) in enumerate((("green_maze","Green maze"),("red_wall","Red wall"))):
        for col,(metric,measure) in enumerate((("top1","Retrieval Top-1"),("predicted_displacement_mlp_rmse","Displacement RMSE (px)"))):
            ax=axes[row,col]
            for name in shortlist:
                df=all_horizons[(all_horizons.model==name)&(all_horizons.scene==scene)&(all_horizons.paths=="all")]
                ax.plot(df.horizon,df[metric],marker="o",label=name)
            ax.set_title(f"{title} · {measure}")
            ax.set_xlabel("Forecast horizon in environment steps")
            ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8)
    fig.savefig(OUT/"forecast_horizons.png",dpi=125)
    plt.close(fig)
    return True


def render():
    OUT.mkdir(parents=True,exist_ok=True)
    progress=live()
    summary,latest=evaluation_tables(progress)
    curves=loss_curves()
    extra=extra_episodes()
    leading_difference=leading_ensemble_difference()
    horizon=horizon_plot(latest)
    complement_file=WORK/"ensembles/complementarity.csv"
    complement=pd.DataFrame()
    if complement_file.is_file():
        shutil.copyfile(complement_file,OUT/"ensemble_complementarity.csv")
        report=pd.read_csv(complement_file).query("scene=='pooled'")
        complement=report.groupby("model",as_index=False)[["any_constituent_correct","constituent_disagreement",
                    "recovered_when_all_constituents_miss","missed_when_some_constituent_correct","ensemble_top1"]].mean()
    def table(frame):
        return frame.round(5).to_html(index=False,border=0,na_rep="—",classes="data")
    final_training=summary.query("architecture in @NAMES and updates==24576")
    ensembles=summary[summary.architecture.isin(CONFIG["ensemble"])]
    trained=summary[summary.architecture.isin(NAMES)]
    complete=(len(final_training)==8 and len(trained)==32 and len(ensembles)==14
              and all((WORK/"evaluation/screen"/tag/"diagnostic.json").is_file()
                      for tag in [*trained.model,*ensembles.model])
              and all((WORK/"evaluation/screen"/f"{name}_{step:05d}"/"structured.json").is_file()
                      for name in ("S1","S2","S3") for step in STEPS))
    f5=latest.set_index("model").loc["F5_24576"]
    new=latest[~latest.architecture.isin(CONTROLS)].sort_values("top1",ascending=False)
    best=new.iloc[0] if len(new) else None
    outcome="Training and screening are in progress."
    if best is not None:
        outcome=(("Best final result" if complete else "Best completed screening result")+
                 f" is {best.model} at {best.top1:.2%} retrieval. F5 scores {f5.top1:.2%}.")
    if complete:
        supported=new[(new.top1>f5.top1)&(new.retrieval_difference_low95>0)&
                      (new.green_maze_displacement_rmse<=f5.green_maze_displacement_rmse+.25)&
                      (new.red_wall_displacement_rmse<=f5.red_wall_displacement_rmse+.25)]
        if len(supported):
            outcome+=" Local shortlist "+", ".join(supported.model.tolist())+"."
        outcome+=" Keep F5's 1.139752 as the strongest official result."
    cols=["model","updates","parameters","top1","estimated_official","low95","high95","action_top1","late_top1",
          "green_maze_displacement_rmse","red_wall_displacement_rmse","onnx_mib","cpu_estimated_seconds",
          "training_minutes","extrapolation"]
    sections=[]
    observations=[]
    for name,control in [("H1","F5"),("H2","F5"),("H3","F5"),("S1","F5"),("S2","S1"),("S3","S2"),("H4","F5"),("H5","F5")]:
        values=latest.set_index("model")
        if {f"{name}_24576",f"{control}_24576"}<=set(values.index):
            a,b=[values.loc[f"{m}_24576"] for m in (name,control)]
            sections.append(f"<li>{name} compared with {control}: {100*(a.top1-b.top1):+.2f} pp retrieval, "
                            f"{a.green_maze_displacement_rmse-b.green_maze_displacement_rmse:+.3f} px green "
                            f"displacement RMSE.</li>")
    if complete:
        rows=latest.set_index("model")
        f5_top=rows.loc["F5_24576","top1"]
        best_hybrid=max(("H1","H2","H3"),key=lambda key:rows.loc[f"{key}_24576","top1"])
        best_structured=max(("S1","S2","S3"),key=lambda key:rows.loc[f"{key}_24576","top1"])
        observations.extend([f"{best_hybrid} leads the conditioning combinations on pooled retrieval.",
                             f"{best_structured} leads the structured family on pooled retrieval.",
                             "Use the matched physical metrics and paired intervals when deciding whether any difference warrants "
                             "an ablation. These single-seed results leave training seed variability unresolved."])
        if rows.loc[f"{best_hybrid}_24576","top1"]>f5_top:
            observations.append("For a replicated hybrid improvement, isolate the latent action affine and the hidden conditioning site.")
        if rows.loc[f"{best_structured}_24576","top1"]>f5_top:
            observations.append("For a replicated structured improvement, separate the spatial representation choices from the predictor "
                                "heads and the structured regularization.")
        if rows.loc["H5_24576","top1"]>f5_top:
            observations.append("For a replicated H5 improvement, separate the effect of 512D latents from the larger predictor.")
    heatp=sorted(OUT.glob("*-heatmaps.png"))
    heat="".join(f'<p>{p.stem}</p><img src="{p.name}" alt="Structured position heatmaps">' for p in heatp[-3:])
    gpu=pd.read_csv(OUT/"gpu_summary.csv") if progress.node.notna().any() else pd.DataFrame()
    sustained=pd.read_csv(OUT/"sustained_compute.csv") if (OUT/"sustained_compute.csv").is_file() else pd.DataFrame()
    diag_links=" · ".join(f'<a href="{x.name}">{x.stem.replace("_"," ")}</a>' for x in
                         [OUT/"structured_components.csv",OUT/"structured_probes.csv",OUT/"geometry.csv"] if x.is_file())
    probe_table=pd.DataFrame()
    if (OUT/"structured_probes.csv").is_file():
        records_ = pd.read_csv(OUT/"structured_probes.csv")
        p_only=records_[(records_.component=="p")&(records_.target=="position")&(records_.horizon==25)
                        &records_.model.str.endswith("_24576")]
        if not p_only.empty:
            probe_table=p_only.pivot(index=["model","scene"],columns="phase",values="rmse_2d").reset_index()
    content=f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Hybrid world models and ensembles</title><style>
body{{font:16px/1.5 system-ui,sans-serif;background:#edf2f0;color:#192b26;margin:0}}main{{max-width:1350px;margin:auto;padding:28px}}header,section{{padding:24px;border-radius:12px;margin:16px 0;background:#fff}}header{{background:#163f36;color:white}}.scroll{{overflow:auto}}table{{border-collapse:collapse;font-size:.86rem;text-align:right;width:100%}}th,td{{padding:6px 8px;border-bottom:1px solid #daebe3;white-space:nowrap}}tr:nth-child(even){{background:#f5f9f6}}img{{max-width:100%;display:block}}a{{color:#19614e}}
</style><main><header><h1>Hybrid world models and ensembles</h1><p>{outcome}</p><p>Final training checkpoints screened {len(final_training)}/8 · CPU ensembles screened {len(ensembles)}/14</p></header>
<section><h2>Final checkpoint and ensemble comparison</h2><div class="scroll">{table(latest.sort_values("top1",ascending=False)[cols])}</div>
<p>Higher Top-1, action ranking and late retrieval are better. Displacement is in pixels. Frozen calibration intervals use the previous weakly anchored fit. Transfer uncertainty is greater for the structured models and ensembles. Host CPU timing is an estimate for the evaluation workload.</p>
<p><a href="summary.csv">All milestones and controls</a> · <a href="horizons.csv">Per-horizon and environment metrics</a> · <a href="matched_comparisons.csv">Matched differences</a></p>
{('<img src="forecast_horizons.png" alt="Retrieval and displacement by environment and forecast horizon">' if horizon else '')}</section>
<section><h2>Architecture comparisons</h2><ul>{''.join(sections)}</ul>
{(''.join(f'<p>{statement}</p>' for statement in observations))}
<p>H3 has one action affine at the input, one state and scene affine before the first GELU, and one scene affine after the second GELU. The three structured runs share the same encoder branches and loss. Each ensemble is compared with F5 and each constituent in the matched differences table. Relative retrieval lift measures whether the concatenation helps, and physical readout errors test whether the gain transfers beyond latent retrieval.</p>
<p>Technical ensemble checks cover the combined graph and output parity. The published rules describe the single ONNX contract and allowed data. They do not explicitly address independently trained branches. Organizer eligibility therefore remains unconfirmed.</p></section>
{('<section><h2>Ensemble complementarity</h2><p>Disagreement is the fraction of queries where at least one constituent is right and at least one is wrong. The recovery column counts queries won by the merged embedding when all individual embeddings miss. Neither column is a hidden score estimate.</p><div class="scroll">'+table(complement)+'</div><p><a href="ensemble_complementarity.csv">Breakdown by environment and horizon</a></p></section>' if not complement.empty else '')}
{('<section><h2>E6 versus the smaller E1</h2><p>Effect of adding the second F5 seed to the F5 and G5 concatenation. Paired intervals are exploratory.</p><div class="scroll">'+table(leading_difference)+'</div></section>' if not leading_difference.empty else '')}
{('<section><h2>Additional episodes for the top CPU ensembles</h2><p>These episodes were already inspected in earlier work. Paired intervals are exploratory and hold the retrieval candidate pools fixed.</p><div class="scroll">'+table(extra)+'</div><p><a href="additional_episodes.csv">Additional episode metrics</a></p></section>' if not extra.empty else '')}
<section><h2>Training and compute</h2><div class="scroll">{table(progress)}</div><div class="scroll">{table(gpu)}</div>
<p><a href="launch_manifest.json">Launch commands and matched recipe audit</a> · <a href="gpu_telemetry.csv">Raw allocation telemetry</a></p>
{('<h3>Two-minute simultaneous-process sample</h3><div class="scroll">'+table(sustained)+'</div>' if not sustained.empty else '')}
{('<img src="loss_curves.png" alt="Loss curves by training update"><p><a href="loss_curves.csv">Sampled training loss data</a></p>' if curves else '')}</section>
<section><h2>Structured diagnostics</h2><p>{diag_links}</p>
{('<p>Position-only readout at +25. The same ridge probe is applied to the encoded target and the predicted position branch. A gap indicates that a representation with decodable spatial information can still forecast it poorly.</p><div class="scroll">'+table(probe_table)+'</div>' if not probe_table.empty else '')}
{heat}</section>
<section><h2>Reproduction</h2><p><a href="../README.md">Configurations, controls and commands</a></p></section></main></html>"""
    tmp=OUT/"findings.partial"
    tmp.write_text(content)
    tmp.replace(OUT/"findings.html")
    write_json(OUT/"status.json",{"final_models_screened":len(final_training),"ensembles_screened":len(ensembles),
                                 "complete":bool(complete),"outcome":outcome,"updated":time.time()})
    print(outcome,flush=True)
    return complete


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--follow",action="store_true")
    args=parser.parse_args()
    while not render() and args.follow:
        time.sleep(90)
