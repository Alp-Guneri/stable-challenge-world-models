"""Rank controlled screening results and report paired episode uncertainty."""
import argparse
import json

import numpy as np
import pandas as pd

from shared import STAGE, write_json
from evaluate_stage import add_blend

RUNS=STAGE.parent/"campaign-stages23"
SCREEN=RUNS/"evaluation/screen"


def paired_difference(variant,baseline):
    with np.load(variant/"details.npz") as a,np.load(baseline/"details.npz") as b:
        np.testing.assert_array_equal(a["episode"],b["episode"])
        mask=a["scene"]==1
        episodes,inverse=np.unique(a["episode"][mask],return_inverse=True)
        n=np.bincount(inverse)
        draws=np.random.default_rng(281).multinomial(len(n),np.ones(len(n))/len(n),size=2000)
        counts=draws@n

        def rmse(data):
            errors=data["displacement_squared_error"][mask].astype(float)
            sums=np.column_stack([np.bincount(inverse,weights=column) for column in errors.T])
            return np.sqrt((draws@sums)/counts[:,None]).mean(1)

        return np.quantile(rmse(a)-rmse(b),[0.025,0.975])


def utilization(variant,step,metadata):
    host=metadata.get("host","")
    if not host:
        return np.nan,0
    artifact=RUNS/"training"/variant/"seed0"/f"step_{step:05d}"/"training.json"
    if not artifact.exists():
        return np.nan,0
    end=artifact.stat().st_mtime
    start=end-metadata.get("seconds",0)
    sources=[RUNS/"logs"/f"utilization-{host}.csv"]
    sources+=list((RUNS/"logs").glob(f"{variant}-*-gpu.csv"))
    samples=np.array([])
    for path in sources:
        if not path.is_file() or not path.stat().st_size:
            continue
        try:
            frame=pd.read_csv(path)
            t=pd.to_datetime(frame.iloc[:,0],format="%Y/%m/%d %H:%M:%S.%f",errors="coerce")
            numeric=pd.to_numeric(frame.iloc[:,1].str.extract(r"(\d+)",expand=False),errors="coerce")
            timezone="America/New_York"
            times=t.dt.tz_localize(timezone,ambiguous="NaT",nonexistent="NaT")
            bounds=pd.to_datetime([start,end],unit="s",utc=True).tz_convert(timezone)
            inside=numeric[times.between(*bounds)].dropna().to_numpy()
            if len(inside)>len(samples):
                samples=inside
        except (IndexError,ValueError,AttributeError,pd.errors.EmptyDataError):
            continue
    return (float(np.mean(samples)),len(samples)) if len(samples) else (np.nan,0)


def build():
    add_blend(SCREEN)
    summary=pd.read_csv(SCREEN/"summary.csv")
    scores=summary[summary.paths=="all"].set_index(["model","scene"])
    rows=[]
    sets=[]
    for directory in sorted(SCREEN.iterdir()):
        if not directory.is_dir() or not (directory/"export.json").exists() or not (directory/"evaluation.json").exists():
            continue
        name=directory.name
        meta=json.loads((directory/"export.json").read_text())
        eval_meta=json.loads((directory/"evaluation.json").read_text())
        variant,step=(name.split("_")[0],int(name.split("_")[1])) if "_" in name else (name,24000)
        model={s:scores.loc[(name,s)] for s in ("green_maze","red_wall","pooled")}
        green,red,pooled=[model[s] for s in ("green_maze","red_wall","pooled")]
        util,n=utilization(variant,step,meta)
        row=dict(model=name,variant=variant,steps=step,stage=variant[:1],blend=pooled.blend_50_50,
                 top1=pooled.top1,nmse=pooled.nmse,motion_r2=pooled.motion_r2,action_top1=pooled.action_top1,
                 green_top1=green.top1_within,green_action_top1=green.action_top1,
                 red_top1=red.top1_within,red_action_top1=red.action_top1,
                 green_displacement=green.predicted_displacement_mlp_rmse,red_displacement=red.predicted_displacement_mlp_rmse,
                 green_position=green.predicted_position_mlp_rmse,green_velocity=green.predicted_velocity_mlp_rmse,
                 green_encoded_position=green.encoded_position_mlp_rmse,green_encoded_velocity=green.encoded_velocity_mlp_rmse,
                 red_position=red.predicted_position_mlp_rmse,red_velocity=red.predicted_velocity_mlp_rmse,
                 trainable_parameters=meta.get("parameters",1486880 if variant=="R24" else np.nan),
                 seconds=meta.get("seconds",np.nan),steps_per_second=meta.get("steps_per_second",np.nan),
                 peak_mib=meta.get("peak_allocated_mib",np.nan),gpu_mean_util=util,gpu_util_samples=n,
                 onnx_mib=meta["onnx_mib"],eval_seconds=eval_meta["elapsed_seconds"])
        rows.append(row)
        sets.append(pd.read_csv(directory/"with_blend.csv").assign(model=name,variant=variant,updates=step))
    frame=pd.DataFrame(rows)
    frame["green_delta_px"]=np.nan
    frame["green_delta_percent"]=np.nan
    frame["green_velocity_delta"]=np.nan
    frame["red_displacement_delta_px"]=np.nan
    frame["top1_delta_percentage_points"]=np.nan
    frame["green_delta_ci_low"]=np.nan
    frame["green_delta_ci_high"]=np.nan
    frame["passes_guard"]=False
    frame["meaningful_win"]=False
    for idx,row in frame.iterrows():
        if row.stage not in ("E","P"):
            continue
        baseline_name=f"{row.stage}0_{row.steps:05d}"
        peers=frame[frame.model==baseline_name]
        if peers.empty:
            continue
        base=peers.iloc[0]
        delta=row.green_displacement-base.green_displacement
        lo,hi=paired_difference(SCREEN/row.model,SCREEN/baseline_name)
        guard=(row.top1>=base.top1-0.03 and row.action_top1>=base.action_top1-0.03
               and row.red_displacement<=base.red_displacement*1.05)
        win=(guard and delta<=-max(0.10,0.02*base.green_displacement) and hi<0)
        frame.loc[idx,["green_delta_px","green_delta_ci_low","green_delta_ci_high","passes_guard","meaningful_win"]]=[
            delta,lo,hi,bool(guard),bool(win)]
        frame.loc[idx,["green_delta_percent","green_velocity_delta","red_displacement_delta_px",
                       "top1_delta_percentage_points"]]=[
            100*delta/base.green_displacement,row.green_velocity-base.green_velocity,
            row.red_displacement-base.red_displacement,100*(row.top1-base.top1)]
    frame=frame.sort_values(["stage","steps","green_displacement","green_velocity","top1"],ascending=[True,True,True,True,False])
    frame["rank_at_budget"]=frame.groupby(["stage","steps"]).cumcount()+1
    frame.to_csv(RUNS/"ranked.csv",index=False)
    frame[frame.stage.isin(["P","R"])].to_csv(RUNS/"stage2-ranked.csv",index=False)
    frame[frame.stage=="E"].to_csv(RUNS/"stage3-ranked.csv",index=False)
    horizons=pd.concat(sets)
    horizons.to_csv(RUNS/"horizons.csv",index=False)
    effects=[]
    for steps in sorted(frame.steps.unique()):
        by_model=frame[frame.steps==steps].set_index("variant")
        for candidate,baseline in (("E2","E1"),("E4","E3")):
            if candidate in by_model.index and baseline in by_model.index:
                a,b=by_model.loc[candidate],by_model.loc[baseline]
                low,high=paired_difference(SCREEN/a.model,SCREEN/b.model)
                effects.append({"candidate":candidate,"baseline":baseline,"steps":steps,
                                "green_displacement_delta":a.green_displacement-b.green_displacement,
                                "ci_low":low,"ci_high":high,"green_velocity_delta":a.green_velocity-b.green_velocity,
                                "green_encoded_velocity_delta":a.green_encoded_velocity-b.green_encoded_velocity,
                                "red_displacement_delta":a.red_displacement-b.red_displacement,
                                "top1_delta_pp":100*(a.top1-b.top1)})
    if effects:
        pd.DataFrame(effects).to_csv(RUNS/"fusion-effects.csv",index=False)
    return frame


def select(frame,initial):
    picks={}
    extensions=[]
    for family in ("P","E"):
        compare=frame[(frame.stage==family)&(frame.steps==4096)]
        if not initial:
            later=frame[(frame.stage==family)&(frame.steps==8192)]
            if len(later)>=2:
                compare=later
        if compare.empty:
            continue
        baseline=compare[compare.variant==family+"0"]
        winner=compare[compare.meaningful_win]
        if not winner.empty:
            choice=winner.iloc[0]
        elif not baseline.empty:
            choice=baseline.iloc[0]
        else:
            continue
        picks[family]={"variant":choice.variant,"steps":int(choice.steps),"green_displacement":float(choice.green_displacement)}
        if initial and not baseline.empty:
            base=baseline.iloc[0]
            alternatives=compare[compare.variant!=family+"0"]
            better_rollout=alternatives.green_delta_px < -0.03
            better_velocity=(alternatives.green_delta_percent<=2)&(alternatives.green_velocity_delta<=-0.03)
            promising=alternatives[alternatives.passes_guard&(better_rollout|better_velocity)]
            if promising.empty and family=="E":
                # Test a stronger observed-state representation at a later budget even if its
                # early dynamics are weak. It must still pass the regular rollout selection.
                promising=alternatives[(alternatives.green_encoded_position<=0.85*base.green_encoded_position)&
                                       (alternatives.green_encoded_velocity<=1.05*base.green_encoded_velocity)]
                promising=promising.sort_values("green_encoded_position")
            if not promising.empty:
                extensions.append(str(promising.iloc[0].variant))
                if family=="P":
                    extensions.append("P0")
    return {"selection":picks,"extensions":extensions,
            "rule":"Mean green MLP displacement RMSE over five horizons, >=max(0.10px,2%) improvement and paired 95% CI below zero. "
                   "Pooled retrieval and action ranking within 3 percentage points and red displacement within 5% of matched control."}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial",action="store_true")
    args=parser.parse_args()
    frame=build()
    selection=select(frame,args.initial)
    write_json(RUNS/("initial_selection.json" if args.initial else "selection.json"),selection)
    print(selection)
