"""Compare Stage 4/5 results with the matched shared control using paired episodes."""
import argparse
import json

import numpy as np
import pandas as pd

from dispatch45 import RUN, SCREEN, checkpoint, name
from evaluate_stage import add_blend
from paired import ERRORS, paired_intervals
from shared import write_json

COMPARISONS = ["blend_50_50","top1","top1_within","nmse","motion_r2","action_top1",*ERRORS]


def utilization(key,details):
    start=checkpoint(key)/"training.json"
    end=start.stat().st_mtime
    seconds=details["seconds"]
    timezone="America/New_York"
    bounds=pd.to_datetime([end-seconds,end],unit="s",utc=True).tz_convert(timezone)
    best=np.array([])
    for path in (RUN/"logs").glob(f"{key[0]}-*-gpu.csv"):
        if not path.stat().st_size:
            continue
        try:
            frame=pd.read_csv(path)
            dates=pd.to_datetime(frame.iloc[:,0],format="%Y/%m/%d %H:%M:%S.%f",errors="coerce")
            dates=dates.dt.tz_localize(timezone,ambiguous="NaT",nonexistent="NaT")
            values=pd.to_numeric(frame.iloc[:,1].astype(str).str.extract(r"(\d+)",expand=False),errors="coerce")
            sample=values[dates.between(*bounds)].dropna().to_numpy()
            if len(sample)>len(best):
                best=sample
        except (IndexError,ValueError,pd.errors.EmptyDataError):
            continue
    return (float(best.mean()) if len(best) else np.nan,len(best))


def build():
    add_blend(SCREEN)
    all_scores=pd.read_csv(SCREEN/"summary.csv").query("paths=='all'").set_index(["model","scene"])
    rows=[]
    horizons=[]
    intervals=[]
    differences=[]
    for directory in sorted(SCREEN.iterdir()):
        if not (directory/"export.json").is_file() or not (directory/"evaluation.json").is_file():
            continue
        meta=json.loads((directory/"export.json").read_text())
        audit=json.loads((directory/"evaluation.json").read_text())
        variant,steps,seed=[meta[k] for k in ("variant","steps","seed")]
        key=variant,steps,seed
        label=directory.name
        control=name(("A0",steps,seed))
        if (control,"green_maze") not in all_scores.index:
            continue
        group=all_scores.loc[label]
        base=all_scores.loc[control]
        green,red,total=[group.loc[x] for x in ("green_maze","red_wall","pooled")]
        candidate_intervals=paired_intervals(directory,SCREEN/control)
        intervals.extend({**item,"model":label,"control":control,"steps":steps,"seed":seed} for item in candidate_intervals)
        ci=next(p for p in candidate_intervals if (p["scene"],p["paths"],p["horizon"],p["metric"])==
                ("green_maze","all",0,"predicted_displacement_mlp_rmse"))
        a=green.predicted_displacement_mlp_rmse
        b=base.loc["green_maze"].predicted_displacement_mlp_rmse
        red_ratio=red.predicted_displacement_mlp_rmse/base.loc["red_wall"].predicted_displacement_mlp_rmse
        blend_delta=total.blend_50_50-base.loc["pooled"].blend_50_50
        action_delta=total.action_top1-base.loc["pooled"].action_top1
        passed=(variant!="A0" and blend_delta>=.005 and a-b<=-max(.10,.02*b)
                and ci["ci_high"]<0 and red_ratio<=1.05 and action_delta>=-.03)
        utilization_pct,n=utilization(key,meta)
        row={"model":label,"control":control,"variant":variant,"steps":steps,"seed":seed,
             "blend":total.blend_50_50,"delta_blend":blend_delta,"top1":total.top1,
             "nmse":total.nmse,"motion_r2":total.motion_r2,"action_top1":total.action_top1,
             "delta_action_top1":action_delta,"green_displacement":a,"red_displacement":red.predicted_displacement_mlp_rmse,
             "delta_green_displacement":a-b,"green_ci_low":ci["ci_low"],"green_ci_high":ci["ci_high"],
             "red_displacement_ratio":red_ratio,"passes_both":passed,"parameters":meta["parameters"],
             "training_head_parameters":meta["velocity_head_parameters"],
             "seconds":meta["seconds"],"steps_per_second":meta["steps_per_second"],
             "peak_allocated_mib":meta["peak_allocated_mib"],"utilization":utilization_pct,"utilization_samples":n,
             "onnx_mib":meta["onnx_mib"],"eval_seconds":audit["elapsed_seconds"],"initial_sha256":meta["initial_sha256"]}
        for scene,s in (("green",green),("red",red)):
            for metric in ERRORS:
                row[f"{scene}_{metric}"]=s[metric]
        rows.append(row)
        columns=["scene","paths","horizon"]
        h=pd.read_csv(directory/"with_blend.csv").set_index(columns)
        c=pd.read_csv(SCREEN/control/"with_blend.csv").set_index(columns)
        horizons.append(h.reset_index().assign(model=label,control=control,steps=steps,seed=seed))
        differences.append((h[COMPARISONS]-c[COMPARISONS]).reset_index().assign(model=label,control=control,steps=steps,seed=seed))
    frame=pd.DataFrame(rows)
    assert frame.initial_sha256.nunique()==1
    for family,title in (("A","stage4"),("D","stage5")):
        part=frame[frame.variant.str.startswith(family)|frame.variant.eq("A0")].copy()
        if family=="D":
            part["variant"]=part.variant.replace({"A0":"D0"})
        for metric,ascending in (("blend",False),("green_displacement",True)):
            part[f"rank_{metric}"]=part.groupby(["steps","seed"])[metric].rank(ascending=ascending,method="min").astype(int)
        part.sort_values(["steps","seed","rank_green_displacement"]).to_csv(RUN/f"{title}-ranked.csv",index=False)
    frame.to_csv(RUN/"ranked.csv",index=False)
    pd.concat(horizons).to_csv(RUN/"horizons.csv",index=False)
    pd.concat(differences).to_csv(RUN/"matched-horizon-deltas.csv",index=False)
    pd.DataFrame(intervals).to_csv(RUN/"physical-paired-bootstrap.csv",index=False)
    return frame


def plan(frame):
    followups=[]
    for family in ("A","D"):
        subset=frame[(frame.steps==4096)&(frame.seed==0)&frame.variant.str.startswith(family)&(frame.variant!="A0")]
        promising=subset[(subset.red_displacement_ratio<=1.10)&(subset.delta_action_top1>=-.03)&
                         ((subset.delta_green_displacement<-.05)&(subset.delta_blend>=-.008) |
                          ((subset.delta_blend>=.012)&(subset.delta_green_displacement<=.04)&(subset.green_ci_low<0)))]
        promising=promising.sort_values(["passes_both","delta_green_displacement","delta_blend"],
                                     ascending=[False,True,False])
        if len(promising):
            followups.append(promising.iloc[0].variant)
    jobs=[]
    if followups:
        candidates=["A0",*followups]
        jobs=[(v,8192,0) for v in candidates]+[(v,4096,1) for v in candidates]
    return {"jobs":jobs,"promoted":followups}


def select(frame):
    picks={}
    for family in ("A","D"):
        rows=frame[(frame.seed==0)&frame.variant.str.startswith(family)&(frame.variant!="A0")]
        usable=rows[rows.passes_both].sort_values(["steps","delta_green_displacement"],ascending=[False,True])
        for _,candidate in usable.iterrows():
            after=rows[(rows.variant==candidate.variant)&(rows.steps>candidate.steps)]
            if len(after) and not after.passes_both.any():
                continue
            second=frame[(frame.seed==1)&(frame.variant==candidate.variant)]
            if second.empty or not ((second.delta_green_displacement<0)&(second.delta_blend>0)).all():
                continue
            picks[family]={"variant":candidate.variant,"steps":int(candidate.steps),"delta_blend":candidate.delta_blend,
                           "delta_green_displacement":candidate.delta_green_displacement}
            break
    return {"select":picks,"reference":"A0/D0","stage6":"Retain original architecture and objective" if not picks else "Review selected components",
            "selection_rule":"Blend gain >=0.005, green displacement gain >=max(0.10px,2%) with 95% paired upper bound below zero, "
                             "red displacement increase <=5% and action top-1 loss <=3pp. Require consistent direction on seed 1."}


if __name__=="__main__":
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--plan",action="store_true")
    mode=args.parse_args()
    frame=build()
    findings=plan(frame) if mode.plan else select(frame)
    write_json(RUN/("followups.json" if mode.plan else "review-recommendation.json"),findings)
    print(findings,flush=True)
