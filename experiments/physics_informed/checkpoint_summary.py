"""Aggregate checkpoint evaluation files and build independent rankings."""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from checkpoint_evaluate import CALIBRATION_RANGE, METRIC_KEYS, score, speed_score
from checkpoint_inventory import REPORT, ROOT, WORK

STATS = ["encoded_temporal_variance_ratio","predicted_temporal_variance_ratio","speed_rmse","velocity_rmse",
         "teacher_nmse","autoregressive_nmse","displacement_rmse","retrieval",
         "h25_encoded_velocity_distance","h25_predicted_velocity_distance"]
FAMILIES = ("conventional_vector","structured_vector","persistent_spatial_cnn")
MISSING = ["path","checkpoint_id","model","updates","stage","error"]
FAMILY_LINES = {
    "reference": {"reference_campaign","reference_nce8","nce8_s0","nce8_s1","ref_s1","ref_holdout","ref_wide","ref_long",
                  "reference","reference-s1","model","P0"},
    "reference_velocity_and_film": {"F2","F3","F4","F2_continuation","G3","G5","G6","G7","D1","D2","D3"},
    "reference_action_encoder": {"F5","G1","G2","G4","L1","X5","H1","H2","H3","H4","H5","P1","P2"},
    "structured_original": {"S1","S2","S3"},
    "structured_transition": {"T1","T2","T3","T4","T5","T6","L2","L3","L4"},
    "structured_hard_negatives": {"X4","Y1","Y3","Y4","Y5","Y6","Y8"},
    "structured_other_dynamics": {"X6","X7","X8"},
    "spatial_prediction": {"X1","X2","X3","Y2"},
    "spatial_motion": {"Y7","Z1","Z2","Z3","Z4"},
    "lewm": {"lewm_a","lewm_b","lewm_c3","lewm_long","lewm-b128","lewm-b256","lewm-b512"},
    "early_cnn": {"strong","strong-motion","motion","motion-s1","actions","combined"},
}


def get(path):
    return json.loads(path.read_text()) if path.exists() else {}


def checkpoint_tables():
    inv=pd.read_csv(REPORT/"checkpoint_inventory_initial.csv",keep_default_na=False)
    from checkpoint_inventory import read, BASE
    suspension=read(BASE/"round_z/logs/suspensions.json")
    digest=get(REPORT/"evaluation_manifest.json")["window_sha256"]
    failures=pd.read_csv(REPORT/"inventory_failures.csv",keep_default_na=False).to_dict("records")
    rows=[]
    for rec in inv.to_dict("records"):
        key=rec["checkpoint_id"]
        src=WORK/"raw"/key
        a,b=(get(src/f"{stage}.json") for stage in ("a","b"))
        if a and a.get("window_sha256")!=digest:
            a,b={},{}
        for stage in ("a","b"):
            status=get(src/f"{stage}_failure.json")
            if status:
                failures.append(dict(checkpoint_id=key,model=rec["model"],updates=rec["updates"],
                                     path=rec["onnx_path"] or rec["native_path"],stage=stage,error=status["error"]))
        c=get(src/"submission.json")
        row=rec|a|b
        paused=suspension.get(rec["model"],{})
        row["suspension"]=paused.get("status")=="suspended" and str(paused["update"])==str(row["updates"])
        if c and c["sha256"]==row["onnx_sha256"]:
            row.update(checker_pass=c.get("checker_pass"),checker_eligible=c.get("eligible",False),
                       cpu_estimated_full_suite_seconds=c.get("cpu_estimated_full_suite_seconds_single_thread"),
                       native_export_status=c.get("native_export_status",""))
        row["stage_a_complete"]=bool(a)
        row["stage_b_complete"]=bool(b)
        row["lineage"]=next((name for name,models in FAMILY_LINES.items() if rec["model"] in models),rec["campaign"])
        row["onnx_mib"]=float(row["onnx_bytes"])/2**20 if row["onnx_bytes"] else np.nan
        sig=row.get("export_signature") or row["inference_signature"] or row["native_weight_signature"]
        row["dedup_key"]=sig
        rows.append(row)
    raw=pd.DataFrame(rows)
    raw["updates"]=pd.to_numeric(raw.updates,errors="coerce")
    raw["official_score"]=pd.to_numeric(raw.official_score,errors="coerce")
    for metric in STATS:
        cols=[f"{p}_{metric}" for p in ("screen","confirm")]
        for col in cols:
            if col not in raw:
                raw[col]=np.nan
        raw[metric]=raw[cols].mean(axis=1,skipna=False)
    raw["estimated_official_score"]=score(raw.encoded_temporal_variance_ratio)
    raw["speed_based_score"]=speed_score(raw.speed_rmse)
    raw["split_score_gap"]=(raw.get("screen_estimated_official_score",np.nan)-raw.get("confirm_estimated_official_score",np.nan)).abs()
    ratio=raw.encoded_temporal_variance_ratio
    minimum,maximum=CALIBRATION_RANGE
    raw["extrapolation"]=np.select([ratio.lt(minimum),ratio.gt(maximum),ratio.isna()],["below range","above range","unavailable"],default="in range")
    for split in ("screen","confirm"):
        col=raw[f"{split}_encoded_temporal_variance_ratio"]
        raw[f"{split}_extrapolation"] = np.select([col.lt(minimum),col.gt(maximum),col.isna()],
                                                  ["below range","above range","unavailable"],default="in range")
    # Prefer the exact official artifact, then a completed archived export in a proved training split.
    raw=raw.assign(has_score=raw.official_score.notna(),known=raw.coverage.ne("unknown"))
    raw=raw.sort_values(["has_score","stage_b_complete","known","basis"],ascending=[False,False,False,True])
    duplicates=raw[raw.duplicated("dedup_key",keep=False)]
    final=raw.drop_duplicates("dedup_key",keep="first").copy()
    aliases={key:sorted({p for r in df.itertuples()
                         for p in [r.onnx_path,r.native_path,*json.loads(r.aliases)] if p})
             for key,df in duplicates.groupby("dedup_key")}
    # Retain every artifact path and its SHA for rows merged after an exact recovery export.
    for i,r in final.iterrows():
        if r.dedup_key in aliases:
            alternatives=aliases[r.dedup_key]
            final.at[i,"aliases"]=json.dumps([p for p in alternatives if p not in {r.onnx_path,r.native_path}])
    have=set(final.loc[final.official_score.notna(),"encoder_signature"])-{""}
    final["shares_encoder_with_official"]=[bool(s and s in have) for s in final.encoder_signature]
    assert final.official_model.ne("").sum()==23
    assert not final.dedup_key.duplicated().any()
    return final.drop(columns=["dedup_key","has_score","known"]),pd.DataFrame(failures,columns=MISSING),len(raw)-len(final)


def rankings(metrics):
    scored=metrics[metrics.estimated_official_score.notna()].copy()
    overall=scored.sort_values(["coverage","estimated_official_score"],ascending=[True,False]).copy()
    overall["rank"]=overall.groupby("coverage").cumcount()+1
    held=overall[overall.coverage.eq("held_out_both")]
    by_family=held[held.speed_rmse.notna()].sort_values(["architecture_family","speed_rmse"])
    by_family=by_family.assign(family_rank=by_family.groupby("architecture_family").cumcount()+1)
    runs=[]
    for run,group in metrics.groupby(["campaign","model","seed","run"],dropna=False):
        group=group.sort_values("updates",na_position="first")
        r=dict(zip(("campaign","model","seed","run"),run))
        r["available_checkpoints"]=len(group)
        final=group.iloc[-1]
        matched=group[group.updates.eq(24576)]
        r.update(final_id=final.checkpoint_id,final_updates=final.updates,final_is_suspension=final.suspension,
                 final_hash=final.onnx_sha256)
        for field,minimize in (("estimated_official_score",False),("speed_rmse",True),("retrieval",False)):
            valid=group[group[field].notna()]
            r[f"final_{field}"]=final[field]
            if len(matched):
                equivalent=matched.iloc[0][field]
                r[f"at_24576_{field}"]=equivalent
                r[f"final_minus_24576_{field}"]=final[field]-equivalent
            if not valid.empty:
                ix=valid[field].idxmin() if minimize else valid[field].idxmax()
                winner=valid.loc[ix]
                r |= {f"best_{field}_updates":winner.updates,f"best_{field}_id":winner.checkpoint_id,
                      f"best_{field}":winner[field],f"final_minus_best_{field}":final[field]-winner[field],
                      f"best_{field}_hash":winner.onnx_sha256}
                if len(valid)>1:
                    r[f"earliest_{field}"]=valid.iloc[0][field]
                    r[f"final_minus_earliest_{field}"]=final[field]-valid.iloc[0][field]
        runs.append(r)
    return overall,by_family,pd.DataFrame(runs)


def candidate_pool(held):
    return held[held.official_score.isna() & held.stage_b_complete & held.speed_rmse.notna()
                & held.onnx_sha256.ne("") & held.onnx_mib.le(20)].copy()


def viable(pool):
    return pool[pool.updates.ge(4096) & pool.screen_retrieval.ge(.75) & pool.confirm_retrieval.ge(.75)
                & pool.displacement_rmse.le(15)]


def diverse(pool):
    """Interleave families, prioritizing in-range estimates and distinct runs and lineages."""
    by=pool.assign(out_of_range=pool.extrapolation.ne("in range"))
    by=by.sort_values(["out_of_range","estimated_official_score","split_score_gap"],ascending=[True,False,True])
    queues={f:list(by[by.architecture_family.eq(f)].itertuples()) for f in FAMILIES}
    from collections import Counter
    seen=set()
    lineages=Counter()
    for cap in (2,4,math.inf):
        again=True
        while again:
            again=False
            for family in FAMILIES:
                for r in queues[family]:
                    if r.run in seen or lineages[r.lineage]>=cap:
                        continue
                    if get(WORK/"raw"/r.checkpoint_id/"submission.json").get("eligible") is False:
                        continue
                    yield r
                    if not get(WORK/"raw"/r.checkpoint_id/"submission.json").get("eligible"):
                        continue
                    seen.add(r.run)
                    lineages[r.lineage]+=1
                    again=True
                    break


def candidates(pool, verify=False, limit=15):
    if pool.empty:
        return pd.DataFrame()
    rows=[]
    unrestricted=pool.sort_values("estimated_official_score",ascending=False).head(limit)
    for index,(_,r) in enumerate(unrestricted.iterrows(),1):
        rows.append(r.to_dict()|dict(shortlist="unrestricted_primary",shortlist_rank=index,
                    reason="Highest frozen estimate among unevaluated held-out scored exports"))
    eligible_pool=viable(pool)
    in_range=eligible_pool[eligible_pool.extrapolation.eq("in range")].sort_values("speed_rmse")
    from itertools import chain
    seen,checked,set_size=set(),set(),0
    # One in-range speed leader tests whether improved transition-scale decodability transfers.
    schedule=chain(in_range.head(1).itertuples(),diverse(eligible_pool))
    speed_test=set(in_range.head(1).checkpoint_id)
    for r in schedule:
        if r.checkpoint_id in checked:
            continue
        checked.add(r.checkpoint_id)
        if verify:
            from checkpoint_submission import verify as validate
            try:
                eligibility=validate(r._asdict())
            except Exception as error:
                from shared import write_json
                eligibility={"sha256":r.onnx_sha256,"eligible":False,"error":str(error)}
                write_json(WORK/"raw"/r.checkpoint_id/"submission.json",eligibility)
        else:
            eligibility=get(WORK/"raw"/r.checkpoint_id/"submission.json")
        if not eligibility.get("eligible") or r.run in seen:
            continue
        seen.add(r.run)
        set_size+=1
        reason=("Best in-range speed readout among competitive checkpoints" if r.checkpoint_id in speed_test else
                "High in-range frozen estimate and a distinct training run" if r.extrapolation=="in range"
                else "Architecture coverage outside the observed calibration range")
        rows.append(r._asdict()|dict(shortlist="diversity_aware_checked",shortlist_rank=set_size,reason=reason,
                    checker_pass=True,checker_eligible=True,native_export_status=eligibility["native_export_status"],
                    cpu_estimated_full_suite_seconds=eligibility["cpu_estimated_full_suite_seconds_single_thread"]))
        if set_size==limit:
            break
    return pd.DataFrame(rows)
