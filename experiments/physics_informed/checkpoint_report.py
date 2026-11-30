"""Publish the complete Markdown inventory analysis and a sortable HTML companion."""
import argparse
import html
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from checkpoint_evaluate import CALIBRATION_RANGE, METRIC_KEYS, score
from checkpoint_inventory import REPORT, ROOT, WORK
from checkpoint_summary import FAMILIES, candidate_pool, candidates, checkpoint_tables, get, rankings
from shared import write_json

BEST = {"X8":1.140348,"F5":1.139752}
LONG = ("L1","L2","L3","L4","Y1")
SCORE = "estimated_official_score"
FAMILY = "architecture_family"
KEYS = ["checkpoint_id","model","seed","updates",FAMILY]
RANKING = ["rank",*KEYS,"encoded_temporal_variance_ratio",SCORE,"screen_estimated_official_score",
           "confirm_estimated_official_score","split_score_gap","extrapolation","official_score","retrieval","coverage"]
SUPPORT = ["speed_rmse","velocity_rmse","teacher_nmse","autoregressive_nmse","displacement_rmse","retrieval",
           "predicted_temporal_variance_ratio","h25_encoded_velocity_distance","h25_predicted_velocity_distance"]
CANDIDATES = ["shortlist_rank",*KEYS,SCORE,"speed_based_score","split_score_gap","extrapolation","onnx_mib",
              "cpu_estimated_full_suite_seconds","checker_eligible","shares_encoder_with_official","reason"]
FIGS = {
    "score_training_updates.png": "Provisional score versus optimizer updates",
    "speed_training_updates.png": "Prediction-trained MLP speed RMSE versus optimizer updates",
    "retrieval_vs_score.png": "Retrieval versus the provisional estimate",
    "split_agreement.png": "Screening versus confirmation estimates",
}
FILES = (
    "checkpoint_inventory.csv","checkpoint_metrics.csv","checkpoint_score_predictions.csv","architecture_family_rankings.csv",
    "best_checkpoint_per_run.csv","submission_candidates.csv","evaluation_failures.csv","evaluation_manifest.json",
    "checkpoint_inventory_initial.csv","inventory_exclusions.csv","inventory_failures.csv","missing_archived_artifacts.csv",
    "representation_warnings.csv","physical_error_warnings.csv","teacher_forcing_availability.csv",
)
MD = REPORT/"checkpoint_evaluation_report.md"
CSS = """body{font:16px system-ui;margin:28px auto;padding:0 20px;max-width:1280px;color:#172333}
p,li{max-width:100ch} h2{margin-top:2rem} img{max-width:100%;height:auto} th,td{padding:.38rem .7rem;border-bottom:1px solid #dde4ec;white-space:nowrap}
th{background:#edf3f7;position:sticky;top:0;cursor:pointer} td{text-align:right} td:nth-child(2){text-align:left}
.table{overflow:auto;max-height:36rem} table{border-collapse:collapse} a{color:#075280}"""
SORT = """<script>
for(const table of document.querySelectorAll('table')){
 const compare=new Intl.Collator(undefined,{numeric:true,sensitivity:'base'});
 for(const [i,header] of Array.from(table.querySelectorAll('th')).entries()){
  header.tabIndex=0;
  const sort=()=>{
   const sign=header.getAttribute('aria-sort')==='ascending'?-1:1;
   for(const node of table.querySelectorAll('th'))node.removeAttribute('aria-sort');
   header.setAttribute('aria-sort',sign===1?'ascending':'descending');
   const get=tr=>tr.children[i].textContent.trim();
   const rows=Array.from(table.tBodies[0].rows);
   rows.sort((a,b)=>{
    const x=get(a),y=get(b);
    if(x==='—')return y==='—'?0:1;
    if(y==='—')return -1;
    const num=Number.isFinite(+x)&&Number.isFinite(+y);
    return sign*(num?+x-+y:compare.compare(x,y));
   });
   table.tBodies[0].append(...rows);
  };
  header.onclick=sort;
  header.onkeydown=event=>{if(event.key==='Enter'||event.key===' ')sort()};
 }
}
</script>"""


def savetable(frame,name):
    path=REPORT/name
    partial=path.with_suffix(".partial")
    frame.to_csv(partial,index=False)
    partial.replace(path)


def plot(metrics,overall):
    colors=dict(zip(FAMILIES,("#2967a3","#cb6537","#21836c")))
    all_runs=metrics[metrics.model.isin(LONG)]
    for k,f in ((SCORE,"score_training_updates.png"),("speed_rmse","speed_training_updates.png")):
        fig,ax=plt.subplots(figsize=(9.5,4.8),layout="constrained")
        for model,data in all_runs.groupby("model"):
            data=data.sort_values("updates").dropna(subset=[k,"updates"])
            if data.empty: continue
            line,=ax.plot(data.updates,data[k],"o-",label=model)
            stopped=data[data.suspension.eq(True)|data.suspension.eq("True")]
            ax.scatter(stopped.updates,stopped[k],s=95,marker="s",color=line.get_color(),facecolors="none")
        for model,control in zip(LONG,("F5","T5","T4","T1","X4")):
            data=metrics[metrics.model.eq(control)].sort_values("updates").dropna(subset=[k,"updates"])
            if not data.empty:
                ax.plot(data.updates,data[k],"x--",alpha=.45,label=f"{control} short")
        for name in BEST:
            data=metrics[metrics.official_model.eq(name)].dropna(subset=[k])
            if len(data):
                ax.scatter(data.updates,data[k],s=80,marker="D",facecolors="none",edgecolors="black")
                ax.annotate(name,(data.updates.iloc[0],data[k].iloc[0]),xytext=(5,4),textcoords="offset points")
        ax.grid(alpha=.24)
        ax.set_xlabel("Optimizer updates")
        ax.set_ylabel("Provisional score" if k==SCORE else "Speed RMSE (px per environment step)")
        if ax.lines: ax.legend(ncols=3,frameon=False)
        fig.savefig(REPORT/f,dpi=160)
        plt.close(fig)
    held=overall[overall.coverage.eq("held_out_both")]
    for f,x,y,xt,yt in (
        ("retrieval_vs_score.png","retrieval",SCORE,"Pooled cross-episode retrieval Top-1","Provisional score"),
        ("split_agreement.png","screen_estimated_official_score","confirm_estimated_official_score","Screening estimate","Confirmation estimate")):
        fig,ax=plt.subplots(figsize=(7,5.2),layout="constrained")
        for name,group in held.groupby(FAMILY):
            ax.scatter(group[x],group[y],s=18,alpha=.55,label=name.replace("_"," "),color=colors.get(name))
        for model in BEST:
            control=held[held.model.eq(model)].dropna(subset=[x,y])
            if not control.empty:
                r=control.iloc[0]
                ax.scatter(r[x],r[y],s=70,facecolors="none",edgecolors="black",lw=1.2)
                ax.annotate(model,(r[x],r[y]),xytext=(5,4),textcoords="offset points")
        if x.startswith("screen"):
            lo=min(ax.get_xlim()[0],ax.get_ylim()[0])
            hi=max(ax.get_xlim()[1],ax.get_ylim()[1])
            ax.plot([lo,hi],[lo,hi],color="#243646",ls="--",alpha=.5)
        else:
            ax.axhline(BEST["X8"],color="#243646",ls="--",alpha=.6,label="X8 official score")
        ax.set(xlabel=xt,ylabel=yt)
        ax.grid(alpha=.24)
        ax.legend(frameon=False)
        fig.savefig(REPORT/f,dpi=160)
        plt.close(fig)


def markdown_table(frame):
    def format_value(value):
        if pd.isna(value) or value=="": return "—"
        if isinstance(value,float): return f"{value:.6g}"
        return str(value).replace("|","\\|").replace("\n"," ")
    columns=list(map(str,frame.columns))
    rows=[[format_value(v) for v in r] for r in frame.itertuples(index=False,name=None)]
    return "\n".join("| "+" | ".join(row)+" |" for row in [columns,["---"]*len(columns),*rows])


def view(frame,keys):
    return frame.reindex(columns=keys)


def frame_html(frame):
    return "<div class='table'>"+frame.replace("",np.nan).to_html(index=False,border=0,na_rep="—",escape=True,
                                                              float_format=lambda n:f"{n:.6g}")+"</div>"


def documented_missing():
    reports={
        "encoder ablations":"experiments/ablations/results/encoder/report/per_run.csv",
        "loss ablations":"experiments/ablations/results/loss/report/per_run.csv",
        "main encoder/predictor ablations":"experiments/ablations/results/main/report/per_run.csv",
        "InfoNCE and regularization weights":"experiments/infonce/results/weights/report/per_run.csv",
        "alternative contrastive losses":"experiments/infonce/results/contrastive/report/per_run.csv",
        "predictor history":"experiments/predictor_history/results/all/report/per_run.csv",
    }
    rows=[]
    for family,relative in reports.items():
        archive=ROOT/relative
        for rec in pd.read_csv(archive).to_dict("records"):
            rows.append(dict(historical_family=family,combo=rec["combo"],seed=rec["seed"],source=relative,
                             scope="Historical result row; no identity-verified artifact from this report directory"))
    return pd.DataFrame(rows)


def findings(metrics,overall,by_family,runs,short,failures,manifest,merged):
    held=overall[overall.coverage.eq("held_out_both")]
    controls=overall[overall.official_model.ne("")].sort_values("official_score",ascending=False)
    ready=short[short.shortlist.eq("diversity_aware_checked")] if not short.empty else short
    a=int(metrics.stage_a_complete.sum())
    b=int(metrics.stage_b_complete.sum())
    current=len(metrics)
    good=held[held.extrapolation.eq("in range")]
    over=held[held[SCORE]>BEST["X8"]]
    over_new=over[over.official_score.isna()]
    top=held.iloc[0] if not held.empty else None
    min_speed=held.dropna(subset=["speed_rmse"]).nsmallest(3,"speed_rmse")
    min_velocity=held.dropna(subset=["velocity_rmse"]).nsmallest(3,"velocity_rmse")
    split=held[held.split_score_gap.notna()]
    cmax=score(CALIBRATION_RANGE[0])
    t0=" ".join(f"{r.model} at {r.updates:g} updates leads on {label} at {getattr(r,col):.4f}."
               for col,label,df in (("speed_rmse","speed",min_speed.head(1)),("velocity_rmse","velocity",min_velocity.head(1))) for r in df.itertuples())
    flagged=int((held.extrapolation!="in range").sum())
    complete=a==current and b==current
    title="Complete checkpoint reevaluation"
    intro=(f"The scan found {manifest['discovered_files']} candidate files and {manifest['inventory_rows']} initial distinct records. "
           f"Exact recovered-graph deduplication merged {merged} more rows. The inventory has {current} unique records, "
           f"with {a} complete encoder evaluations and {b} complete supporting evaluations. "
           f"The scope includes all 23 official controls. X8 scored {BEST['X8']:.6f} officially and F5 scored {BEST['F5']:.6f}.")
    protocol=("Ranking A uses equal-weight pooled screening and confirmation encoded temporal variance ratios. Each ratio is computed "
              "over all five future target embeddings after subtracting each window's temporal mean. The frozen equation is "
              "3.546888078 − 3.487421932 × ratio. The speed diagnostic is 3.439150037 − 4.081487678 × prediction-trained MLP speed RMSE. "
              "Separate rankings preserve the distinction between the two equations. The screening and confirmation sets have 668 and 664 "
              "fixed windows. Training episodes supply all probe fitting and validation windows. Physical RMSE values average the five horizon-level "
              "pooled RMSE values on each split. Displacement uses the encoded-fit MLP on the forecast and current embedding. +25 geometry is reported "
              "for both encoded and predicted unit latents.")
    audit=("Existing official metrics were matched using exported artifact SHA-256 and the fixed window manifest. "
           "Legacy Torch weights were loaded only for inference export and conformance tests. Exact ONNX graph identity ignores generated node names "
           "and follows live tensor dependencies. Full-corpus and unknown coverage are kept out of the primary ranking. Historical report rows without "
           "a verified weight match are listed as report-only records and can include repeated references to the same run. Unavailable metrics remain blank.")
    uncertainty=(f"The calibration interval {CALIBRATION_RANGE[0]:.4f}–{CALIBRATION_RANGE[1]:.4f} maps to a maximum in-range estimate of {cmax:.4f}. "
                 f"Consequently, every estimate above X8's {BEST['X8']:.6f} or F5's {BEST['F5']:.6f} is an extrapolation. "
                 "Retrospective family-balanced LOFO RMSE was 0.0496, pooled LOFO RMSE 0.0472, and LOLO RMSE 0.0669. "
                 "Median and 90th-percentile absolute LOFO errors were 0.0366 and 0.0670. Within-family speed ranking accuracy was 88.1%. "
                 "These empirical errors describe the earlier validation sample. Selecting the maximum among many checkpoints increases selection optimism.")
    if len(split):
        split_sentence=(f"The held-out median screening-to-confirmation score difference is {split.split_score_gap.median():.4f}; "
                        f"the largest is {split.split_score_gap.max():.4f}.")
    else:
        split_sentence="Split agreement is pending."
    diversity=("The unrestricted top 15 use the frozen point estimate alone. The checked shortlist interleaves architecture families, prefers in-range "
               "scores, keeps one checkpoint per run, and initially limits selections to two per lineage. It reserves one spot for the best in-range "
               "speed readout. A shortlist diagnostic screen excludes "
               "checkpoints before 4,096 updates, retrieval below 75% on either split, or pooled displacement RMSE above 15 px. These are pragmatic "
               "shortlisting choices after examining the evaluation flaws. All scores and errors remain in the unrestricted tables. "
               "An exact export must pass the CPU checker, "
               "the 20 MiB limit, the local single-thread runtime projection and a batch-neighbor perturbation test. The official runtime "
               "remains hardware-dependent. CPU timing is measured only for tested exports.")
    ranking_text=(f"{top.model} at {top.updates:g} updates has the highest held-out point estimate, {top[SCORE]:.4f} "
                  f"({top.extrapolation})." if top is not None else "No held-out checkpoint estimates are available.")
    if top is not None:
        ranking_text+=f" Its encoded temporal ratio is {top.encoded_temporal_variance_ratio:.6f}"
        if np.isfinite(top.retrieval):
            ranking_text+=f" and its held-out retrieval is {top.retrieval:.2%}"
        ranking_text+="."
    clean=good[good.official_score.isna()]
    if len(clean):
        candidate=clean.iloc[0]
        ranking_text+=f" The highest unevaluated in-range estimate is {candidate[SCORE]:.4f} for {candidate.model} at {candidate.updates:g} updates."
    parity=get(WORK/"independent_master_parity.json")
    if parity:
        names=", ".join(parity)
        maximum=max(v for differences in parity.values() for v in differences.values())
        audit+=f" Independent recomputation on {names} reproduced the cached supporting metrics with maximum absolute difference {maximum:.2g}."
    strong_retrieval=held.dropna(subset=["retrieval"]).nlargest(1,"retrieval")
    if len(strong_retrieval):
        r=strong_retrieval.iloc[0]
        reversal=f"{r.model} at {r.updates:g} updates leads retrieval at {r.retrieval:.2%} with a frozen score rank of {int(r['rank'])}."
    else:
        reversal="Retrieval evaluation is pending."
    long_rows=runs[runs.model.isin(LONG)]
    long_delta=[]
    for r in long_rows.itertuples():
        s=getattr(r,"final_minus_24576_estimated_official_score",np.nan)
        v=getattr(r,"final_minus_24576_speed_rmse",np.nan)
        q=getattr(r,"final_minus_24576_retrieval",np.nan)
        if np.isfinite([s,v,q]).all():
            long_delta.append(f"{r.model} ({s:+.3f} estimate, {v:+.3f} speed RMSE, {100*q:+.2f} retrieval points)")
    long_text=("From 24,576 updates to the final or suspended checkpoint, the changes were "+", ".join(long_delta)+"."
               if long_delta else "Matched long-run deltas are pending.")
    checked_text=" ".join(f"{r.model} at {r.updates:g} updates is an in-range option in {r.architecture_family.replace('_',' ')}."
                           for r in ready[ready.extrapolation.eq("in range")].drop_duplicates(FAMILY).itertuples()) if len(ready) else ""
    choice_notes=[]
    for name,update,why in (
        ("F1",24576,"tests whether accurate short-timescale velocity carries over to the official tasks"),
        ("Y3",16384,"tests a structured corruption model with physical forecasts close to X8 and smaller split disagreement"),
        ("F5",16384,"tests the estimator along the same training trajectory as an official control"),
    ):
        option=ready[ready.model.eq(name)&ready.updates.eq(update)] if len(ready) else ready
        if len(option):
            row=option.iloc[0]
            choice_notes.append(f"{name} at {update:,} updates {why}. It estimates {row[SCORE]:.4f} with "
                                f"{row.speed_rmse:.4f} speed RMSE and {row.retrieval:.2%} retrieval.")
    plausible=(" ".join(choice_notes) if choice_notes else checked_text)
    questions=[
        ("1. How many unique checkpoints are available?",f"The deduplicated inventory has {current} records. The tables show evaluation completeness and exclusions."),
        ("2. Which checkpoint has the highest estimated score?",ranking_text),
        ("3. Which checkpoints decode speed and velocity best?",t0 or "No comparable readouts are available yet."),
        ("4. Is there evidence of a meaningful improvement over X8 or F5?",
         f"{len(over_new)} unevaluated held-out estimates exceed X8 and all of them extrapolate. "
         "The evidence is insufficient to identify a checkpoint likely to beat X8 or F5. "
         "Good physical readouts can coexist with weaker retrieval, as the speed leadership of the short frozen-encoder P3 run illustrates."),
        ("5. Which families perform best under the new metrics?",
         "Conventional vector models lead the in-range estimates and the speed readouts. Structured vector models supply the strongest "
         "competitive physical forecasts. Persistent spatial CNNs deliver some of the strongest retrieval but much lower in-range score estimates. "
         "Search depth differs by family, and the lowest temporal ratios are concentrated in weak or early runs."),
        ("6. Did retrieval overlook models favored by the new metric?",
         reversal+" The run table shows other reversals. These are disagreements between local measures."),
        ("7. Did extended training improve the newly selected metrics?",
         long_text+" Learning-rate schedule length and training duration changed together."),
        ("8. Which intermediate checkpoints are most useful?",
         "The shortlist includes L2 at 16,384 updates, F5 at 16,384, Y3 at 16,384, and X8 at 22,528. "
         "The raw score peaks of all five extended runs occur at 4,096 updates, outside calibration. Use the later checked milestones for prospective tests."),
        ("9. Which predictions extrapolate?",f"{flagged} ranked held-out checkpoints lie outside the calibration interval. "
         "The warning table shows encoded effective rank, leading-component variance, and collapsed-feature fraction. Low temporal variation can come from stable features or feature collapse."),
        ("10. Which models should receive prospective evaluation?",
         f"{len(ready)} exports passed local checks for the diversity-aware shortlist. {plausible} "
         "Use a spatial shortlist model to test calibration transfer. Keep X8 and F5 as measured controls."),
    ]
    by_campaign=metrics.groupby("campaign").agg(checkpoints=("checkpoint_id","size"),stage_a=("stage_a_complete","sum"),
                stage_b=("stage_b_complete","sum"),official=("official_score","count")).reset_index()
    family_rows=[]
    for family,g in held.groupby(FAMILY):
        maximum=g.iloc[0]
        best_valid=g[g.extrapolation.eq("in range")].head(1)
        speeds=g.dropna(subset=["speed_rmse"])
        fastest=speeds.loc[speeds.speed_rmse.idxmin()] if len(speeds) else None
        family_rows.append({FAMILY:family,"n":len(g),"median_estimate":g[SCORE].median(),"estimate_leader":maximum.model,
                            "max_estimate":maximum[SCORE],"highest_in_range_estimate":best_valid[SCORE].max(),
                            "best_speed":speeds.speed_rmse.min(),"speed_leader":fastest.model if fastest is not None else ""})
    coverage=metrics.groupby("coverage").agg(checkpoints=("checkpoint_id","size"),
               encoder_evaluated=("stage_a_complete","sum"),fully_evaluated=("stage_b_complete","sum"))
    coverage=coverage.reindex(["held_out_both","partially_contaminated","full_corpus","unknown"],fill_value=0).reset_index()
    tables=[
        ("Inventory coverage",by_campaign),
        ("Training-data coverage",coverage),
        ("Control checkpoints",view(controls,[*KEYS,"official_score",SCORE,"extrapolation","coverage",*SUPPORT])),
        ("Held-out estimated-score leaderboard",view(held,RANKING)),
        ("In-range held-out leaders",view(good,RANKING)),
        ("Other coverage rankings",view(overall[overall.coverage.ne("held_out_both")],RANKING)),
        ("Family comparisons",pd.DataFrame(family_rows)),
        ("Within-family speed rankings",view(by_family,["family_rank",*KEYS,"speed_based_score",*SUPPORT])),
        ("Top velocity readouts",view(min_velocity,[*KEYS,*SUPPORT])),
        ("Highest retrieval",view(held.dropna(subset=["retrieval"]).nlargest(15,"retrieval"),RANKING)),
        ("Extended training and suspended runs",view(runs[runs.model.isin(LONG)],["model","final_updates","final_is_suspension",
          *[p for k in (SCORE,"speed_rmse","retrieval") for p in (f"at_24576_{k}",f"best_{k}_updates",f"best_{k}",f"final_{k}","final_minus_24576_"+k)]])),
        ("Best checkpoint per run and seed",view(runs,["campaign","model","seed","available_checkpoints","final_updates","final_id",
          *[p for k in (SCORE,"speed_rmse","retrieval") for p in (f"best_{k}_updates",f"best_{k}",f"final_minus_best_{k}")]])),
        ("Split disagreement leaders",view(split.nlargest(15,"split_score_gap"),RANKING)),
        ("Extrapolation and collapse diagnostics",view(held[held.extrapolation.ne("in range")],
          [*KEYS,SCORE,"extrapolation","screen_extrapolation","confirm_extrapolation","screen_encoded_effective_rank",
           "confirm_encoded_effective_rank","screen_encoded_top1_variance","screen_encoded_collapse_fraction",*SUPPORT])),
        ("Unrestricted top 15",view(short[short.shortlist.eq("unrestricted_primary")] if len(short) else short,CANDIDATES)),
        ("Diversity-aware checked shortlist",view(ready,CANDIDATES)),
        ("Checked artifact identities",view(ready,["shortlist_rank",*KEYS,"onnx_path","onnx_sha256","native_export_status"])),
        ("Evaluation failures",failures),
    ]
    paragraphs=[intro,protocol,audit,uncertainty,split_sentence,diversity]
    if not complete:
        paragraphs.insert(1,"Some inventory records are incomplete or could not be recovered. Rankings use available evaluations. The failure ledger records the remaining gaps.")
    return title,paragraphs,questions,tables


def render(check=False):
    metrics,failures,merged=checkpoint_tables()
    overall,by_family,runs=rankings(metrics)
    pool=candidate_pool(overall[overall.coverage.eq("held_out_both")])
    short=candidates(pool,verify=check)
    from checkpoint_diagnostics import physical_warnings, representation_warnings
    representation=representation_warnings(metrics,short)
    physical=physical_warnings(metrics)
    teacher=view(metrics,[*KEYS,"screen_teacher_nmse","confirm_teacher_nmse","teacher_status"])
    availability=teacher[teacher.screen_teacher_nmse.isna()|teacher.confirm_teacher_nmse.isna()]
    manifest=get(REPORT/"evaluation_manifest.json")
    manifest.update(report_generated_utc=datetime.now(timezone.utc).isoformat(),unique_checkpoints=len(metrics),
        exact_recovery_graph_merges=merged,stage_a=int(metrics.stage_a_complete.sum()),stage_b=int(metrics.stage_b_complete.sum()),
        frozen_score=dict(intercept=3.546888078,slope=-3.487421932,input=METRIC_KEYS["encoded_temporal_variance_ratio"],
                          calibration_range=list(CALIBRATION_RANGE)),speed_score=dict(intercept=3.439150037,slope=-4.081487678,
                          input=METRIC_KEYS["speed_rmse"]),historical_error=dict(family_balanced_lofo_rmse=.0496,
        pooled_lofo_rmse=.0472,lolo_rmse=.0669,median_lofo_abs=.0366,p90_lofo_abs=.0670),official_controls=BEST,
        unsupported_teacher_checkpoints=len(availability),master_recomputation=get(WORK/"independent_master_parity.json"))
    write_json(REPORT/"evaluation_manifest.json",manifest)
    inventory_cols=pd.read_csv(REPORT/"checkpoint_inventory_initial.csv",nrows=0).columns
    for frame,name in ((view(metrics,inventory_cols),"checkpoint_inventory.csv"),(metrics,"checkpoint_metrics.csv"),(view(overall,RANKING),"checkpoint_score_predictions.csv"),
                       (by_family,"architecture_family_rankings.csv"),(runs,"best_checkpoint_per_run.csv"),
                       (short,"submission_candidates.csv"),(failures,"evaluation_failures.csv"),
                       (documented_missing(),"missing_archived_artifacts.csv"),
                       (representation,"representation_warnings.csv"),(physical,"physical_error_warnings.csv"),
                       (teacher,"teacher_forcing_availability.csv")):
        savetable(frame,name)
    plot(metrics,overall)
    title,paragraphs,questions,panels=findings(metrics,overall,by_family,runs,short,failures,manifest,merged)
    paragraphs.append(f"Teacher forcing has no validated equivalent for {len(availability)} checkpoints in this inventory. "
                      "The availability table records the adapter or parity issue. These missing values do not affect either frozen score equation.")
    panels.extend([("Temporal and static variance audit",representation),("Displacement error outliers",physical),
                   ("Teacher forcing unavailable",availability)])
    if len(representation):
        first=representation.iloc[0]
        paragraphs.append(f"The highest held-out raw estimate is associated with {first.model}. Its screening temporal-variance ratio is "
                          f"{first.encoded_temporal_variance_ratio:.6f}. Its screening environment means explain "
                          f"{first.environment_mean_variance_fraction:.1%} of pooled variance, "
                          f"its leading principal component explains {first.leading_pc_variance_fraction:.1%}, and "
                          f"{first.collapsed_feature_fraction:.1%} of features have standard deviation below 0.01. "
                          "The static and spectral diagnostics distinguish a weak or static representation from a robust forecasting model.")
    intro=[f"# {title}",*paragraphs,"## Research findings",
           *(f"### {a}\n\n{b}" for a,b in questions),"## Learning curves and split consistency",
           *(f"![{a}]({p})" for p,a in FIGS.items())]
    markdown=intro+[f"## {h}\n\n{markdown_table(t)}" for h,t in panels]
    markdown+=["## Reproduction and full tables",
               "[Reproduction commands](../README.md) · [Master metric dictionary](../../master_metrics/report/metric_dictionary.md)",
               "\n".join(f"- [{p}]({p})" for p in FILES)]
    MD.write_text("\n\n".join(markdown)+"\n")
    output=(f"<!doctype html><meta charset='utf-8'><title>{title}</title><style>{CSS}</style><h1>{title}</h1>"
            +"".join(f"<p>{html.escape(p)}</p>" for p in paragraphs)
            +"<h2>Research findings</h2>"+"".join(f"<h3>{html.escape(h)}</h3><p>{html.escape(p)}</p>" for h,p in questions)
            +"".join(f"<figure><img src='{p}' alt='{html.escape(a)}'><figcaption>{html.escape(a)}</figcaption></figure>" for p,a in FIGS.items())
            +"".join(f"<h2>{html.escape(h)}</h2>"+frame_html(t) for h,t in panels)
            +"<h2>Full result tables</h2><ul>"+"".join(f"<li><a href='{p}'>{p}</a></li>" for p in FILES)+"</ul>"+SORT)
    MD.with_suffix(".html").write_text(output)
    print(f"{len(metrics)} unique | A {manifest['stage_a']} | B {manifest['stage_b']} | {len(failures)} failures",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    render(parser.parse_args().check)
