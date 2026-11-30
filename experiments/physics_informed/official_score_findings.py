"""Write interpretation alongside the full validation outputs and predeclared caveats."""
import html

import numpy as np
import pandas as pd

from official_score_cv import F, pair_acc
from official_score_data import OUT, load

PRETTY={"pred_temporal_ratio":"Predicted temporal variance ratio","enc_temporal_ratio":"Encoded temporal variance ratio",
        "pred_temporal_rank":"Predicted temporal effective rank","speed_rmse":"Prediction-trained MLP speed RMSE",
        "velocity_rmse":"Prediction-trained MLP velocity RMSE","teacher_nmse":"Teacher-forced target-variance NMSE",
        "autoregressive_nmse":"Autoregressive target-variance NMSE","historical_nmse":"Historical rolled-target NMSE",
        "displacement_rmse":"Encoded-trained MLP forecast displacement RMSE","retrieval":"Pooled retrieval Top-1"}
FAMILIES=("conventional_vector","structured_vector","persistent_spatial_cnn")


def summary_row(data,case,protocol,est):
    picked=data[(data.dataset==case)&(data.protocol==protocol)&(data.estimator==est)]
    return picked.iloc[0] if len(picked) else None


def write_report(meta,validation,pred,folds,gaps,saved,html_table,md_table):
    provisional=saved["provisional"]
    short=saved["shortlist"]
    table=validation.query("dataset=='mean' and protocol=='lofo'").sort_values("family_balanced_rmse")
    best_fixed=table[table.estimator.str.startswith("ols:identity:")].iloc[0]
    lofo=table.iloc[0]
    lolo=validation.query("dataset=='mean' and protocol=='lolo'").sort_values(["rmse","family_balanced_rmse"]).iloc[0]
    balanced_lolo=validation.query("dataset=='mean' and protocol=='lolo'").sort_values("family_balanced_rmse").iloc[0]
    fixed_lolo=validation.query("dataset=='mean' and protocol=='lolo' and estimator.str.startswith('ols:identity:')",engine="python").sort_values("rmse").iloc[0]
    pr=summary_row(validation,"mean","lofo",provisional)
    mean=summary_row(validation,"mean","lofo","mean")
    retrieval=summary_row(validation,"mean","lofo","frozen_retrieval")
    focal=summary_row(validation,"mean","lofo",short["fixed_single"])
    pair=summary_row(validation,"mean","lofo",short["fixed_pair"])
    triple=summary_row(validation,"mean","lofo",short["fixed_triple"])
    nonlin=summary_row(validation,"mean","lofo",short["restricted_nonlinear"])
    adaptive=summary_row(validation,"mean","lofo",short["adaptive"])
    keys=list(dict.fromkeys([provisional,"mean","frozen_retrieval","ols:identity:retrieval",
                    *short.values(),lofo.estimator,lolo.estimator]))
    picked=validation.query("dataset=='mean' and estimator in @keys").copy()
    table_views=picked[["estimator","protocol","rmse","family_balanced_rmse","worst_family_rmse","mae","oos_r2","pairwise_accuracy"]]
    view=table[["estimator","rmse","family_balanced_rmse","worst_family_rmse","mae","family_balanced_ranking_accuracy"]]
    per_family=table[table.estimator.isin(keys)][["estimator",*sum(([f+"_rmse",f+"_ranking_accuracy"] for f in FAMILIES),[])]]
    sensitivity=validation.query("protocol=='lofo' and estimator in @keys")[["dataset","estimator","family_balanced_rmse","worst_family_rmse","rmse"]]
    cor=pd.read_csv(OUT/"metric_correlations.csv")
    focal_corr=cor.set_index("feature").loc[list(F.values())].copy()
    focal_corr["measure"]=[PRETTY[n] for n in F]
    family_cols=["within_"+f+"_spearman" for f in FAMILIES]
    focal_view=focal_corr[["measure","pearson","spearman","kendall","screen_spearman","confirm_spearman",
                           "between_family_mean_spearman","within_family_rank_correlation",*family_cols]]
    measured=cor.dropna(subset=["spearman"])
    top=measured.assign(magnitude=abs(measured.spearman)).nlargest(12,"magnitude")
    top=top[["feature","pearson","spearman","kendall","within_family_rank_correlation",
             "between_family_mean_spearman","delete_one_spearman_min","delete_one_spearman_max"]]
    differences=[]
    for family in FAMILIES:
        key="within_"+family+"_spearman"
        t=focal_corr.loc[focal_corr[key].abs().idxmax()]
        u=measured.loc[measured[key].abs().idxmax()]
        differences.append({"family":family,"best_focal_measure":t["measure"],"focal_ρ":t[key],
                            "highest_exploratory_abs_ρ_feature":u.feature,"exploratory_ρ":u[key]})
    within=pd.DataFrame(differences)
    stability=pd.read_csv(OUT/"coefficient_stability.csv")
    stab=stability.query("dataset=='mean' and protocol=='lofo' and estimator in @keys")[
      ["estimator","feature","selection_frequency","positive","negative","zero","original_min","original_median","original_max"]]
    focus_gaps=gaps.query("protocol=='lofo' and estimator in @keys and band=='near'")
    focus_gaps=focus_gaps[focus_gaps.estimator.isin([provisional,"frozen_retrieval","ols:identity:speed_rmse"])]
    q=pred.query("dataset=='mean' and protocol=='lofo' and estimator==@provisional").copy()
    q["residual"]=q.prediction-q.actual
    worst=q.assign(abs_residual=q.residual.abs()).nlargest(5,"abs_residual")[
        ["model","family","actual","prediction","residual","extrapolation"]]
    influence=pd.read_csv(OUT/"delete_one_influence.csv").query("estimator==@provisional").nlargest(4,"max_abs_change")
    eq=pd.DataFrame([{"Role":role,"Estimator":est,"Equation":saved["models"][est]["equation"]}
                      for role,est in {"Provisional":provisional,**short}.items()])
    lineage=pd.read_csv(OUT/"lineage_assignments.csv").query("primary").groupby(["family","lineage"]).model.apply(", ".join).reset_index()
    _,metrics,_=load()
    primary=meta.loc[meta.index!="ref_long"].copy()
    primary["retrieval"]=metrics["mean"].loc[primary.index,F["retrieval"]]
    weak=pred.query("dataset=='mean' and protocol=='lofo' and estimator=='frozen_retrieval'").copy()
    weak["signed_error"]=weak.prediction-weak.actual
    family_means=primary.groupby("family").agg(models=("official_score","size"),mean_official=("official_score","mean"),
                      mean_retrieval=("retrieval","mean")).join(weak.groupby("family").signed_error.mean()).reset_index()
    z=saved["models"][provisional]
    absq=z["empirical_lofo_absolute_residual_quantiles"]
    input_explanations=pd.DataFrame([{"Alias":alias,"Definition key":key,"Readout / target":PRETTY[alias]} for alias,key in F.items()])
    no_causal=("Metric associations are exploratory. The focal list was already informed by this dataset. Neither nested validation "
               "nor the predeclared broad search makes this a prospective test. Comparing estimator classes on the same outer predictions "
               "creates selection optimism.")
    audit=("Twenty-two held-out models contribute one score each, with 8 conventional vector, 8 structured vector, and 6 persistent spatial CNN models. "
           "Reference Long appears only in the 23-model sensitivity dataset because it trained on both local evaluation splits. "
           "Hashes were checked against the exact locally identified exports. Official score labels come from the supplied records. "
           "All primary features equally average screening and confirmation. Archived sensitivity substitutes only matching screening metrics and keeps newly computed columns for unavailable archived measures.")
    method=("For LOMO, inner folds leave one model out. For LOFO, inner folds alternate the two training families, so each inner fit sees one family. "
            "For LOLO, inner folds leave one of the remaining lineages out. Every fit estimates median imputation, constant filtering, and scaling on its own training slice. "
            "Fixed specifications retain their predeclared terms. The broad selector searches only pooled horizon summaries, keeps at most one feature per category, "
            "filters redundancy at absolute Spearman 0.85 and repeats selection inside every inner fold. Ridge uses SSE + alpha times squared coefficient norm. "
            "Lasso and elastic net use the scikit-learn objectives after standardization. Isotonic orientation and clipping endpoints come from the training slice. "
            "OOS R² compares with the corresponding fold mean, and ties get half credit in the pairwise metric.")
    leading=(f"{provisional} is the provisional estimator, with family-balanced LOFO RMSE {pr.family_balanced_rmse:.4f}, pooled LOFO RMSE "
             f"{pr.rmse:.4f}, and worst-family RMSE {pr.worst_family_rmse:.4f}. The fold mean and old retrieval formula reached "
             f"{mean.family_balanced_rmse:.4f} and {retrieval.family_balanced_rmse:.4f} respectively on the same family-balanced metric.")
    q1=(f"The largest full-dataset absolute Spearman association was {top.iloc[0].feature} ({top.iloc[0].spearman:+.3f}). "
        f"Among the predeclared linear single metrics, {short['fixed_single']} had the lowest family-balanced LOFO RMSE ({focal.family_balanced_rmse:.4f}). "
        "The broad correlation winner was found after searching the entire dataset.")
    speed=focal_corr.loc[F["speed_rmse"],family_cols].to_numpy(float)
    velocity=focal_corr.loc[F["velocity_rmse"],family_cols].to_numpy(float)
    teacher=focal_corr.loc[F["teacher_nmse"]]
    speed_lofo=summary_row(validation,"mean","lofo","ols:identity:speed_rmse")
    q2=(f"Prediction-trained speed RMSE has Spearman {speed[0]:+.2f}, {speed[1]:+.2f} and {speed[2]:+.2f} "
        f"in conventional, structured and spatial models, respectively; velocity RMSE has {velocity[0]:+.2f}, "
        f"{velocity[1]:+.2f} and {velocity[2]:+.2f}. Teacher-forced NMSE is negative within all three families "
        f"but pooled Spearman is {teacher.spearman:+.2f}. Speed gives {speed_lofo.family_balanced_ranking_accuracy:.1%} "
        f"family-balanced within-family ordering versus {pr.family_balanced_ranking_accuracy:.1%} for the provisional numerical estimator, "
        f"but its numerical RMSE is worse ({speed_lofo.family_balanced_rmse:.4f}). Family means provide only three points and "
        "within-family samples range from six to eight.")
    q3=(f"The best fixed two-term and three-term family-balanced errors were {pair.family_balanced_rmse:.4f} and {triple.family_balanced_rmse:.4f}, "
        f"against {focal.family_balanced_rmse:.4f} for the best fixed single. "
        f"The best adaptive procedure reached {adaptive.family_balanced_rmse:.4f}.")
    raw="ols:identity:"+nonlin.estimator.split(":")[-1]
    wins=[]
    for case in ("mean","screen","confirm"):
        a=summary_row(validation,case,"lofo",nonlin.estimator)
        b=summary_row(validation,case,"lofo",raw)
        if a is not None and b is not None:
            wins.append((case,a.family_balanced_rmse-b.family_balanced_rmse))
    matched=", ".join(f"{case} {gap:+.4f}" for case,gap in wins)
    q4=(f"The best restricted nonlinear specification, {nonlin.estimator}, reached {nonlin.family_balanced_rmse:.4f} family-balanced LOFO RMSE. "
        f"Its change against the raw linear fit on the same term was {matched}. "
        "Repeated splits are robustness checks on the same 22 official scores. These results cannot establish a prospective nonlinear advantage.")
    q5=(f"The lowest observed family-balanced LOFO error was {lofo.family_balanced_rmse:.4f} for {lofo.estimator}. "
        f"The best predeclared affine specification was {best_fixed.estimator} at {best_fixed.family_balanced_rmse:.4f}. "
        "The provisional decision applies the predeclared simplicity margin among affine specifications and compares with the mean baseline.")
    q6=(f"The best observed pooled LOLO RMSE was {lolo.rmse:.4f} for {lolo.estimator}. Among fixed affine specifications, "
        f"{fixed_lolo.estimator} reached {fixed_lolo.rmse:.4f}. Under equal family weighting, {balanced_lolo.estimator} led at "
        f"{balanced_lolo.family_balanced_rmse:.4f}. LOLO can retain other lineages from the same architecture family.")
    near=focus_gaps.query("estimator==@provisional and scope=='within_family'").sort_values("gap")
    gap_text=", ".join(f"around {r.gap:.2f}, {r.accuracy:.0%} on {r.pairs} pairs" if r.pairs else
                       f"around {r.gap:.2f}, no pairs" for r in near.itertuples())
    q7=(f"For the provisional estimator, within-family LOFO ranking was {gap_text}. "
        "The near band is ±25% of the named score gap. The CSV also gives at-least thresholds. "
        "Within-family rankings avoid rewarding simple family separation. Pairs reuse the same models, and some bins have few or zero pairs. "
        "These observed fractions do not establish the ability to distinguish future models.")
    rank=focal_corr.loc[F["retrieval"],family_cols].to_numpy(float)
    q8=(f"Pooled retrieval ranks conventional vector models well in this sample (ρ {rank[0]:+.2f}), with different relationships "
        f"in structured (ρ {rank[1]:+.2f}) and spatial CNN models (ρ {rank[2]:+.2f}). "
        "The old formula compresses official predictions when families occupy similar retrieval ranges. Its signed family biases appear in the family table.")
    if z.get("features"):
        local_delta=metrics["screen"][z["features"]].loc[primary.index]-metrics["confirm"][z["features"]].loc[primary.index]
        change=np.abs(local_delta.to_numpy()@np.asarray(z["original_coefficients"]))
        split_shift=f" Applying the frozen equation separately to the two splits changes estimates by a median {np.median(change):.4f} and maximum {change.max():.4f}. This is local split sensitivity."
    else:
        split_shift=""
    metric_note=""
    if provisional=="ols:identity:enc_temporal_ratio":
        low,high=z["train_min"][0],z["train_max"][0]
        metric_note=(f" The input is the ratio of mean feature variance after subtracting each window's five-horizon "
                     f"encoded-target mean to mean feature variance before temporal centering. Pooled ratios from screening "
                     f"and confirmation are averaged. The full-fit input range is {low:.4f}–{high:.4f}. "
                     f"In LOFO, {pr.extrapolation_fraction:.0%} of the held-out models fall outside their fold's training range.")
    q9=(f"The frozen provisional equation is {z['equation']}. Input ranges, preprocessing and exact coefficients are in candidate_estimators.json. "
        f"The median, 80th and 90th percentiles of absolute LOFO errors were {absq['0.5']:.4f}, {absq['0.8']:.4f} and {absq['0.9']:.4f}. "
        f"{metric_note}{split_shift} The held-out residuals and delete-one refits capture different sources of error. They do not provide a calibrated interval for unseen architectures.")
    q10=("For prospective testing, aim for roughly 15–20 new official artifacts across at least three new families, with several models per family and overlapping "
         "official-score ranges. This is a design target, not a power guarantee. Freeze the equation and evaluation protocol first. Compare with the fold-mean and "
         "old retrieval controls, inspect each family's errors and report within-family accuracy for the intended score gaps.")
    questions=[("1. Best individual metric",q1),("2. Within-family relationships",q2),("3. Multiple metrics",q3),
               ("4. Restricted nonlinear models",q4),("5. Unseen architecture families",q5),("6. Unseen lineages",q6),
               ("7. Resolution at small score gaps",q7),("8. Why retrieval failed",q8),("9. Provisional estimator",q9),
               ("10. Prospective evidence",q10)]
    links=["metric_correlations.csv","metric_redundancy.csv","metric_redundancy_matrix.npz","validation_results.csv",
           "out_of_fold_predictions.csv","fold_feature_selections.csv","coefficient_stability.csv","family_assignments.csv",
           "lineage_assignments.csv","candidate_estimators.json","ranking_by_score_gap.csv","delete_one_influence.csv","archived_screen_replacements.csv"]
    panels=[("Predeclared metric keys",input_explanations),("Strongest exploratory correlations",top),
            ("Focal correlations and family separation",focal_view),("Within-family rankings",within),
            ("Architecture family means and frozen retrieval bias",family_means),("Predictor comparison",view),
            ("Shortlist across validation protocols",table_views),("Per-family held-out performance",per_family),
            ("Split and checkpoint sensitivity",sensitivity),("Original-unit equations",eq),
            ("Coefficient and selection stability",stab),("Largest delete-one refit shifts",influence),
            ("Score gap ranking accuracy",focus_gaps),("Worst held-out errors",worst),("Lineage assignments",lineage)]
    css="body{font:16px system-ui;margin:32px auto;max-width:1320px;padding:0 18px;color:#172333} h2{margin-top:34px} p{max-width:95ch} table{border-collapse:collapse}th,td{padding:7px;border-bottom:1px solid #dce4ea;white-space:nowrap}th{background:#eef4f7}.table{overflow:auto;max-height:560px}img{max-width:100%}a{color:#075280}"
    headline="Official score prediction"
    figures=[("actual_vs_oof.png","Actual versus leave-one-family-out predictions"),
             ("residuals_by_model.png","Prediction residuals by model and family"),
             ("metric_clusters.png","Exploratory rank correlation clusters")]
    files=" · ".join(f'<a href="{f}">{f}</a>' for f in links)
    files+=' · <a href="../../master_metrics/report/metric_dictionary.md">Master metric dictionary</a>'
    body=("<!doctype html><meta charset='utf-8'><meta name='viewport' content='width=device-width'>"
          f"<title>{headline}</title><style>{css}</style><h1>{headline}</h1>"
          +"".join(f"<p>{html.escape(t)}</p>" for t in (leading,audit,method,no_causal))
          +f"<p>{files}</p><h2>Research questions</h2>"
          +"".join(f"<h3>{html.escape(t)}</h3><p>{html.escape(d)}</p>" for t,d in questions)
          +'<h2>Held-out predictions and redundancy</h2>'
          +''.join(f'<figure><img src="{f}" alt="{title}"><figcaption>{title}</figcaption></figure>' for f,title in figures)
          +"".join(f"<h2>{html.escape(t)}</h2>"+html_table(d) for t,d in panels))
    (OUT/"analysis_report.html").write_text(body)
    markdown=[f"# {headline}",leading,"## Dataset audit",audit,"## Methods and limitations",method,no_causal,
              "## Research questions"]
    markdown.extend(f"### {title}\n\n{answer}" for title,answer in questions)
    markdown.append("## Held-out predictions and redundancy")
    markdown.extend(f"![{title}]({path})\n\n*{title}*" for path,title in figures)
    markdown.extend(f"## {title}\n\n{md_table(table)}" for title,table in panels)
    markdown.extend(("## Analysis artifacts", "\n".join(
        [f"- [{path}]({path})" for path in links]
        + ["- [Master metric dictionary](../../master_metrics/report/metric_dictionary.md)"])))
    (OUT/"analysis_report.md").write_text("\n\n".join(markdown)+"\n")
    summary=f"# {headline}\n\n{leading}\n\n{audit}\n\n{no_causal}\n\n"
    summary+="\n\n".join(f"## {t}\n\n{d}" for t,d in questions)
    summary+="\n\n## Model comparison\n\n"+md_table(table_views)
    summary+="\n\n## Gap resolution\n\n"+md_table(focus_gaps)
    summary+="\n\n[Full report](analysis_report.md) · [Frozen equations](candidate_estimators.json) · [Validation CSV](validation_results.csv)\n"
    (OUT/"summary.md").write_text(summary)
