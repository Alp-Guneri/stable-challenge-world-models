"""Assemble validation metrics, frozen equations and the official-score analysis report."""
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from official_score_cv import Engine, F, pair_acc, score, specifications
from official_score_data import CONFIG, CONFIG_PATH, INPUT, OUT, load
from master_inventory import sha

DATASETS=("mean","screen","confirm","mean_with_ref_long","screen_archived")
AXIS=["dataset","protocol","estimator"]
COLORS={"conventional_vector":"#0072B2","structured_vector":"#D55E00","persistent_spatial_cnn":"#009E73"}
BASELINES=("mean","frozen_retrieval","ols:identity:retrieval")


def html_table(df):
    return '<div class="table">'+df.round(4).astype(object).where(df.notna(),"—").to_html(index=False,border=0,escape=True)+'</div>'


def md_table(df):
    from breakthrough_report import markdown_table
    return markdown_table(df.round(4).astype(object).where(df.notna(),"—"))


def description(label):
    aliases={"mean":"Fold mean","frozen_retrieval":"Frozen retrieval","family_mean":"Family mean (LOMO only)"}
    if label in aliases:
        return aliases[label]
    if label.startswith("ols:"):
        _,transform,terms=label.split(":",2)
        return f"{transform} · {terms}" if transform!="identity" else terms
    return label


def names(table):
    selected=table.query("dataset=='mean' and protocol=='lofo'").sort_values(["family_balanced_rmse","worst_family_rmse"])
    fixed=[r for r in selected.itertuples() if r.estimator.startswith("ols:identity:")]
    best=min(r.family_balanced_rmse for r in fixed)
    simple=min((r for r in fixed if r.family_balanced_rmse<=best+.005),
               key=lambda r:(r.estimator.count("+"),r.worst_family_rmse,r.family_balanced_rmse))
    mean=selected[selected.estimator=="mean"].iloc[0]
    provisional=simple.estimator
    if mean.family_balanced_rmse<=simple.family_balanced_rmse:
        provisional="mean"
    return provisional,{
        "speed_ranking_diagnostic":"ols:identity:speed_rmse",
        "fixed_single":next(r.estimator for r in fixed if "+" not in r.estimator),
        "fixed_pair":next(r.estimator for r in fixed if r.estimator.count("+")==1),
        "fixed_triple":next(r.estimator for r in fixed if r.estimator.count("+")==2),
        "adaptive":selected[selected.estimator.str.startswith(("nested_","broad_"))].iloc[0].estimator,
        "restricted_nonlinear":selected[selected.estimator.str.startswith(("isotonic:","ols:log:","ols:quadratic:"))].iloc[0].estimator,
    }


def stability(folds):
    records=[]
    for row in folds.itertuples():
        d=json.loads(row.state_json)
        feats=d.get("features",[])
        for i, coef in enumerate(d.get("original_coefficients",[])):
            key=feats[0] if d["transform"]=="quadratic" else feats[i]
            records.append(dict(dataset=row.dataset,protocol=row.protocol,estimator=row.estimator,fold=row.fold,
                                feature=key,transform=d["transform"],power=i+1 if d["transform"]=="quadratic" else 1,
                                coefficient=coef,standardized_coefficient=d.get("standardized_coefficients",[np.nan]*len(feats))[i]))
    raw=pd.DataFrame(records)
    sizes=folds.groupby(AXIS).size()
    out=[]
    for (ds,pr,est,feat,trans,power),g in raw.groupby(AXIS+["feature","transform","power"]):
        x=g.coefficient
        row=dict(dataset=ds,protocol=pr,estimator=est,feature=feat,transform=trans,power=power,
                    folds_selected=len(g),selection_frequency=len(g)/sizes.loc[ds,pr,est],
                    positive=int((x>1e-10).sum()),negative=int((x< -1e-10).sum()),zero=int((abs(x)<=1e-10).sum()),
                    original_min=x.min(),original_median=x.median(),original_max=x.max(),
                    standardized_median=g.standardized_coefficient.median())
        out.append(row)
    return pd.DataFrame(out)


def resolution(pred):
    out=[]
    for (protocol,est),g in pred.query("dataset=='mean'").groupby(["protocol","estimator"]):
        for scope in ("all_pairs","within_family"):
            i,j=np.triu_indices(len(g),1)
            diff=g.actual.to_numpy()[i]-g.actual.to_numpy()[j]
            rank=g.prediction.to_numpy()[i]-g.prediction.to_numpy()[j]
            same=g.family.to_numpy()[i]==g.family.to_numpy()[j]
            for gap in (.02,.05,.10):
                for band in ("near","at_least"):
                    take=(np.abs(diff)>=gap) if band=="at_least" else ((np.abs(diff)>=.75*gap)&(np.abs(diff)<=1.25*gap))
                    if scope=="within_family": take&=same
                    outcomes=(diff[take]*rank[take]>0)+.5*(rank[take]==0)
                    out.append(dict(protocol=protocol,estimator=est,scope=scope,gap=gap,band=band,
                                    pairs=take.sum(),accuracy=outcomes.mean() if len(outcomes) else np.nan))
    return pd.DataFrame(out)


def candidates(meta,metrics,schema,provisional,short,validation,pred):
    fixed,grids=specifications()
    meta=meta.drop(CONFIG["exclude_primary"])
    eng=Engine(meta,metrics["mean"],schema)
    all_idx=np.arange(len(meta))
    configurations={}
    influence=[]
    for name in dict.fromkeys([provisional,*short.values(),*BASELINES]):
        grid=[fixed[name]] if name in fixed else grids[name]
        spec,inner=eng.choose("lofo",all_idx,grid)
        fitted,state,flags=eng.fit(spec,all_idx,all_idx,True)
        state["estimator"]=name
        state["inner_family_cv_rmse_full_fit"]=inner
        state["equation"]=equation(state)
        state["checks"]=validation.query("dataset=='mean' and estimator==@name").astype(object).where(lambda d:d.notna(),"").to_dict("records")
        q=pred.query("dataset=='mean' and protocol=='lofo' and estimator==@name").copy()
        q["residual"]=q.prediction-q.actual
        state["empirical_lofo_absolute_residual_quantiles"]={str(x):float(np.quantile(abs(q.residual),x)) for x in (.5,.8,.9,1.)}
        state["lofo_worst_observations"]=q.assign(abs_error=abs(q.residual)).nlargest(3,"abs_error")[
             ["model","family","actual","prediction","residual","extrapolation"]].to_dict("records")
        if spec.kind in ("mean","ols","ridge","lasso","elastic","isotonic") and name!="frozen_retrieval":
            for i,model in enumerate(meta.index):
                keep=all_idx[all_idx!=i]
                new_spec,_=eng.choose("lofo",keep,grid)
                new,state2,_=eng.fit(new_spec,keep,all_idx,True)
                diff=new-fitted
                coeff=state2.get("original_coefficients",[])
                influence.append(dict(estimator=name,omitted_model=model,max_abs_change=np.abs(diff).max(),
                       mean_abs_change=np.abs(diff).mean(),omitted_prediction_change=diff[i],
                       refit_spec=new_spec.label,refit_coefficients=json.dumps(coeff)))
        # Confirm serialized intercept and coefficients reproduce the full-fit implementation.
        if spec.kind in ("ols","ridge","lasso","elastic") and state.get("original_coefficients"):
            a=metrics["mean"].loc[meta.index,state["features"]].to_numpy()
            if spec.transform=="log": a=np.log(a)
            if spec.transform=="quadratic": a=np.c_[a,a[:,0]**2]
            np.testing.assert_allclose(fitted,state["intercept"]+a@state["original_coefficients"],rtol=1e-11,atol=1e-11)
        configurations[name]=state
    pd.DataFrame(influence).to_csv(OUT/"delete_one_influence.csv",index=False)
    result={"provisional":provisional,"purpose":"Retrospective frozen estimator for prospective evaluation only",
            "score_scale":"absolute official score","input_aggregation":"equal mean of screening and confirmation metrics",
            "training_model_ids":meta.index.tolist(),"config_sha256":sha(CONFIG_PATH),
            "master_metrics_sha256":sha(INPUT/"master_metrics.csv"),"metric_dictionary":"../../master_metrics/report/metric_dictionary.md",
            "shortlist":short,"models":configurations}
    (OUT/"candidate_estimators.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    return result


def equation(state):
    if "knots_output" in state:
        return "Piecewise linear interpolation through stored knots, clipped at the training endpoints"
    terms=state.get("features",[])
    if not terms:
        return f"S = {state['intercept']:.10g}"
    labels={v:k for k,v in F.items()}
    labels=[labels.get(key,key) for key in terms]
    if state["transform"]=="log": labels=[f"ln({x})" for x in labels]
    if state["transform"]=="quadratic": labels.append(labels[0]+"²")
    return f"S = {state['intercept']:.10g}"+"".join(f" {coef:+.10g} × {label}" for coef,label in zip(state["original_coefficients"],labels))


def figures(pred,provisional,short):
    picks=list(dict.fromkeys([provisional,short["fixed_single"],"frozen_retrieval","mean"]))[:4]
    fig,axes=plt.subplots(1,len(picks),figsize=(3.6*len(picks),4.0),layout="constrained",sharex=True,sharey=True)
    use=pred.query("dataset=='mean' and protocol=='lofo'")
    for ax,est in zip(np.atleast_1d(axes),picks):
        z=use[use.estimator==est]
        for g,t in z.groupby("family"):
            ax.scatter(t.actual,t.prediction,s=35,color=COLORS[g],label=g.replace("_"," "))
        lo=min(.70,z.prediction.min()); hi=max(1.20,z.prediction.max())
        ax.plot([lo,hi],[lo,hi],":",color="#566473")
        ax.set(title=description(est),xlabel="Actual official score")
        ax.grid(alpha=.15)
    np.atleast_1d(axes)[0].set_ylabel("Held-out predicted score")
    np.atleast_1d(axes)[-1].legend(fontsize=8,loc="best")
    fig.savefig(OUT/"actual_vs_oof.png",dpi=160);plt.close(fig)
    z=use[use.estimator==provisional].copy().sort_values(["family","actual"])
    fig,ax=plt.subplots(figsize=(11,4.5),layout="constrained")
    ax.bar(z.model,z.prediction-z.actual,color=[COLORS[g] for g in z.family])
    ax.axhline(0,color="#222",lw=1)
    ax.tick_params(axis="x",rotation=45)
    ax.set(ylabel="Predicted minus actual",title=f"Leave-one-family-out residuals · {description(provisional)}")
    for name,color in COLORS.items(): ax.scatter([],[],color=color,label=name.replace("_"," "))
    ax.legend(ncols=3,fontsize=8)
    fig.savefig(OUT/"residuals_by_model.png",dpi=150);plt.close(fig)
    cor=pd.read_csv(OUT/"metric_correlations.csv").dropna(subset=["spearman"])
    nodes=pd.read_csv(OUT/"metric_redundancy.csv")
    sample=cor.assign(magnitude=abs(cor.spearman)).sort_values("magnitude",ascending=False).merge(nodes,on="feature")
    top=sample.drop_duplicates("cluster").head(24).sort_values("cluster")
    with np.load(OUT/"metric_redundancy_matrix.npz") as f:
        seek={k:i for i,k in enumerate(f["feature"])}
        idx=[seek[k] for k in top.feature]
        mat=f["spearman"][np.ix_(idx,idx)]
    fig,ax=plt.subplots(figsize=(8,7),layout="constrained")
    im=ax.imshow(mat,vmin=-1,vmax=1,cmap="RdBu_r")
    labels=[f"{i+1} · {k[:38]}" for i,k in enumerate(top.metric)]
    ax.set(yticks=np.arange(len(labels)),yticklabels=labels,xticks=np.arange(len(labels)),xticklabels=np.arange(1,len(labels)+1))
    ax.tick_params(axis="both",labelsize=7)
    fig.colorbar(im,ax=ax,label="Spearman ρ")
    ax.set_title("Representative metric clusters · exploratory")
    top[["feature","cluster","spearman"]].to_csv(OUT/"redundancy_figure_features.csv",index=False)
    fig.savefig(OUT/"metric_clusters.png",dpi=150);plt.close(fig)


def render():
    meta,metrics,schema=load()
    pred=pd.concat([pd.read_csv(OUT/f"oof_{c}.csv") for c in DATASETS],ignore_index=True)
    folds=pd.concat([pd.read_csv(OUT/f"folds_{c}.csv") for c in DATASETS],ignore_index=True)
    assert not pred.duplicated(AXIS+["model"]).any()
    expected=pred.dataset.map({c:(23 if c=="mean_with_ref_long" else 22) for c in DATASETS})
    assert (pred.groupby(AXIS).model.transform("size")==expected).all()
    assert np.isfinite(pred.prediction).all()
    assert np.allclose(pred.actual,pred.model.map(meta.official_score))
    # Reconstruct outer and inner partitions to audit disjoint grouping and sample counts.
    for r in folds.itertuples():
        dataset=meta if r.dataset=="mean_with_ref_long" else meta.drop(CONFIG["exclude_primary"])
        held=r.held_models.split(";")
        train=dataset.drop(index=held)
        assert len(train)==r.train_n and len(held)+len(train)==len(dataset)
        if r.protocol!="lomo":
            ident="family" if r.protocol=="lofo" else "lineage"
            assert set(dataset.loc[held,ident])=={r.fold} and r.fold not in set(train[ident])
    validation=pd.DataFrame([dict(zip(AXIS,k),**score(g)) for k,g in pred.groupby(AXIS)])
    validation.to_csv(OUT/"validation_results.csv",index=False)
    pred.assign(residual=pred.prediction-pred.actual).to_csv(OUT/"out_of_fold_predictions.csv",index=False)
    folds.to_csv(OUT/"fold_feature_selections.csv",index=False)
    stability(folds).to_csv(OUT/"coefficient_stability.csv",index=False)
    keep=meta.assign(primary=~meta.index.isin(CONFIG["exclude_primary"]))
    keep[["official_score","family","architecture_evidence","encoder_family","predictor_family","internal_state","primary"]].to_csv(OUT/"family_assignments.csv")
    keep[["lineage","family","primary"]].to_csv(OUT/"lineage_assignments.csv")
    provisional,short=names(validation)
    saved=candidates(meta,metrics,schema,provisional,short,validation,pred)
    gaps=resolution(pred)
    gaps.to_csv(OUT/"ranking_by_score_gap.csv",index=False)
    figures(pred,provisional,short)
    from official_score_findings import write_report
    write_report(meta,validation,pred,folds,gaps,saved,html_table,md_table)
    print("Provisional:",provisional,flush=True)


if __name__=="__main__":
    render()
