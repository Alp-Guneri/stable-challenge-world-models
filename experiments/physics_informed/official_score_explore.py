"""Exploratory metric correlations and redundancy. Outputs are never used for model selection."""
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster,linkage
from scipy.spatial.distance import squareform
from scipy.stats import kendalltau,rankdata

from official_score_data import CONFIG, OUT, load


def corr(x,y):
    x=np.asarray(x,float)
    y=np.asarray(y,float)
    x=x-x.mean(0)
    y=y-y.mean()
    d=np.linalg.norm(x,axis=0)*np.linalg.norm(y)
    return np.divide(y@x,d,out=np.full(x.shape[1],np.nan),where=d>0)


def ranks(x): return rankdata(x,axis=0)


def spearman(x,y): return corr(ranks(x),rankdata(y))


def bounds(x):
    good=np.isfinite(x).any(0)
    low=np.full(x.shape[1],np.nan); high=low.copy()
    low[good]=np.nanmin(x[:,good],axis=0); high[good]=np.nanmax(x[:,good],axis=0)
    return low,high


def run(meta,metrics,schema):
    meta=meta.drop(CONFIG["exclude_primary"])
    y=meta.official_score.to_numpy()
    family=meta.family.to_numpy()
    families=np.unique(family)
    ab=metrics["mean"].loc[meta.index]
    # Metric missingness is recorded, without outcome-based exclusions.
    available=ab.columns[ab.notna().all() & (ab.std()>1e-12)]
    x=ab[available].to_numpy()
    assert np.isfinite(x).all()
    values=pd.DataFrame(index=available)
    values["pearson"]=corr(x,y)
    values["spearman"]=spearman(x,y)
    values["kendall"]=[kendalltau(col,y).statistic for col in x.T]
    for split in ("screen","confirm"):
        d=metrics[split].loc[meta.index,available].to_numpy()
        values[split+"_pearson"]=corr(d,y)
        values[split+"_spearman"]=spearman(d,y)
        values[split+"_kendall"]=[kendalltau(col,y).statistic for col in d.T]
    standardized=np.empty_like(x)
    yr=np.empty_like(y)
    for g in families:
        mask=family==g
        values["within_"+g+"_spearman"]=spearman(x[mask],y[mask])
        values["without_"+g+"_spearman"]=spearman(x[~mask],y[~mask])
        values["without_"+g+"_pearson"]=corr(x[~mask],y[~mask])
        values["without_"+g+"_kendall"]=[kendalltau(col,y[~mask]).statistic for col in x[~mask].T]
        rank=ranks(x[mask])
        standardized[mask]=(rank-rank.mean(0))/np.maximum(rank.std(0),1e-12)
        r=rankdata(y[mask])
        yr[mask]=(r-r.mean())/r.std()
    values["within_family_rank_correlation"]=corr(standardized,yr)
    values["between_family_mean_spearman"]=spearman(np.stack([x[family==g].mean(0) for g in families]),
                                                    np.asarray([y[family==g].mean() for g in families]))
    leave=[]
    for i,n in enumerate(meta.index):
        mask=np.arange(len(y))!=i
        a=spearman(x[mask],y[mask])
        values["without_model_"+n+"_spearman"]=a
        values["without_model_"+n+"_pearson"]=corr(x[mask],y[mask])
        values["without_model_"+n+"_kendall"]=[kendalltau(col,y[mask]).statistic for col in x[mask].T]
        leave.append(a)
    values["delete_one_spearman_min"],values["delete_one_spearman_max"]=bounds(np.stack(leave))
    out=schema.join(values)
    out["coverage"]=ab.notna().sum()
    out["status"]=np.where(out.index.isin(available),"measured","constant or incomplete")
    out.index.name="feature"
    out.to_csv(OUT/"metric_correlations.csv")
    m=np.corrcoef(ranks(x),rowvar=False)
    m=np.clip(np.nan_to_num(m),-1,1)
    np.fill_diagonal(m,1)
    dist=(1-np.abs(m)); np.fill_diagonal(dist,0)
    cluster=fcluster(linkage(squareform(dist,checks=False),method="average"),t=1-CONFIG["redundancy_abs_spearman"],criterion="distance")
    np.savez_compressed(OUT/"metric_redundancy_matrix.npz",feature=available.to_numpy(dtype=str),spearman=m.astype(np.float32))
    independently=np.abs(m)
    np.fill_diagonal(independently,-1)
    nearby=independently.argmax(1)
    table=pd.DataFrame({"feature":available,"cluster":cluster,"nearest_feature":available[nearby],
                        "signed_spearman":m[np.arange(len(available)),nearby]})
    table["cluster_size"]=table.groupby("cluster").feature.transform("size")
    table.to_csv(OUT/"metric_redundancy.csv",index=False)
    print("Explore:",len(available),"nonconstant complete metrics;",len(set(cluster)),"redundancy clusters",flush=True)


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    run(*load())
