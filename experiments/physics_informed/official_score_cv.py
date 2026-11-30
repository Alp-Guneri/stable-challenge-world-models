"""Nested, score-blind outer predictions from predeclared search procedures."""
import argparse
from dataclasses import dataclass
from itertools import combinations
import json
import warnings

import numpy as np
import pandas as pd
from scipy.stats import rankdata, kendalltau
from sklearn.exceptions import ConvergenceWarning
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import ElasticNet

from official_score_data import CONFIG, OUT, archived_screen, load

F=CONFIG["focal"]


@dataclass(frozen=True)
class Spec:
    kind: str="ols"
    terms: tuple=()
    count: int=0
    alpha: float=0.
    l1: float=0.
    transform: str="identity"

    @property
    def label(self):
        stem="+".join(self.terms) if self.terms else f"broad{self.count}"
        return f"{self.kind}:{self.transform}:{stem}"+(f":a{self.alpha:g}:l1{self.l1:g}" if self.alpha else "")


def specifications():
    fixed={"mean":Spec("mean"),"frozen_retrieval":Spec("frozen",("retrieval",)),
           "family_mean":Spec("family")}
    focal=[Spec(terms=(k,)) for k in F]
    focal.extend(Spec(terms=tuple(t)) for t in CONFIG["fixed_pairs"]+CONFIG["fixed_triples"])
    nonlinear=[Spec(terms=(k,),transform="log") for k in CONFIG["positive_error_transforms"]]
    for k in CONFIG["nonlinear_fixed_inputs"]:
        nonlinear.extend([Spec(terms=(k,),transform="quadratic"),Spec("isotonic",(k,))])
    fixed.update((s.label,s) for s in focal+nonlinear)
    for count in (1,2,3):
        s=Spec(count=count)
        fixed[f"broad_ols_{count}"]=s
    grids={"nested_focal_linear":focal,"nested_focal_all":focal+nonlinear}
    for count in (1,2,3):
        for kind in ("ridge","lasso","elastic"):
            ratios=CONFIG["l1_ratios"] if kind=="elastic" else [1.] if kind=="lasso" else [0.]
            grids[f"nested_broad_{kind}_{count}"]=[
                Spec(kind,count=count,alpha=a,l1=r) for a in CONFIG["alpha"] for r in ratios]
    return fixed,grids


def grouped(labels,items):
    labels=np.asarray(labels)
    ids=labels[items]
    return [(items[ids!=k],items[ids==k],str(k)) for k in np.unique(ids)]


def inner_groups(protocol,meta,train):
    attr={"lomo":"model","lofo":"family","lolo":"lineage"}[protocol]
    labels=meta.index.to_numpy() if attr=="model" else meta[attr].to_numpy()
    return grouped(labels,train)


def association(x,y):
    x=rankdata(x,axis=0)
    x=x-x.mean(0)
    y=rankdata(y)
    y=y-y.mean()
    den=np.linalg.norm(x,axis=0)*np.linalg.norm(y)
    return np.divide(y@x,den,out=np.zeros(x.shape[1]),where=den>0)


class Engine:
    def __init__(self,meta,metrics,schema):
        self.meta=meta
        self.y=meta.official_score.to_numpy()
        self.x=metrics.loc[meta.index].to_numpy(float)
        self.names=np.asarray(metrics.columns)
        self.index={k:i for i,k in enumerate(self.names)}
        self.scopes=schema.loc[self.names,"category"].to_numpy()
        self.broad=np.flatnonzero([k.startswith("pooled__mean__") for k in self.names])
        self.cache={}

    def select(self,train,count):
        k=tuple(train)
        if k not in self.cache:
            ci=self.broad
            x=self.x[np.ix_(train,ci)]
            med=np.nanmedian(x,axis=0)
            x=np.where(np.isfinite(x),x,med)
            keep=np.isfinite(x).all(0)&(np.ptp(x,axis=0)>1e-12)
            ci,x=ci[keep],x[:,keep]
            assoc=association(x,self.y[train])
            rank=rankdata(x,axis=0)
            rank-=rank.mean(0)
            norm=np.linalg.norm(rank,axis=0)
            rank=np.divide(rank,norm,out=np.zeros_like(rank),where=norm>0)
            order=np.argsort(-np.abs(assoc),kind="stable")
            selected=[]; categories=set()
            for j in order:
                category=self.scopes[ci[j]]
                if category in categories: continue
                if selected and np.max(np.abs(rank[:,j]@rank[:,selected]))>=CONFIG["redundancy_abs_spearman"]:
                    continue
                selected.append(j);categories.add(category)
                if len(selected)==3: break
            self.cache[k]=ci[selected]
        return self.cache[k][:count]

    def process(self,spec,train,test):
        observed=self.x[np.ix_(train,self.indices(spec,train))]
        rawtest=self.x[np.ix_(test,self.indices(spec,train))]
        idx=self.indices(spec,train)
        valid=np.isfinite(observed).any(0)
        observed,rawtest,idx=observed[:,valid],rawtest[:,valid],idx[valid]
        med=np.nanmedian(observed,axis=0)
        x=np.where(np.isfinite(observed),observed,med)
        z=np.where(np.isfinite(rawtest),rawtest,med)
        low,high=np.min(x,axis=0),np.max(x,axis=0)
        keep=(high-low)>1e-12
        x,z,idx,med,low,high=(arr[...,keep] for arr in (x,z,idx,med,low,high))
        flags=np.any((z<low-1e-12)|(z>high+1e-12),axis=1)
        if spec.transform=="log":
            assert (x>0).all() and (z>0).all(),spec
            xt,zt=np.log(x),np.log(z)
        else:
            xt,zt=x,z
        center=xt.mean(0)
        scale=xt.std(0)
        return ((xt-center)/scale,(zt-center)/scale,idx,med,low,high,center,scale,flags)

    def indices(self,spec,train):
        return np.asarray([self.index[F[k]] for k in spec.terms],dtype=int) if spec.terms else self.select(train,spec.count)

    def fit(self,spec,train,test,details=False):
        y=self.y[train]
        start={"specified":spec.label,"kind":spec.kind,"transform":spec.transform,
               "alpha":spec.alpha,"l1_ratio":spec.l1}
        if spec.kind=="mean":
            return np.full(len(test),y.mean()),start|{"intercept":float(y.mean())},np.zeros(len(test),bool)
        if spec.kind=="family":
            fam=self.meta.family.to_numpy()
            values={key:float(y[fam[train]==key].mean()) for key in np.unique(fam[train])}
            return np.asarray([values.get(k,y.mean()) for k in fam[test]]),start|{"family_means":values},np.zeros(len(test),bool)
        if spec.kind=="frozen":
            col=self.index[F["retrieval"]]
            profile=self.x[train,col]
            values=self.x[test,col]
            return -.03438+1.37758*values,start|{"intercept":-.03438,
                           "features":[F["retrieval"]],"original_coefficients":[1.37758],
                           "train_min":[float(profile.min())],"train_max":[float(profile.max())]},(values<profile.min())|(values>profile.max())
        x,z,idx,med,low,high,center,scale,flags=self.process(spec,train,test)
        if len(idx)==0:
            return np.full(len(test),y.mean()),start|{"intercept":float(y.mean()),"features":[]},flags
        state=start|{"features":self.names[idx].tolist(),"impute_median":med.tolist(),
                     "train_min":low.tolist(),"train_max":high.tolist(),"standardize_center":center.tolist(),
                     "standardize_scale":scale.tolist()}
        if spec.kind=="isotonic":
            direction=bool(association(x,y)[0]>=0)
            model=IsotonicRegression(increasing=direction,out_of_bounds="clip").fit(x[:,0],y)
            if details:
                state.update(knots_input_original=(model.X_thresholds_*scale[0]+center[0]).tolist(),
                             knots_output=model.y_thresholds_.tolist(),increasing=direction)
            return model.predict(z[:,0]),state,flags
        quadratic=spec.transform=="quadratic"
        if quadratic:
            x=np.column_stack((x,x[:,0]**2))
            z=np.column_stack((z,z[:,0]**2))
        if spec.kind=="ols":
            a=np.column_stack((np.ones(len(y)),x))
            solution=np.linalg.lstsq(a,y,rcond=None)[0]
            intercept,coefs=solution[0],solution[1:]
        elif spec.kind=="ridge":
            coefs=np.linalg.solve(x.T@x+spec.alpha*np.eye(x.shape[-1]),x.T@(y-y.mean()))
            intercept=y.mean()
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore",ConvergenceWarning)
                model=ElasticNet(alpha=spec.alpha,l1_ratio=spec.l1,tol=1e-8,max_iter=30000).fit(x,y)
            intercept,coefs=model.intercept_,model.coef_
        if details:
            if quadratic:
                linear=coefs[0]/scale[0]-2*center[0]*coefs[1]/scale[0]**2
                original=[float(linear),float(coefs[1]/scale[0]**2)]
                offset=intercept-coefs[0]*center[0]/scale[0]+coefs[1]*(center[0]/scale[0])**2
            else:
                v=coefs/scale
                original=v.tolist()
                offset=intercept-v@center
            state|={"intercept":float(offset),"original_coefficients":original,"standardized_coefficients":coefs.tolist(),
                    "active_terms":int(np.count_nonzero(abs(coefs)>1e-10))}
        return intercept+z@coefs,state,flags

    def choose(self,program,train,grid):
        if len(grid)==1:
            return grid[0],None
        folds=inner_groups(program,self.meta,train)
        assert len(folds)>=2 and all(len(a) for a,_,_ in folds)
        # Group-balanced losses: family/family for LOFO; lineage/lineage for LOLO.
        loss=[]
        for spec in grid:
            estimates=[np.mean((self.fit(spec,a,b)[0]-self.y[b])**2) for a,b,_ in folds]
            loss.append(np.sqrt(np.mean(estimates)))
        j=min(range(len(grid)),key=lambda i:(loss[i],len(grid[i].terms) or grid[i].count,i))
        return grid[j],float(loss[j])


def validate(meta,x,schema,dataset):
    fixed,grids=specifications()
    engine=Engine(meta,x,schema)
    predictions,choices=[],[]
    suite={**{key:[s] for key,s in fixed.items()},**grids}
    for protocol in CONFIG["outer_programs"]:
        for train,test,fold in inner_groups(protocol,meta,np.arange(len(meta))):
            for name,grid in suite.items():
                if name=="family_mean" and protocol!="lomo": continue
                spec,loss=engine.choose(protocol,train,grid)
                prediction,state,extrap=engine.fit(spec,train,test,True)
                common={"dataset":dataset,"protocol":protocol,"estimator":name,"fold":fold}
                choices.append({**common,"held_models":";".join(meta.index[test]),"train_n":len(train),
                                "inner_rmse":loss,"selected_spec":spec.label,
                                "features":";".join(state.get("features",[])),
                                "state_json":json.dumps(state,allow_nan=False)})
                for j,s,flag in zip(test,prediction,extrap):
                    predictions.append({**common,"model":meta.index[j],"family":meta.family.iloc[j],
                           "lineage":meta.lineage.iloc[j],"actual":engine.y[j],"prediction":float(s),
                           "mean_baseline":float(engine.y[train].mean()),"extrapolation":bool(flag)})
        print(dataset,protocol,"complete",flush=True)
    return pd.DataFrame(predictions),pd.DataFrame(choices)


def pair_acc(actual,predicted):
    i,j=np.triu_indices(len(actual),1)
    difference=np.asarray(actual)[i]-np.asarray(actual)[j]
    ranking=np.asarray(predicted)[i]-np.asarray(predicted)[j]
    active=difference!=0
    return float((np.mean((difference[active]*ranking[active]>0)+.5*(ranking[active]==0)))) if active.any() else np.nan


def score(frame):
    y=frame.actual.to_numpy(); p=frame.prediction.to_numpy(); d=p-y
    by=frame.assign(squared=d*d).groupby("family").squared.mean()
    baseline=np.square(y-frame.mean_baseline.to_numpy()).sum()
    out=dict(n=len(y),rmse=np.sqrt(np.mean(d*d)),mae=np.abs(d).mean(),
             mean_signed_error=d.mean(),max_abs_error=np.max(np.abs(d)),
             pearson=np.corrcoef(y,p)[0,1] if np.ptp(p)>0 and np.ptp(y)>0 else np.nan,
             spearman=association(p[:,None],y)[0] if np.ptp(p)>0 and np.ptp(y)>0 else np.nan,
             kendall=kendalltau(p,y).statistic,oos_r2=1-np.sum(d*d)/baseline if baseline else np.nan,
             pairwise_accuracy=pair_acc(y,p),family_balanced_rmse=np.sqrt(by.mean()),worst_family_rmse=np.sqrt(by.max()),
             extrapolation_fraction=frame.extrapolation.mean())
    ranks=[]
    for f,g in frame.groupby("family"):
        out[f+"_rmse"]=np.sqrt(by[f])
        a=pair_acc(g.actual,g.prediction)
        ranks.append(a)
        out[f+"_ranking_accuracy"]=a
    out["family_balanced_ranking_accuracy"]=np.nanmean(ranks)
    return out


def run(dataset):
    meta,metrics,schema=load()
    if dataset!="mean_with_ref_long":
        meta=meta.drop(CONFIG["exclude_primary"])
    if dataset=="screen_archived":
        x,replacements=archived_screen(meta,metrics["screen"])
        replacements.to_csv(OUT/"archived_screen_replacements.csv",index=False)
    else:
        x=metrics["mean" if dataset=="mean_with_ref_long" else dataset]
    pred,choices=validate(meta,x,schema,dataset)
    pred.to_csv(OUT/f"oof_{dataset}.csv",index=False)
    choices.to_csv(OUT/f"folds_{dataset}.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("dataset",choices=("mean","screen","confirm","mean_with_ref_long","screen_archived"))
    OUT.mkdir(parents=True,exist_ok=True)
    run(p.parse_args().dataset)
