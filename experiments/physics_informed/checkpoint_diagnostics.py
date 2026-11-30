"""Audit extreme estimates and very large physical errors using the saved outputs."""
import numpy as np
import pandas as pd

from checkpoint_evaluate import Evaluation
from checkpoint_inventory import WORK
from shared import SCENES


def representation_warnings(metrics,shortlist):
    eval=Evaluation("cpu")
    held=metrics[metrics.coverage.eq("held_out_both")]
    selected=pd.concat([held.nlargest(15,"estimated_official_score"),
                        held[held.extrapolation.eq("in range")].nlargest(5,"estimated_official_score"),
                        metrics[metrics.official_model.isin(["X8","F5"])],
                        shortlist[shortlist.shortlist.eq("diversity_aware_checked")] if len(shortlist) else held.iloc[:0]])
    rows=[]
    for r in selected.drop_duplicates("checkpoint_id").itertuples():
        if not r.stage_a_complete:
            continue
        with np.load(r.encoder_cache) as f:
            assert np.array_equal(f["held"],eval.held)
            target=f["target"]
        for split,ids in eval.splits.items():
            x=target[np.isin(eval.held,ids)].astype(np.float64)
            scene=eval.tags[ids,2]
            flat=x.reshape(-1,x.shape[-1])
            center=flat.mean(0)
            scale=np.square(flat-center).sum()
            pv=sum(5*np.sum(scene==i)*np.square(x[scene==i].mean((0,1))-center).sum()
                   for i,_ in enumerate(SCENES))
            window=np.square(x.mean(1,keepdims=True)-center).sum()*5
            rows.append(dict(checkpoint_id=r.checkpoint_id,model=r.model,updates=r.updates,split=split,
                             encoded_temporal_variance_ratio=getattr(r,f"{split}_encoded_temporal_variance_ratio"),
                             episode_window_mean_variance_fraction=window/scale,
                             environment_mean_variance_fraction=pv/scale,
                             effective_rank=getattr(r,f"{split}_encoded_effective_rank"),
                             leading_pc_variance_fraction=getattr(r,f"{split}_encoded_top1_variance"),
                             collapsed_feature_fraction=getattr(r,f"{split}_encoded_collapse_fraction"),
                             feature_variance=getattr(r,f"{split}_encoded_feature_variance"),
                             retrieval=getattr(r,f"{split}_retrieval")))
    return pd.DataFrame(rows)


def physical_warnings(metrics):
    eval=Evaluation("cpu")
    rows=[]
    for r in metrics[metrics.displacement_rmse.gt(20)].itertuples():
        raw=WORK/"raw"/r.checkpoint_id/"readouts.npz"
        if not raw.exists():
            continue
        with np.load(raw) as f:
            for split,ids in eval.splits.items():
                decoded=f[f"{split}_encoded_fit_displacement_mlp"]
                truth=eval.state[ids,1:,0]-eval.state[ids,0:1,0]
                error=np.linalg.norm(decoded-truth,axis=-1)
                largest=np.unravel_index(np.argmax(error),error.shape)
                rows.append(dict(checkpoint_id=r.checkpoint_id,model=r.model,updates=r.updates,split=split,
                        mean_per_horizon_rmse=np.sqrt(np.square(error).mean(0)).mean(),
                        p50_error=np.quantile(error,.5),p95_error=np.quantile(error,.95),p99_error=np.quantile(error,.99),
                        maximum_error=float(error[largest]),max_error_horizon=5*(largest[1]+1),
                        max_error_episode=int(eval.tags[ids[largest[0]],0]),
                        fraction_errors_above_20px=(error>20).mean(),
                        all_decodes_finite=bool(np.isfinite(decoded).all())))
    return pd.DataFrame(rows)
