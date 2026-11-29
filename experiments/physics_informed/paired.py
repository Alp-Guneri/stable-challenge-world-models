"""Episode-paired bootstrap intervals from saved screening errors."""
import numpy as np

from shared import SCENES

ERRORS = {
    "predicted_position_mlp_rmse":"position_squared_error",
    "predicted_velocity_mlp_rmse":"velocity_squared_error",
    "predicted_displacement_mlp_rmse":"displacement_squared_error",
    "encoded_position_mlp_rmse":"encoded_position_squared_error",
    "encoded_velocity_mlp_rmse":"encoded_velocity_squared_error",
}
def paired_intervals(candidate,baseline, *, draws_count=2000, seed=599, include_pooled=False):
    with np.load(candidate/"details.npz") as a,np.load(baseline/"details.npz") as b:
        np.testing.assert_array_equal(a["episode"],b["episode"])
        np.testing.assert_array_equal(a["clear"],b["clear"])
        np.testing.assert_array_equal(a["scene"],b["scene"])
        ep=a["episode"]
        ae=np.stack([a[key] for key in ERRORS.values()],axis=-1)
        be=np.stack([b[key] for key in ERRORS.values()],axis=-1)
        rows=[]
        groups=list(enumerate(SCENES))
        if include_pooled:
            groups.append((-1,"pooled"))
        for i,scene in groups:
            all_paths=(a["scene"]==i) if i>=0 else np.ones(len(ep),dtype=bool)
            for k in range(-1,5):
                for paths in (("all",) if k==-1 else ("all","wall_clear")):
                    mask=all_paths if paths=="all" else all_paths&a["clear"][:,k]
                    ids,inv=np.unique(ep[mask],return_inverse=True)
                    if len(ids)<10 or mask.sum()<20:
                        continue
                    n=np.bincount(inv)
                    draws=np.random.default_rng(seed).multinomial(len(n),np.ones(len(n))/len(n),size=draws_count)
                    counts=draws@n
                    def reduction(arr):
                        val=arr[mask] if k==-1 else arr[mask,k:k+1]
                        block=val.reshape(len(inv),-1)
                        sums=np.column_stack([np.bincount(inv,weights=x) for x in block.T])
                        boot=np.sqrt((draws@sums)/counts[:,None]).reshape(len(draws),-1,len(ERRORS)).mean(1)
                        point=np.sqrt(val.mean(0)).mean(0)
                        return boot,point
                    x,point_a=reduction(ae)
                    y,point_b=reduction(be)
                    for metric,value,ci in zip(ERRORS,point_a-point_b,np.quantile(x-y,[.025,.975],axis=0).T):
                        rows.append({"scene":scene,"paths":paths,"horizon":(k+1)*5,"metric":metric,
                                     "delta":float(value),"ci_low":float(ci[0]),"ci_high":float(ci[1]),
                                     "windows":int(mask.sum()),"episodes":len(ids)})
    return rows
