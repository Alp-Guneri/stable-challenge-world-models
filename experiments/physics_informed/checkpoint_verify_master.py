import csv
import json
import tempfile
from pathlib import Path
import numpy as np
from checkpoint_evaluate import Evaluation, REPORT, WORK, MASTER_WORK
from checkpoint_metrics import compute
from shared import write_json
e=Evaluation("cpu")
all_results={}
for name in ("F5","X8","Y7"):
    with (REPORT/"checkpoint_inventory_initial.csv").open() as f:
        r=next(r for r in csv.DictReader(f) if r["official_model"]==name)
    out=WORK/"raw"/r["checkpoint_id"]
    with np.load(MASTER_WORK/"raw"/name/"latents.npz") as f:
        current,truth,dev=f["encoded_current"],f["encoded_targets"],f["development_rollout"]
        pred=np.r_[f["screen_forecast"],f["confirm_forecast"]]
    with tempfile.TemporaryDirectory() as t:
        actual=compute(e,r,current,truth,dev,pred,Path(t))
    expected=json.loads((out/"b.json").read_text())
    diffs={}
    for split in ("screen","confirm"):
        for m in ("speed_rmse","velocity_rmse","displacement_rmse","retrieval","autoregressive_nmse","teacher_nmse",
                  "h25_predicted_velocity_distance","h25_encoded_velocity_distance","predicted_temporal_variance_ratio"):
            k=f"{split}_{m}"
            assert actual[k] is not None,(name,k,actual["teacher_status"])
            np.testing.assert_allclose(actual[k],expected[k],atol=1e-6,rtol=2e-6,err_msg=f"{name} {k}")
            diffs[k]=float(abs(actual[k]-expected[k]))
    all_results[name]=diffs
    print(name,"recomputed metrics matched",flush=True)
write_json(WORK/"independent_master_parity.json",all_results)
