"""Supplement legacy teacher-forced rows from exact ONNX transition slices."""
import json

import numpy as np
import pandas as pd

from master_extract import manifest, split_rows
from master_inventory import WORK
from master_teacher import legacy_onnx_teacher
from shared import SCENES, windows_path, write_json


def run(record):
    output=WORK/"raw"/record["model"]
    with np.load(output/"latents.npz") as f:
        data={k:f[k] for k in ("held_rows","encoded_targets","encoded_current","screen_forecast","confirm_forecast")}
    forced=legacy_onnx_teacher(record,data)
    with np.load(windows_path()) as f:
        tags=f["tags"]
    lookup={i:j for j,i in enumerate(data["held_rows"])}
    table=pd.read_csv(output/"metrics.csv",keep_default_na=False,na_values={"value":[""],"ci95_low":[""],"ci95_high":[""]})
    for split,ids in split_rows(tags).items():
        truth=data["encoded_targets"][[lookup[i] for i in ids]]
        predictor=forced[split]
        for i,env in enumerate(("pooled",*SCENES)):
            use=np.ones(len(ids),dtype=bool) if i==0 else tags[ids,2]==i-1
            t=truth[use]
            mse=np.square(predictor[use]-t).mean((0,2))
            var=np.square(t-t.mean(0,keepdims=True)).mean((0,2))
            for name,values in (("teacher_forced_mse",mse),("teacher_forced_target_variance_nmse",mse/np.maximum(var,1e-12))):
                sel=(table.split==split)&(table.environment==env)&(table.metric==name)
                for h,value in enumerate(np.r_[values.mean(),values]):
                    table.loc[sel & (table.horizon==5*h),"value"]=value
    temp=output/"metrics.partial"
    table.to_csv(temp,index=False)
    temp.replace(output/"metrics.csv")
    with (output/"legacy_teacher_outputs.npz").open("wb") as f:
        np.savez_compressed(f,**forced)
    checks=json.loads((output/"checks.json").read_text())
    checks["teacher_forcing"]={split:"Matched free rollout and first transition of exact ONNX graph slices" for split in forced}
    checks["nonfinite_metrics"]=int((~np.isfinite(table.value)).sum())
    write_json(output/"checks.json",checks)
    print(record["model"],"exact ONNX teacher forcing complete",flush=True)


if __name__=="__main__":
    for model in manifest():
        if model["model"] in ("strong","ref_long"):
            run(model)
