"""Offline frozen checkpoint interventions. This module has no export path."""
import argparse
import hashlib
import json
import os
import time

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch

from hybrid_campaign import WORK as CAMPAIGN, REPORT as CAMPAIGN_REPORT, folder
from shared import ROOT, STAGE, SCENES, CORPUS, create_split, load, windows_path, write_json
from final_candidates import build_candidate
from extract import encoder_graph, infer_clips
from variants import reference
from warm_variants import scene_from_frame

RAW = STAGE.parent / "structured_diagnostics"
REPORT = ROOT / "experiments/physics_informed/results/structured_diagnostics/report"
COMPONENTS = {"p":slice(0,16),"v":slice(16,32),"e":slice(32,64),"r":slice(64,256)}
HORIZONS = np.arange(5,26,5)
TRANSITION = tuple(f"T{i}" for i in range(1,7))
if os.getenv("WM_TRANSITION_CAMPAIGN") == "1":
    RAW = CAMPAIGN / "diagnostics"
    REPORT = CAMPAIGN_REPORT / "report"


def screen_data():
    split=create_split()["episodes_by_scene"]
    with np.load(windows_path()) as w:
        tags,state,actions,clear=[w[k] for k in ("tags","state","actions","clear")]
    test=np.flatnonzero(np.isin(tags[:,0],[e for s in SCENES for e in split[s]["screen"]]))
    dev=np.r_[np.flatnonzero(tags[:,3]==0),np.flatnonzero(tags[:,3]==1)]
    assert not np.intersect1d(tags[dev,0],tags[test,0]).size
    return tags,state,actions,clear,test,dev


def paths(name):
    if name=="F5":
        root=STAGE.parent/"campaign-stage6-final"
        run=root/"training/F5/cnn-mlp-ref_nce8x/seed0"
    else:
        root=CAMPAIGN
        run=folder(name)
    return run/"step_24576",root/"evaluation/screen"/f"{name}_24576"


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle,"sha256").hexdigest()


def checkpoint(name,device):
    directory,_=paths(name)
    path=directory/"training.ckpt"
    saved=torch.load(path,map_location="cpu",weights_only=False)
    assert saved["global_step"]==24576
    model=build_candidate(name)
    state={k.removeprefix("backbone."):v for k,v in saved["state_dict"].items() if k.startswith("backbone.")}
    model.load_state_dict(state,strict=True)
    return model.eval().to(device)


def replace(z,target,keys):
    if keys=="all":
        return target
    return torch.cat([target[:,s] if key in keys else z[:,s] for key,s in COMPONENTS.items()],-1)


@torch.inference_mode()
def interventions(model, name, encoded, actions, scene):
    z0=encoded[:,0]
    truth=encoded[:,1:]
    model_pred=model.predictor
    if name=="F5":
        scale,shift=model_pred.encode_actions(actions)
        preds=[model_pred.cell(encoded[:,k],actions[:,k],(scale[:,k],shift[:,k])) for k in range(5)]
        return {"B1":torch.stack(preds,1)}, {}
    v=COMPONENTS["v"]
    affine=model_pred.action_encoder(actions) if model_pred.action_encoder is not None else None
    diagnostics={}

    def parts(z,k):
        h=z if affine is None else z*(1+affine[0][:,k])+affine[1][:,k]
        if model_pred.state_film is not None:
            h=model_pred.state_film(h,z,scene)
        h=model_pred.trunk(torch.cat((h,actions[:,k]),-1))
        p,v_now,e,r=z.split((16,16,32,192),-1)
        return p,v_now,e,r,h,v_now+model_pred.motion(h)

    def run(mode,ordinary=None):
        z=z0
        result=[]
        for k in range(5):
            if mode in ("A1","A4"):
                z=ordinary[:,k-1] if k else z0   # local edit on the ordinary rollout history
            if mode=="B1":
                z=encoded[:,k]
            if mode.startswith("B2_"):
                z=replace(z,encoded[:,k],mode[3:])
            p,vc,e,r,h,vn=parts(z,k)
            supplied=truth[:,k,v] if mode in ("A1","A2") else vc if mode=="A4" else vn
            position=model_pred.position(torch.cat((h,supplied),-1))
            pn=position if model_pred.direct_position else p+position
            z=torch.cat((pn,truth[:,k,v] if mode=="A2" else vn,e,r+model_pred.residual(h)),-1)
            if mode in ("A1","A4"):
                torch.testing.assert_close(z[:,16:],ordinary[:,k,16:])
            if mode=="A0":
                diagnostics.setdefault("hidden",[]).append(h)
            result.append(z)
        return torch.stack(result,1)
    base=run("A0")
    native=model_pred(z0,actions,scene)
    torch.testing.assert_close(base,native,rtol=0,atol=0)
    modes={key:run(key,base) for key in ("A1","A2","A4","B1","B2_p","B2_v","B2_e","B2_r","B2_pv")}
    modes.update(A0=base,A3=modes["B2_v"])
    h=torch.stack(diagnostics["hidden"],1)
    inputs=torch.cat((h,base[:,:,v]),-1)
    first,_,last=model_pred.position
    pre=first(inputs)
    deriv=torch.special.ndtr(pre)+pre*torch.exp(-pre.square()/2)/np.sqrt(2*np.pi)
    jac=(last.weight[None,None]*deriv[:,:,None]) @ first.weight
    spread=inputs.std(0,unbiased=False)
    # RMS output response to independent empirical one-SD input perturbations.
    scaled=jac*spread[None,:,None,:]
    sensitivity={}
    for key,slice_ in (("hidden",slice(0,512)),("motion",slice(512,528))):
        sensitivity[key+"_jacobian_norm"]=jac[...,slice_].square().sum(dim=(-2,-1)).sqrt()
        sensitivity[key+"_scaled_norm"]=scaled[...,slice_].square().sum(dim=(-2,-1)).sqrt()
    return modes,sensitivity


def infer(name):
    start=time.monotonic()
    tag,_,action,_,test,dev=screen_data()
    directory,baseline=paths(name)
    artifact=directory/"model.onnx"
    digest=sha(artifact)
    assert digest==json.loads((baseline/"evaluation.json").read_text())["sha256"]
    source=load(CORPUS).frames
    options=ort.SessionOptions()
    options.intra_op_num_threads=min(6,len(os.sched_getaffinity(0)))
    options.inter_op_num_threads=1
    session=lambda model:ort.InferenceSession(model,options,providers=["CPUExecutionProvider"])
    full=session(str(artifact))
    settings=session(encoder_graph(onnx.load(artifact),False))
    times=tag[test,-1]
    query=np.r_[tag[dev,-1],times,(times[:,None]+HORIZONS).ravel()]
    unique,inverse=np.unique(query,return_inverse=True)
    enc=infer_clips(settings,source,unique)[0][:,0][inverse]
    x_dev=enc[:len(dev)]
    current,truth=np.split(enc[len(dev):],[len(test)])
    truth=truth.reshape(len(test),5,256)
    original=infer_clips(full,source,times,action[test])[0]
    np.testing.assert_allclose(original[:,0],current,rtol=2e-4,atol=2e-4)
    model=checkpoint(name,"cpu")
    frames=reference.to_model_frames(torch.from_numpy(source[times[:,None]+[-10,-5,0]]))
    scene=scene_from_frame(frames[:,-1])
    np.testing.assert_array_equal(scene.numpy(),tag[test,2])
    encoded=torch.from_numpy(np.concatenate((original[:,:1],truth),1))
    predictions,sensitivity=interventions(model,name,encoded,torch.from_numpy(action[test]),scene)
    torch.testing.assert_close(predictions["B1"][:,0],torch.from_numpy(original[:,1]),rtol=4e-4,atol=4e-4)
    replay=predictions.pop("A0",None)
    if replay is not None:
        torch.testing.assert_close(replay,torch.from_numpy(original[:,1:]),rtol=4e-4,atol=4e-4)
    out=RAW/name
    out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/"latent.npz",x_dev=x_dev,current=original[:,0],truth=truth,A0=original[:,1:],
                        **{k:x.numpy() for k,x in predictions.items()},
                        **{"sens_"+k:x.numpy() for k,x in sensitivity.items()})
    write_json(out/"provenance.json",{"checkpoint":str(directory/"training.ckpt"),"checkpoint_sha256":sha(directory/"training.ckpt"),
              "onnx":str(artifact),"onnx_sha256":digest,"training_configuration":str(directory.parent/"candidate-config.json"),
              "windows_sha256":sha(windows_path()),"seconds":time.monotonic()-start,
              "unique_encoded_clips":len(unique),"screen_windows":len(test),"device":"CPU",
              "torch_ort_max_abs":float((replay-torch.from_numpy(original[:,1:])).abs().max()) if replay is not None else None})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",choices=("F5","S1","S2","S3",*TRANSITION))
    torch.set_num_threads(2)
    infer(parser.parse_args().model)
