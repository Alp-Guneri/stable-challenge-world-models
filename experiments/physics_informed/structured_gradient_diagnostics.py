"""Measure weighted loss gradients on frozen weights without an optimizer."""
import argparse
import time

import numpy as np
import pandas as pd
import torch
from stable_pretraining.losses.utils import VCRegLoss

from diagnose_structured import RAW, COMPONENTS, TRANSITION, checkpoint, paths, sha
from shared import CORPUS, DEV_END, load, write_json
from structured_models import structured_loss
from variants import reference


def run(name,device):
    from transition_models import SETTINGS, component_mse, rollout_pair, teacher_mask, transition_loss, weights
    from warm_variants import scene_from_frame
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    start=time.monotonic()
    model=checkpoint(name,device)
    original={k:v.clone().cpu() for k,v in model.state_dict().items()}
    c=load(CORPUS)
    data=reference.Windows(c,np.arange(DEV_END))
    loader=torch.utils.data.DataLoader(data,batch_size=128,num_workers=0,
        sampler=torch.utils.data.WeightedRandomSampler(data.weights,512,replacement=True,
            generator=torch.Generator().manual_seed(4913)))
    norm=VCRegLoss(std_coeff=25,cov_coeff=1)
    enc,pred=model.encoder,model.predictor
    modules={"shared_spatial_encoder":enc.spatial,"motion_encoder":enc.motion,
             "environment_encoder":enc.environment,"residual_encoder":enc.residual,
             "trunk":pred.trunk,"motion_head":pred.motion,"position_head":pred.position,
             "residual_head":pred.residual,"action_encoder":pred.action_encoder,"state_film":pred.state_film}
    params=list(model.parameters())
    lookup={id(p):i for i,p in enumerate(params)}
    groups={k:[(lookup[id(p)],None) for p in m.parameters()] for k,m in modules.items() if m is not None}
    for k,rows in (("position_heatmap_projection",slice(0,8)),("environment_map_projection",slice(8,40))):
        groups[k]=[(lookup[id(p)],rows) for p in enc.spatial[-1].parameters()]
    measurements,cosines,loss_values=[],[],[]
    for j,batch in enumerate(loader):
        frames=reference.to_model_frames(batch["frames"].to(device))
        z=model.encode_training(frames)
        actions=batch["actions"].to(device)
        if name in TRANSITION:
            total,y,logs=transition_loss(model,z,actions,frames[:,2],norm,j)
            terms={k:v for k,v in logs.items() if k not in {"loss","p_mse","v_mse","e_mse","r_mse"}}
            coefficient=weights(name)
        else:
            y=model.rollout(z[:,:1],actions,frames[:,2])
            terms=structured_loss(y,z,norm,return_weighted=True)
            total=sum(terms.values())
            coefficient=tuple(25*(s.stop-s.start)/256 for s in COMPONENTS.values())
        terms.update({f"mse_{n}":w*err for n,w,err in zip(COMPONENTS,coefficient,component_mse(y,z))})
        if name in TRANSITION and SETTINGS["models"][name].get("mixed"):
            with torch.no_grad():
                _, mixed=rollout_pair(model.predictor,z,actions,scene_from_frame(frames[:,2]),
                                      teacher_mask(z,actions.shape[1],j))
                mixed_parts=component_mse(mixed,z)
                for key,w,error in zip(COMPONENTS,coefficient,mixed_parts):
                    loss_values.append(dict(batch=j,term=f"mixed_mse_{key}",
                                            weighted_value=float(SETTINGS["mixed_weight"]*w*error)))
        terms["total"]=total
        terms["representation_regularization"]=sum(terms[k] for k in (
            "global_vc","temporal_vc","position_hinges","environment_consistency","environment_hinge"))
        vectors={}
        for i,(term,loss) in enumerate(terms.items()):
            grads=torch.autograd.grad(loss,params,allow_unused=True,retain_graph=i+1<len(terms))
            for group,indices in groups.items():
                pieces=[]
                for idx,rows in indices:
                    g=grads[idx] if grads[idx] is not None else torch.zeros_like(params[idx])
                    pieces.append((g if rows is None else g[rows]).flatten())
                vec=torch.cat(pieces).detach()
                length=float(vec.norm())
                vectors[term,group]=vec
                measurements.append(dict(batch=j,term=term,group=group,parameters=vec.numel(),
                                         grad_l2=length,grad_rms=length/np.sqrt(vec.numel())))
            loss_values.append(dict(batch=j,term=term,weighted_value=float(loss.detach())))
        for group in groups:
            for a,b in [("mse","infonce"),("mse_p","mse_r"),("mse_v","mse_r"),("branch_balance","infonce")]:
                x,y=vectors[a,group],vectors[b,group]
                denominator=float(x.norm()*y.norm())
                cosines.append(dict(batch=j,group=group,first=a,second=b,cosine=float(x@y)/denominator if denominator>0 else np.nan))
    for k,v in model.state_dict().items():
        torch.testing.assert_close(v.cpu(),original[k],rtol=0,atol=0)
    assert all(p.grad is None for p in params)
    out=RAW/name
    out.mkdir(exist_ok=True,parents=True)
    for filename,rows in (("gradient_norms",measurements),("gradient_cosines",cosines),("development_losses",loss_values)):
        pd.DataFrame(rows).to_csv(out/f"{filename}.csv",index=False)
    write_json(out/"gradient_provenance.json",dict(batches=4,batch_size=128,seed=4913,fit_episodes=[0,DEV_END-1],
               checkpoint_sha256=sha(paths(name)[0]/"training.ckpt"),device=device,seconds=time.monotonic()-start,
               peak_gpu_mib=torch.cuda.max_memory_allocated()/2**20 if device=="cuda" else None,
               state_unchanged=True))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",choices=["S1","S2","S3",*TRANSITION])
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    a=p.parse_args()
    run(a.model,a.device)
