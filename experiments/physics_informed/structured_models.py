"""Shared structured encoder, residual dynamics and self-supervised objective."""
import torch
from torch import nn
from torch.nn import functional as F

from hybrid_models import StateFiLM
from hybrid_campaign import CONFIG
from variants import reference
from warm_variants import scene_from_frame

P, V, E, R = (16, 16, 32, 192)
PARTS = (P, V, E, R)


class StructuredEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.spatial = nn.Sequential(nn.Conv2d(3,16,4,2,1), nn.GroupNorm(4,16), nn.GELU(),
                                     nn.Conv2d(16,32,4,2,1), nn.GroupNorm(4,32), nn.GELU(),
                                     nn.Conv2d(32,40,1))
        xy = torch.linspace(-1,1,16)
        y,x = torch.meshgrid(xy,xy,indexing="ij")
        self.register_buffer("coordinates",torch.stack((x,y),-1).reshape(256,2))
        self.motion = nn.Sequential(nn.Linear(32,64),nn.GELU(),nn.Linear(64,V))
        self.environment = nn.Sequential(nn.Linear(32*4*4,64),nn.GELU(),nn.Linear(64,E))
        self.residual = reference.Encoder(dim=R)

    def spatial_features(self, frames):
        batch,time = frames.shape[:2]
        spatial = self.spatial(frames.flatten(0,1)-.5)
        heatmaps = spatial[:,:8].flatten(2).softmax(-1)
        position = (heatmaps @ self.coordinates).reshape(batch,time,P)
        appearance = F.avg_pool2d(spatial[:,8:],4).flatten(1).reshape(batch,time,-1)
        return position,appearance,heatmaps.reshape(batch,time,8,16,16)

    def embed(self, frames):
        p,appearance,_ = self.spatial_features(frames)
        # The input sequence is already sampled at five-step spacing.
        motion = self.motion(torch.cat((p[:,1:-1]-p[:,:-2],p[:,2:]-p[:,1:-1]),-1))
        environment = self.environment((appearance[:,:-2]+appearance[:,1:-1]+appearance[:,2:])/3)
        windows = torch.stack([frames[:,k:k+3] for k in range(frames.shape[1]-2)], dim=1)
        residual = self.residual(windows.flatten(0,1)).reshape(frames.shape[0],-1,R)
        return torch.cat((p[:,2:],motion,environment,residual),-1)


class StructuredPredictor(nn.Module):
    def __init__(self, candidate):
        super().__init__()
        self.action_encoder = reference.ActionEncoder(256) if candidate != "S1" else None
        self.state_film = StateFiLM(256,256) if candidate == "S3" else None
        self.trunk = nn.Sequential(nn.Linear(266,512),nn.GELU(),nn.Linear(512,512),nn.GELU())
        self.motion = nn.Linear(512,V)
        self.residual = nn.Linear(512,R)
        self.direct_position = False
        self.position = nn.Sequential(nn.Linear(512+V,128),nn.GELU(),nn.Linear(128,P))

    def step(self,z,action,conditioned,scene):
        if self.state_film is not None:
            conditioned = self.state_film(conditioned,z,scene)
        h = self.trunk(torch.cat((conditioned,action),-1))
        p,v,e,r = z.split(PARTS,-1)
        v_next = v + self.motion(h)
        position = self.position(torch.cat((h,v_next),-1))
        p_next = position if self.direct_position else p + position
        return torch.cat((p_next,v_next,e,r+self.residual(h)),-1)

    def forward(self,z,actions,scene):
        if self.action_encoder is not None:
            scale, shift = self.action_encoder(actions)
        result = []
        for k, block in enumerate(actions.unbind(1)):
            conditioned = z if self.action_encoder is None else z*(1+scale[:,k])+shift[:,k]
            z = self.step(z,block,conditioned,scene)
            result.append(z)
        return torch.stack(result,1)


class StructuredModel(nn.Module):
    def __init__(self,candidate):
        super().__init__()
        self.candidate = candidate
        self.encoder = StructuredEncoder()
        self.predictor = StructuredPredictor(candidate)

    def encode_training(self,frames):
        return self.encoder.embed(frames)

    def rollout(self,context,actions,latest_frame):
        scene = scene_from_frame(latest_frame) if self.predictor.state_film is not None else None
        return self.predictor(context[:,0],actions,scene)

    def forward(self,frames,actions):
        current = self.encoder.embed(frames)
        return torch.cat((current,self.rollout(current,actions,frames[:,-1])),1)


def std_hinge(x, floor):
    return (floor - (x.var(dim=0,unbiased=False)+1e-5).sqrt()).relu().mean()


def structured_loss(pred,full,vcreg,*,return_weighted=False):
    config = CONFIG["structured_loss"]
    target = full[:,1:]
    error = (pred-target).square()
    mse = error.mean()
    infonce = torch.stack([reference.info_nce(a,b) for a,b in zip(pred.unbind(1),target.unbind(1))]).mean()
    p,v,e,r = full.split(PARTS,-1)
    dyn = torch.cat((v,r),-1)
    global_vc = vcreg(dyn.flatten(0,1))
    temporal_vc = vcreg((dyn-dyn.mean(1,keepdim=True)).flatten(0,1))
    p_std = std_hinge(p.flatten(0,1),config["position_global_std_floor"])
    p_temporal_std = std_hinge((p-p.mean(1,keepdim=True)).flatten(0,1),config["position_temporal_std_floor"])
    e_means = e.mean(1)
    e_consistency = (e-e_means[:,None]).square().mean()
    e_std = std_hinge(e_means,config["environment_std_floor"])
    branch_mse = error.split(PARTS,-1)
    balance = (branch_mse[0].mean()+branch_mse[1].mean())/2
    weighted = {"mse":25*mse,"infonce":8*infonce,"global_vc":global_vc,"temporal_vc":temporal_vc,
                "position_hinges":config["position_std_weight"]*(p_std+p_temporal_std),
                "environment_consistency":config["environment_consistency_weight"]*e_consistency,
                "environment_hinge":config["environment_std_weight"]*e_std,
                "branch_balance":config["structured_balance_weight"]*balance}
    loss = sum(weighted.values())
    if return_weighted:
        return weighted
    terms = dict(loss=loss,mse=mse,infonce=infonce,vcreg=global_vc,vcreg_t=temporal_vc,
                 position_std_hinge=p_std,position_temporal_std_hinge=p_temporal_std,
                 environment_consistency=e_consistency,environment_std_hinge=e_std,
                 dynamic_branch_balance=balance)
    for name, values, errors in zip("pver",(p,v,e,r),branch_mse):
        terms[f"{name}_mse"] = errors.mean()
        terms[f"{name}_rms"] = values.square().mean().sqrt()
        terms[f"{name}_std"] = values.flatten(0,1).std(0).mean()
    for k, value in enumerate(error.mean((0,2)),1):
        terms[f"mse_k{k}"] = value
    return loss,{k:v.detach() for k,v in terms.items()}
