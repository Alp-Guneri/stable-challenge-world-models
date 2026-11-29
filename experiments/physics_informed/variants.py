"""Predictor and frame-fusion variants for the controlled ablations."""
import sys

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from shared import ROOT
sys.path.insert(0,str(ROOT/"experiments/ablations"))
import example_train as reference
import lewm
import models as ablations
from stable_pretraining.backbone import MLP


class BlockPredictor(nn.Module):
    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        if variant == "P2":
            self.context = MLP(256+21,[512,512,256],activation_layer=nn.GELU)
        else:
            self.cell = reference.Predictor()
            if variant == "P1":
                self.encode_actions = reference.ActionEncoder(256)

    def forward(self,z,actions):
        result=[]
        if self.variant=="P1":
            scale,shift=self.encode_actions(actions)
        previous=torch.zeros_like(actions[:,0])
        available=torch.zeros_like(previous[:,:1])
        for k,block in enumerate(actions.unbind(1)):
            if self.variant=="P2":
                z=z+self.context(torch.cat((z,block,previous,available),-1))
                previous,available=block,torch.ones_like(available)
            elif self.variant=="P1":
                z=self.cell(z,block,(scale[:,k],shift[:,k]))
            else:
                z=self.cell(z,block)
            result.append(z)
        return torch.stack(result,1)


class SingleStepPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.cell=MLP(258,[512,512,256],activation_layer=nn.GELU)

    def forward(self,z,actions):
        result=[]
        for action in actions.reshape(len(z),25,2).unbind(1):
            z=z+self.cell(torch.cat((z,action),-1))/5
            result.append(z)
        return torch.stack(result,1)


class DirectPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("prefix",torch.ones(5,5).tril().unsqueeze(-1),persistent=False)
        self.register_buffer("horizons",torch.eye(5),persistent=False)
        self.head=MLP(256+50+5,[512,512,256],activation_layer=nn.GELU)

    def forward(self,z,actions):
        controls=(actions[:,None]*self.prefix[None]).flatten(2)
        horizons=self.horizons[None].expand(z.shape[0],-1,-1)
        state=z[:,None].expand(-1,5,-1)
        return state+self.head(torch.cat((state,controls,horizons),-1))


class TransformerPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.start=nn.Linear(256,128)
        self.actions=nn.Linear(10,128)
        self.positions=nn.Parameter(torch.randn(1,5,128)*0.02)
        blocks=[]
        for _ in range(4):
            block=lewm.Block(128,4,32,256)
            block.attn.causal=True
            blocks.append(block)
        self.blocks=nn.Sequential(*blocks)
        self.output=nn.Linear(128,256)

    def forward(self,z,actions):
        tokens=self.start(z)[:,None]+self.actions(actions)+self.positions
        return z[:,None]+self.output(self.blocks(tokens))


def predictor(variant):
    if variant in ("P0","P1","P2"):
        return BlockPredictor(variant)
    return {"P3":SingleStepPredictor,"P4":DirectPredictor,"P5":TransformerPredictor}[variant]()


class FrozenSubmission(nn.Module):
    def __init__(self,variant,predictor,encoder):
        super().__init__()
        self.variant,self.predictor,self.encoder=variant,predictor,encoder

    def forward(self,frames,actions):
        current=self.encoder(frames)
        future=self.predictor(current,actions)
        if self.variant=="P3":
            future=future[:,4::5]
        return torch.cat((current[:,None],future),1)


class FrameCNN(reference.Encoder):
    def __init__(self):
        super().__init__(dim=96)
        self.conv[0]=nn.Conv2d(3,32,4,stride=2,padding=1)

    def forward(self,frames):
        return self.proj(self.conv(frames-0.5).flatten(1))


class TemporalFusion(nn.Module):
    context_len,dim=1,256

    def __init__(self,variant):
        super().__init__()
        self.is_vit=variant in ("E3","E4")
        self.differences=variant in ("E2","E4")
        self.spatial=(ablations.vit_backbone({"dim":96,"depth":4,"heads":4,"patch":8})
                      if self.is_vit else FrameCNN())
        hidden=284 if self.differences else 384
        self.fusion=MLP((5 if self.differences else 3)*96,[hidden,256],activation_layer=nn.GELU)
        self.microbatch=0

    def embed(self,frames):
        spatial_frames=frames.flatten(0,1)
        if self.training and self.microbatch:
            features=torch.cat([checkpoint(self.spatial,part,use_reentrant=False)
                                for part in spatial_frames.split(self.microbatch)])
        else:
            features=self.spatial(spatial_frames)
        features=features.reshape(frames.shape[0],frames.shape[1],96)
        windows=frames.shape[1]-2
        tokens=torch.stack([features[:,k:k+windows] for k in range(3)],dim=2)
        if self.differences:
            tokens=torch.cat((tokens,tokens[:,:,1:]-tokens[:,:,:-1]),2)
        return self.fusion(tokens.flatten(2))


def encoder_model(variant,microbatch=0):
    model=ablations.WorldModel("cnn","mlp")
    model.encoder=TemporalFusion(variant)
    model.encoder.microbatch=microbatch
    return model
