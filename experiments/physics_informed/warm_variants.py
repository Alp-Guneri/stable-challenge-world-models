"""Warm-start reference variants. Routing consumes the latest permitted RGB frame."""
import copy

import torch
from torch import nn

from variants import ablations


IDS = ("A0","A1","A2","A3","D1","D2","D3")


def scene_from_frame(frame):
    """Use majority background chroma on a fixed 8×8 grid."""
    sampled = frame[:, :, 4::8, 4::8]
    chroma = sampled.amax(dim=1) - sampled.amin(dim=1)
    return (chroma >= 20/255).sum(dim=(1,2)) >= 32


class RoutedPredictor(nn.Module):
    def __init__(self, variant, source):
        super().__init__()
        self.variant = variant
        self.original = source
        if variant == "D1":
            layer = next(layer for layer in source.mlp if isinstance(layer,nn.Linear))
            expanded = nn.Linear(layer.in_features + 8, layer.out_features)
            with torch.no_grad():
                expanded.weight.zero_()
                expanded.weight[:,:layer.in_features].copy_(layer.weight)
                expanded.bias.copy_(layer.bias)
            source.mlp[0] = expanded
            self.environment = nn.Embedding(2,8)
            nn.init.normal_(self.environment.weight,std=.1)
        elif variant == "D2":
            self.film = nn.Embedding(2,512)
            nn.init.zeros_(self.film.weight)
        elif variant == "D3":
            self.maze = copy.deepcopy(source)

    def forward(self,z,action,scene):
        if self.variant=="D1":
            features=torch.cat((z,action,self.environment(scene.long())),-1)
            return z+self.original.mlp(features)
        if self.variant=="D2":
            scale,shift=self.film(scene.long()).chunk(2,-1)
            conditioned=z*(1+scale)+shift
            return z+self.original.mlp(torch.cat((conditioned,action),-1))
        both=z[:,None]
        action=action[:,None]
        return torch.where(scene[:,None],self.maze.step(both,action),self.original.step(both,action))


class RoutedWorldModel(nn.Module):
    def __init__(self,variant,original):
        super().__init__()
        self.encoder=original.encoder
        self.predictor=RoutedPredictor(variant,original.predictor)

    def rollout(self,context,actions,scene):
        current=context[:,0]
        predictions=[]
        for block in actions.unbind(1):
            current=self.predictor(current,block,scene)
            predictions.append(current)
        return torch.stack(predictions,1)

    def forward(self,frames,actions):
        current=self.encoder.embed(frames)
        return torch.cat((current,self.rollout(current,actions,scene_from_frame(frames[:,-1]))),1)


def create_model(variant,source_state=None):
    model=ablations.WorldModel("cnn","mlp")
    if source_state is not None:
        model.load_state_dict(source_state,strict=True)
    if variant.startswith("D"):
        return RoutedWorldModel(variant,model)
    return model
