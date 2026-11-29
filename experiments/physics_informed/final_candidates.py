"""Scratch candidates under the shared Stage 6 and Stage 7 training controls."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from shared import STAGE
from variants import BlockPredictor, SingleStepPredictor, ablations, reference
from warm_variants import RoutedPredictor, scene_from_frame

REPLICATIONS={"G2":"F5","G3":"F2","G4":"G1"}
VELOCITY_CANDIDATES=("F2","F3","G1")
ACTION_CANDIDATES=("F5","G1")
FILM_CANDIDATES=("G5","G6","G7")
VELOCITY=STAGE.parent/"campaign-stages45/velocity-targets.npz"


class CandidateWindows(reference.Windows):
    def __init__(self,corpus,episodes,candidate):
        super().__init__(corpus,episodes)
        self.candidate=REPLICATIONS.get(candidate,candidate)
        self.velocity=None
        if self.candidate in VELOCITY_CANDIDATES:
            with np.load(VELOCITY) as source:
                self.velocity=source["mean"]

    def __getitem__(self,i):
        start,step=self.index[i]
        t=start+step
        if self.candidate=="F1":
            frames=torch.from_numpy(np.array(self.c.frames[t-10:t+26]))
            actions=torch.from_numpy(np.array(self.c.actions[t:t+25])).reshape(5,10)
            return {"frames":frames,"actions":actions}
        batch=super().__getitem__(i)
        if self.velocity is not None:
            batch["velocity"]=torch.from_numpy(self.velocity[t:t+26:5].copy())
        return batch


class CandidateModel(nn.Module):
    def __init__(self,candidate):
        super().__init__()
        candidate=REPLICATIONS.get(candidate,candidate)
        self.candidate=candidate
        base=ablations.WorldModel("cnn","mlp")
        self.encoder,self.predictor=base.encoder,base.predictor
        if candidate=="F1":
            self.predictor=SingleStepPredictor()
        if candidate in ACTION_CANDIDATES:
            self.predictor=BlockPredictor("P1")
            self.predictor.cell.mlp.load_state_dict(base.predictor.mlp.state_dict())
        if candidate in VELOCITY_CANDIDATES:
            # The encoder optimizer owns the training head. No inference path reads it.
            self.encoder.velocity=nn.Sequential(nn.Linear(256,128),nn.GELU(),nn.Linear(128,2))
        if candidate in ("F3","F4"):
            self.predictor=RoutedPredictor("D2",base.predictor)
        if candidate in FILM_CANDIDATES:
            from film_variants import ConditionedPredictor
            self.predictor=ConditionedPredictor(candidate,base.predictor)

    def rollout(self,context,actions,latest_frame):
        if self.candidate in ("F3","F4",*FILM_CANDIDATES):
            scene=scene_from_frame(latest_frame)
            result=[]
            current=context[:,0]
            for block in actions.unbind(1):
                current=self.predictor(current,block,scene)
                result.append(current)
            return torch.stack(result,1)
        if self.candidate=="F1" or self.candidate in ACTION_CANDIDATES:
            return self.predictor(context[:,0],actions)
        return ablations.WorldModel.rollout(self,context,actions)

    def forward(self,frames,actions):
        current=self.encoder.embed(frames)
        pred=self.rollout(current,actions,frames[:,-1])
        if self.candidate=="F1":
            pred=pred[:,4::5]
        return torch.cat((current,pred),1)

    def encode_training(self,frames):
        if self.candidate!="F1":
            return self.encoder.embed(frames)
        # Each intermediate target keeps the same t-10, t-5, t spacing.
        windows=torch.stack((frames[:,:26],frames[:,5:31],frames[:,10:36]),dim=2)
        return self.encoder.net(windows.flatten(0,1)).reshape(frames.shape[0],26,256)


def training_forward(self,batch,stage,loss_name):
    model=self.backbone
    frames=reference.to_model_frames(batch["frames"])
    encoded=model.encode_training(frames).float()
    dense=model.candidate=="F1"
    current_frame=frames[:,10 if dense else 2]
    pred=model.rollout(encoded[:,:1],batch["actions"],current_frame).float()
    regularized=encoded[:,::5] if dense else encoded
    indices=range(4,25,5) if dense else None
    loss,terms=ablations.loss_from_embeddings(pred,encoded[:,1:],regularized,self.vcreg,self.sigreg,loss_name,
                                              report_indices=indices)
    if model.candidate in VELOCITY_CANDIDATES:
        head=model.encoder.velocity
        aux=(F.mse_loss(head(encoded),batch["velocity"])+F.mse_loss(head(pred),batch["velocity"][:,1:]))/2
        loss=loss+.25*aux
        terms.update(velocity_mse=aux.detach(),velocity_weighted=.25*aux.detach(),loss=loss.detach())
    self.log_dict({f"train/{k}":v for k,v in terms.items()},on_step=True,on_epoch=False)
    return {"loss":loss}
