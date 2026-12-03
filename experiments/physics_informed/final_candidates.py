"""Scratch candidates under the shared Stage 6 and Stage 7 training controls."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from shared import STAGE
from variants import BlockPredictor, SingleStepPredictor, ablations, reference
from warm_variants import RoutedPredictor, scene_from_frame

REPLICATIONS={"G2":"F5","G3":"F2","G4":"G1"}
DENSE_CANDIDATES=("F1","W1")
VELOCITY_CANDIDATES=("F2","F3","G1")
ACTION_CANDIDATES=("F5","G1")
FILM_CANDIDATES=("G5","G6","G7")
VELOCITY=STAGE.parent/"campaign-stages45/velocity-targets.npz"
HYBRIDS=("H1","H2","H3","H4","H5","S1","S2","S3")


EXPLORATORY = tuple(f"{prefix}{i}" for prefix in ("X", "Y") for i in range(1, 9)) + ("Z1", "Z2", "Z3", "Z4")
MULTI_PREDICTOR = ("M1", "M2", "M3", "M4")  # multi_predictor.py


def build_candidate(candidate):
    if candidate in MULTI_PREDICTOR:
        from multi_predictor import MultiPredictorModel
        return MultiPredictorModel(candidate)
    if candidate in ("Z1", "Z2", "Z3", "Z4"):
        from round_z_models import RoundZSpatial
        return RoundZSpatial(candidate)
    if candidate in EXPLORATORY:
        from breakthrough_models import build_exploratory
        return build_exploratory(candidate)
    if candidate in ("T1","T2","T3","T4","T5","T6"):
        from transition_models import build_transition
        return build_transition(candidate)
    if candidate in HYBRIDS[:5]:
        from hybrid_models import HybridModel
        return HybridModel(candidate)
    if candidate in HYBRIDS[5:]:
        from structured_models import StructuredModel
        return StructuredModel(candidate)
    return CandidateModel(candidate)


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
        if self.candidate in DENSE_CANDIDATES:
            frames=torch.from_numpy(np.array(self.c.frames[t-10:t+26]))
            actions=torch.from_numpy(np.array(self.c.actions[t:t+25])).reshape(5,10)
            return {"frames":frames,"actions":actions}
        batch=super().__getitem__(i)
        if self.candidate in ("Y7", "Z1", "Z2", "Z3", "Z4"):
            from round_y_motion import fetch_targets
            batch.update(fetch_targets(self.c, t))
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
        if candidate=="W1":
            from w1_model import HistoryTransition
            self.predictor=HistoryTransition()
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
        if self.candidate in (*DENSE_CANDIDATES, *ACTION_CANDIDATES, "X5"):
            return self.predictor(context[:,0],actions)
        return ablations.WorldModel.rollout(self,context,actions)

    def forward(self,frames,actions):
        current=self.encoder.embed(frames)
        pred=self.rollout(current,actions,frames[:,-1])
        if self.candidate in DENSE_CANDIDATES:
            pred=pred[:,4::5]
        return torch.cat((current,pred),1)

    def encode_training(self,frames):
        if self.candidate not in DENSE_CANDIDATES:
            return self.encoder.embed(frames)
        # Each intermediate target keeps the same t-10, t-5, t spacing.
        windows=torch.stack((frames[:,:26],frames[:,5:31],frames[:,10:36]),dim=2)
        return self.encoder.net(windows.flatten(0,1)).reshape(frames.shape[0],26,256)


def training_forward(self,batch,stage,loss_name):
    model=self.backbone
    frames=reference.to_model_frames(batch["frames"])
    if model.candidate in MULTI_PREDICTOR:
        from multi_predictor import training_loss
        loss, logs = training_loss(self, batch, frames, loss_name)
        self.log_dict({f"train/{k}": v.detach() for k,v in logs.items()}, on_step=True, on_epoch=False)
        return {"loss": loss}
    if model.candidate in EXPLORATORY:
        from breakthrough_models import loss_terms
        loss, logs = loss_terms(self, batch, frames, loss_name)
        self.log_dict({f"train/{k}": v.detach() for k,v in logs.items()}, on_step=True, on_epoch=False)
        return {"loss": loss}
    encoded=model.encode_training(frames).float()
    dense=model.candidate in DENSE_CANDIDATES
    current_frame=frames[:,10 if dense else 2]
    if model.candidate in ("T1","T2","T3","T4","T5","T6"):
        from transition_models import transition_loss
        loss, _, terms = transition_loss(model, encoded, batch["actions"], current_frame,
                                         self.vcreg, self.trainer.global_step)
        self.log_dict({f"train/{k}": v.detach() for k,v in terms.items()},on_step=True,on_epoch=False)
        return {"loss": loss}
    if model.candidate=="W1":
        actions, affine=model.predictor.conditioning(batch["actions"])
        pred=model.predictor.rollout(encoded[:,0],actions,affine).float()
    else:
        pred=model.rollout(encoded[:,:1],batch["actions"],current_frame).float()
    if model.candidate in HYBRIDS[5:]:
        from structured_models import structured_loss
        loss, terms = structured_loss(pred, encoded, self.vcreg)
        self.log_dict({f"train/{k}": v for k,v in terms.items()},on_step=True,on_epoch=False)
        return {"loss": loss}
    regularized=encoded[:,::5] if dense else encoded
    indices=range(4,25,5) if dense else None
    loss,terms=ablations.loss_from_embeddings(pred,encoded[:,1:],regularized,self.vcreg,self.sigreg,loss_name,
                                              report_indices=indices)
    if model.candidate=="W1":
        from w1_model import recovery_loss
        recovery,target=model.predictor.recovery(encoded,pred,actions,affine)
        extra,diagnostics=recovery_loss(recovery,target,ablations.LOSS_PRESETS[loss_name])
        loss=loss+extra
        terms.update(diagnostics,loss=loss.detach())
    if model.candidate in VELOCITY_CANDIDATES:
        head=model.encoder.velocity
        aux=(F.mse_loss(head(encoded),batch["velocity"])+F.mse_loss(head(pred),batch["velocity"][:,1:]))/2
        loss=loss+.25*aux
        terms.update(velocity_mse=aux.detach(),velocity_weighted=.25*aux.detach(),loss=loss.detach())
    self.log_dict({f"train/{k}":v for k,v in terms.items()},on_step=True,on_epoch=False)
    return {"loss":loss}
