"""Causal action-history conditioning and detached transition recovery for W1."""
import torch
from torch import nn
from torch.nn import functional as F

from example_train import info_nce

HISTORY = 5
STEPS = 25
RECOVERY_WEIGHT = 0.5


class HistoryTransition(nn.Module):
    def __init__(self):
        super().__init__()
        offsets = torch.arange(STEPS)[:, None] + torch.arange(1 - HISTORY, 1)
        self.register_buffer("history_indices", offsets.clamp_min(0).flatten(), persistent=False)
        self.register_buffer("history_valid", offsets.ge(0)[None, :, :, None], persistent=False)
        self.action_encoder = nn.Sequential(
            nn.Conv1d(3, 32, 3, padding=1),
            nn.GELU(),
            nn.Conv1d(32, 32, 3, padding=1),
            nn.GELU(),
            nn.Flatten(1),
            nn.Linear(160, 512),
        )
        nn.init.zeros_(self.action_encoder[-1].weight)
        nn.init.zeros_(self.action_encoder[-1].bias)
        self.cell = nn.Sequential(
            nn.Linear(258, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 256)
        )

    def histories(self, actions):
        # The mask is a third input channel, so padded and observed zero actions remain distinct.
        history = actions.index_select(1, self.history_indices).reshape(-1, STEPS, HISTORY, 2)
        valid = self.history_valid.expand_as(history[..., :1])
        features = torch.cat((torch.where(valid, history, 0.), valid.to(actions.dtype)), dim=-1)
        return features.transpose(-2, -1)

    def conditioning(self, blocks):
        actions = blocks.reshape(-1, STEPS, 2)
        history = self.histories(actions)
        affine = self.action_encoder(history.flatten(0, 1)).reshape(-1, STEPS, 512)
        return actions, affine

    def step(self, latent, action, affine):
        scale, shift = affine.chunk(2, dim=-1)
        modulated = latent * (1 + scale) + shift
        return latent + self.cell(torch.cat((modulated, action), dim=-1)) / 5

    def rollout(self, latent, actions, affine):
        prediction = []
        for action, modulation in zip(actions.unbind(1), affine.unbind(1)):
            latent = self.step(latent, action, modulation)
            prediction.append(latent)
        return torch.stack(prediction, dim=1)

    def forward(self, latent, blocks):
        return self.rollout(latent, *self.conditioning(blocks))

    def recovery(self, encoded, predicted, actions, affine):
        rows = torch.arange(len(encoded), device=encoded.device)
        incoming = torch.randint(1, STEPS, (len(encoded),), device=encoded.device)
        strength = torch.rand((len(encoded), 1), device=encoded.device)
        actual = encoded[rows, incoming]
        error = (predicted[rows, incoming - 1] - actual).detach()
        source = actual + strength * error
        recovery = self.step(source, actions[rows, incoming], affine[rows, incoming])
        return recovery, encoded[rows, incoming + 1]


def recovery_loss(prediction, target, weights):
    mse = F.mse_loss(prediction, target)
    contrastive = info_nce(prediction, target, weights["tau"])
    weighted = RECOVERY_WEIGHT * (weights["mse"] * mse + weights["infonce"] * contrastive)
    return weighted, {"recovery_mse": mse.detach(), "recovery_infonce": contrastive.detach(),
                      "recovery_weighted": weighted.detach()}
