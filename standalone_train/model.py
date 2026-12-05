"""A structured encoder with five independent structured predictors. The exported model outputs their mean.

The latent is [p (16) | v (16) | e (32) | r (192)]: keypoint positions, their motion, a slowly varying environment
code and a residual from the reference CNN. Every predictor applies a temporal action-encoder FiLM and a state/scene
FiLM, updates v and r residually, and advances p from its hidden state and the new v.

Modules are created in the order of the original code (encoder, predictor 0, predictors 1-4), so the same seed gives
bit-identical initial weights, and the parameter names match the original checkpoints.
"""
import torch
from torch import nn
from torch.nn import functional as F

from layers import ActionEncoder, Encoder, StateFiLM, scene_from_frame

P, V, E, R = (16, 16, 32, 192)
PARTS = (P, V, E, R)
PREDICTORS = 5


class StructuredEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.spatial = nn.Sequential(nn.Conv2d(3, 16, 4, 2, 1), nn.GroupNorm(4, 16), nn.GELU(),
                                     nn.Conv2d(16, 32, 4, 2, 1), nn.GroupNorm(4, 32), nn.GELU(),
                                     nn.Conv2d(32, 40, 1))
        xy = torch.linspace(-1, 1, 16)
        y, x = torch.meshgrid(xy, xy, indexing="ij")
        self.register_buffer("coordinates", torch.stack((x, y), -1).reshape(256, 2))
        self.motion = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, V))
        self.environment = nn.Sequential(nn.Linear(32*4*4, 64), nn.GELU(), nn.Linear(64, E))
        self.residual = Encoder(dim=R)

    def spatial_features(self, frames):
        batch, time = frames.shape[:2]
        spatial = self.spatial(frames.flatten(0, 1) - .5)
        heatmaps = spatial[:, :8].flatten(2).softmax(-1)
        position = (heatmaps @ self.coordinates).reshape(batch, time, P)
        appearance = F.avg_pool2d(spatial[:, 8:], 4).flatten(1).reshape(batch, time, -1)
        return position, appearance

    def embed(self, frames):
        """[B, T, 3, 64, 64] frames 5 steps apart -> [B, T - 2, 256], one latent per window of three frames."""
        p, appearance = self.spatial_features(frames)
        motion = self.motion(torch.cat((p[:, 1:-1] - p[:, :-2], p[:, 2:] - p[:, 1:-1]), -1))
        environment = self.environment((appearance[:, :-2] + appearance[:, 1:-1] + appearance[:, 2:]) / 3)
        windows = torch.stack([frames[:, k:k+3] for k in range(frames.shape[1] - 2)], dim=1)
        residual = self.residual(windows.flatten(0, 1)).reshape(frames.shape[0], -1, R)
        return torch.cat((p[:, 2:], motion, environment, residual), -1)


class StructuredPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.action_encoder = ActionEncoder(256)
        self.state_film = StateFiLM(256, 256)
        self.trunk = nn.Sequential(nn.Linear(266, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU())
        self.motion = nn.Linear(512, V)
        self.residual = nn.Linear(512, R)
        self.position = nn.Sequential(nn.Linear(512 + V, 128), nn.GELU(), nn.Linear(128, P))

    def step(self, z, action, conditioned, scene):
        """One 5-action step. ``conditioned`` is z after the action FiLM."""
        conditioned = self.state_film(conditioned, z, scene)
        h = self.trunk(torch.cat((conditioned, action), -1))
        p, v, e, r = z.split(PARTS, -1)
        v_next = v + self.motion(h)
        p_next = p + self.position(torch.cat((h, v_next), -1))
        return torch.cat((p_next, v_next, e, r + self.residual(h)), -1)

    def forward(self, z, actions, scene):
        scale, shift = self.action_encoder(actions)
        result = []
        for k, block in enumerate(actions.unbind(1)):
            z = self.step(z, block, z * (1 + scale[:, k]) + shift[:, k], scene)
            result.append(z)
        return torch.stack(result, 1)


class PredictorEnsemble(nn.Module):
    """Independent predictors. ``rollouts`` stacks their predictions, ``forward`` averages them."""

    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)

    def rollouts(self, z, actions, scene):
        return torch.stack([member(z, actions, scene) for member in self.members])

    def forward(self, z, actions, scene):
        return self.rollouts(z, actions, scene).mean(0)


class WorldModel(nn.Module):
    def __init__(self, count=PREDICTORS):
        super().__init__()
        self.encoder = StructuredEncoder()
        members = [StructuredPredictor() for _ in range(count)]
        self.predictor = PredictorEnsemble(members)

    def encode_training(self, frames):
        return self.encoder.embed(frames)

    def rollouts(self, current, actions, latest_frame):
        """[predictors, B, 5, D] from the current latent [B, D]."""
        return self.predictor.rollouts(current, actions, scene_from_frame(latest_frame))

    def forward(self, frames, actions):
        """The submission contract: frames [B, 3, 3, 64, 64], actions [B, 5, 10] -> z [B, 6, 256]."""
        current = self.encoder.embed(frames)
        return torch.cat((current, self.rollouts(current[:, 0], actions, frames[:, -1]).mean(0)), 1)
