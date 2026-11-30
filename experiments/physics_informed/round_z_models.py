"""Independent spatial dynamics variants using the Y7 objective."""
import torch
from torch import nn
from torch.nn import functional as F

from breakthrough_models import PrefixCorrection, SpatialModel
from round_y_motion import attach_heads
from variants import reference

NAMES = ("Z1", "Z2", "Z3", "Z4")


class UnrestrictedCorrection(PrefixCorrection):
    def __init__(self):
        super().__init__(nn.Identity())
        self.correct[-1] = nn.Linear(256, 256)
        nn.init.zeros_(self.correct[-1].weight)
        nn.init.zeros_(self.correct[-1].bias)

    def forward(self, z, base, actions):
        seq = actions.reshape(-1, 25, 2)
        mask = self.mask[None, :, :, None].expand(z.size(0), -1, -1, -1)
        prefix = self.prefix(torch.cat((seq[:, None]*mask, mask.to(seq.dtype)), -1).flatten(2))
        horizon = self.horizon.weight[None].expand(z.size(0), -1, -1)
        return self.correct(torch.cat((z[:, None].expand_as(base), base, prefix, horizon), -1))


class RoundZSpatial(SpatialModel):
    def __init__(self, name):
        super().__init__(name)
        attach_heads(self)
        if name == "Z1":
            self.predictor.correction = UnrestrictedCorrection()
        if name == "Z2":
            source = self.encoder.project
            self.encoder.project = nn.ModuleList([nn.Conv2d(128, 16, 1), nn.Conv2d(128, 16, 1)])
            with torch.no_grad():
                for index, part in enumerate(self.encoder.project):
                    indices = slice(16*index, 16*(index+1))
                    part.weight.copy_(source.weight[indices])
                    part.bias.copy_(source.bias[indices])
            self.predictor.action = reference.ActionEncoder(16)
            self.predictor.output = nn.Conv2d(64, 16, 3, padding=1)
        if name == "Z3":
            self.predictor.displacement = nn.Conv2d(64, 2, 3, padding=1)
            nn.init.zeros_(self.predictor.displacement.weight)
            nn.init.zeros_(self.predictor.displacement.bias)
            coords = (torch.arange(8)+.5)/8*2-1
            self.predictor.register_buffer("grid", torch.stack(torch.meshgrid(coords, coords, indexing="xy"), -1)[None])
        if name == "Z4":
            self.encoder.features = self.encoder.features[:6]
            self.encoder.project = nn.Conv2d(64, 32, 1)
            self.encoder.readout = nn.Linear(32*16*16, 256)
            coords = torch.linspace(-1, 1, 16)
            self.predictor.coords = torch.stack(torch.meshgrid(coords, coords, indexing="xy"))[None]

    def encode(self, frames):
        name = self.candidate
        if name in ("Z1", "Z3"):
            return super().encode(frames)
        histories = torch.stack([frames[:, k:k+3] for k in range(frames.size(1)-2)], 1)
        features = self.encoder.features(histories.reshape(-1, 9, 64, 64)-.5)
        if name == "Z2":
            maps = torch.cat([part(features) for part in self.encoder.project], 1)
        else:
            maps = self.encoder.project(features)
        maps = maps.unflatten(0, (frames.size(0), histories.size(1)))
        return maps, self.encoder.readout(maps.flatten(2))

    def warp(self, state, displacement):
        # Backward source offset in grid cells, with the centers defined by align_corners=False.
        grid = self.predictor.grid + displacement.permute(0, 2, 3, 1)*(2/8)
        return F.grid_sample(state, grid, mode="bilinear", padding_mode="border", align_corners=False)

    def transition(self, state, action, scale, shift):
        predictor = self.predictor
        height, width = state.shape[-2:]
        if self.candidate == "Z2":
            static, dynamic = state.split(16, 1)
            modulated = torch.cat((static, dynamic*(1+scale[..., None, None])+shift[..., None, None]), 1)
        else:
            modulated = state*(1+scale[..., None, None])+shift[..., None, None]
        planes = action[..., None, None].expand(-1, -1, height, width)
        coords = predictor.coords.expand(state.size(0), -1, -1, -1)
        h = predictor.input(torch.cat((modulated, planes, coords), 1))
        for block in predictor.blocks:
            h = F.gelu(h+block(h))
        residual = predictor.output(h)
        if self.candidate == "Z2":
            return torch.cat((static, dynamic+residual), 1), {}
        if self.candidate == "Z3":
            displacement = 4*predictor.displacement(h).tanh()
            warped = self.warp(state, displacement)
            return warped+residual, {"offset": displacement, "transport": warped-state, "residual": residual}
        return state+residual, {}

    def rollout_details(self, z, state, actions, frame):
        aux = {}
        if self.candidate == "Z1":
            ordinary, maps = super().predict(z, state, actions, frame)
            correction = self.predictor.correction(z, ordinary, actions)
            return ordinary+correction, maps, {"correction": correction, "uncorrected": ordinary}
        scale, shift = self.predictor.action(actions)
        maps = []
        for k, action in enumerate(actions.unbind(1)):
            state, diagnostics = self.transition(state, action, scale[:, k], shift[:, k])
            maps.append(state)
            for key, value in diagnostics.items():
                aux.setdefault(key, []).append(value)
        maps = torch.stack(maps, 1)
        return self.encoder.readout(maps.flatten(2)), maps, {k: torch.stack(v, 1) for k, v in aux.items()}

    def predict(self, z, state, actions, frame):
        output, maps, _ = self.rollout_details(z, state, actions, frame)
        return output, maps
