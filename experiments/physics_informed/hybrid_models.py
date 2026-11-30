"""Action encoder and FiLM combinations with explicit conditioning sites."""
import torch
from torch import nn

from film_variants import modulate
from final_candidates import CandidateModel
from variants import reference
from warm_variants import scene_from_frame


def zero_affine(layer):
    nn.init.zeros_(layer.weight)
    if getattr(layer, "bias", None) is not None:
        nn.init.zeros_(layer.bias)
    return layer


class StateFiLM(nn.Module):
    """G5's additive environment affine and nonlinear state/environment generator."""
    def __init__(self, latent, features):
        super().__init__()
        self.environment = zero_affine(nn.Embedding(2, 2*features))
        self.generator = nn.Sequential(nn.Linear(latent+1, 32), nn.GELU(),
                                       zero_affine(nn.Linear(32, 2*features)))

    def forward(self, features, z, scene):
        context = torch.cat((z, scene[:, None].to(z.dtype)), dim=-1)
        return modulate(features, self.environment(scene.long()) + self.generator(context))


class HybridBlock(nn.Module):
    def __init__(self, candidate, f5):
        super().__init__()
        self.candidate = candidate
        self.f5 = f5
        if candidate in {"H1", "H3"}:
            self.state_film = StateFiLM(256, 256 if candidate == "H1" else 512)
        if candidate == "H2":
            self.environment_input = zero_affine(nn.Embedding(2, 512))
            self.environment_hidden = zero_affine(nn.Embedding(2, 2048))
        if candidate == "H3":
            # Only the second G6 hidden site exists in corrected H3.
            self.environment_hidden = zero_affine(nn.Embedding(2, 1024))

    def step(self, z, action, scale, shift, scene):
        conditioned = z * (1+scale) + shift
        net = self.f5.cell.mlp
        if self.candidate == "H1":
            conditioned = self.state_film(conditioned, z, scene)
            return z + net(torch.cat((conditioned, action), -1))
        environment = scene.long()
        if self.candidate == "H2":
            conditioned = modulate(conditioned, self.environment_input(environment))
            hidden = iter(self.environment_hidden(environment).chunk(2, -1))
        h = torch.cat((conditioned, action), -1)
        gelu = 0
        for layer in net:
            if isinstance(layer, nn.GELU):
                gelu += 1
                if self.candidate == "H3" and gelu == 1:
                    # G5 originally modulates the preactivation latent. Its
                    # corrected first-hidden site is likewise pre-GELU.
                    h = self.state_film(h, z, scene)
                h = layer(h)
                if self.candidate == "H2":
                    h = modulate(h, next(hidden))
                elif gelu == 2:
                    h = modulate(h, self.environment_hidden(environment))
            else:
                h = layer(h)
        return z + h

    def forward(self, z, actions, scene):
        scale, shift = self.f5.encode_actions(actions)
        states = []
        for block, s, b in zip(actions.unbind(1), scale.unbind(1), shift.unbind(1)):
            z = self.step(z, block, s, b, scene)
            states.append(z)
        return torch.stack(states, dim=1)


class HybridModel(CandidateModel):
    def __init__(self, candidate):
        super().__init__("F5")
        if candidate == "H5":
            self.encoder.dim = 512
            self.encoder.net = reference.Encoder(dim=512)
            self.predictor.cell = reference.Predictor(dim=512, hidden=768)
            self.predictor.encode_actions = reference.ActionEncoder(512)
        elif candidate != "H4":
            self.candidate = candidate
            self.predictor = HybridBlock(candidate, self.predictor)

    def rollout(self, context, actions, latest_frame):
        if self.candidate in {"H1", "H2", "H3"}:
            return self.predictor(context[:, 0], actions, scene_from_frame(latest_frame))
        return super().rollout(context, actions, latest_frame)
