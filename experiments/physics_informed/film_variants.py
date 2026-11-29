"""Extensions of the D2/F4 reference FiLM predictor."""

import torch
from torch import nn

from warm_variants import RoutedPredictor


def modulate(features, affine):
    scale, shift = affine.chunk(2, dim=-1)
    return features * (1 + scale) + shift


class ConditionedPredictor(RoutedPredictor):
    def __init__(self, candidate, source):
        super().__init__("D2", source)
        self.candidate = candidate
        latent = source.mlp[-2].out_features
        block = source.mlp[0].in_features - latent
        if candidate == "G6":
            hidden = [layer.out_features for layer in source.mlp if isinstance(layer, nn.Linear)][:-1]
            self.hidden_affine = nn.Embedding(2, 2 * sum(hidden))
            self.hidden_splits = tuple(2 * width for width in hidden)
            nn.init.zeros_(self.hidden_affine.weight)
        else:
            context = latent if candidate == "G5" else block
            self.generator = nn.Sequential(nn.Linear(context + 1, 32), nn.GELU(), nn.Linear(32, 2 * latent))
            nn.init.zeros_(self.generator[-1].weight)
            nn.init.zeros_(self.generator[-1].bias)

    def forward(self, z, action, scene):
        environment = scene.long()
        affine = self.film(environment)
        if self.candidate != "G6":
            # The nonlinear generator lets the same state or action produce different modulation by scene.
            context = z if self.candidate == "G5" else action
            affine = affine + self.generator(torch.cat((context, scene[:, None].to(z.dtype)), dim=-1))
            features = torch.cat((modulate(z, affine), action), dim=-1)
            return z + self.original.mlp(features)

        features = torch.cat((modulate(z, affine), action), dim=-1)
        hidden_affine = iter(self.hidden_affine(environment).split(self.hidden_splits, dim=-1))
        for layer in self.original.mlp:
            features = layer(features)
            if isinstance(layer, nn.GELU):
                features = modulate(features, next(hidden_affine))
        return z + features
