"""Building blocks: the challenge's reference CNN, the temporal action encoder, StateFiLM, the scene label, InfoNCE
and SIGReg."""
import torch
from torch import nn
from torch.nn import functional as F

from contract import ACTION_DIM, HIST, SIZE, SKIP


class Encoder(nn.Module):
    """The reference CNN: [B, HIST, 3, 64, 64] in [0, 1] -> [B, dim]. Used here as the 192-wide residual branch."""

    def __init__(self, dim=256, width=32):
        super().__init__()
        chans = [HIST * 3, width, 2 * width, 4 * width, 4 * width]
        layers = []
        for cin, cout in zip(chans[:-1], chans[1:]):  # 64 -> 32 -> 16 -> 8 -> 4
            layers += [nn.Conv2d(cin, cout, 4, stride=2, padding=1), nn.GroupNorm(8, cout), nn.GELU()]
        self.conv = nn.Sequential(*layers)
        self.proj = nn.Linear(chans[-1] * (SIZE // 16) ** 2, dim)

    def forward(self, frames):
        b = frames.shape[0]
        x = frames.reshape(b, HIST * 3, SIZE, SIZE) - 0.5
        return self.proj(self.conv(x).flatten(1))


class ActionEncoder(nn.Module):
    """Use adjacent action pairs and their positions in the block to condition dynamics (zero-initialized FiLM)."""

    def __init__(self, dim):
        super().__init__()
        self.temporal = nn.Sequential(
            nn.Conv1d(ACTION_DIM, 32, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(32, 32, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.affine = nn.Linear(32 * SKIP, 2 * dim)
        nn.init.zeros_(self.affine.weight)
        nn.init.zeros_(self.affine.bias)

    def forward(self, actions):
        batch, horizon, _ = actions.shape
        blocks = actions.reshape(batch * horizon, SKIP, ACTION_DIM).transpose(1, 2)
        features = self.temporal(blocks).flatten(1)
        return self.affine(features).reshape(batch, horizon, -1).chunk(2, dim=-1)


def modulate(features, affine):
    scale, shift = affine.chunk(2, dim=-1)
    return features * (1 + scale) + shift


def zero_affine(layer):
    nn.init.zeros_(layer.weight)
    if getattr(layer, "bias", None) is not None:
        nn.init.zeros_(layer.bias)
    return layer


class StateFiLM(nn.Module):
    """Additive environment affine plus a nonlinear state/environment generator, both starting at zero."""

    def __init__(self, latent, features):
        super().__init__()
        self.environment = zero_affine(nn.Embedding(2, 2 * features))
        self.generator = nn.Sequential(nn.Linear(latent + 1, 32), nn.GELU(),
                                       zero_affine(nn.Linear(32, 2 * features)))

    def forward(self, features, z, scene):
        context = torch.cat((z, scene[:, None].to(z.dtype)), dim=-1)
        return modulate(features, self.environment(scene.long()) + self.generator(context))


def scene_from_frame(frame):
    """Green maze (True) or red wall (False), by majority background chroma on a fixed 8 × 8 grid."""
    sampled = frame[:, :, 4::8, 4::8]
    chroma = sampled.amax(dim=1) - sampled.amin(dim=1)
    return (chroma >= 20/255).sum(dim=(1, 2)) >= 32


def info_nce(pred, target, temperature=0.1):
    logits = F.normalize(pred, dim=-1) @ F.normalize(target, dim=-1).T / temperature
    return F.cross_entropy(logits, torch.arange(len(pred), device=pred.device))


class SIGReg(nn.Module):
    """LeWM's sketched isotropic Gaussian regularizer, buffers only. The loss never calls it; the training module
    holds it only so checkpoints keep the keys (``sigreg.t``, ``sigreg.phi``, ``sigreg.weights``) of the original
    repository's checkpoints, and either code can resume the other's."""

    def __init__(self, knots: int = 17, num_proj: int = 1024):
        super().__init__()
        self.num_proj = num_proj
        t = torch.linspace(0, 3, knots, dtype=torch.float32)
        dt = 3 / (knots - 1)
        weights = torch.full((knots,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)
