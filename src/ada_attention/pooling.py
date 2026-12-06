"""Block-major representative keys, values and masses. Inputs are unrotated."""
import math

import torch
from torch import Tensor, nn

from .config import ADAConfig


class Compressor(nn.Module):
    def __init__(self, heads: int, dim: int, config: ADAConfig):
        super().__init__()
        self.config = config
        if config.compressor in ("soft2", "quadrature2"):
            self.direction = nn.Parameter(torch.randn(heads, dim))
        if config.compressor == "soft2":
            self.raw_tau = nn.Parameter(torch.full((heads,), math.log(1 / 2.5)))

        if config.adaptive_threshold:
            self.raw_threshold = nn.Parameter(torch.zeros(heads))

    def soft_weights(self, z, var, active):
        """Complementary memberships from centered, unrotated block projections."""
        c = self.config
        dtype = z.dtype
        if c.standardize:
            z = z * torch.rsqrt(var + c.variance_eps)
        tau = 0.5 + 3.5 * self.raw_tau.to(dtype).sigmoid()
        if c.adaptive_threshold:
            threshold = 4.0 * self.raw_threshold.to(dtype).tanh()
            z = z - threshold[None, :, None, None]
        a = c.assignment_eps + (1 - 2 * c.assignment_eps) * (tau[None, :, None, None] * z).sigmoid()
        weights = torch.stack((a, 1 - a), -2) * active.unsqueeze(-2)
        return weights

    def forward(self, k: Tensor, v: Tensor, valid: Tensor):
        c = self.config
        b, h, n, d = k.shape
        dtype = torch.float64 if k.dtype == torch.float64 else torch.float32
        def blocked(t):
            return t.to(dtype).reshape(b, h, n // c.block_size, c.block_size, d)
        keys, values = blocked(k), blocked(v)
        active = valid.reshape(b, 1, -1, c.block_size)
        m = active.sum(-1, keepdim=True).to(dtype)
        count = m.clamp_min(1)
        def average(x):
            return (x * active[..., None]).sum(-2) / count

        if c.compressor == "half2":
            halves = active.unflatten(-1, (2, c.block_size // 2))
            mass = halves.sum(-1).to(dtype).expand(-1, h, -1, -1)
            def half_mean(x):
                split = x.unflatten(-2, (2, c.block_size // 2))
                return (split * halves[..., None]).sum(-2) / mass.clamp_min(1)[..., None]
            return half_mean(keys).to(k.dtype), half_mean(values).to(v.dtype), mass
        if c.compressor == "mean1":
            return (average(keys).unsqueeze(-2).to(k.dtype), average(values).unsqueeze(-2).to(v.dtype),
                    m.expand(-1, h, -1, -1))
        z = (keys * self.direction.to(dtype)[None, :, None, None, :]).sum(-1) / math.sqrt(d)
        z = z - (z * active).sum(-1, keepdim=True) / count
        var = (z.square() * active).sum(-1, keepdim=True) / count
        if c.compressor == "soft2":
            weights = self.soft_weights(z, var, active)
            masses = weights.sum(-1)
            norm = weights / torch.where(masses > 0, masses, 1)[..., None]
            # Elementwise reductions preserve FP32 accumulation under autocast.
            def centroid(x):
                return (norm[..., None] * x.unsqueeze(-3)).sum(-2)
            return centroid(keys).to(k.dtype), centroid(values).to(v.dtype), masses

        z = torch.where(var > c.variance_eps, z * torch.rsqrt(var.clamp_min(c.variance_eps)), 0.0)
        gamma = (z.pow(3) * active).sum(-1, keepdim=True) / count
        if c.gamma_clip is not None:
            gamma = gamma.clamp(-c.gamma_clip, c.gamma_clip)
        gap = (gamma.square() + 4).sqrt()
        # Calculate the small root by reciprocal to avoid cancellation.
        large = (gamma + torch.where(gamma >= 0, gap, -gap)) * 0.5
        other = -1 / large
        plus, minus = torch.maximum(large, other), torch.minimum(large, other)
        nodes = torch.cat((plus, minus), -1)
        masses = m * torch.cat((-minus / gap, plus / gap), -1)
        def quadrature(x):
            mu = average(x)
            slope = average(z[..., None] * (x - mu.unsqueeze(-2)))
            return mu.unsqueeze(-2) + nodes[..., None] * slope.unsqueeze(-2)
        return quadrature(keys).to(k.dtype), quadrature(values).to(v.dtype), masses
