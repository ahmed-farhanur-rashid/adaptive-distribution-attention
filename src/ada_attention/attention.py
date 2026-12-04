import torch
from torch import nn
from torch.nn import functional as F

from .config import ADAConfig
from .pooling import Compressor
from .reference import reference_attention


class Attention(nn.Module):
    """Shared QKV/output interface for full, SWA, block-local, and ADA layers."""
    def __init__(self, width: int, heads: int, config: ADAConfig, kind="ada", backend="reference"):
        super().__init__()
        if heads <= 0 or width <= 0 or width % heads:
            raise ValueError("width must be divisible by heads")
        if kind not in {"full", "swa", "block_local", "ada"} or backend not in {"reference", "flex"}:
            raise ValueError("unknown attention kind or backend")
        self.width, self.heads, self.config = width, heads, config
        self.kind, self.backend = kind, backend
        self.qkv = nn.Linear(width, width * 3)
        self.output = nn.Linear(width, width)
        dim = width // heads
        self.compressor = Compressor(heads, dim, config) if kind == "ada" else None
        self.calibrate = None
        self.distance_bias = None
        if kind == "ada" and config.calibration:
            self.calibrate = nn.Linear(width, 2 * heads)
            nn.init.zeros_(self.calibrate.weight)
            nn.init.zeros_(self.calibrate.bias)
            with torch.no_grad():
                self.calibrate.bias[:heads].fill_(-4)
        if kind == "ada" and config.distance_clip:
            self.distance_bias = nn.Parameter(torch.zeros(heads, 2 * config.distance_clip + 1))

    def forward(self, x, layout):
        b, n, _ = x.shape
        if self.config != layout.config or n != layout.length or b != layout.valid.size(0):
            raise ValueError("layout does not match module or inputs")
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4).unbind(0)
        alpha = far_bias = None
        if self.calibrate is not None:
            raw_alpha, raw_bias = self.calibrate(F.layer_norm(x, (self.width,))).transpose(1, 2).chunk(2, 1)
            alpha, far_bias = raw_alpha.float().sigmoid(), 2 * raw_bias.float().tanh()
            if x.dtype == torch.float64:
                alpha, far_bias = raw_alpha.sigmoid(), 2 * raw_bias.tanh()
        core = reference_attention
        if self.backend == "flex":
            from .flex import flex_core
            core = flex_core
        out = core(q, k, v, layout, self.kind, self.compressor, alpha, far_bias, self.distance_bias)
        return self.output(out.transpose(1, 2).reshape(b, n, self.width)) * layout.valid[:, :n, None]
