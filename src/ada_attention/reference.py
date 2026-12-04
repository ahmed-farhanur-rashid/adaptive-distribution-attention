"""Dense oracle and shared input transformations for bidirectional attention."""
import math

import torch
from torch.nn import functional as F

from .masking import Layout, dense_visibility, prepare_layout
from .position import rotate


def prepare_qkv(q, k, v, layout, kind, compressor):
    c = layout.config
    extra = layout.valid.shape[1] - layout.length
    if extra:
        q, k, v = (F.pad(t, (0, 0, 0, extra)) for t in (q, k, v))
    mass = None
    if kind == "ada":
        kc, vc, mass = compressor(k, v, layout.valid)
        kc, vc, mass = kc.flatten(2, 3), vc.flatten(2, 3), mass.flatten(2, 3)
        if c.rope:
            kc = rotate(kc, layout.centers.repeat_interleave(c.slots, dim=-1))
    if c.rope:
        q, k = rotate(q, layout.positions), rotate(k, layout.positions)
    if kind == "ada":
        k, v = torch.cat((k, kc), dim=2), torch.cat((v, vc), dim=2)
    return q, k, v, mass


def regional_terms(q, layout, alpha, far_bias):
    """Offsets [B,H,Q]; counts always refer to original valid tokens."""
    b, h, n, _ = q.shape
    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    def field(x):
        if x is None or not layout.config.calibration:
            return torch.zeros((b, h, n), device=q.device, dtype=dtype)
        return F.pad(x.to(dtype), (0, n - layout.length))
    alpha, bias = field(alpha), field(far_bias)
    def offset(count):
        return -alpha * count.to(dtype).clamp_min(1).log().repeat_interleave(
            layout.config.block_size, -1)[:, None]
    return offset(layout.local_count), offset(layout.far_count) + bias


def reference_attention(q, k, v, layout: Layout, kind="ada", compressor=None,
                        alpha=None, far_bias=None, distance_bias=None):
    c = layout.config
    q, k, v, mass = prepare_qkv(q, k, v, layout, kind, compressor)
    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    scores = q.to(dtype) @ k.to(dtype).transpose(-1, -2) / math.sqrt(q.shape[-1])
    if kind == "ada":
        n = q.shape[2]
        local, far = regional_terms(q, layout, alpha, far_bias)
        logmass = torch.where(mass > 0, mass, 1.0).log()
        summary = scores[..., n:] + far[..., None] + logmass[:, :, None, :]
        if distance_bias is not None:
            i = torch.arange(n, device=q.device) // c.block_size
            j = torch.arange(mass.size(-1), device=q.device) // c.slots
            idx = (j - i[:, None]).clamp(-c.distance_clip, c.distance_clip) + c.distance_clip
            summary = summary + distance_bias[:, idx]
        scores = torch.cat((scores[..., :n] + local[..., None], summary), -1)
    weights = scores.masked_fill(~dense_visibility(layout, kind)[:, None], -torch.inf).softmax(-1)
    out = (weights @ v.to(dtype)).to(q.dtype)
    return (out * layout.valid[:, None, :, None])[:, :, :layout.length]


def ada_attention(q, k, v, *, valid, positions, doc_ids, config, compressor,
                  alpha=None, far_bias=None, distance_bias=None, backend="reference"):
    """Convenience API. For repeated calls, prepare one layout and reuse it per batch."""
    if q.ndim != 4 or k.shape != q.shape or v.shape != q.shape or valid.shape != (q.size(0), q.size(2)):
        raise ValueError("expected matching [B,H,N,D] inputs and [B,N] validity")
    if compressor.config != config:
        raise ValueError("compressor and attention configs differ")
    layout = prepare_layout(valid, positions, doc_ids, config)
    if backend == "reference":
        return reference_attention(q, k, v, layout, "ada", compressor, alpha, far_bias, distance_bias)
    if backend == "flex":
        from .flex import compiled_attention, prepare_mask
        prepare_mask(layout, "ada")
        return compiled_attention(q, k, v, layout, "ada", compressor, alpha, far_bias, distance_bias)
    raise ValueError("unknown backend")
