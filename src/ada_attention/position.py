import torch


def rotate(x, positions):
    """Interleaved RoPE, shared base 10000. Supports fractional summary positions."""
    d = x.shape[-1]
    if d % 2:
        raise ValueError("RoPE requires an even head dimension")
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    freq = 10000.0 ** (-torch.arange(0, d, 2, dtype=dtype, device=x.device) / d)
    angles = positions.to(dtype)[:, None, :, None] * freq
    cos, sin = angles.cos(), angles.sin()
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2).to(x.dtype)
