"""Static-shape accelerated path for PyTorch 2.12. Prepare masks outside forward."""
import math

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

from .reference import prepare_qkv, regional_terms


_create_mask = torch.compile(create_block_mask, dynamic=False, fullgraph=True)


def prepare_mask(layout, kind):
    """Cache on a single layout snapshot (including exact padding and document IDs)."""
    if kind in layout.masks or (kind == "full" and layout.unrestricted):
        return
    if kind not in ("full", "swa", "block_local", "ada"):
        raise ValueError("invalid attention kind")
    c = layout.config
    valid, docs = layout.valid, layout.docs
    counts, block_docs = layout.counts, layout.block_docs
    bsz, n = valid.shape
    blocks = counts.size(1)
    half_counts = layout.half_counts
    def mask(b, h, qi, ki):
        # Clamp for partial physical tiles and for both branches of torch.where.
        q = qi.clamp_max(n - 1)
        raw = ki.clamp_max(n - 1)
        qb = q // c.block_size
        visible = valid[b, raw] & (docs[b, q] == docs[b, raw])
        if kind in ("ada", "block_local"):
            visible = visible & ((qb - raw // c.block_size).abs() <= c.radius)
        elif kind == "swa":
            delta = raw - q
            visible = visible & (delta >= -(c.window // 2)) & (delta < c.window - c.window // 2)
        if kind == "ada":
            sb = ((ki - n) // c.slots).clamp(0, blocks - 1)
            far = (counts[b, sb] > 0) & (docs[b, q] == block_docs[b, sb]) & ((qb - sb).abs() > c.radius)
            if half_counts is not None:
                far = far & (half_counts[b, (ki - n).clamp(0, 2 * blocks - 1)] > 0)
            visible = torch.where(ki < n, visible, far)
        return torch.where(valid[b, q], visible, ki == 0)
    kv_len = n + (blocks * c.slots if kind == "ada" else 0)
    layout.masks[kind] = _create_mask(mask, bsz, None, n, kv_len, device=valid.device, BLOCK_SIZE=c.tile_size)


def factorized_qk(q, k, mass, local, far):
    """Encode the raw (unshifted) calibrated logits with three coordinates.

    Q extras are sqrt(D) times [1, local, far]. Raw K extras are [0, 1, 0]
    and summary extras are [log(mass), 0, 1]. Zero-pad Q/K to a kernel width;
    the caller applies 1/sqrt(original D). V keeps its original width.
    """
    d = q.size(-1)
    scale = math.sqrt(d)
    q_extra = torch.stack((torch.ones_like(local), local, far), dim=-1) * scale
    logmass = torch.where(mass > 0, mass, 1.0).log()
    raw = torch.stack((torch.zeros_like(local), torch.ones_like(local), torch.zeros_like(local)), -1)
    summary = torch.stack((logmass, torch.zeros_like(mass), torch.ones_like(mass)), -1)
    k_extra = torch.cat((raw, summary), dim=2)
    padded = 1 << (d + 2).bit_length()
    def extend(content, extra):
        return F.pad(torch.cat((content, extra.to(content.dtype)), -1), (0, padded - d - 3))
    return extend(q, q_extra), extend(k, k_extra)


def flex_core(q, k, v, layout, kind="ada", compressor=None, alpha=None, far_bias=None, distance_bias=None):
    """Compile the calling layer, or use compiled_attention for standalone projected inputs."""
    if not q.is_cuda:
        raise ValueError("the accelerated path requires CUDA")
    c = layout.config
    if kind == "ada" and c.compressor == "quadrature2":
        raise ValueError("quadrature2 is an experimental reference-only compressor")
    output_dtype = q.dtype
    high_precision = kind == "ada" and c.factorized_fp32
    if high_precision:
        q, k, v = q.float(), k.float(), v.float()
    q, k, v, mass = prepare_qkv(q, k, v, layout, kind, compressor)
    if kind == "full" and layout.unrestricted:
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            return F.scaled_dot_product_attention(q, k, v, is_causal=False)
    mod = None
    scale = None
    if kind == "ada" and c.factorized_scores:
        if distance_bias is not None:
            raise ValueError("factorized scores do not implement the optional distance table")
        scale = 1.0 / math.sqrt(q.size(-1))
        local, far = regional_terms(q, layout, alpha, far_bias)
        q, k = factorized_qk(q, k, mass, local, far)
    elif kind == "ada":
        n = q.size(2)
        # A common row shift cancels in softmax. Center on the local offset so
        # its gradient does not rely on cancellation across many raw keys.
        delta_region = None
        if c.calibration and (alpha is not None or far_bias is not None):
            local, far = regional_terms(q, layout, alpha, far_bias)
            delta_region = far - local
        logmass = torch.where(mass > 0, mass, 1.0).log() if c.compressor == "soft2" else None
        counts = layout.half_counts if c.compressor == "half2" else layout.counts
        num_slots = mass.size(2)
        def mod(score, b, h, qi, ki):
            i = qi.clamp_max(n - 1)
            slot = (ki - n).clamp(0, num_slots - 1)
            if logmass is None:
                summary = counts[b, slot].to(torch.float32).clamp_min(1).log()
            else:
                summary = logmass[b, h, slot]
            if delta_region is not None:
                summary = summary + delta_region[b, h, i]
            if distance_bias is not None:
                delta = slot // c.slots - i // c.block_size
                summary = summary + distance_bias[h, delta.clamp(-c.distance_clip, c.distance_clip) + c.distance_clip]
            return score + torch.where(ki < n, 0.0, summary)
    options = {"BACKEND": "TRITON"}
    # FP32 widened Q/K exceed the SM120 shared-memory limit at stock tile sizes.
    if c.factorized_scores and q.dtype == torch.float32:
        options.update(fwd_BLOCK_M=32, fwd_BLOCK_N=32, bwd_BLOCK_M1=32, bwd_BLOCK_N1=32,
                       bwd_BLOCK_M2=32, bwd_BLOCK_N2=32)
    elif c.tile_size == 64:
        options.update(fwd_BLOCK_M=64, fwd_BLOCK_N=64)
    if high_precision:
        with torch.autocast("cuda", enabled=False):
            out = flex_attention(q, k, v, scale=scale, block_mask=layout.masks[kind], kernel_options=options)
        out = out.to(output_dtype)
    else:
        out = flex_attention(q, k, v, score_mod=mod, scale=scale, block_mask=layout.masks[kind],
                             kernel_options=options)
    return (out * layout.valid[:, None, :, None])[:, :, :layout.length]


compiled_attention = torch.compile(flex_core, dynamic=False, fullgraph=True)
