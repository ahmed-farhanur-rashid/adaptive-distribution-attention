"""Static metadata shared by layers. A document boundary may occur between blocks."""
from dataclasses import dataclass, field

import torch
from torch import Tensor
from torch.nn.functional import pad

from .config import ADAConfig


@dataclass
class Layout:
    config: ADAConfig
    length: int
    valid: Tensor
    positions: Tensor
    docs: Tensor
    counts: Tensor
    block_docs: Tensor
    centers: Tensor
    local_count: Tensor
    far_count: Tensor
    unrestricted: bool
    half_counts: Tensor | None = None
    masks: dict = field(default_factory=dict, repr=False)


def prepare_layout(valid: Tensor, positions: Tensor, doc_ids: Tensor, config: ADAConfig) -> Layout:
    """Snapshot caller metadata. Reuse only for this batch, treating the snapshot as read-only."""
    if valid.ndim != 2 or positions.shape != valid.shape or doc_ids.shape != valid.shape:
        raise ValueError("metadata must have matching [batch, length] shapes")
    if valid.dtype != torch.bool or any(t.dtype not in (torch.int32, torch.int64) for t in (positions, doc_ids)):
        raise ValueError("expected boolean validity and integer positions/doc_ids")
    if valid.device != positions.device or valid.device != doc_ids.device:
        raise ValueError("metadata device mismatch")
    b, n = valid.shape
    if min(b, n) < 1:
        raise ValueError("batch and sequence dimensions must be positive")
    size = config.block_size
    padding = (0, -n % size)
    valid, positions, docs = (pad(t, padding) for t in (valid, positions.long(), doc_ids.long()))
    active, pos, ids = (t.reshape(b, -1, size) for t in (valid, positions, docs))
    counts = active.sum(-1)
    block_docs = ids.gather(-1, active.long().argmax(-1, keepdim=True)).squeeze(-1)
    if bool((active & (ids != block_docs[..., None])).any()):
        raise ValueError("align document boundaries to blocks before pooling")
    lo = pos.masked_fill(~active, torch.iinfo(pos.dtype).max).amin(-1)
    hi = pos.masked_fill(~active, torch.iinfo(pos.dtype).min).amax(-1)
    centers = torch.where(counts > 0, (lo.double() + hi.double()) * 0.5, 0.0)
    # Group equal document IDs independently in each row, including arbitrary ID values.
    sorted_ids = block_docs.sort(dim=1).values
    groups = torch.searchsorted(sorted_ids, block_docs.contiguous())
    total = torch.zeros_like(counts).scatter_add_(1, groups, counts).gather(1, groups)
    nb = counts.shape[1]
    radius = min(config.radius, nb - 1)
    indices = torch.arange(nb, device=valid.device)[:, None] + torch.arange(-radius, radius + 1, device=valid.device)
    inside = (indices >= 0) & (indices < nb)
    indices = indices.clamp(0, nb - 1)
    near = inside & (block_docs[:, indices] == block_docs[..., None])
    local = (counts[:, indices] * near).sum(-1)
    unrestricted = bool(valid.all() & (docs == docs[:, :1]).all())
    half_counts = valid.reshape(b, -1, size // 2).sum(-1) if config.compressor == "half2" else None
    return Layout(config, n, valid, positions, docs, counts, block_docs, centers,
                  local, total - local, unrestricted, half_counts)


def dense_visibility(layout: Layout, kind: str):
    """Boolean oracle mask [B,Q,K]. Invalid rows get one dummy edge."""
    c = layout.config
    valid = layout.valid
    n = valid.shape[1]
    i = torch.arange(n, device=valid.device)
    blocks = i // c.block_size
    near = (blocks[:, None] - blocks).abs() <= c.radius
    raw = (layout.docs[:, :, None] == layout.docs[:, None, :]) & valid[:, None, :]
    if kind in ("ada", "block_local"):
        raw = raw & near
    elif kind == "swa":
        delta = i[None, :] - i[:, None]
        raw = raw & (delta >= -(c.window // 2)) & (delta < c.window - c.window // 2)
    elif kind != "full":
        raise ValueError("unknown attention kind")
    if kind == "ada":
        far = ~near[:, ::c.block_size] & (layout.counts[:, None, :] > 0)
        far = far & (layout.docs[:, :, None] == layout.block_docs[:, None, :])
        slots = far.repeat_interleave(c.slots, dim=-1)
        if c.compressor == "half2":
            slots = slots & (layout.half_counts[:, None] > 0)
        raw = torch.cat((raw, slots), dim=-1)
    dummy = torch.arange(raw.size(-1), device=valid.device) == 0
    return torch.where(valid[..., None], raw, dummy)
