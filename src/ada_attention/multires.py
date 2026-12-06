"""Static sliding-window ADA. Use existing pooled representatives for every far source."""

from dataclasses import dataclass
import math

import torch
from torch.nn import functional as F
from torch.nn.attention.flex_attention import AuxRequest, flex_attention

from .attention import Attention
from .config import ADAConfig
from .flex import _create_mask, factorized_qk, prepare_mask
from .masking import prepare_layout
from .position import rotate


@dataclass(frozen=True)
class LayerSpec:
    mode: str
    window: int = 512
    block_size: int = 64
    representatives: int = 2
    rope: bool = True

    def __post_init__(self):
        if self.mode not in ("min", "mid", "max"):
            raise ValueError("mode must be min, mid or max")
        if self.window < 1 or self.block_size < 1 or self.representatives not in (1, 2):
            raise ValueError(
                "positive window/block and one (mean1) or two (soft2) representatives required"
            )

    def config(self):
        return ADAConfig(
            window=self.window,
            block_size=self.block_size,
            rope=self.rope,
            compressor="soft2" if self.representatives == 2 else "mean1",
            calibration=False,
            factorized_scores=self.mode == "mid",
        )


def execution_kind(spec, n):
    if spec.mode == "max" or spec.window >= 2 * n - 1:
        return "full"
    return "swa" if spec.mode == "min" else "sliding_mid"


def make_mask(layout):
    valid, docs = layout.valid, layout.docs
    n = valid.size(1)
    c = layout.config
    blocks = layout.counts.size(1)

    def mask(b, h, qi, ki):
        q, raw = qi.clamp_max(n - 1), ki.clamp_max(n - 1)
        lo = q - c.window // 2
        hi = lo + c.window
        local = (raw >= lo) & (raw < hi) & valid[b, raw] & (docs[b, q] == docs[b, raw])
        block = ((ki - n) // c.slots).clamp(0, blocks - 1)
        start = block * c.block_size
        far = ((start + c.block_size <= lo) | (start >= hi)) & (layout.counts[b, block] > 0)
        far = far & (docs[b, q] == layout.block_docs[b, block])
        return torch.where(valid[b, q], torch.where(ki < n, local, far), ki == 0)

    return mask


def layer_layout(spec, valid, positions, docs, *, backend="flex"):
    layout = prepare_layout(valid, positions, docs, spec.config())
    kind = execution_kind(spec, layout.length)
    if backend == "flex":
        if kind == "sliding_mid":
            b, n = layout.valid.shape
            c = layout.config
            layout.masks[kind] = _create_mask(
                make_mask(layout),
                b,
                None,
                n,
                n + n // c.block_size * c.slots,
                device=valid.device,
                BLOCK_SIZE=c.tile_size,
            )
        else:
            prepare_mask(layout, kind)
    return layout


def memberships(pool, k, valid):
    b, h, n, d = k.shape
    c = pool.config
    keys = k.unflatten(2, (-1, c.block_size))
    active = valid.reshape(b, 1, -1, c.block_size)
    if c.compressor == "mean1":
        return active.unsqueeze(-2).to(k.dtype).expand(-1, h, -1, -1, -1)
    z = (keys * pool.direction.to(k.dtype)[None, :, None, None, :]).sum(-1) / math.sqrt(d)
    count = active.sum(-1, keepdim=True).clamp_min(1)
    z = z - (z * active).sum(-1, keepdim=True) / count
    return pool.soft_weights(z, (z.square() * active).sum(-1, keepdim=True) / count, active)


def sliding_mid(q, k, v, layout, pool, backend):
    """Merge local/full-block attention and the two partial far block fragments.

    Each boundary fragment restricts the original block memberships to its far
    tokens. It retains the original block's RoPE anchor, including for packed rows.
    """
    c = layout.config
    n = layout.valid.size(1)
    size, slots, d = c.block_size, c.slots, q.size(-1)
    pad = (0, 0, 0, n - layout.length)
    q, k, v = (F.pad(t, pad) for t in (q, k, v))
    dtype = torch.float64 if k.dtype == torch.float64 else torch.float32
    w = memberships(pool, k.to(dtype), layout.valid)
    # Prefix sums give all whole-block and boundary centroids in O(N*S*D).
    # Separate suffix scans avoid subtracting nearly equal sums for tiny masses.
    kv = torch.cat((k.to(dtype), v.to(dtype), torch.ones_like(v[..., :1], dtype=dtype)), -1)
    weighted = w[..., None] * kv.unflatten(2, (-1, size)).unsqueeze(3)
    prefix = weighted.cumsum(-2)
    suffix = weighted.flip((-2,)).cumsum(-2).flip((-2,))
    whole = prefix[..., -1, :]

    def unpack(moment):
        mass = moment[..., -1]
        vectors = moment[..., :-1] / torch.where(mass > 0, mass, 1.0)[..., None]
        key, value = vectors.split(d, -1)
        return key.to(k.dtype), value.to(v.dtype), mass

    kc, vc, mass = unpack(whole.flatten(2, 3))
    if c.rope:
        q, k = rotate(q, layout.positions), rotate(k, layout.positions)
        kc = rotate(kc, layout.centers.repeat_interleave(slots, dim=-1))
    pos = torch.arange(n, device=q.device)
    lo = pos - c.window // 2
    hi = lo + c.window

    def fragment(bank, index, used):
        index = index.clamp(0, n - 1)
        block = index // size
        # Index batch/head-independent positions; keep slot ordering.
        moment = bank.transpose(3, 4)[:, :, block, index % size]
        fk, fv, fm = unpack(moment)
        if c.rope:
            anchor = layout.centers[:, block].repeat_interleave(slots, -1)
            fk = rotate(fk.flatten(2, 3), anchor).unflatten(2, (n, slots))
        seen = used[None, :] & layout.valid & (layout.docs == layout.block_docs[:, block])
        score = (q.to(dtype).unsqueeze(-2) * fk.to(dtype)).sum(-1) / math.sqrt(d)
        score = score + torch.where(fm > 0, fm, 1.0).log()
        return score.masked_fill(~(seen[:, None, :, None] & (fm > 0)), -torch.inf), fv

    left, lv = fragment(prefix, lo - 1, (lo > 0) & (lo % size != 0))
    right, rv = fragment(suffix, hi, (hi < n) & (hi % size != 0))
    keys, values = torch.cat((k, kc), 2), torch.cat((v, vc), 2)
    zeros = torch.zeros_like(q[..., 0], dtype=dtype)
    fq, fk = factorized_qk(q, keys, mass, zeros, zeros)
    if backend == "flex":
        out, aux = flex_attention(
            fq,
            fk,
            values,
            block_mask=layout.masks["sliding_mid"],
            scale=d**-0.5,
            return_aux=AuxRequest(lse=True),
            kernel_options={"BACKEND": "TRITON"},
        )
        lse = aux.lse
    else:
        mask_fn = make_mask(layout)
        b = torch.arange(q.size(0), device=q.device)[:, None, None]
        j = torch.arange(keys.size(2), device=q.device)
        visible = mask_fn(b, 0, pos[None, :, None], j)
        score = (fq.to(dtype) @ fk.to(dtype).transpose(-1, -2)) * d**-0.5
        score = score.masked_fill(~visible[:, None], -torch.inf)
        lse = score.logsumexp(-1)
        out = score.softmax(-1) @ values.to(dtype)
    probs = torch.cat((lse[..., None], left, right), -1).softmax(-1)
    out = out.to(dtype) * probs[..., :1] + (torch.cat((lv, rv), -2).to(dtype) * probs[..., 1:, None]).sum(
        -2
    )
    return (out.to(q.dtype) * layout.valid[:, None, :, None])[:, :, : layout.length]


class MultiResolutionAttention(Attention):
    """Declare one immutable spec per layer and prepare matching layouts outside forward."""

    def __init__(self, width, heads, spec, backend="reference"):
        kind = {"min": "swa", "mid": "ada", "max": "full"}[spec.mode]
        super().__init__(width, heads, spec.config(), kind, backend)
        self.spec = spec

    def forward(self, x, layout):
        if layout.config != self.config or x.size(1) != layout.length or x.size(0) != layout.valid.size(0):
            raise ValueError("layout and static layer spec must match")
        kind = execution_kind(self.spec, layout.length)
        if kind == self.kind:
            return super().forward(x, layout)
        b, n, _ = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4).unbind(0)
        if kind == "sliding_mid":
            out = sliding_mid(q, k, v, layout, self.compressor, self.backend)
        else:
            from .flex import flex_core
            from .reference import reference_attention

            core = flex_core if self.backend == "flex" else reference_attention
            out = core(q, k, v, layout, "full")
        return self.output(out.transpose(1, 2).reshape(b, n, self.width)) * layout.valid[:, :n, None]
