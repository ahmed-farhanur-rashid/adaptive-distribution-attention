"""Static hybrid stack construction, score counts and matched RTX timings."""

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import statistics
import time

import torch
from torch import nn
from torch.nn import functional as F

from ada_attention import LayerSpec, MultiResolutionAttention, layer_layout
from bench_attention import Stack
from gate2_recall import Recall


def specs(arm, compact=False):
    local = {"A": "min", "B": "mid", "C": "mid", "D": "min", "E": "max"}[arm]
    w = 512 if arm in "ABE" else 256
    scale = 8 if compact else 1
    return tuple(LayerSpec(mode, w // scale, 64 // scale, 2, not compact) for mode in ("max", local, local))


class Hybrid(nn.Module):
    def __init__(self, layers, seed, recall):
        super().__init__()
        self.specs = layers
        width, heads = (64, 2) if recall else (384, 6)
        if recall:
            base = Recall(seed, "soft2")
            self.key, self.value, self.final = base.key, base.value, base.final
        else:
            torch.manual_seed(seed)
            base = Stack(width, heads, 1024, layers[0].config(), ["ada"] * len(layers), seed)
            self.final = base.classify
        self.blocks = base.blocks
        for block, spec in zip(self.blocks, layers, strict=True):
            old = block.attention
            attn = MultiResolutionAttention(width, heads, spec, "flex")
            attn.qkv, attn.output = old.qkv, old.output
            if attn.compressor is not None:
                attn.compressor.load_state_dict(old.compressor.state_dict())
            block.attention = attn
        self.recall = recall

    def forward(self, inputs, readout, layouts):
        x = inputs
        if self.recall:
            x = self.key(x[..., 0].long()) + self.value(x[..., 1].long())
        for block, layout in zip(self.blocks, layouts):
            x = block(x, layout)
        if self.recall:
            return self.final(x[torch.arange(x.size(0), device=x.device), readout])
        return F.binary_cross_entropy_with_logits(self.final(x).squeeze(-1).float(), readout)


def layouts_for(layers, b, n):
    p = torch.arange(n, device="cuda").expand(b, -1)
    layouts = {spec: layer_layout(spec, p >= 0, p, p * 0) for spec in dict.fromkeys(layers)}
    return tuple(layouts[s] for s in layers)


def score_count(spec, n):
    total = 0
    for i in range(n):
        lo = max(0, i - spec.window // 2)
        hi = min(n, i + spec.window - spec.window // 2)
        if spec.mode == "max":
            total += n
        else:
            total += hi - lo
            if spec.mode == "mid":
                left = math.ceil(lo / spec.block_size)
                right = math.ceil(n / spec.block_size) - hi // spec.block_size if hi < n else 0
                total += spec.representatives * (left + right)
    return total


def bench(arm, n, path):
    if path.exists():
        raise FileExistsError(path)
    layers = specs(arm)
    model = Hybrid(layers, 17, False).cuda()
    torch.manual_seed(171)
    x = torch.randn(1, n, 384, device="cuda")
    targets = torch.randint(2, (1, n), device="cuda").float()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5, fused=True)
    torch.cuda.synchronize()
    t = time.perf_counter()
    layouts = layouts_for(layers, 1, n)
    torch.cuda.synchronize()
    setup = time.perf_counter() - t
    compiled = torch.compile(model, fullgraph=True, dynamic=False)

    def forward():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return compiled(x, targets, layouts)

    def step():
        opt.zero_grad(set_to_none=True)
        loss = forward()
        loss.backward()
        opt.step()
        return loss

    t = time.perf_counter()
    loss = step()
    torch.cuda.synchronize()
    first = time.perf_counter() - t
    assert torch.isfinite(loss)
    from torch._dynamo.utils import get_compilation_metrics

    compile_s = sum(m.entire_frame_compile_time_s or 0 for m in get_compilation_metrics())
    for _ in range(3):
        step()
    rounds = []
    for _ in range(3):
        events = []
        torch.cuda.synchronize()
        for _ in range(10):
            a, b, c = (torch.cuda.Event(enable_timing=True) for _ in range(3))
            opt.zero_grad(set_to_none=True)
            a.record()
            loss = forward()
            b.record()
            loss.backward()
            c.record()
            events.append((a, b, c))
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        for _ in range(10):
            loss = step()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t
        assert torch.isfinite(loss)
        rounds.append(
            dict(
                forward_ms=statistics.median(a.elapsed_time(b) for a, b, c in events),
                backward_ms=statistics.median(b.elapsed_time(c) for a, b, c in events),
                step_ms=100 * elapsed,
                tokens_s=n * 10 / elapsed,
                peak_allocated=torch.cuda.max_memory_allocated(),
            )
        )
    path.write_text(
        json.dumps(
            dict(
                arm=arm,
                n=n,
                batch=1,
                specs=[asdict(s) for s in layers],
                params=sum(p.numel() for p in model.parameters()),
                scores_per_head=[score_count(s, n) for s in layers],
                mask_setup_s=setup,
                first_step_s=first,
                dynamo_frame_compile_s_including_mask=compile_s,
                rounds=rounds,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=list("ABCDE"))
    p.add_argument("length", type=int, choices=(1024, 2048))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    bench(args.arm, args.length, args.output)
