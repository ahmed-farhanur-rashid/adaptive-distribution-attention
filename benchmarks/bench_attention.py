"""RTX microbenchmarks for projected attention layers and synthetic encoder stacks."""
import argparse
import gc
import hashlib
import json
import math
import platform
import statistics
import subprocess
import time
import uuid
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from ada_attention import ADAConfig, Attention, layer_schedule, prepare_layout
from ada_attention.flex import prepare_mask


class Block(nn.Module):
    def __init__(self, width, heads, hidden, config, kind):
        super().__init__()
        self.pre_attn = nn.LayerNorm(width)
        self.pre_ffn = nn.LayerNorm(width)
        self.up = nn.Linear(width, 2 * hidden)
        self.down = nn.Linear(hidden, width)
        self.attention = Attention(width, heads, config, kind, "flex")

    def forward(self, x, layout):
        x = x + self.attention(self.pre_attn(x), layout)
        gate, value = self.up(self.pre_ffn(x)).chunk(2, -1)
        return x + self.down(F.silu(gate) * value)


class Stack(nn.Module):
    def __init__(self, width, heads, hidden, config, schedule, seed):
        super().__init__()
        self.blocks = nn.ModuleList()
        self.classify = nn.Linear(width, 1)
        for i, kind in enumerate(schedule):
            torch.manual_seed(seed + i)
            self.blocks.append(Block(width, heads, hidden, config, kind))

    def forward(self, x, layout, targets):
        for block in self.blocks:
            x = block(x, layout)
        logits = self.classify(x).squeeze(-1).float()
        loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        valid = layout.valid[:, :x.shape[1]]
        return (loss * valid).sum() / valid.sum().clamp_min(1)


VARIANTS = ("full", "swa512", "swa192", "block_local", "mean1", "soft2", "calibrated", "hybrid", "hybrid_ada",
            "factorized", "factorized_calibrated", "threshold", "threshold_factorized", "threshold_factorized_fp32")


def spec(variant, depth, tile):
    c = ADAConfig(compressor="mean1" if variant == "mean1" else "soft2",
                  window=192 if variant == "swa192" else 512, tile_size=tile,
                  calibration=variant in ("calibrated", "hybrid_ada", "factorized_calibrated"),
                  factorized_scores=variant in ("factorized", "factorized_calibrated", "threshold_factorized", "threshold_factorized_fp32"),
                  adaptive_threshold=variant in ("threshold", "threshold_factorized", "threshold_factorized_fp32"),
                  factorized_fp32=variant == "threshold_factorized_fp32")
    kind = {"swa512": "swa", "swa192": "swa", "mean1": "ada", "soft2": "ada", "calibrated": "ada"}.get(variant, variant)
    if c.factorized_scores or c.adaptive_threshold:
        kind = "ada"
    return c, layer_schedule(kind, depth)


def timed_sync(fn):
    torch.cuda.synchronize()
    start = time.perf_counter()
    value = fn()
    torch.cuda.synchronize()
    return value, time.perf_counter() - start


def measure(fn, args, valid_count):
    _, warmup = timed_sync(lambda: [fn() for _ in range(args.warmup)])
    rounds = []
    for _ in range(args.repeats):
        events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                  for _ in range(args.iters)]
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        for a, b in events:
            a.record()
            fn()
            b.record()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        ms = sorted(a.elapsed_time(b) for a, b in events)
        rounds.append(dict(median_ms=statistics.median(ms), p90_ms=ms[math.ceil(.9 * len(ms)) - 1],
                           wall_seconds=elapsed, valid_tokens_s=valid_count * args.iters / elapsed,
                           valid_tokens=valid_count * args.iters, iterations=args.iters,
                           peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved()))
    return dict(warmup_seconds=warmup, rounds=rounds)


def run(args, row):
    b, n = row["batch"], row["sequence_length"]
    torch.manual_seed(args.seed)
    depth = args.depth if args.scope == "stack" else 1
    c, schedule = spec(row["variant"], depth, args.tile)
    w = args.heads * 64
    # Generate identical data before constructing any variant-specific parameters.
    x = torch.randn(b, n, w, device="cuda")
    targets = torch.randint(2, (b, n), device="cuda").float()
    positions = torch.arange(n, device="cuda").expand(b, -1)
    valid = positions < max(1, round(n * (1 - args.padding)))
    ids = torch.zeros_like(positions)
    tokens = int(valid.sum())
    def prepare():
        layout = prepare_layout(valid, positions, ids, c)
        for kind in set(schedule):
            prepare_mask(layout, kind)
        return layout
    layout, cold_mask = timed_sync(prepare)
    _, warm_mask = timed_sync(prepare)
    torch.manual_seed(args.seed)
    if args.scope == "stack":
        model = Stack(w, args.heads, args.ffn, c, schedule, args.seed)
    else:
        model = Attention(w, args.heads, c, schedule[0], "flex")
    model.cuda()
    compiled = torch.compile(model, dynamic=False, fullgraph=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, fused=True)
    row.update(config=asdict(c), slots=c.slots if "ada" in schedule else 0, schedule=schedule,
               params=sum(p.numel() for p in model.parameters()), valid_per_batch=tokens,
               padding_ratio=1 - tokens / (b * n), cold_layout_seconds=cold_mask,
               rebuild_layout_seconds=warm_mask, metrics={}, compile_seconds={},
               backends=["Flash SDPA" if k == "full" and layout.unrestricted else "Triton FlexAttention" for k in schedule],
               fallback=False)
    def operation(mode):
        def call():
            current = prepare() if mode == "step_rebuild" else layout
            with torch.set_grad_enabled(mode != "forward"), torch.autocast("cuda", dtype=torch.bfloat16):
                if args.scope == "stack":
                    loss = compiled(x, current, targets)
                else:
                    y = compiled(x, current)
                    if mode != "forward":
                        loss = (y.float() * targets[..., None]).sum() / (tokens * w)
            if mode != "forward":
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if mode in ("step", "step_rebuild"):
                    optimizer.step()
        return call
    from torch._dynamo.utils import get_compilation_metrics
    for mode in args.modes:
        fn = operation(mode)
        before = {id(m) for m in get_compilation_metrics()}
        _, cold = timed_sync(fn)
        metrics = [m for m in get_compilation_metrics() if id(m) not in before]
        row["compile_seconds"][mode] = sum(m.entire_frame_compile_time_s or 0 for m in metrics)
        row["metrics"][mode] = dict(first_call_seconds=cold, **measure(fn, args, tokens))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scope", choices=("attention", "stack"), default="attention")
    p.add_argument("--variants", nargs="+", choices=VARIANTS, default=["full", "swa512", "block_local", "mean1", "soft2", "calibrated"])
    p.add_argument("--lengths", nargs="+", type=int, default=[1024])
    p.add_argument("--batches", nargs="+", type=int, default=[1])
    p.add_argument("--heads", choices=(6, 12), type=int, default=6)
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--ffn", type=int, default=1024)
    p.add_argument("--tile", type=int, choices=(64, 128), default=128)
    p.add_argument("--padding", type=float, default=0)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--modes", nargs="+", choices=("forward", "backward", "step", "step_rebuild"),
                   default=["forward", "backward", "step"])
    p.add_argument("--output", type=Path, required=True, help="append one JSON object per variant/shape")
    p.add_argument("--resume", action="store_true", help="skip successful matching cases already in the output file")
    args = p.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        p.error("a CUDA GPU supporting BF16 is required")
    if args.scope == "attention" and any(v in ("hybrid", "hybrid_ada") for v in args.variants):
        p.error("mixed schedules require --scope stack")
    if min(args.depth, args.ffn, args.warmup, args.iters, args.repeats, *args.batches, *args.lengths) <= 0 or not 0 <= args.padding < 1:
        p.error("invalid benchmark dimensions or timing settings")
    git = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    root = Path(__file__).resolve().parents[1]
    sources = sorted((root / "src").rglob("*.py")) + [Path(__file__)]
    digest = hashlib.sha256(b"".join(f.read_bytes() for f in sources)).hexdigest()
    env = dict(torch=torch.__version__, cuda=torch.version.cuda, triton=version("triton"), python=platform.python_version(),
               gpu=torch.cuda.get_device_name(), capability=torch.cuda.get_device_capability())
    manifest = dict(git_commit=git, source_sha256=digest, environment=env, precision="BF16 autocast / FP32 parameters",
                    architecture=args.scope, objective="synthetic token BCE" if args.scope == "stack" else "linear readout for backward",
                    generator=None, tokenizer_hash=None, checkpoint=None, data="seeded synthetic tensors",
                    arguments={**vars(args), "output": str(args.output)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Match the numerical setup and timing protocol, including the source digest.
    # A rerun after an error or an OOM is permitted and retains its original record.
    def case_key(row):
        opts = row["arguments"]
        return (row["source_sha256"], row["variant"], row["sequence_length"], row["batch"],
                row["environment"]["gpu"],
                row["environment"]["torch"], opts["scope"], opts["heads"], opts["depth"], opts["ffn"],
                opts["tile"], opts["padding"], opts["seed"], opts["warmup"], opts["iters"], opts["repeats"],
                tuple(opts["modes"]))
    done = set()
    if args.resume and args.output.exists():
        with args.output.open() as f:
            for line in f:
                prior = json.loads(line)
                if prior["status"] == "ok":
                    done.add(case_key(prior))
    for n in args.lengths:
        for b in args.batches:
            for variant in args.variants:
                if case_key(dict(**manifest, variant=variant, sequence_length=n, batch=b)) in done:
                    continue
                torch.compiler.reset()
                gc.collect()
                torch.cuda.empty_cache()
                row = dict(**manifest, run_id=uuid.uuid4().hex, variant=variant, sequence_length=n, batch=b)
                print(f"{args.scope} {variant} B={b} N={n}", flush=True)
                start = time.perf_counter()
                error = None
                try:
                    run(args, row)
                    row["status"] = "ok"
                except torch.OutOfMemoryError as exc:
                    row.update(status="oom", error=str(exc).splitlines()[0])
                except Exception as exc:
                    row.update(status="error", error=str(exc).splitlines()[0])
                    error = exc
                row["wall_seconds"] = time.perf_counter() - start
                with args.output.open("a") as f:
                    print(json.dumps(row), file=f)
                if error:
                    raise error


if __name__ == "__main__":
    main()
