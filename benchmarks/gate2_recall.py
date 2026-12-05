"""Bounded supervised associative recall; run full MHA first, then matched cases."""
import argparse
import json
import platform
import subprocess
import time
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ada_attention import ADAConfig, Compressor, layer_schedule, prepare_layout
from ada_attention.flex import prepare_mask
from bench_attention import Block

VARIANTS = ("full", "swa", "hybrid", "mean1", "half2", "soft2")
SEEDS = (17, 23, 37)
N, WIDTH, HEADS, DEPTH, BATCH, STEPS = 128, 64, 2, 3, 32, 1200
RUN_LIMIT = 150.
GROUPS = np.random.default_rng(1201).permutation(48).reshape(4, 12)
COLORS = np.random.default_rng(1202).permutation(32).reshape(4, 8)
STRATA = tuple(product((1, -1), ((40, 63), (64, 95)), (3, 7)))


def sample(rng, split):
    """Every candidate is exchangeable within a direction/distance stratum.

    Groups implement pair-disjoint train, validation and test sets. Every key
    and every value occurs in each split. All candidates share the group.
    """
    strata = rng.permutation(np.tile(np.arange(8), BATCH // 8))
    side = np.where(strata < 4, 1, -1)
    low = np.where(strata % 4 < 2, 40, 64)
    span = np.where(low == 40, 24, 32)
    distractors = np.where(strata % 2 == 0, 3, 7)
    q = rng.integers(0, N - (low + span - 1))
    q = np.where(side == 1, q, N - 1 - q)
    # Randomly order distinct offsets in one shared band, including the target.
    offsets = np.arange(32)[None, :]
    scores = np.where(offsets < span[:, None], rng.random((BATCH, 32)), 2.)
    distances = low[:, None] + scores.argsort(axis=1)[:, :8]
    places = q[:, None] + side[:, None] * distances
    group = rng.integers(4, size=BATCH)
    keys = GROUPS[group[:, None], rng.random((BATCH, 12)).argsort(axis=1)[:, :8]]
    if split == "train":
        palette = np.concatenate((COLORS[group], COLORS[(group+1) % 4]), axis=1)
    else:
        palette = COLORS[(group + {"validation": 2, "test": 3}[split]) % 4]
    vals = np.take_along_axis(palette, rng.random(palette.shape).argsort(axis=1)[:, :8], 1)
    row, col = np.where(np.arange(8)[None, :] <= distractors[:, None])
    tokens = np.zeros((BATCH, N, 2), dtype=np.uint8)
    tokens[row, places[row, col], 0] = keys[row, col] + 1
    tokens[row, places[row, col], 1] = vals[row, col] + 1
    tokens[np.arange(BATCH), q, 0] = keys[:, 0] + 1
    return tokens, q, vals[:, 0], strata, places[:, :2], distances[:, 0]


class Recall(nn.Module):
    def __init__(self, seed, variant):
        super().__init__()
        torch.manual_seed(seed)
        self.key = nn.Embedding(49, WIDTH, padding_idx=0)
        self.value = nn.Embedding(33, WIDTH, padding_idx=0)
        self.final = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 32))
        base = ADAConfig(block_size=8, radius=1, window=16, rope=False, calibration=False)
        self.config = replace(base, compressor=variant if variant in ("mean1", "half2") else "soft2",
                              factorized_scores=variant == "soft2")
        self.schedule = layer_schedule("ada" if variant in ("mean1", "half2", "soft2") else variant, DEPTH)
        self.blocks = nn.ModuleList()
        for kind in self.schedule:
            # Create identical initial backbones and split banks in every arm.
            block = Block(WIDTH, HEADS, 128, base, "ada")
            attn = block.attention
            attn.kind, attn.config = kind, self.config
            if variant == "soft2":
                attn.compressor.config = self.config
            else:
                block.unused_split = attn.compressor.requires_grad_(False)
                attn.compressor = Compressor(HEADS, WIDTH // HEADS, self.config) if kind == "ada" else None
            self.blocks.append(block)

    def forward(self, tokens, query, layout):
        x = self.key(tokens[..., 0].long()) + self.value(tokens[..., 1].long())
        for block in self.blocks:
            x = block(x, layout)
        return self.final(x[torch.arange(x.size(0), device=x.device), query])


@torch.no_grad()
def evaluate(run, layout, split):
    rng = np.random.default_rng({"validation": 98142, "test": 98143}[split])
    counts = np.zeros((8, 3), dtype=np.int64)
    predicted, labels = [], []
    for _ in range(32):
        tokens, q, y, strata, places, _ = sample(rng, split)
        # Counterfactual changes the correct answer without changing any position or key.
        swapped = tokens.copy()
        idx = np.arange(BATCH)
        swapped[idx, places[:, 0], 1], swapped[idx, places[:, 1], 1] = (
            tokens[idx, places[:, 1], 1], tokens[idx, places[:, 0], 1])
        def predict(t):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return run(torch.as_tensor(t, device="cuda"), torch.as_tensor(q, device="cuda"), layout).argmax(-1).cpu().numpy()
        p, s = predict(tokens), predict(swapped)
        for col, value in enumerate((np.ones(BATCH), p == y, s == swapped[idx, places[:, 0], 1] - 1)):
            np.add.at(counts[:, col], strata, value.astype(np.int64))
        predicted.extend(p.tolist())
        labels.extend(y.tolist())
    return dict(accuracy=counts[:, 1].sum().item()/counts[:, 0].sum().item(),
                strata=[dict(direction="right" if side == 1 else "left", distance=list(band), distractors=d,
                             n=int(n), correct=int(c), swapped_correct=int(sw))
                        for ((side, band, d), (n, c, sw)) in zip(STRATA, counts)],
                predictions=predicted, labels=labels)


def train(seed, variant, steps=STEPS):
    torch.compiler.reset()
    torch.cuda.empty_cache()
    start = time.perf_counter()
    model = Recall(seed, variant).cuda()
    pos = torch.arange(N, device="cuda").expand(BATCH, -1)
    meta = prepare_layout(torch.ones_like(pos, dtype=torch.bool), pos, pos*0, model.config)
    for kind in set(model.schedule):
        prepare_mask(meta, kind)
    run = torch.compile(model, fullgraph=True, dynamic=False)
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=.001, weight_decay=.01, fused=True)
    rng = np.random.default_rng(3000 + seed)
    trace = []
    torch.cuda.reset_peak_memory_stats()
    for step in range(steps):
        tokens, q, y, *_ = sample(rng, "train")
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = run(torch.as_tensor(tokens, device="cuda"), torch.as_tensor(q, device="cuda"), meta)
            loss = F.cross_entropy(logits, torch.as_tensor(y, device="cuda"))
        loss.backward()
        opt.step()
        if step == 0:
            torch.cuda.synchronize()
            steady = time.perf_counter()
        if (step+1) % 25 == 0:
            val = loss.item()
            if not np.isfinite(val) or time.perf_counter()-steady > RUN_LIMIT:
                raise RuntimeError("nonfinite loss or per-run time cap reached")
            trace.append([step+1, val])
    torch.cuda.synchronize()
    end = time.perf_counter()
    allocated, reserved = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
    validation = evaluate(run, meta, "validation")
    passed = validation["accuracy"] >= .75 and all(s["correct"]/s["n"] >= .60 for s in validation["strata"])
    test = evaluate(run, meta, "test") if variant != "full" or seed != SEEDS[0] or passed else None
    return dict(seed=seed, variant=variant, steps=steps, batch=BATCH, context=N, width=WIDTH, heads=HEADS, depth=DEPTH,
                schedule=model.schedule, optimizer="fused AdamW, lr=.001, wd=.01", train_examples=BATCH*steps,
                total_parameters=sum(p.numel() for p in model.parameters()),
                active_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                init_compile_first_step_s=steady-start, steady_train_s=end-steady, train_wall_s=end-start,
                eval_wall_s=time.perf_counter()-end, peak_allocated=allocated, peak_reserved=reserved,
                validation=validation, test=test, validation_gate=passed, losses=trace,
                torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                python=platform.python_version(), commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip())


def main(output, steps=STEPS, screen_only=False):
    output.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        for variant in VARIANTS:
            path = output/f"recall_{seed}_{variant}.json"
            if path.exists():
                row = json.loads(path.read_text())
            else:
                print(f"seed {seed} {variant}", flush=True)
                row = train(seed, variant, steps)
                temporary = path.with_suffix(".tmp")
                temporary.write_text(json.dumps(row)+"\n")
                temporary.replace(path)
            if (row["seed"], row["variant"], row["steps"], row["batch"], row["context"]) != (seed, variant, steps, BATCH, N):
                raise ValueError("output directory contains another protocol")
            if seed == SEEDS[0] and variant=="full" and not row["validation_gate"]:
                raise SystemExit("Full-MHA screening gate failed; see the validation strata")
            if screen_only:
                return


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, choices=(600, 1200), default=STEPS)
    p.add_argument("--screen-only", action="store_true")
    args=p.parse_args()
    main(args.output, args.steps, args.screen_only)
