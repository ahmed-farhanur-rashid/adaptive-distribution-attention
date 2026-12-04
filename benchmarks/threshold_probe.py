"""Held-out projected-input diagnostic. Fit only low-dimensional compressor parameters on CPU."""
import argparse
import json
import math
import subprocess
from pathlib import Path

import torch

from ada_attention import ADAConfig, Compressor, prepare_layout, reference_attention
from approximation import CASES, sample, statistics


H, D, SIZE, N = 2, 16, 32, 192
TRAIN = [2, 3, 5, 7, 11, 13]
EVAL = [17, 23, 37, 41, 53]
DIRECTION = torch.randn(H, D, generator=torch.Generator().manual_seed(101))
UNIT = torch.nn.functional.normalize(DIRECTION, dim=-1)[None, :, None, :]


def fixture(seed, count, sign=1):
    """Random locations and independent block values; the rare key is aligned with u."""
    rng = torch.Generator().manual_seed(seed)
    shape = (1, H, N // SIZE, SIZE)
    order = torch.rand(shape, generator=rng).argsort(dim=-1)
    minority = (order < count).reshape(1, H, N, 1)
    values = torch.randn(1, H, N // SIZE, D, generator=rng).repeat_interleave(SIZE, dim=2)
    q = (sign * math.sqrt(D) * UNIT).expand(1, H, N, D)
    k = sign * 6 * UNIT * minority
    v = values * minority
    return q, k, v, minority.float()


def layout(c, pos=None, partial=False):
    if pos is None:
        pos = torch.arange(N)[None]
    valid = torch.arange(N)[None] < (N - 5 if partial else N)
    return prepare_layout(valid, pos, torch.zeros_like(pos), c)


def pool_for(name):
    mode = name if name in ("mean1", "quadrature2") else "soft2"
    config = ADAConfig(block_size=SIZE, radius=1, rope=False, calibration=False,
                       compressor=mode, adaptive_threshold=name.startswith("threshold"))
    p = Compressor(H, D, config)
    if mode != "mean1":
        p.direction.data.copy_(DIRECTION)
    p.requires_grad_(False)
    return p


def fit(name, balanced):
    p = pool_for(name)
    parameter = p.raw_tau if name == "tau_fit" else p.raw_threshold
    parameter.requires_grad_(True)
    opt = torch.optim.Adam([parameter], lr=.06)
    batch = []
    meta = layout(p.config)
    for i, seed in enumerate(TRAIN):
        for sign in ([1, -1] if balanced else [1]):
            q, k, v, _ = fixture(seed, [1, 2, 4][i % 3], sign)
            target = reference_attention(q, k, v, meta, "full")
            batch.append((q, k, v, target))
    for step in range(120):
        # Pair mirrored samples in each balanced update.
        i = step % len(TRAIN)
        samples = batch[2*i:2*i+2] if balanced else [batch[i]]
        loss = 0.
        for q, k, v, target in samples:
            y = reference_attention(q, k, v, meta, compressor=p)
            loss = loss + (y - target).square().sum() / target.square().sum()
        opt.zero_grad()
        (loss / len(samples)).backward()
        opt.step()
    return p.requires_grad_(False)


def eval_case(p, q, k, v, pos=None, minority=None):
    # All variants see the same metadata, directions and exact comparison output.
    from dataclasses import replace
    c = replace(p.config, rope=pos is not None)
    meta = layout(c, pos=pos, partial=minority is None)
    target = reference_attention(q, k, v, meta, "full")
    y = reference_attention(q, k, v, meta, compressor=p)
    metrics = {"relative_l2": ((y - target).flatten(2).norm(dim=-1) /
                               target.flatten(2).norm(dim=-1).clamp_min(1e-8)).flatten().tolist()}
    if minority is not None:
        # For convex pooling the value centroid of a binary indicator is its slot purity.
        # Quadrature can extrapolate so report this metric only for the convex compressors.
        if c.compressor != "quadrature2":
            _, vc, mass = p(k, minority.expand_as(v), meta.valid)
            purity, slot = vc[..., 0].max(-1, keepdim=True)
            captured = purity * mass.gather(-1, slot)
            per_block_count = minority.reshape(1, H, -1, SIZE).sum(-1, keepdim=True)
            metrics.update(slot_purity=purity.flatten().tolist(),
                           minority_captured_fraction=(captured / per_block_count).flatten().tolist())
    return metrics


def main(path):
    torch.set_num_threads(1)
    pools = {name: pool_for(name) for name in ("mean1", "soft2", "quadrature2")}
    pools.update(tau_fit=fit("tau_fit", False), threshold_fit=fit("threshold_fit", False),
                 threshold_balanced=fit("threshold_balanced", True))
    report = dict(train_seeds=TRAIN, eval_seeds=EVAL, steps=120, lr=.06, seed_direction=101,
                  train_counts=[1, 2, 4], dtype="float32", context=N, block_size=SIZE, radius=1,
                  torch=torch.__version__, git_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                  parameters={}, cases={})
    for name, p in pools.items():
        report["parameters"][name] = {
            "threshold": (4*p.raw_threshold.tanh()).tolist() if p.config.adaptive_threshold else [0.] * H,
            "tau": (.5 + 3.5*p.raw_tau.sigmoid()).tolist() if hasattr(p, "raw_tau") else None}
    for seed in EVAL:
        fixtures = {}
        for sign in (1, -1):
            for count in (1, 2, 3, 4):
                q, k, v, rare = fixture(seed, count, sign)
                fixtures[f"sign{sign:+d}_count{count}"] = (q, k, v, None, rare, DIRECTION)
        for case in CASES:
            q, k, v, pos, direction = sample(case, seed, SIZE)
            fixtures[case] = (q, k, v, pos if case == "random_positions" else None, None, direction)
        for case, (q, k, v, pos, rare, direction) in fixtures.items():
            results = report["cases"].setdefault(case, {})
            for name, p in pools.items():
                if hasattr(p, "direction"):
                    p.direction.copy_(direction)
                row = results.setdefault(name, {})
                for key, vals in eval_case(p, q, k, v, pos, rare).items():
                    row.setdefault(key, []).extend(vals)
    for results in report["cases"].values():
        for row in results.values():
            for key in row:
                row[key] = statistics(row[key])
    path.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args().output)
