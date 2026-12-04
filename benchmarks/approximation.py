"""Seeded CPU diagnostic on shared, synthetic, projected inputs. No fitting."""
import argparse
import json
import math
import subprocess
from dataclasses import replace
from pathlib import Path

import torch
from torch.nn.functional import cosine_similarity, one_hot

from ada_attention import ADAConfig, Compressor, prepare_layout, reference_attention


CASES = ("homogeneous", "two_populations", "many_populations", "varying_directions",
         "rare_outlier", "conflicting_values", "random_positions")


def sample(case, seed, size=32):
    gen = torch.Generator().manual_seed(seed)
    h, blocks, d = 2, 6, 16
    n = blocks * size
    def random(*shape):
        return torch.randn(*shape, generator=gen)
    q, k, v = random(3, 1, h, n, d)
    pos = torch.arange(n)[None]
    direction = random(h, d)
    unit = torch.nn.functional.normalize(direction, dim=-1)[None, :, None]
    if case == "homogeneous":
        k = k[:, :, ::size].repeat_interleave(size, 2)
    elif case in ("two_populations", "many_populations", "conflicting_values"):
        count = 5 if case == "many_populations" else 2
        labels = torch.randint(count, (n,), generator=gen)
        k = random(1, h, count, d)[:, :, labels]
        v = random(1, h, count, d)[:, :, labels]
        if case == "conflicting_values":
            v[..., 1::2, :] *= -1
    elif case == "rare_outlier":
        q = unit.expand_as(q) * math.sqrt(d)
        k.zero_()
        v.zero_()
        k[:, :, ::size] = unit * 6
        v[:, :, ::size] = random(1, h, blocks, d)
    elif case == "random_positions":
        pos = torch.randperm(n, generator=gen)[None]
    return q, k, v, pos, direction


def statistics(values):
    t = torch.tensor(values, dtype=torch.float64)
    return dict(mean=t.mean().item(), median=t.quantile(.5).item(), p90=t.quantile(.9).item(),
                p99=t.quantile(.99).item(), min=t.min().item(), max=t.max().item())


def diagnose(case, seed, acc):
    c = ADAConfig(block_size=32, radius=1, rope=case == "random_positions", calibration=False)
    q, k, v, pos, direction = sample(case, seed, c.block_size)
    valid = torch.ones_like(pos, dtype=torch.bool)
    valid[:, -5:] = False
    ids = torch.zeros_like(pos)
    n, d = q.shape[-2:]
    block = torch.arange(n) // c.block_size
    blocks = int(block[-1]) + 1
    # Independently measure probability per region by attending to block-indicator values.
    indicator = one_hot(block, d).float().expand_as(v)
    far = ((block[:, None] - torch.arange(blocks)).abs() > c.radius)
    layout = prepare_layout(valid, pos, ids, c)
    def outputs(kind, pool=None, alpha=None):
        y, block_weight = (reference_attention(q, k, values, layout, kind, pool, alpha)
                           for values in (v, indicator))
        pfar = (block_weight[..., :blocks] * far).sum(-1)
        return y[:, :, valid[0]], pfar[:, :, valid[0]]
    exact, exact_far = outputs("full")
    for variant in ("block_local", "mean1", "soft2", "quadrature2", "quadrature2_clip4", "soft2_initialized"):
        pooled = variant != "block_local"
        name = "soft2" if variant == "soft2_initialized" else variant.split("_clip")[0]
        conf = replace(c, compressor=name if pooled else "mean1", calibration=variant == "soft2_initialized",
                       gamma_clip=4. if "clip" in variant else None)
        layout = prepare_layout(valid, pos, ids, conf)
        pool = Compressor(q.size(1), d, conf) if pooled else None
        if pooled and name != "mean1":
            pool.direction.data.copy_(direction)
        alpha = torch.full_like(q[..., 0], torch.sigmoid(torch.tensor(-4.)).item()) if conf.calibration else None
        out, pfar = outputs("ada" if pooled else "block_local", pool, alpha)
        def record(metric, values):
            acc.setdefault(variant, {}).setdefault(metric, []).extend(values.detach().flatten().tolist())
        record("relative_l2_by_seed_head", (out - exact).flatten(2).norm(dim=-1) / exact.flatten(2).norm(dim=-1).clamp_min(1e-8))
        record("cosine_by_seed_head", cosine_similarity(out.flatten(2), exact.flatten(2), dim=-1))
        record("abs_far_probability_error_by_query", (pfar - exact_far).abs())
        record("far_probability", pfar)
        if pooled and conf.slots == 2:
            kc, _, masses = pool(k, v, valid)
            record("slot_mass_fraction", masses / masses.sum(-1, keepdim=True))
            record("centroid_separation_l2", (kc[..., 0, :] - kc[..., 1, :]).norm(dim=-1))
            record("centroid_norm", kc.norm(dim=-1))
            if name == "quadrature2":
                z = (k * direction[None, :, None, :]).sum(-1).reshape(1, q.size(1), -1, conf.block_size) / math.sqrt(d)
                mask = valid.reshape(1, 1, -1, conf.block_size)
                count = mask.sum(-1, keepdim=True)
                z = z - (z * mask).sum(-1, keepdim=True) / count
                var = (z.square() * mask).sum(-1, keepdim=True) / count
                z = torch.where(var > conf.variance_eps, z * var.clamp_min(conf.variance_eps).rsqrt(), 0.)
                skew = (z.pow(3) * mask).sum(-1, keepdim=True) / count
                record("fraction_exceeding_gamma_4", (skew.abs() > 4).float())
    return exact_far.mean().item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    seeds = [17, 23, 37, 41, 53]
    results = {}
    with torch.no_grad():
        for case in CASES:
            acc = {}
            full_far = [diagnose(case, seed, acc) for seed in seeds]
            results[case] = {v: {m: statistics(vals) for m, vals in metrics.items()} for v, metrics in acc.items()}
            results[case]["full_mean_far_probability"] = sum(full_far) / len(full_far)
    report = dict(seeds=seeds, torch=torch.__version__, device="cpu", dtype="float32",
                  git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  shape=[1, 2, 192, 16], block_size=32, radius=1, valid_tokens_per_row=187,
                  initialized_alpha=torch.sigmoid(torch.tensor(-4.)).item(), far_bias=0.,
                  results=results)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
