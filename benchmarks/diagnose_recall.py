"""Seed-17 terminal checkpoint diagnostics for the Gate 2 associative recall task."""
import argparse
import gzip
import hashlib
import json
import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ada_attention import Attention, prepare_layout
from ada_attention.flex import prepare_mask
from ada_attention.reference import regional_terms
from gate2_recall import BATCH, HEADS, N, RUN_LIMIT, STEPS, WIDTH, Recall, sample

ARMS = ("full", "mean1", "soft2", "soft2_calibrated")
ROOT = Path(__file__).resolve().parents[1]
GATE2 = ROOT / "results/gate2"
FRESH_SEED = 62017


def build(arm):
    if arm != "soft2_calibrated":
        return Recall(17, arm)
    # Start from the same initialized backbone, including the learned split.
    model = Recall(17, "soft2")
    model.config = replace(model.config, calibration=True)
    for block in model.blocks:
        attn = Attention(WIDTH, HEADS, model.config, "ada", "flex")
        missing, extra = attn.load_state_dict(block.attention.state_dict(), strict=False)
        assert set(missing) == {"calibrate.weight", "calibrate.bias"} and not extra
        block.attention = attn
    return model


def make_layout(model):
    pos = torch.arange(N, device="cuda").expand(BATCH, -1)
    layout = prepare_layout(pos >= 0, pos, pos * 0, model.config)
    for kind in set(model.schedule):
        prepare_mask(layout, kind)
    return layout


def fit(arm, output, checkpoints):
    checkpoint = checkpoints / f"{arm}.pt"
    metrics = output / f"fit_{arm}.json"
    if checkpoint.exists() or metrics.exists():
        raise FileExistsError(f"Refusing to overwrite {arm} fit")
    torch.compiler.reset()
    start = time.perf_counter()
    model = build(arm).cuda()
    layout = make_layout(model)
    run = torch.compile(model, fullgraph=True, dynamic=False)
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                            lr=.001, weight_decay=.01, fused=True)
    rng = np.random.default_rng(3017)
    trace = []
    torch.cuda.reset_peak_memory_stats()
    for step in range(1, STEPS + 1):
        tokens, query, labels, *_ = sample(rng, "train")
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = run(torch.as_tensor(tokens, device="cuda"), torch.as_tensor(query, device="cuda"), layout)
            loss = F.cross_entropy(logits, torch.as_tensor(labels, device="cuda"))
        loss.backward()
        opt.step()
        if step == 1:
            torch.cuda.synchronize()
            steady = time.perf_counter()
        if step % 25 == 0:
            value = loss.item()
            if not np.isfinite(value) or time.perf_counter() - steady > RUN_LIMIT:
                raise RuntimeError("Training loss or per-arm budget gate failed")
            trace.append([step, value])
    torch.cuda.synchronize()
    end = time.perf_counter()
    torch.save(model.state_dict(), checkpoint)
    metrics.write_text(json.dumps(dict(arm=arm, seed=17, training_rng=3017, steps=STEPS, batch=BATCH,
        init_and_first_step_s=steady-start, steady_s=end-steady, peak_allocated=torch.cuda.max_memory_allocated(),
        trainable=sum(p.numel() for p in model.parameters() if p.requires_grad), losses=trace,
        gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest()), indent=2) + "\n")


def inputs(split):
    if split == "fresh_train":
        rng = np.random.default_rng(FRESH_SEED)
        for _ in range(32):
            tokens, query, labels, _, places, _ = sample(rng, "train")
            yield tokens, query, labels, places
    else:
        # Read the saved episodes themselves, including the designated distractor.
        with gzip.open(GATE2 / "recall_test_cases.jsonl.gz", "rt") as f:
            rows = [json.loads(line) for line in f]
        assert len(rows) == 1024
        for offset in range(0, len(rows), BATCH):
            batch = rows[offset:offset+BATCH]
            tokens = np.zeros((BATCH, N, 2), dtype=np.uint8)
            for i, row in enumerate(batch):
                for pos, key, val in row["memories"]:
                    tokens[i, pos] = [key, val + 1]
                tokens[i, row["query"], 0] = row["key"]
            yield (tokens, np.array([r["query"] for r in batch]), np.array([r["label"] for r in batch]),
                   np.array([[r["target_position"], r["swap_position"]] for r in batch]))


def slot_weights(attn, k, layout):
    """Use one-hot within-block value vectors to read the production pooling map."""
    b, h, n, dim = k.shape
    size = layout.config.block_size
    assert dim >= size
    index = torch.arange(n, device=k.device) % size
    basis = F.one_hot(index, dim).to(k).expand(b, h, -1, -1)
    _, coefficients, masses = attn.compressor(k, basis, layout.valid)
    return coefficients[..., :size] * masses[..., None]


def routing(attn, x, layout, query, target, candidates, exact, force_far):
    """Return every attention output and source coefficients at the episode query.

    This dense FP32 instrument is specific to unpadded, one-document recall.
    The exact token is visible once, using its original regional offset.
    """
    b, n, _ = x.shape
    h, size = attn.heads, layout.config.block_size
    q, k, v = attn.qkv(x).reshape(b, n, 3, h, -1).permute(2, 0, 3, 1, 4).unbind()
    d = q.shape[-1]
    pos = torch.arange(n, device=x.device)
    near = (pos[:, None] // size - pos // size).abs() <= layout.config.radius
    rows = torch.arange(b, device=x.device)[:, None]
    heads = torch.arange(h, device=x.device)[None, :]
    raw = q @ k.transpose(-2, -1) / math.sqrt(d)
    metrics = {}
    if attn.kind == "full":
        probs = raw.softmax(-1)
        output = probs @ v
        source = probs[rows, heads, query[:, None]]
    else:
        kc, vc, masses = attn.compressor(k, v, layout.valid)
        weights = slot_weights(attn, k, layout)
        # Each extracted member keeps mass one. All other memberships stay fixed.
        kept = torch.zeros((b, n), device=x.device, dtype=torch.bool)
        if exact is not None:
            kept.scatter_(1, exact[:, None], True)
            weights = weights * (~kept).reshape(b, 1, n//size, 1, size)
            masses = weights.sum(-1)
            norm = weights / masses.clamp_min(1e-20)[..., None]
            kc = norm @ k.unflatten(2, (-1, size))
            vc = norm @ v.unflatten(2, (-1, size))
        else:
            norm = weights / masses[..., None]
        alpha = bias = None
        if attn.calibrate is not None:
            aa, ab = attn.calibrate(F.layer_norm(x, (attn.width,))).transpose(1, 2).chunk(2, 1)
            alpha, bias = aa.sigmoid(), 2 * ab.tanh()
        local, far = regional_terms(q, layout, alpha, bias)
        metrics["far_minus_local_offset"] = (far-local)[rows, heads, query[:, None]]
        raw = raw + torch.where(near, local[..., None], far[..., None])
        raw = raw.masked_fill(~(near | kept[:, None, None, :]), -torch.inf)
        summary = q @ kc.flatten(2, 3).transpose(-2, -1) / math.sqrt(d)
        summary = summary + masses.flatten(2, 3).log()[:, :, None, :] + far[..., None]
        summary = summary.masked_fill(near[:, ::size].repeat_interleave(layout.config.slots, dim=-1), -torch.inf)
        logits = torch.cat((raw, summary), -1)
        if force_far:
            region_local = F.pad(near, (0, summary.size(-1)), value=False)
            probs = (.05 * logits.masked_fill(~region_local, -torch.inf).softmax(-1) +
                     .95 * logits.masked_fill(region_local, -torch.inf).softmax(-1))
        else:
            probs = logits.softmax(-1)
        output = probs @ torch.cat((v, vc.flatten(2, 3)), 2)
        selected = probs[rows, heads, query[:, None]]
        slot_probs = selected[:, :, n:].reshape_as(masses)
        source = selected[:, :, :n] + (slot_probs[..., None] * norm).sum(-2).flatten(2, 3)
        membership = weights[rows, heads, target[:, None]//size, :, target[:, None]%size]
        purity = norm[rows, heads, target[:, None]//size, :, target[:, None]%size]
        metrics.update(target_assignment_slot0=membership[..., 0],
                       strongest_target_assignment=membership.amax(-1),
                       highest_target_slot_purity=purity.amax(-1))
    token = source[rows, heads, target[:, None]]
    block = (source * ((pos // size) == (target[:, None]//size))[:, None, :]).sum(-1)
    total_candidates = (source * candidates[:, None, :]).sum(-1)
    metrics.update(far_mass=(source * (~near[query])[:, None]).sum(-1),
                   target_block_mass=block, target_value_mass=token,
                   target_fraction_of_block=token / block.clamp_min(1e-20),
                   target_fraction_of_candidates=token / total_candidates.clamp_min(1e-20))
    return attn.output(output.transpose(1, 2).reshape(b, n, -1)), metrics, source


def replay(model, layout, tokens, query, places, mode):
    x = model.key(tokens[..., 0].long()) + model.value(tokens[..., 1].long())
    exact = {"exact_target": places[:, 0], "exact_distractor": places[:, 1]}.get(mode)
    stats = []
    for block in model.blocks:
        out, metrics, _ = routing(block.attention, block.pre_attn(x), layout, query, places[:, 0],
                                  tokens[..., 1] != 0, exact, mode == "far95")
        x = x + out
        gate, val = block.up(block.pre_ffn(x)).chunk(2, -1)
        x = x + block.down(F.silu(gate) * val)
        stats.append(metrics)
    return model.final(x[torch.arange(x.size(0), device=x.device), query]), stats


@torch.no_grad()
def probe(arm, output, checkpoints, solver_control=False):
    name = "full_weights_mean1" if solver_control else arm
    out_file = output / f"probe_{name}.json"
    if out_file.exists():
        raise FileExistsError(f"Refusing to overwrite {out_file}")
    weights = checkpoints / f"{arm}.pt"
    saved = json.loads((output / f"fit_{arm}.json").read_text())
    assert saved["checkpoint_sha256"] == hashlib.sha256(weights.read_bytes()).hexdigest()
    torch.compiler.reset()
    model = build(arm).cuda().eval()
    model.load_state_dict(torch.load(weights, weights_only=True))
    if solver_control:
        # The two models share the entire parameter structure (including the
        # frozen split bank). Only the parameter-free mean1 operator changes.
        assert arm == "full"
        pooled = build("mean1").cuda().eval()
        pooled.load_state_dict(model.state_dict(), strict=True)
        model = pooled
    layout = make_layout(model)
    assert layout.unrestricted and not model.config.rope
    run = torch.compile(model, fullgraph=True, dynamic=False)
    results = {}
    for split in ("fresh_train", "pair_disjoint"):
        modes = ["compiled", "native"] + ([] if arm == "full" else ["exact_target", "exact_distractor", "far95"])
        if solver_control:
            modes = ["native", "exact_target", "exact_distractor"]
        data = {m:dict(predictions=[], correct_prob=[], cross_entropy=[], layer_head_means={}) for m in modes}
        labels = []
        for tokens, query, y, places in inputs(split):
            labels.extend(y.tolist())
            tokens, query, places, y = (torch.as_tensor(a, device="cuda") for a in (tokens, query, places, y))
            for mode in modes:
                stats = []
                if mode == "compiled":
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        logits = run(tokens, query, layout).float()
                else:
                    logits, stats = replay(model, layout, tokens, query, places, mode)
                row = data[mode]
                ce = F.cross_entropy(logits, y, reduction="none")
                row["predictions"].extend(logits.argmax(-1).tolist())
                row["correct_prob"].extend((-ce).exp().tolist())
                row["cross_entropy"].extend(ce.tolist())
                if stats:
                    means = row["layer_head_means"]
                    for name in stats[0]:
                        per_head = torch.stack([s[name].double().sum(0) for s in stats]).cpu().numpy()
                        means[name] = means.get(name, 0.) + per_head
        for mode, row in data.items():
            row["accuracy"] = float(np.mean(np.array(row["predictions"]) == labels))
            row["layer_head_means"] = {k:(v/len(labels)).tolist() for k,v in row["layer_head_means"].items()}
        results[split] = dict(labels=labels, modes=data)
    out_file.write_text(json.dumps(results, allow_nan=False) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("fit", "probe", "solver-control"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--checkpoints", type=Path, required=True)
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    args = p.parse_args()
    args.checkpoints.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    for arm in (("full",) if args.phase == "solver-control" else args.arms):
        print(args.phase, arm, flush=True)
        if args.phase == "fit":
            fit(arm, args.output, args.checkpoints)
        else:
            probe(arm, args.output, args.checkpoints, solver_control=args.phase == "solver-control")


if __name__ == "__main__":
    main()
