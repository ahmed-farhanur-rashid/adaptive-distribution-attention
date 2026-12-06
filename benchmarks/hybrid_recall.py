"""Fixed-budget associative recall and checkpoint-based equal-time comparisons."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from torch.nn import functional as F

from diagnose_recall import inputs
from gate2_recall import BATCH, N, STEPS, RUN_LIMIT, STRATA, sample
from hybrid_ada import Hybrid, layouts_for, specs

INTERVAL = 100


def tensors(*items):
    return tuple(torch.as_tensor(x, device="cuda") for x in items)


def episodes(split):
    if split == "validation":
        rng = np.random.default_rng(98142)
        for _ in range(32):
            t, q, y, s, p, _ = sample(rng, "validation")
            yield t, q, y, p, s
    else:
        for t, q, y, p in inputs(split):
            distance = np.abs(p[:, 0] - q)
            count = (t[..., 1] != 0).sum(1)
            strata = (p[:, 0] < q) * 4 + (distance >= 64) * 2 + (count == 8)
            yield t, q, y, p, strata


@torch.no_grad()
def evaluate(run, layouts, split, swap=False):
    labels, preds, strata, swapped = [], [], [], []
    for t, q, y, p, s in episodes(split):

        def prediction(a):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return run(*tensors(a, q), layouts).argmax(-1).tolist()

        preds.extend(prediction(t))
        labels.extend(y.tolist())
        strata.extend(s.tolist())
        if swap:
            idx = np.arange(len(q))
            alt = t.copy()
            alt[idx, p[:, 0], 1] = t[idx, p[:, 1], 1]
            alt[idx, p[:, 1], 1] = t[idx, p[:, 0], 1]
            swapped.extend((prediction(alt) == (alt[idx, p[:, 0], 1] - 1)).tolist())
    correct = np.array(preds) == labels
    cells = []
    for i, (side, band, d) in enumerate(STRATA):
        mask = np.array(strata) == i
        cells.append(
            dict(
                direction="right" if side == 1 else "left",
                native_distance=band,
                distractors=d,
                n=int(mask.sum()),
                correct=int(correct[mask].sum()),
            )
        )
    return dict(
        accuracy=correct.mean(),
        strata=cells,
        labels=labels,
        predictions=preds,
        swapped_accuracy=float(np.mean(swapped)) if swap else None,
    )


def filename(arm, seed):
    return f"{arm}_{seed}"


def train(arm, seed, out, scratch):
    tag = filename(arm, seed)
    result = out / f"recall_{tag}.json"
    dest = out / "weights" / f"{tag}.pt"
    if result.exists() or dest.exists():
        raise FileExistsError(tag)
    scratch.mkdir(parents=True, exist_ok=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    layers = specs(arm, True)
    model = Hybrid(layers, seed, True).cuda()
    layouts = layouts_for(layers, BATCH, N)
    run = torch.compile(model, fullgraph=True, dynamic=False)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01, fused=True)
    rng = np.random.default_rng(3000 + seed)

    def check(step, elapsed):
        val = evaluate(run, layouts, "validation")
        return dict(step=step, train_s=elapsed, validation=val["accuracy"], strata=val["strata"])

    curve = [check(0, 0.0)]
    losses = []
    active = 0.0
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for step in range(1, STEPS + 1):
        t, q, y, *_ = sample(rng, "train")
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = F.cross_entropy(run(*tensors(t, q), layouts), tensors(y)[0])
        loss.backward()
        opt.step()
        if step == 1:
            torch.cuda.synchronize()
            first = time.perf_counter() - start
            start = time.perf_counter()
        if step % 25 == 0:
            losses.append([step, loss.item()])
            if not np.isfinite(losses[-1][1]) or active + time.perf_counter() - start > RUN_LIMIT:
                raise RuntimeError("training cap or nonfinite loss")
        if step % INTERVAL == 0:
            torch.cuda.synchronize()
            active += time.perf_counter() - start
            curve.append(check(step, active))
            torch.save(model.state_dict(), scratch / f"{tag}_{step}.pt")
            torch.cuda.synchronize()
            start = time.perf_counter()
    torch.save(
        dict(
            model=model.state_dict(),
            optimizer=opt.state_dict(),
            step=STEPS,
            training_rng=rng.bit_generator.state,
            seed=seed,
            arm=arm,
            specs=[asdict(s) for s in layers],
        ),
        dest,
    )
    terminal = {
        split: evaluate(run, layouts, split, swap=True) for split in ("fresh_train", "pair_disjoint")
    }
    thresholds = {str(v): next((r for r in curve if r["validation"] >= v), None) for v in (0.5, 0.75, 0.9)}
    row = dict(
        seed=seed,
        arm=arm,
        steps=STEPS,
        batch=BATCH,
        training_examples=STEPS * BATCH,
        specs=[asdict(s) for s in layers],
        parameters=sum(p.numel() for p in model.parameters()),
        compile_and_first_train_step_s=first,
        active_train_s=active,
        peak_allocated=torch.cuda.max_memory_allocated(),
        curves=curve,
        losses=losses,
        thresholds=thresholds,
        terminal=terminal,
        checkpoint=str(dest.relative_to(out)),
    )
    result.write_text(json.dumps(row, allow_nan=False) + "\n")


def matched(arms, seed, out, scratch):
    rows = {a: json.loads((out / f"recall_{filename(a, seed)}.json").read_text()) for a in arms}
    budget = min(r["active_train_s"] for r in rows.values())
    for arm, row in rows.items():
        torch.compiler.reset()
        tag = filename(arm, seed)
        dest = out / f"matched_{tag}.json"
        if dest.exists():
            raise FileExistsError(dest)
        eligible = [r for r in row["curves"] if r["train_s"] <= budget]
        chosen = eligible[-1]
        step = chosen["step"]
        if step == STEPS:
            scores = row["terminal"]
            ckpt = row["checkpoint"]
        else:
            layers = specs(arm, True)
            model = Hybrid(layers, seed, True).cuda()
            ckpt = f"weights/{tag}_matched_{step}.pt"
            shutil.copyfile(scratch / f"{tag}_{step}.pt", out / ckpt)
            model.load_state_dict(torch.load(out / ckpt, weights_only=True))
            layouts = layouts_for(layers, BATCH, N)
            run = torch.compile(model, fullgraph=True, dynamic=False)
            scores = {s: evaluate(run, layouts, s) for s in ("fresh_train", "pair_disjoint")}
        dest.write_text(
            json.dumps(
                dict(
                    seed=seed,
                    arm=arm,
                    budget_s=budget,
                    checkpoint=ckpt,
                    checkpoint_step=step,
                    train_s=chosen["train_s"],
                    validation=chosen["validation"],
                    scores=scores,
                )
            )
            + "\n"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("fit", "matched"))
    p.add_argument("--arms", nargs="+", choices=list("ABCDE"), default=list("ABCDE"))
    p.add_argument("--seed", type=int, choices=(17, 23, 37), default=17)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--scratch", type=Path, required=True)
    args = p.parse_args()
    if args.phase == "fit":
        for a in args.arms:
            torch.compiler.reset()
            torch.cuda.empty_cache()
            print("fit", a, args.seed, flush=True)
            train(a, args.seed, args.output, args.scratch)
    else:
        matched(args.arms, args.seed, args.output, args.scratch)
