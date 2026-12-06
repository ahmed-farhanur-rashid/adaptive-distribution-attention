"""Aggregate the frozen screening criteria and paired item uncertainty."""

import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np


def read(path):
    return json.loads(path.read_text())


def pair(first, second):
    labels = np.array(first["labels"])
    np.testing.assert_array_equal(labels, second["labels"])
    delta = (np.array(first["predictions"]) == labels).astype(float)
    delta -= np.array(second["predictions"]) == labels
    draws = np.random.default_rng(1701).integers(len(labels), size=(5000, len(labels)))
    return dict(delta=delta.mean(), ci95=np.quantile(delta[draws].mean(1), [0.025, 0.975]).tolist())


def summarize(root, seed, arms):
    timings = {}
    for arm in arms:
        for n in (1024, 2048):
            b = read(root / f"bench_{arm}_{n}.json")
            timings[f"{arm}_{n}"] = dict(
                **{
                    key: median(r[key] for r in b["rounds"])
                    for key in ("forward_ms", "backward_ms", "step_ms", "tokens_s")
                },
                peak_mib=max(r["peak_allocated"] for r in b["rounds"]) / 2**20,
                first_step_s=b["first_step_s"],
                layout_s=b["mask_setup_s"],
                scores=sum(b["scores_per_head"]),
            )
    terminal = {a: read(root / f"recall_{a}_{seed}.json") for a in arms}
    matched = {a: read(root / f"matched_{a}_{seed}.json") for a in arms}
    comparisons = {}
    for a, b in (("B", "A"), ("C", "D"), ("C", "A")):
        if a not in arms or b not in arms:
            continue
        ratio = timings[f"{a}_2048"]["step_ms"] / timings[f"{b}_2048"]["step_ms"]
        val = terminal[a]["curves"][-1]["validation"] - terminal[b]["curves"][-1]["validation"]
        val_time = matched[a]["validation"] - matched[b]["validation"]
        comparisons[f"{a}-{b}"] = dict(
            step_cost_ratio=ratio,
            validation_delta=val,
            equal_time_validation_delta=val_time,
            paired_terminal_test=pair(
                terminal[a]["terminal"]["pair_disjoint"], terminal[b]["terminal"]["pair_disjoint"]
            ),
            paired_equal_time_test=pair(
                matched[a]["scores"]["pair_disjoint"], matched[b]["scores"]["pair_disjoint"]
            ),
            expansion_gate=bool(b != "A" or a != "C")
            and ((val >= 0.03 and ratio <= 1.1) or val_time >= 0.03 or (ratio <= 0.9 and val >= -0.02)),
        )
    return dict(seed=seed, timings=timings, comparisons=comparisons)


def plot_curves(root, seed, arms):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for arm in arms:
        r = read(root / f"recall_{arm}_{seed}.json")
        curve = r["curves"]
        loss = np.array(r["losses"])
        # Each plotted loss averages four logged minibatches per 100 updates.
        axes[0].plot(loss[3::4, 0], loss[:, 1].reshape(-1, 4).mean(1), label=arm)
        accuracy = [100 * c["validation"] for c in curve]
        for axis, key in zip(axes[1:], ("step", "train_s")):
            axis.plot([c[key] for c in curve], accuracy, marker=".", label=arm)
    axes[0].set(ylabel="Training cross-entropy", xlabel="Optimizer updates")
    axes[1].set(ylabel="Validation accuracy (%)", xlabel="Optimizer updates", ylim=(0, 100))
    axes[2].set(ylabel="Validation accuracy (%)", xlabel="Active training time (s)", ylim=(0, 100))
    for axis in axes:
        axis.grid(alpha=0.2)
    axes[0].legend(title="Pattern", ncol=2)
    fig.savefig(root / f"curves_{seed}.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--arms", nargs="+", choices=list("ABCDE"), default=list("ABCDE"))
    p.add_argument("--plot", action="store_true")
    args = p.parse_args()
    if args.plot:
        plot_curves(args.output, args.seed, args.arms)
    data = summarize(args.output, args.seed, args.arms)
    (args.output / f"summary_{args.seed}.json").write_text(json.dumps(data, indent=2) + "\n")
