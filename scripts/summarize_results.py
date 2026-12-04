"""Render the Gate 1 matrix from append-only GPU measurements, including failures."""
import argparse
import json
from pathlib import Path
from statistics import mean


def aggregate(row, mode, key):
    return mean(r[key] for r in row["metrics"][mode]["rounds"])


def render(directory):
    sections = ["# Gate 1 GPU measurements", "",
                "The tables use milliseconds and show the mean of the two within-round median CUDA-event times. "
                "Each timed round has 30 iterations after 10 warm-ups. "
                "The JSONL records also contain p90 latency, valid-token throughput, memory and compilation measurements.", ""]
    for scope in ("stack", "attention"):
        rows = [json.loads(line) for line in (directory / f"{scope}_sweep.jsonl").read_text().splitlines()]
        latest = {(r["batch"], r["sequence_length"], r["variant"]): r for r in rows}
        ok = sum(r["status"] == "ok" for r in latest.values())
        sections.extend([f"## {scope.capitalize()}", "", f"{ok} successful cases out of {len(latest)} recorded shapes and variants.", ""])
        variants = list(dict.fromkeys(r["variant"] for r in rows))
        for mode in rows[0]["arguments"]["modes"]:
            sections.extend([f"### {mode.replace('_',' ').capitalize()}",
                             "", "| Batch | Tokens | " + " | ".join(variants) + " |",
                             "|---:|---:|" + "---:|" * len(variants)])
            for b, n in sorted({(b, n) for b, n, _ in latest}):
                cells = []
                for v in variants:
                    row = latest.get((b, n, v))
                    if not row or row["status"] != "ok":
                        cells.append(row["status"] if row else "pending")
                    else:
                        cells.append(f"{aggregate(row, mode, 'median_ms'):.3f}")
                sections.append(f"| {b} | {n} | " + " | ".join(cells) + " |")
            sections.append("")
        if scope == "stack":
            sections.extend(["### Practical stack comparison", "",
                             "Step includes fused AdamW. Rebuild includes recreating all metadata and sparse masks per step. "
                             "Throughputs use synchronized wall time for the full timed rounds. "
                             "Memory is the largest allocated peak across the two step rounds.", "",
                             "| Batch | Tokens | ADA/hybrid step time | ADA/hybrid rebuild time | Hybrid valid tok/s | ADA valid tok/s | Hybrid MiB | ADA MiB |",
                             "|---:|---:|---:|---:|---:|---:|---:|---:|"])
            for b, n in sorted({(b, n) for b, n, _ in latest}):
                hybrid, ada = (latest.get((b, n, v)) for v in ("hybrid", "calibrated"))
                if any(r is None or r["status"] != "ok" for r in (hybrid, ada)):
                    continue
                ratio = [aggregate(ada, m, "median_ms") / aggregate(hybrid, m, "median_ms") for m in ("step", "step_rebuild")]
                throughput = [aggregate(r, "step", "valid_tokens_s") for r in (hybrid, ada)]
                memory = [max(i["peak_allocated"] for i in r["metrics"]["step"]["rounds"]) / 2**20 for r in (hybrid, ada)]
                sections.append(f"| {b} | {n} | {ratio[0]:.2f}× | {ratio[1]:.2f}× | {throughput[0]:,.0f} | "
                                f"{throughput[1]:,.0f} | {memory[0]:.1f} | {memory[1]:.1f} |")
            sections.append("")
        for row in rows:
            if row["status"] != "ok":
                sections.append(f"- {row['variant']} at B={row['batch']}, N={row['sequence_length']} "
                                f"recorded {row['status']}. {row.get('error', '')}")
    return "\n".join(sections) + "\n"


def plot_stack(directory):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import LogLocator, StrMethodFormatter

    rows = [json.loads(line) for line in (directory / "stack_sweep.jsonl").read_text().splitlines()]
    batches = sorted({r["batch"] for r in rows})
    fig, axes = plt.subplots(1, len(batches), figsize=(4 * len(batches), 3.7), sharey=True, squeeze=False)
    styles = [("hybrid", "SWA / SWA / full", "#333333", "o"),
              ("mean1", "One-slot mean", "#007a7b", "s"),
              ("calibrated", "Calibrated ADA", "#a04315", "^")]
    for ax, batch in zip(axes[0], batches):
        for variant, label, color, marker in styles:
            measured = {r["sequence_length"]: r for r in rows if r["status"] == "ok"
                        and r["variant"] == variant and r["batch"] == batch}
            lengths = sorted(measured)
            ax.plot(lengths, [aggregate(measured[n], "step", "median_ms") for n in lengths],
                    color=color, marker=marker, label=label)
        ax.set(title=f"Batch {batch}", xlabel="Sequence length (tokens)", xscale="log", yscale="log")
        ax.set_xticks([512, 1024, 2048, 4096], labels=["512", "1024", "2048", "4096"])
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.minorticks_off()
        ax.grid(axis="y", alpha=.25)
    axes[0, 0].set_ylabel("Optimizer step (ms, log scale)")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("RTX 5070 Ti · Three-layer encoder stack · BF16 · Cached layout")
    fig.tight_layout()
    fig.savefig(directory / "stack_step.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, default=Path("results"))
    parser.add_argument("--plot", action="store_true", help="also generate the stack latency figure (matplotlib)")
    args = parser.parse_args()
    (args.directory / "BENCHMARKS.md").write_text(render(args.directory))
    if args.plot:
        plot_stack(args.directory)
