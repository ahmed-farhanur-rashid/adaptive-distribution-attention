"""Verify the deployed BF16 predictions on the literal 1,024-position sparse layout."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

from ada_attention import layer_layout
from gate2_recall import BATCH, N
from hybrid_ada import Hybrid, specs
from hybrid_recall import episodes


@torch.no_grad()
def measure(root, arm, seed):
    out = root / f"literal_{arm}_{seed}.json"
    if out.exists():
        raise FileExistsError(out)
    record = json.loads((root / f"recall_{arm}_{seed}.json").read_text())
    layers = tuple(replace(s, window=8 * s.window, block_size=8 * s.block_size) for s in specs(arm, True))
    model = Hybrid(layers, seed, True).cuda().eval()
    model.load_state_dict(torch.load(root / record["checkpoint"], weights_only=True)["model"])
    pos = torch.arange(8 * N, device="cuda").expand(BATCH, -1)
    layouts = {s: layer_layout(s, pos % 8 == 0, pos, pos * 0) for s in dict.fromkeys(layers)}
    layouts = tuple(layouts[s] for s in layers)
    run = torch.compile(model, fullgraph=True, dynamic=False)
    result = {}
    for split in ("pair_disjoint", "fresh_train"):
        pred = []
        labels = []
        for tokens, query, y, _, _ in episodes(split):
            padded = torch.zeros(BATCH, 8 * N, 2, dtype=torch.uint8, device="cuda")
            padded[:, ::8] = torch.as_tensor(tokens, device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = run(padded, torch.as_tensor(8 * query, device="cuda"), layouts)
            pred.extend(logits.argmax(-1).tolist())
            labels.extend(y.tolist())
        compact = record["terminal"][split]
        assert labels == compact["labels"]
        result[split] = dict(
            accuracy=float(np.mean(np.array(pred) == labels)),
            predictions=pred,
            compact_prediction_agreement=float(np.mean(np.array(pred) == compact["predictions"])),
        )
    out.write_text(
        json.dumps(dict(arm=arm, seed=seed, physical_length=8 * N, valid_tokens=N, results=result)) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    for arm in "ABCDE":
        torch.compiler.reset()
        print("literal", arm, flush=True)
        measure(args.output, arm, args.seed)
