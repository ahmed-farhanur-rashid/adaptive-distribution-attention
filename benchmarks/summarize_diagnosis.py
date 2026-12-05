"""Summarize paired seed-17 diagnostic measurements without a GPU or checkpoints."""
import argparse
import json
from pathlib import Path

import numpy as np


def summarize(root):
    probes = {p.stem.removeprefix("probe_"): json.loads(p.read_text()) for p in root.glob("probe_*.json")}
    arms = ("full", "mean1", "soft2", "soft2_calibrated", "full_weights_mean1")
    assert set(probes) == set(arms)
    report = {}
    for split in ("fresh_train", "pair_disjoint"):
        labels = np.array(probes["full"][split]["labels"])
        assert len(labels) == 1024
        indices = np.random.default_rng(1701).integers(len(labels), size=(5000, len(labels)))
        accuracy, correct, comparisons, archive = {}, {}, {}, {}
        for arm in arms:
            data = probes[arm][split]
            np.testing.assert_array_equal(data["labels"], labels)
            accuracy[arm] = {}
            for mode, row in data["modes"].items():
                hits = np.array(row["predictions"]) == labels
                correct[arm, mode] = hits.astype(float)
                assert hits.mean() == row["accuracy"]
                accuracy[arm][mode] = dict(correct=int(hits.sum()), accuracy=float(hits.mean()),
                    mean_ce=np.mean(row["cross_entropy"]), mean_correct_label_probability=np.mean(row["correct_prob"]))
            if arm in ("full","mean1","soft2") and split == "pair_disjoint":
                gate = Path(__file__).resolve().parents[1] / "results/gate2" / f"recall_17_{arm}.json"
                old = json.loads(gate.read_text())["test"]
                np.testing.assert_array_equal(labels, old["labels"])
                archive[arm] = dict(archived_accuracy=old["accuracy"],
                    prediction_agreement=np.mean(np.array(old["predictions"]) == data["modes"]["compiled"]["predictions"]))

        def compare(a, b):
            diff = correct[a] - correct[b]
            key = f"{'/'.join(a)} minus {'/'.join(b)}"
            comparisons[key] = dict(delta=diff.mean(), ci95=np.quantile(diff[indices].mean(1), [.025,.975]).tolist(),
                                    gains=int((diff>0).sum()), losses=int((diff<0).sum()))
        compare(("soft2_calibrated","compiled"), ("soft2","compiled"))
        for arm in arms[1:]:
            compare((arm,"exact_target"), (arm,"native"))
            compare((arm,"exact_target"), (arm,"exact_distractor"))
            if arm != "full_weights_mean1":
                compare((arm,"far95"), (arm,"native"))
        compare(("full_weights_mean1","exact_target"), ("full","native"))
        report[split] = dict(n=len(labels), modes=accuracy, paired=comparisons, archive=archive)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    root = parser.parse_args().output
    (root/"summary.json").write_text(json.dumps(summarize(root), indent=2, allow_nan=False) + "\n")
