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
    np.testing.assert_array_equal(labels,second["labels"])
    delta = (np.array(first["predictions"]) == labels).astype(float)
    delta -= np.array(second["predictions"]) == labels
    draws = np.random.default_rng(1701).integers(len(labels),size=(5000,len(labels)))
    return dict(delta=delta.mean(),ci95=np.quantile(delta[draws].mean(1),[.025,.975]).tolist())


def summarize(root, seed, arms):
    timings = {}
    for arm in arms:
        for n in (1024,2048):
            b = read(root/f"bench_{arm}_{n}.json")
            timings[f"{arm}_{n}"] = dict(
                **{key:median(r[key] for r in b["rounds"]) for key in ("forward_ms","backward_ms","step_ms","tokens_s")},
                peak_mib=max(r["peak_allocated"] for r in b["rounds"])/2**20,
                first_step_s=b["first_step_s"], layout_s=b["mask_setup_s"], scores=sum(b["scores_per_head"]))
    terminal = {a:read(root/f"recall_{a}_{seed}.json") for a in arms}
    matched = {a:read(root/f"matched_{a}_{seed}.json") for a in arms}
    comparisons = {}
    for a,b in (("B","A"),("C","D"),("C","A")):
        if a not in arms or b not in arms:
            continue
        ratio = timings[f"{a}_2048"]["step_ms"]/timings[f"{b}_2048"]["step_ms"]
        val = terminal[a]["curves"][-1]["validation"]-terminal[b]["curves"][-1]["validation"]
        val_time = matched[a]["validation"]-matched[b]["validation"]
        comparisons[f"{a}-{b}"] = dict(step_cost_ratio=ratio,validation_delta=val,
            equal_time_validation_delta=val_time,paired_terminal_test=pair(terminal[a]["terminal"]["pair_disjoint"],
            terminal[b]["terminal"]["pair_disjoint"]),paired_equal_time_test=pair(matched[a]["scores"]["pair_disjoint"],
            matched[b]["scores"]["pair_disjoint"]), expansion_gate=bool(b!= "A" or a!="C") and (
                (val>=.03 and ratio<=1.1) or val_time>=.03 or (ratio<=.9 and val>=-.02)))
    return dict(seed=seed,timings=timings,comparisons=comparisons)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=17)
    p.add_argument("--arms",nargs="+",choices=list("ABCDE"),default=list("ABCDE"))
    args=p.parse_args()
    data=summarize(args.output,args.seed,args.arms)
    (args.output/f"summary_{args.seed}.json").write_text(json.dumps(data,indent=2)+"\n")
