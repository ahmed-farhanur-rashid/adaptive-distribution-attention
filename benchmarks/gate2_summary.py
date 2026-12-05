"""Aggregate head records with document-paired resampling and summarize matched recall seeds."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

import numpy as np

from gate2_recall import SEEDS, STRATA, VARIANTS, sample


def describe(values):
    a=np.asarray(values)
    return dict(mean=float(a.mean()),median=float(np.median(a)),p90=float(np.quantile(a,.9)),
                maximum=float(a.max()),minimum=float(a.min()),count=len(a))


def paired(deltas, seed=1701):
    values=np.array(deltas)
    rng=np.random.default_rng(seed)
    boot=values[rng.integers(len(values),size=(5000,len(values)))].mean(axis=1)
    return dict(mean=float(values.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),
                n=len(values),improved=int((values<0).sum()),deltas=values.tolist())


def encoder_summary(root):
    with gzip.open(root/"encoder_heads.jsonl.gz","rt") as f:
        records=[json.loads(line) for line in f]
    base_fields=("relative_l2","cosine","far_mae","far_mass","full_far_mass")
    perdoc=defaultdict(list)
    perhead=defaultdict(list)
    layer=defaultdict(list)
    counts=defaultdict(int)
    for r in records:
        tag=r["lang"],r["stratum"],r["variant"]
        perdoc[(*tag,r["doc"])].append(r)
        perhead[(*tag,r["layer"],r["head"])].append(r)
        layer[(*tag,r["layer"])].append(r)
        counts[tag]+=r["n"]
    def summary(arr):
        return {k:float(np.mean([i[k] for i in arr])) for k in base_fields}
    docs={k:summary(rs) for k,rs in perdoc.items()}
    groups=defaultdict(list)
    for (lang,stratum,name,doc),value in docs.items():
        groups[(lang,stratum,name)].append((doc,value))
    table=[]
    comparison=[]
    for (lang,st,name),entries in sorted(groups.items()):
        table.append(dict(lang=lang,stratum=st,variant=name,query_head_count=counts[lang,st,name],
                          **{k:describe([r[k] for _,r in entries]) for k in base_fields}))
        if name=="soft2":
            for other in ("mean1","half2"):
                ids=sorted(doc for doc,_ in entries)
                comparisons={}
                for metric in ("relative_l2","cosine","far_mae"):
                    sign=-1 if metric=="cosine" else 1
                    comparisons[metric]=paired([sign*(docs[lang,st,name,i][metric]-docs[lang,st,other,i][metric]) for i in ids])
                comparison.append(dict(lang=lang,stratum=st,control=other,ordered_doc_ids=ids,
                                       **comparisons))
    fields=base_fields+("mean_min_slot_fraction","low_mass_block_fraction","relative_centroid_separation","collapse_fraction")
    def field_dist(rs):
        return {k:describe([r[k] for r in rs]) for k in fields if k in rs[0]}
    with gzip.open(root/"encoder_layer_heads.jsonl.gz","wt") as f:
        for (lang,st,name,i,h),rs in sorted(perhead.items()):
            print(json.dumps(dict(lang=lang,stratum=st,variant=name,layer=i,head=h,**field_dist(rs))),file=f)
    out=dict(paired_delta="soft2 minus control for L2 and far MAE; control minus soft2 for cosine. Negative favors soft2.",
             bootstrap="5000 resamples of whole paired documents within language, seed 1701", documents=table,comparisons=comparison,layers=[
        dict(lang=l,stratum=s,variant=v,layer=i,**field_dist(rs))
        for (l,s,v,i),rs in sorted(layer.items())])
    (root/"encoder_summary.json").write_text(json.dumps(out)+"\n")
    return out


def recall_summary(root):
    results=[]
    rows={(s,v):json.loads((root/f"recall_{s}_{v}.json").read_text()) for s in SEEDS for v in VARIANTS}
    complete=rows[SEEDS[0],"full"]
    assert complete["validation_gate"]
    rng=np.random.default_rng(98143)
    labels=[]
    with gzip.open(root/"recall_test_cases.jsonl.gz","wt") as f:
        for _ in range(32):
            tokens,q,y,strata,places,dist=sample(rng,"test")
            for i in range(len(y)):
                ids=np.flatnonzero(tokens[i,:,1])
                side,band,d=STRATA[strata[i]]
                case=dict(id=len(labels),query=int(q[i]),key=int(tokens[i,q[i],0]),label=int(y[i]),
                          direction="right" if side==1 else "left",distance=int(dist[i]),distractors=d,
                          target_position=int(places[i,0]),swap_position=int(places[i,1]),
                          memories=[[int(j),int(tokens[i,j,0]),int(tokens[i,j,1])-1] for j in ids])
                print(json.dumps(case),file=f)
                labels.append(case["label"])
    correct={}
    for (seed,v),r in rows.items():
        assert r["total_parameters"]==complete["total_parameters"] and r["steps"]==complete["steps"]
        assert labels==r["test"]["labels"]
        correct[seed,v]=(np.array(r["test"]["predictions"])==labels)
    for v in VARIANTS:
        rs=[rows[s,v] for s in SEEDS]
        acc=[r["test"]["accuracy"] for r in rs]
        strata=[]
        for j,(side,band,d) in enumerate(STRATA):
            cells=[r["test"]["strata"][j] for r in rs]
            strata.append(dict(direction="right" if side==1 else "left",distance=band,distractors=d,
                               accuracy=sum(c["correct"] for c in cells)/sum(c["n"] for c in cells),
                               swapped_accuracy=sum(c["swapped_correct"] for c in cells)/sum(c["n"] for c in cells)))
        results.append(dict(variant=v,accuracy_by_seed=acc,mean=float(np.mean(acc)),sd=float(np.std(acc,ddof=1)),
                            strata=strata,active_parameters=rs[0]["active_parameters"],
                            mean_steady_s=float(np.mean([r["steady_train_s"] for r in rs])),
                            mean_train_wall_s=float(np.mean([r["train_wall_s"] for r in rs])),
                            peak_allocated=max(r["peak_allocated"] for r in rs),
                            peak_reserved=max(r["peak_reserved"] for r in rs)))
    diff=[]
    for control in ("mean1","half2"):
        differences=np.stack([correct[s,"soft2"].astype(float)-correct[s,control] for s in SEEDS])
        # The same items recur across seeds; resample items once across all three predictions.
        rng=np.random.default_rng(1701)
        boot=differences.mean(0)[rng.integers(len(labels),size=(5000,len(labels)))].mean(1)
        diff.append(dict(control=control,delta_by_seed=differences.mean(1).tolist(),mean=float(differences.mean()),
                         paired_item_ci95_conditional_on_seeds=np.quantile(boot,[.025,.975]).tolist()))
    (root/"recall_summary.json").write_text(json.dumps(dict(seeds=SEEDS,results=results,comparisons=diff),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,default=Path("results/gate2"))
    args=p.parse_args()
    encoder_summary(args.output)
    recall_summary(args.output)
