"""Fit soft2 only on calibration articles; evaluate frozen multilingual encoder Q/K/V."""
import argparse
import gzip
import json
import math
import platform
import subprocess
import time
from dataclasses import replace
from pathlib import Path

import torch
from torch.nn import functional as F

from ada_attention import ADAConfig, Compressor, prepare_layout
from ada_attention.flex import compiled_attention, factorized_qk, prepare_mask
from ada_attention.masking import dense_visibility
from ada_attention.reference import prepare_qkv
from gate2_data import LIMIT, MANIFEST, REV, digest

NAMES = ("full", "block_local", "mean1", "half2", "soft2", "quadrature2")
BASE = ADAConfig(block_size=64, radius=1, rope=False, calibration=False)


def extract(model, tokens):
    """Read actual native projections and context before each output projection."""
    layers = model.transformer.layer
    captured = [{} for _ in layers]
    hooks = []
    for rec, layer in zip(captured, layers):
        attn = layer.attention
        for key, mod in (("q", attn.q_lin), ("k", attn.k_lin), ("v", attn.v_lin)):
            def save(_, args, out, rec=rec, key=key):
                rec[key] = out.detach()
            hooks.append(mod.register_forward_hook(save))
        def context(_, args, rec=rec):
            rec["context"] = args[0].detach()
        hooks.append(attn.out_lin.register_forward_pre_hook(context))
    try:
        with torch.no_grad():
            model(input_ids=tokens, attention_mask=torch.ones_like(tokens))
    finally:
        for hook in hooks:
            hook.remove()
    h = model.config.n_heads
    return [tuple(r[key].reshape(1, tokens.size(1), h, -1).transpose(1, 2).contiguous()
                  for key in ("q", "k", "v", "context")) for r in captured]


def logits_output(q, k, v, visible, far, mass=None, factorized=False):
    d, n = q.size(-1), q.size(2)
    if factorized:
        neutral = torch.zeros_like(q[..., 0])
        q, k = factorized_qk(q, k, mass, neutral, neutral)
    scores = (q @ k.transpose(-1, -2)) / math.sqrt(d)
    if mass is not None and not factorized:
        logmass = torch.where(mass > 0, mass, 1.).log()
        scores = torch.cat((scores[..., :n], scores[..., n:] + logmass[:, :, None, :]), -1)
    p = scores.masked_fill(~visible[:, None], -torch.inf).softmax(-1)
    far_p = (p * far).sum(-1) if mass is None else p[..., n:].sum(-1)
    return p @ v, far_p


def evaluate_method(q, k, v, name, pool, meta, mask, far):
    if name in ("full", "block_local"):
        out, fp = logits_output(q, k, v, mask, far)
        return out, fp, None
    qc, kc, vc, mass = prepare_qkv(q, k, v, meta, "ada", pool)
    out, fp = logits_output(qc, kc, vc, mask, far, mass, factorized=name == "soft2")
    return out, fp, (kc[..., q.size(2):, :], mass)


def slot_stats(k, reps, mass, c):
    h, d = k.size(1), k.size(-1)
    reps = reps.reshape(h, -1, c.slots, d)
    mass = mass.reshape(h, -1, c.slots)
    frac = mass / mass.sum(-1, keepdim=True)
    result = {"mean_min_slot_fraction": frac.amin(-1).mean(-1),
              "low_mass_block_fraction": (frac.amin(-1) < .01).float().mean(-1)}
    if c.slots == 2:
        blocks = k.reshape(h, -1, c.block_size, d)
        rms = (blocks-blocks.mean(-2, keepdim=True)).square().sum(-1).mean(-1).sqrt()
        sep = (reps[:,:,0]-reps[:,:,1]).norm(dim=-1)
        sep = sep / rms.clamp_min(1e-8)
        result.update(relative_centroid_separation=sep.mean(-1), collapse_fraction=(sep < .1).float().mean(-1))
    return {key:t.tolist() for key,t in result.items()}


def head_metrics(out, target, far, oracle_far, select):
    """One record per head and stratum; exclude empty strata rather than imputing zero."""
    num = select.sum(-1)
    count = num.clamp_min(1)
    def avg(t):
        return (t*select).sum(-1)/count
    delta = (out-target).square().sum(-1)
    power = target.square().sum(-1)
    metrics = dict(n=num, relative_l2=(avg(delta)/avg(power).clamp_min(1e-12)).sqrt(),
                   cosine=avg(F.cosine_similarity(out, target, dim=-1)),
                   far_mae=avg((far-oracle_far).abs()), far_mass=avg(far), full_far_mass=avg(oracle_far))
    return {key:t.squeeze(0).tolist() for key,t in metrics.items()}


def main(root, output, device):
    from transformers import DistilBertModel

    start=time.perf_counter()
    torch.set_num_threads(3)
    torch.manual_seed(17)
    torch.set_float32_matmul_precision("highest")
    manifest=json.loads(MANIFEST.read_text())
    encoded=json.loads((root/"tokens.json").read_text())
    docs=manifest["documents"]
    if manifest["revision"] != REV or len(encoded)!=len(docs):
        raise ValueError("unexpected corpus or model revision")
    identities=set()
    token_hashes=set()
    for doc, tokens in zip(docs, encoded):
        identity=doc["lang"], doc["id"]
        th=digest(json.dumps(tokens).encode())
        if identity in identities or th in token_hashes or th!=doc["token_sha256"] or len(tokens)!=LIMIT:
            raise ValueError("invalid or duplicate experimental document")
        identities.add(identity)
        token_hashes.add(th)
    model=DistilBertModel.from_pretrained(root/"model", local_files_only=True,
                                          attn_implementation="eager").to(device).eval().requires_grad_(False)
    if LIMIT > model.config.max_position_embeddings or model.config.sinusoidal_pos_embds:
        raise ValueError("unsupported native position configuration")
    h, d, layers=model.config.n_heads, model.config.dim//model.config.n_heads, model.config.n_layers
    pos=torch.arange(LIMIT,device=device)[None]
    valid=torch.ones_like(pos,dtype=torch.bool)
    layouts={}
    masks={}
    for name in NAMES:
        c=replace(BASE,compressor=name if name not in ("full","block_local") else "mean1",factorized_scores=name=="soft2")
        layouts[name]=prepare_layout(valid,pos,pos*0,c)
        masks[name]=dense_visibility(layouts[name],name if name in ("full","block_local") else "ada")
    far=((pos[0,:,None]//BASE.block_size-pos//BASE.block_size).abs()>BASE.radius)
    soft_meta=layouts["soft2"]
    pools=[Compressor(h,d,soft_meta.config).to(device) for _ in range(layers)]
    def capture(i):
        return extract(model,torch.tensor([encoded[i]],device=device))
    calibration=[capture(i) for i,doc in enumerate(docs) if doc["split"]=="calibration"]
    rng=torch.Generator().manual_seed(17)
    orders=[torch.randperm(len(calibration),generator=rng).tolist() for _ in range(5)]
    curves=[]
    for j,pool in enumerate(pools):
        opt=torch.optim.Adam(pool.parameters(),lr=.05)
        history=[]
        for order in orders:
            losses=[]
            for i in order:
                q,k,v,target=calibration[i][j]
                y,_,_=evaluate_method(q,k,v,"soft2",pool,soft_meta,masks["soft2"],far)
                loss=((y-target).square().sum((-2,-1))/target.square().sum((-2,-1)).clamp_min(1e-8)).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                losses.append(loss.detach())
            history.append(torch.stack(losses).mean().item())
        pool.requires_grad_(False)
        curves.append(history)
    del calibration
    oracle_max=0.
    gpu_equivalence=None
    opt_pools={name:[Compressor(h,d,layouts[name].config).to(device) for _ in range(layers)]
               for name in ("mean1","half2","quadrature2")}
    output.mkdir(parents=True,exist_ok=True)
    with gzip.open(output/"encoder_heads.jsonl.gz","wt",encoding="utf-8") as rows, torch.no_grad():
        for i,doc in enumerate(docs):
            if doc["split"]!="evaluation":
                continue
            for j,(q,k,v,native) in enumerate(capture(i)):
                target,full_far,_=evaluate_method(q,k,v,"full",None,layouts["full"],masks["full"],far)
                oracle_max=max(oracle_max,(target-native).abs().max().item())
                torch.testing.assert_close(target,native,atol=2e-5,rtol=1e-5)
                for name in NAMES:
                    pool=pools[j] if name=="soft2" else opt_pools[name][j] if name in opt_pools else None
                    meta=layouts[name]
                    if name=="quadrature2":
                        pool.direction.copy_(pools[j].direction)
                    out,fp,reps=evaluate_method(q,k,v,name,pool,meta,masks[name],far)
                    if name=="soft2" and gpu_equivalence is None and device=="cuda":
                        prepare_mask(meta,"ada")
                        compiled=compiled_attention(q,k,v,meta,"ada",pool)
                        gpu_equivalence=((compiled-out).norm()/out.norm()).item()
                        assert gpu_equivalence < .002
                    slot=slot_stats(k,*reps,meta.config) if reps is not None else {}
                    for stratum,select in (("all",torch.ones_like(fp,dtype=torch.bool)),("high_far",full_far>.5)):
                        measurements=head_metrics(out,target,fp,full_far,select)
                        for head in range(h):
                            if measurements["n"][head]:
                                record=dict(doc=doc["id"],lang=doc["lang"],layer=j,head=head,variant=name,
                                            stratum=stratum,**{k:a[head] for k,a in measurements.items()})
                                if stratum=="all":
                                    record.update({k:a[head] for k,a in slot.items()})
                                print(json.dumps(record),file=rows)
    fit=[dict(layer=i,direction=p.direction.tolist(),raw_tau=p.raw_tau.tolist(),
              tau=(.5+3.5*p.raw_tau.sigmoid()).tolist(),epoch_losses=curves[i]) for i,p in enumerate(pools)]
    summary=dict(model=manifest["model"],revision=REV,layers=layers,heads=h,head_dim=d,limit=LIMIT,
                 seed=17,epochs=5,lr=.05,calibration_documents=len(orders[0]),fit=fit,
                 native_context_max_abs=oracle_max,compiled_factorized_spot_relative_l2=gpu_equivalence,
                 wall_seconds=time.perf_counter()-start,device=device,torch=torch.__version__,
                 python=platform.python_version(),commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip())
    (output/"encoder_fit.json").write_text(json.dumps(summary)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    args=p.parse_args()
    main(args.cache,args.output,args.device)
