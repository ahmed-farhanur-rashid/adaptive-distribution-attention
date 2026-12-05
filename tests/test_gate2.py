import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from ada_attention import ADAConfig, Compressor, prepare_layout, reference_attention
from ada_attention.masking import dense_visibility

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from gate2_recall import BATCH, COLORS, GROUPS, N, STRATA, Recall, sample


def test_half2_order_moments_and_empty_slot():
    c=ADAConfig(block_size=4, radius=0, compressor="half2", rope=False)
    valid=torch.tensor([[1,1,1,1,1,0,0,0]],dtype=torch.bool)
    x=torch.arange(8,dtype=torch.double).view(1,1,8,1)
    pool=Compressor(1,1,c)
    kc,vc,mass=pool(x,x+1,valid)
    assert mass.flatten().tolist()==[2,2,1,0]
    assert kc.flatten().tolist()==[.5,2.5,4.,0.]
    assert (vc*mass[...,None]).sum()==((x+1)*valid[...,None]).sum()
    pos=torch.arange(8)[None]
    meta=prepare_layout(valid,pos,pos*0,c)
    mask=dense_visibility(meta,"ada")
    assert mask[0,0].nonzero().flatten().tolist()==[0,1,2,3,10]
    # An unmasked unit-weight dummy slot would dilute the exact result.
    y=reference_attention(x*0,x*0,x+1,meta,compressor=pool)
    torch.testing.assert_close(y[0,0,:5],torch.full((5,1),3.,dtype=torch.double))


def test_recall_splits_distances_and_targets():
    all_pairs={}
    for split in ("train","validation","test"):
        pairs=set()
        rng=np.random.default_rng(6)
        for _ in range(16):
            tokens,query,labels,strata,places,distances=sample(rng,split)
            assert np.all(np.bincount(strata,minlength=8)==BATCH//8)
            for row,(q,y,s) in enumerate(zip(query,labels,strata)):
                t=tokens[row]
                memory=np.flatnonzero(t[:,1])
                key=t[q,0]
                relevant=memory[t[memory,0]==key]
                side,(lo,hi),count=STRATA[s]
                assert relevant.tolist()==[places[row,0]]
                assert t[places[row,0],1]-1==y and t[places[row,1],1]-1!=y
                assert t[q,1]==0 and len(memory)==count+1 and len(set(t[memory,1]))==len(memory)
                assert ((side*(memory-q)>=lo)&(side*(memory-q)<=hi)).all()
                assert distances[row]==abs(q-relevant[0]) and lo>31
                pairs.update(zip(t[memory,0].tolist(),t[memory,1].tolist()))
        all_pairs[split]=pairs
    assert not (all_pairs["train"] & (all_pairs["test"] | all_pairs["validation"]))
    assert not (all_pairs["test"] & all_pairs["validation"])
    for pairs in all_pairs.values():
        assert len({k for k,v in pairs})==GROUPS.size and len({v for k,v in pairs})==COLORS.size


def test_backbone_size_and_shared_initialization():
    m=Recall(17,"soft2")
    shared=dict(m.named_parameters())
    for variant in ("full","swa","hybrid","mean1","half2"):
        control=Recall(17,variant)
        assert sum(p.numel() for p in control.parameters())==sum(p.numel() for p in m.parameters())
        for key,param in control.named_parameters():
            if param.requires_grad:
                torch.testing.assert_close(param,shared[key],atol=0,rtol=0)


def test_frozen_probe_far_metric_and_factorized_scores():
    from gate2_encoder import evaluate_method, head_metrics
    c=ADAConfig(block_size=4,radius=0,compressor="soft2",rope=False,calibration=False)
    pos=torch.arange(16)[None]
    meta=prepare_layout(pos>=0,pos,pos*0,c)
    pool=Compressor(2,4,c)
    q,k,v=torch.randn(3,1,2,16,4)
    far=(pos[0,:,None]//4!=pos//4)
    zeros=q*0
    for name,kind in (("full","full"),("block_local","block_local"),("soft2","ada")):
        mask=dense_visibility(meta,kind)
        out,p,_=evaluate_method(zeros,k,v,name,pool,meta,mask,far)
        torch.testing.assert_close(p,torch.full_like(p,0. if kind=="block_local" else .75))
        torch.testing.assert_close(out,reference_attention(zeros,k,v,meta,kind,pool))
    out,p,_=evaluate_method(q,k,v,"soft2",pool,meta,dense_visibility(meta,"ada"),far)
    torch.testing.assert_close(out,reference_attention(q,k,v,meta,"ada",pool))
    metrics=head_metrics(out,out,p,p,p>.5)
    assert metrics["n"]==(p>.5).sum(-1)[0].tolist() and metrics["relative_l2"]==[0,0]


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(),reason="requires CUDA")
def test_partial_half2_compiled():
    torch.compiler.reset()
    from ada_attention.flex import prepare_mask, compiled_attention
    c=ADAConfig(block_size=64,radius=0,compressor="half2",rope=True)
    pos=torch.arange(150,device="cuda")[None]
    meta=prepare_layout(pos<145,pos,pos*0,c)
    pool=Compressor(2,64,c).cuda()
    q,k,v=torch.randn(3,1,2,150,64,device="cuda",dtype=torch.bfloat16)
    prepare_mask(meta,"ada")
    expected=reference_attention(q.float(),k.float(),v.float(),meta,compressor=pool)
    out=compiled_attention(q,k,v,meta,"ada",pool)
    assert (out.float()-expected).norm()/expected.norm()<.02 and out[:,:,145:].count_nonzero()==0
