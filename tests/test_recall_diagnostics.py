import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from diagnose_recall import build, inputs, routing
from ada_attention import prepare_layout


def test_archived_episodes_match_generator_and_fresh_stream_is_distinct():
    from gate2_recall import sample
    rng = np.random.default_rng(98143)
    for (t, q, y, places), fresh in zip(inputs("pair_disjoint"), inputs("fresh_train"), strict=True):
        a, b, c, _, d, _ = sample(rng, "test")
        for actual, expected in zip((t,q,y,places), (a,b,c,d), strict=True):
            np.testing.assert_array_equal(actual, expected)
        assert not np.array_equal(t, fresh[0])


@pytest.mark.parametrize("arm", ["full", "mean1", "soft2", "soft2_calibrated"])
def test_routing_matches_original_and_conserves_source_mass(arm):
    model = build(arm)
    if arm == "soft2_calibrated":
        original = dict(build("soft2").named_parameters())
        for name, param in model.named_parameters():
            if name in original:
                torch.testing.assert_close(param, original[name], atol=0, rtol=0)
    attn = model.blocks[0].attention
    attn.backend = "reference"
    if attn.calibrate is not None:
        with torch.no_grad():
            attn.calibrate.weight.normal_(std=.03)
    x = torch.randn(2, 64, 64)
    pos = torch.arange(64).expand(2, -1)
    layout = prepare_layout(pos >= 0, pos, pos*0, model.config)
    q, t = torch.tensor([5,59]), torch.tensor([48,9])
    candidates = pos == t[:, None]
    expected = attn(x, layout)
    idx = torch.arange(2)
    v = attn.qkv(x).reshape(2, 64, 3, 2, -1)[:, :, 2].transpose(1, 2)
    for exact, forced in [(None,False)] + ([] if arm == "full" else [(t,False), (None,True)]):
        out, stats, source = routing(attn, x, layout, q, t, candidates, exact, forced)
        torch.testing.assert_close(source.sum(-1), torch.ones(2,2))
        reconstructed = attn.output((source[...,None]*v).sum(2).flatten(1))
        torch.testing.assert_close(out[idx, q], reconstructed)
        if exact is None and not forced:
            torch.testing.assert_close(out, expected)
        if forced:
            torch.testing.assert_close(stats["far_mass"], torch.full((2,2),.95))
        if exact is not None:
            assert stats["strongest_target_assignment"].count_nonzero() == 0
            assert (stats["target_value_mass"] > 0).all()
            # Unit raw scores imply every source, including the preserved token,
            # gets mass 1/N despite the extraction from its original slots.
            with torch.no_grad():
                attn.qkv.weight[:128].zero_()
                attn.qkv.bias[:128].zero_()
                if attn.calibrate is not None:
                    attn.calibrate.weight.zero_()
                    attn.calibrate.bias.zero_()
                    attn.calibrate.bias[:2].fill_(-100)
            _, _, uniform = routing(attn, x, layout, q, t, candidates, exact, False)
            torch.testing.assert_close(uniform, torch.full_like(uniform, 1/64))
