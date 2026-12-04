import io

import pytest
import torch
from torch.func import functional_call

from ada_attention import ADAConfig, Attention, Compressor, ada_attention, layer_schedule, prepare_layout, reference_attention
from ada_attention.masking import dense_visibility


def metadata(c, valid, ids=None, positions=None):
    valid = torch.as_tensor(valid, dtype=torch.bool)
    ids = torch.zeros_like(valid, dtype=torch.long) if ids is None else torch.as_tensor(ids)
    positions = torch.arange(valid.size(1)).expand_as(valid) if positions is None else positions
    return prepare_layout(valid, positions, ids, c)


@pytest.mark.parametrize("name", ["soft2", "mean1", "quadrature2"])
def test_conservation(name):
    c = ADAConfig(block_size=4, compressor=name)
    valid = torch.tensor([[True] * 6 + [False] * 6])
    k, v = torch.randn(2, 1, 3, 12, 6, dtype=torch.double)
    kc, vc, mass = Compressor(3, 6, c).double()(k, v, valid)
    torch.testing.assert_close(mass.sum(-1), valid.reshape(1, 3, 4).sum(-1)[:, None].expand(1, 3, 3).double())
    assert (mass[..., :2, :] > 0).all() and (mass[..., 2, :] == 0).all()
    for x, center in ((k, kc), (v, vc)):
        x = x.reshape(1, 3, 3, 4, 6)
        keep = valid.reshape(1, 1, 3, 4, 1)
        torch.testing.assert_close((mass[..., None] * center).sum(-2), (x * keep).sum(-2))
        if name != "quadrature2":
            low = x.masked_fill(~keep, torch.inf).amin(-2, keepdim=True)
            high = x.masked_fill(~keep, -torch.inf).amax(-2, keepdim=True)
            assert (((center >= low - 1e-12) & (center <= high + 1e-12)) | ~keep.any(-2, keepdim=True)).all()


@pytest.mark.parametrize("clip", [None, 4.0])
def test_quadrature_two_populations(clip):
    c = ADAConfig(block_size=32, compressor="quadrature2", gamma_clip=clip, rope=False)
    k = torch.zeros(1, 1, 32, 1, dtype=torch.double)
    k[:, :, -1] = 6
    v = k / 6
    pool = Compressor(1, 1, c).double()
    pool.direction.data.fill_(1)
    kc, vc, mass = pool(k, v, torch.ones(1, 32, dtype=torch.bool))
    y = ((kc.flatten() + mass.flatten().log()).softmax(0) * vc.flatten()).sum()
    exact = torch.exp(torch.tensor(6., dtype=torch.double)) / (31 + torch.exp(torch.tensor(6., dtype=torch.double)))
    if clip is None:
        torch.testing.assert_close(y, exact, atol=1e-12, rtol=0)
    else:
        assert (y - exact).abs() > 1e-3


@pytest.mark.parametrize("name", ["soft2", "mean1", "quadrature2"])
def test_homogeneous_and_mass_splitting(name):
    c = ADAConfig(block_size=4, radius=0, rope=False, calibration=False, compressor=name)
    layout = metadata(c, [[1] * 10])
    q, v = torch.randn(2, 1, 2, 10, 4, dtype=torch.double)
    k = torch.randn(1, 2, 3, 4, dtype=torch.double).repeat_interleave(4, dim=2)[:, :, :10]
    out = reference_attention(q, k, v, layout, compressor=Compressor(2, 4, c).double())
    torch.testing.assert_close(out, reference_attention(q, k, v, layout, "full"), atol=1e-12, rtol=0)


@pytest.mark.parametrize("alpha,expected", [(0., .0625), (1., .5)])
def test_original_region_cardinality(alpha, expected):
    c = ADAConfig(block_size=64, radius=0, rope=False)
    layout = metadata(c, [[1] * 1024])
    k = torch.zeros(1, 1, 1024, 1, dtype=torch.double)
    v = k.clone()
    v[:, :, :64] = 1
    out = reference_attention(k, k, v, layout, compressor=Compressor(1, 1, c).double(),
                              alpha=torch.full_like(k[..., 0], alpha))
    torch.testing.assert_close(out[:, :, :64], torch.full_like(out[:, :, :64], expected))


@pytest.mark.parametrize("n", [1, 3, 4, 8, 11])
def test_local_only_padding(n):
    c = ADAConfig(block_size=4, radius=3)
    layout = metadata(c, [[1] * n, [1] * (n // 2) + [0] * (n - n // 2), [0] * n])
    q, k, v = torch.randn(3, 3, 2, n, 4)
    out = reference_attention(q, k, v, layout, compressor=Compressor(2, 4, c),
                              alpha=torch.rand_like(q[..., 0]), far_bias=torch.rand_like(q[..., 0]))
    assert out.shape == q.shape and out.dtype == q.dtype
    torch.testing.assert_close(out, reference_attention(q, k, v, layout, "full"))
    assert (out.transpose(1, 2)[~layout.valid[:, :n]] == 0).all()


def test_masks_and_centers():
    c = ADAConfig(block_size=2, radius=1, window=4)
    layout = metadata(c, [[1] * 9])
    assert layout.centers.tolist() == [[.5, 2.5, 4.5, 6.5, 8.]]
    def visible(kind, i):
        return dense_visibility(layout, kind)[0, i].nonzero().flatten().tolist()
    assert visible("ada", 2) == [0, 1, 2, 3, 4, 5, 16, 17, 18, 19]
    assert visible("ada", 8) == [6, 7, 8, 10, 11, 12, 13, 14, 15]
    assert visible("ada", 9) == [0]
    assert visible("swa", 4) == [2, 3, 4, 5]
    assert visible("block_local", 5) == [2, 3, 4, 5, 6, 7]
    assert layout.local_count.tolist() == [[4, 6, 6, 5, 3]]
    assert (layout.local_count + layout.far_count == 9).all()


@pytest.mark.parametrize("kind", ["full", "swa", "ada", "block_local"])
def test_document_isolation_and_bidirectionality(kind):
    c = ADAConfig(block_size=2, radius=0, window=4)
    pos = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3]])
    layout = metadata(c, [[1] * 8], [[8] * 4 + [-5] * 4], pos)
    layer = Attention(8, 2, c, kind)
    x = torch.randn(1, 8, 8, requires_grad=True)
    y = layer(x, layout)
    y[0, 0].sum().backward(retain_graph=True)
    assert x.grad[:, 4:].count_nonzero() == 0 and x.grad[:, 1].abs().sum() > 0
    x.grad = None
    y[0, 1].sum().backward()
    assert x.grad[:, 0].abs().sum() > 0
    changed = x.detach().clone()
    changed[:, 4:] *= -17
    torch.testing.assert_close(y[:, :4], layer(changed, layout)[:, :4])
    assert layout.centers.tolist() == [[.5, 2.5, .5, 2.5]]
    with pytest.raises(ValueError, match="align"):
        metadata(c, [[1, 1]], [[1, 2]])


def test_position_translation_and_checkpoint():
    c = ADAConfig(block_size=2, radius=0, distance_clip=2)
    layer = Attention(8, 2, c).double()
    valid = [[1] * 7 + [0]]
    layout = metadata(c, valid)
    x = torch.randn(1, 8, 8, dtype=torch.double)
    y = layer(x, layout)
    translated = metadata(c, valid, positions=layout.positions + 733)
    torch.testing.assert_close(y, layer(x, translated), atol=1e-12, rtol=0)
    buf = io.BytesIO()
    torch.save({"weights": layer.state_dict(), "rng": torch.get_rng_state()}, buf)
    expected = torch.rand(4)
    buf.seek(0)
    state = torch.load(buf)
    restored = Attention(8, 2, c).double()
    restored.load_state_dict(state["weights"])
    torch.set_rng_state(state["rng"])
    torch.testing.assert_close(expected, torch.rand(4), atol=0, rtol=0)
    torch.testing.assert_close(y, restored(x, layout), atol=0, rtol=0)


@pytest.mark.parametrize("name", ["soft2", "quadrature2"])
def test_gradcheck(name):
    c = ADAConfig(block_size=3, radius=0, compressor=name, distance_clip=1)
    layout = metadata(c, [[1] * 7])
    model = Attention(4, 1, c).double()
    x = torch.randn(1, 7, 4, dtype=torch.double, requires_grad=True)
    params = dict(model.named_parameters())
    def run(x, *weights):
        return functional_call(model, dict(zip(params, weights)), (x, layout))
    assert torch.autograd.gradcheck(run, (x, *params.values()), fast_mode=True)


@pytest.mark.parametrize("name", ["soft2", "quadrature2", "mean1"])
def test_degenerate_bf16(name):
    c = ADAConfig(block_size=4, radius=0, compressor=name)
    layout = metadata(c, [[1] * 5 + [0] * 3, [0] * 8])
    q, k, v = torch.randn(3, 2, 2, 8, 4).bfloat16()
    q *= 30
    k[:, :, :4] = 0
    pool = Compressor(2, 4, c)
    expected = reference_attention(q.float(), k.float(), v.float(), layout, compressor=pool)
    q, k, v = (t.requires_grad_() for t in (q, k, v))
    out = reference_attention(q, k, v, layout, compressor=pool)
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out.float(), expected, atol=.04, rtol=.04)
    out.float().sum().backward()
    assert all(t.grad.isfinite().all() for t in (q, k, v, *pool.parameters()))


def test_api_and_schedules():
    c = ADAConfig(block_size=2)
    layout = metadata(c, [[1, 1]])
    x = torch.randn(1, 1, 2, 4)
    pool = Compressor(1, 4, c)
    y = ada_attention(x, x, x, valid=layout.valid, positions=layout.positions,
                      doc_ids=layout.docs, compressor=pool, config=c)
    torch.testing.assert_close(y, reference_attention(x, x, x, layout, "full"))
    assert layer_schedule("hybrid", 8) == ("swa", "swa", "full", "swa", "swa", "full", "swa", "swa")
    assert layer_schedule("hybrid_ada", 8) == ("ada",) * 7 + ("full",)
