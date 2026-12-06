from unittest.mock import patch

import pytest
import torch

from ada_attention import Attention, LayerSpec, MultiResolutionAttention, layer_layout
from ada_attention.pooling import Compressor


def case(spec, backend="reference", device="cpu", n=31, dim=32):
    p = torch.arange(n, device=device)[None]
    layout = layer_layout(spec, p != n - 2, p % 16, p // 16, backend=backend)
    return MultiResolutionAttention(dim, 2, spec, backend).to(device), layout


@pytest.mark.parametrize("mode,kind", [("min", "swa"), ("max", "full")])
def test_endpoints_and_no_compression(mode, kind):
    spec = LayerSpec(mode, 7, 4)
    m, layout = case(spec)
    other = Attention(32, 2, spec.config(), kind)
    other.load_state_dict(m.state_dict())
    x = torch.randn(1, 31, 32, requires_grad=True)
    with (
        patch.object(Compressor, "forward", side_effect=AssertionError),
        patch.object(Compressor, "soft_weights", side_effect=AssertionError),
    ):
        a = m(x, layout)
    b = other(x, layout)
    g = torch.randn_like(a)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    for aa, bb in zip(
        torch.autograd.grad(a, [x, *m.parameters()], g), torch.autograd.grad(b, [x, *other.parameters()], g)
    ):
        torch.testing.assert_close(aa, bb, rtol=0, atol=0)
    assert m.compressor is None


@pytest.mark.parametrize("mode", ["min", "mid", "max"])
def test_isolation_and_bidirectionality(mode):
    spec = LayerSpec(mode, 7, 4)
    m, layout = case(spec)
    x = torch.randn(1, 31, 32, requires_grad=True)
    out = m(x, layout)
    g = torch.autograd.grad(out[0, 6].sum(), x)[0]
    assert g[0, 5].norm() > 0 and g[0, 7].norm() > 0
    assert g[0, 16:].count_nonzero() == 0 and out[0, -2].count_nonzero() == 0


def test_mid_matches_old_at_equivalent_windows():
    spec = LayerSpec("mid", 12, 4)
    m, layout = case(spec)
    m.double()
    other = Attention(32, 2, spec.config(), "ada").double()
    other.load_state_dict(m.state_dict())
    x = torch.randn(1, 31, 32, dtype=torch.double, requires_grad=True)
    a, b = m(x, layout)[:, 2::4], other(x, layout)[:, 2::4]
    torch.testing.assert_close(a, b)
    g = torch.randn_like(a)
    for aa, bb in zip(
        torch.autograd.grad(a, [x, *m.parameters()], g), torch.autograd.grad(b, [x, *other.parameters()], g)
    ):
        torch.testing.assert_close(aa, bb)


@pytest.mark.parametrize("slots", [1, 2])
def test_boundary_membership_conservation_and_gradients(slots):
    from ada_attention.multires import sliding_mid

    spec = LayerSpec("mid", 5, 4, slots, False)
    m, layout = case(spec)
    q = torch.zeros(1, 2, 31, 16, dtype=torch.double)
    k = torch.randn_like(q)
    v = torch.randn_like(k, requires_grad=True)
    a = sliding_mid(q, k, v, layout, m.compressor, "reference")
    for j in range(31):
        if j == 29:
            continue
        valid = layout.valid[0, :31] & (layout.docs[0, :31] == layout.docs[0, j])
        torch.testing.assert_close(a[:, :, j], v[:, :, valid].mean(2))
    a.sum().backward()
    assert v.grad[:, :, 29].count_nonzero() == 0


def test_literal_recall_windows_collapse():
    from ada_attention.multires import execution_kind

    assert all(
        execution_kind(LayerSpec(mode, w), 128) == "full"
        for mode in ("min", "mid", "max")
        for w in (256, 512)
    )


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("mode", ["min", "mid", "max"])
def test_compiled_bf16_update(mode, parity_errors):
    torch.compiler.reset()
    torch.manual_seed(17)
    spec = LayerSpec(mode, 17, 8)
    # Cover packed rows, physical padding and both partial-window edges.
    m, layout = case(spec, "flex", "cuda", n=63, dim=64)
    other = MultiResolutionAttention(64, 2, spec, "reference").cuda()
    other.load_state_dict(m.state_dict())
    x = torch.randn(1, 63, 64, device="cuda", requires_grad=True)
    g = torch.randn_like(x)
    run = torch.compile(m, fullgraph=True, dynamic=False)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = run(x, layout)
    z = other(x, layout)

    def error(a, b):
        return (a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-6)

    output_error = error(y, z).item()
    assert output_error < 0.025
    grads = torch.autograd.grad(z, [x, *other.parameters()], g)
    y.backward(g)
    gradient_error = max(error(actual.grad, ref).item() for actual, ref in zip([x, *m.parameters()], grads))
    parity_errors[f"multires_{mode}"] = dict(
        output_relative_l2=output_error, worst_gradient_relative_l2=gradient_error
    )
    print(f"{mode}: relative L2 output={output_error:.6f}, worst gradient={gradient_error:.6f}")
    assert gradient_error < 0.095
    old = [p.clone() for p in m.parameters()]
    torch.optim.AdamW(m.parameters(), lr=0.001).step()
    assert all(torch.isfinite(p).all() and not torch.equal(p, v) for p, v in zip(m.parameters(), old))


@pytest.mark.parametrize("mode,w", [("min", 512), ("mid", 512), ("mid", 256), ("min", 256), ("max", 512)])
def test_literal_sparse_coordinates_match_compact(mode, w):
    torch.manual_seed(17)

    def layer(n, scale):
        spec = LayerSpec(mode, w // scale, 64 // scale, 2, False)
        pos = torch.arange(n)[None]
        valid = pos % (8 // scale) == 0
        return MultiResolutionAttention(16, 1, spec).double(), layer_layout(
            spec, valid, pos, pos * 0, backend="reference"
        )

    wide, wl = layer(1024, 1)
    small, sl = layer(128, 8)
    wide.load_state_dict(small.state_dict())
    x = torch.randn(1, 128, 16, dtype=torch.double, requires_grad=True)
    idx = torch.arange(128) * 8
    expanded = x.new_zeros(1, 1024, 16).index_copy(1, idx, x)
    a, b = small(x, sl), wide(expanded, wl)[:, idx]
    torch.testing.assert_close(a, b)
    g = torch.randn_like(a)
    for aa, bb in zip(
        torch.autograd.grad(a, [x, *small.parameters()], g),
        torch.autograd.grad(b, [x, *wide.parameters()], g),
    ):
        torch.testing.assert_close(aa, bb)


def test_mid_partial_random_against_per_query_oracle():
    """Explicitly pool only far members and enumerate raw local tokens."""
    import math
    from ada_attention.multires import sliding_mid
    from ada_attention.position import rotate

    spec = LayerSpec("mid", 7, 4)
    m, layout = case(spec, n=31, dim=16)
    pool = m.compressor.double()
    torch.manual_seed(4)
    q, k, v = torch.randn(3, 1, 2, 31, 8, dtype=torch.double, requires_grad=True).unbind()
    got = sliding_mid(q, k, v, layout, pool, "reference")
    padded = torch.nn.functional.pad(k, (0, 0, 0, 1))
    basis = torch.eye(4, dtype=k.dtype).repeat(8, 2).expand_as(padded)
    _, coeff, masses = pool(padded, basis, layout.valid)
    assignment = coeff[..., :4] * masses[..., None]
    cases = [0, 6, 13, 16, 21, 30]
    qr, kr = rotate(q, layout.positions[:, :31]), rotate(k, layout.positions[:, :31])
    expected = []
    for i in cases:
        keys, values, logs = [], [], []
        for block in range(8):
            far = []
            for j in range(block * 4, min(block * 4 + 4, 31)):
                if not layout.valid[0, j] or layout.docs[0, j] != layout.docs[0, i]:
                    continue
                if i - 3 <= j <= i + 3:
                    keys.append(kr[:, :, j])
                    values.append(v[:, :, j])
                    logs.append(q.new_zeros(1, 2))
                else:
                    far.append(j)
            if far:
                for slot in range(2):
                    w = assignment[:, :, block, slot, [j % 4 for j in far]]
                    mass = w.sum(-1)
                    a = w[..., None] / mass[..., None, None]
                    key = (a * k[:, :, far]).sum(2)
                    keys.append(rotate(key.unsqueeze(2), layout.centers[:, block : block + 1]).squeeze(2))
                    values.append((a * v[:, :, far]).sum(2))
                    logs.append(mass.log())
        score = (qr[:, :, i, None] * torch.stack(keys, 2)).sum(-1) / math.sqrt(8) + torch.stack(logs, 2)
        expected.append((score.softmax(-1)[..., None] * torch.stack(values, 2)).sum(2))
    ref = torch.stack(expected, 2)
    got = got[:, :, cases]
    torch.testing.assert_close(got, ref)
    g = torch.randn_like(ref)
    for a, b in zip(
        torch.autograd.grad(got, (q, k, v, *pool.parameters()), g),
        torch.autograd.grad(ref, (q, k, v, *pool.parameters()), g),
    ):
        torch.testing.assert_close(a, b)
