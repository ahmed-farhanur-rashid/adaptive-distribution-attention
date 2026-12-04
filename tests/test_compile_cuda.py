import copy

import pytest
import torch

from ada_attention import ADAConfig, Attention, Compressor, prepare_layout, reference_attention
from ada_attention.flex import compiled_attention, prepare_mask

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(), reason="requires BF16 CUDA GPU")]


def check(name, actual, expected, errors, relative=.05, max_scaled=.06):
    x, y = actual.detach().float(), expected.detach().float()
    diff = x - y
    rel = (diff.norm() / y.norm().clamp_min(1e-8)).item()
    peak = diff.abs().max().item()
    scaled = peak / max(y.abs().max().item(), 1e-8)
    errors[name] = dict(relative_l2=rel, max_abs=peak, max_abs_over_peak=scaled)
    assert x.isfinite().all() and rel < relative and scaled < max_scaled, (name, errors[name])


def layout_for(c, n, mixed):
    pos = torch.arange(n, device="cuda").expand(2, -1)
    ids = torch.zeros_like(pos)
    valid = torch.ones_like(pos, dtype=torch.bool)
    if mixed:
        valid[0, -7:] = False
        valid[1] = False
        ids[0, :c.block_size] = 1
        pos = torch.where(ids == 0, pos - c.block_size, pos)
    return prepare_layout(valid, pos, ids, c)


@pytest.mark.parametrize("seed,n,tile", [(19, 253, 128), (37, 320, 64)])
def test_projected_cuda(seed, n, tile, parity_errors):
    torch.manual_seed(seed)
    c = ADAConfig(radius=0, tile_size=tile)
    layout = layout_for(c, n, True)
    prepare_mask(layout, "ada")
    base = torch.randn(3, 2, 2, n, 64, device="cuda", dtype=torch.bfloat16)
    # Independent FP32 oracle receives the exact same BF16 input values.
    params = torch.randn(2, 2, 2, n, device="cuda")
    pool = Compressor(2, 64, c).cuda()
    upstream = torch.randn_like(base[0])
    def run(optimized):
        core = compiled_attention if optimized else reference_attention
        q, k, v = [t.to(torch.bfloat16 if optimized else torch.float32).detach().requires_grad_() for t in base]
        a, bias = [t.detach().requires_grad_() for t in (params[0].sigmoid(), params[1])]
        p = copy.deepcopy(pool)
        y = core(q, k, v, layout, "ada", p, a, bias)
        g = torch.autograd.grad(y, (q, k, v, p.direction, p.raw_tau, a, bias), upstream.to(y.dtype))
        return (y, *g)
    expected, actual = run(False), run(True)
    for key, x, y in zip(("out", "q", "k", "v", "direction", "tau", "alpha", "bias"), actual, expected):
        check(f"{seed}_{key}", x, y, parity_errors)


@pytest.mark.parametrize("kind,name", [("ada", "soft2"), ("ada", "mean1"), ("swa", "mean1"),
                                       ("block_local", "mean1"), ("full", "mean1")])
def test_module_cuda(kind, name, parity_errors):
    c = ADAConfig(compressor=name, radius=1, window=128)
    layout = layout_for(c, 256, False)
    prepare_mask(layout, kind)
    ref = Attention(128, 2, c, kind).cuda()
    model = copy.deepcopy(ref)
    model.backend = "flex"
    # Capture the module as one graph. Subsequent optimizer steps reuse the graph.
    compiled = torch.compile(model, dynamic=False, fullgraph=True)
    x = torch.randn(2, 256, 128, device="cuda", requires_grad=True)
    g = torch.randn_like(x)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    y = ref(x, layout)
    (y * g).sum().backward()
    x.grad = None
    with torch.autocast("cuda", dtype=torch.bfloat16):
        z = compiled(x, layout)
    (z.float() * g).sum().backward()
    tag = f"{kind}_{name}"
    check(tag + "_out", z, y, parity_errors)
    for (key, p), oracle in zip(model.named_parameters(), ref.parameters()):
        check(tag + "_" + key, p.grad, oracle.grad, parity_errors, relative=.07, max_scaled=.08)
    optimizer.step()
    if kind == "ada" and name == "soft2":
        from torch._dynamo.utils import counters
        graphs = counters["stats"]["unique_graphs"]
        for _ in range(20):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = (compiled(x, layout).float() * g).mean()
            loss.backward()
            optimizer.step()
        assert loss.isfinite() and counters["stats"]["unique_graphs"] == graphs


@pytest.mark.parametrize("name,calibration", [("mean1", False), ("soft2", False), ("soft2", True)])
def test_inference_batch_one(name, calibration, parity_errors):
    c = ADAConfig(compressor=name, calibration=calibration)
    base = torch.arange(1024, device="cuda")[None]
    layout = prepare_layout(torch.ones_like(base, dtype=torch.bool), base, base * 0, c)
    ref = Attention(384, 6, c).cuda()
    model = copy.deepcopy(ref)
    model.backend = "flex"
    prepare_mask(layout, "ada")
    x = torch.randn(1, 1024, 384, device="cuda")
    with torch.no_grad():
        expected = ref(x, layout)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            actual = torch.compile(model, dynamic=False, fullgraph=True)(x, layout)
    check(f"inference_{name}_{calibration}", actual, expected, parity_errors)
