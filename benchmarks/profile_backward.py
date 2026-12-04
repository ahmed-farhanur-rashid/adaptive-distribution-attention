"""Attribute the measured backward gap to GPU kernels at one fixed Gate 1 shape."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import subprocess

import torch
from torch.profiler import ProfilerActivity, profile

from ada_attention import Attention, prepare_layout
from ada_attention.flex import prepare_mask
from bench_attention import spec


def profile_case(variant, n, b, heads):
    torch.manual_seed(17)
    c, _ = spec(variant, 1, 128)
    pos = torch.arange(n, device="cuda").expand(b, -1)
    layout = prepare_layout(torch.ones_like(pos, dtype=torch.bool), pos, torch.zeros_like(pos), c)
    prepare_mask(layout, "ada")
    x = torch.randn(b, n, heads * 64, device="cuda")
    grad = torch.randn_like(x, dtype=torch.bfloat16)
    model = Attention(heads * 64, heads, c, "ada", "flex").cuda()
    run = torch.compile(model, fullgraph=True, dynamic=False)
    def forward():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return run(x, layout)
    for _ in range(10):
        model.zero_grad(set_to_none=True)
        forward().backward(grad)
    outputs = [forward() for _ in range(3)]
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
        for out in outputs:
            model.zero_grad(set_to_none=True)
            out.backward(grad)
        torch.cuda.synchronize()
    totals = defaultdict(float)
    for event in trace.events():
        if event.device_type == torch.autograd.DeviceType.CUDA:
            totals[event.name] += event.device_time_total / len(outputs)
    total = sum(totals.values())
    top = sorted(totals, key=totals.get, reverse=True)[:12]
    return dict(total_kernel_us=total, top_kernels=[
        dict(name=k, mean_backward_us=totals[k], fraction=totals[k] / total) for k in top])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--variants", nargs="+", default=["mean1", "soft2", "calibrated"],
                   choices=["mean1", "soft2", "calibrated", "factorized", "factorized_calibrated",
                            "threshold", "threshold_factorized"])
    args = p.parse_args()
    result = dict(git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  shape=[2, 6, 2048, 64], gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  precision="BF16 autocast, FP32 parameters", seed=17, warmup=10, profiled_backwards=3)
    result["variants"] = {v: profile_case(v, 2048, 2, 6) for v in args.variants}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
