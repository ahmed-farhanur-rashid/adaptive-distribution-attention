"""Identify the actual runtime and exercise BF16 matmul + backward."""
import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path

import torch


def environment():
    data = dict(python=platform.python_version(), torch=torch.__version__,
                cuda_build=torch.version.cuda, triton=version("triton"),
                cuda_available=torch.cuda.is_available())
    if data["cuda_available"]:
        device = torch.cuda.get_device_properties(0)
        data.update(gpu=device.name, capability=[device.major, device.minor],
                    total_memory=device.total_memory, properties=str(device),
                    bf16=torch.cuda.is_bf16_supported())
        x = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        (x @ x.T).float().mean().backward()
        data["bf16_backward_finite"] = bool(x.grad.isfinite().all())
        if not data["bf16_backward_finite"]:
            raise RuntimeError("BF16 matmul backward failed")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(environment(), indent=2)
    print(report)
    if args.output:
        args.output.write_text(report + "\n")
