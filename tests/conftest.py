import pytest
import torch


@pytest.fixture(autouse=True)
def reproducible():
    torch.manual_seed(17)
    torch.set_num_threads(1)


def pytest_addoption(parser):
    parser.addoption("--parity-json", help="write measured CUDA errors after successful tests")


@pytest.fixture(scope="session")
def parity_errors(request):
    import json
    from pathlib import Path

    errors = {}
    yield errors
    path = request.config.getoption("--parity-json")
    if path:
        Path(path).write_text(json.dumps(errors, indent=2) + "\n")
