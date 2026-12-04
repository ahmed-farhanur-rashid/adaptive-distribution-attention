import pytest
import torch


@pytest.fixture(autouse=True)
def reproducible():
    torch.manual_seed(17)
    torch.set_num_threads(1)
