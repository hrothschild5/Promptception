import torch


def test_smoke():
    x = torch.zeros(2, 3)
    assert x.shape == (2, 3)