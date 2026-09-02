import torch


def deltas_to_relative_positions(delta):
    return torch.cumsum(delta, dim=-2)

