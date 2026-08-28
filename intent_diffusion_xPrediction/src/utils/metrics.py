import torch


def mse(pred, target):
    return torch.mean((pred - target) ** 2)


def rmse(pred, target):
    return torch.sqrt(mse(pred, target))


def ade(pred, target):
    return torch.linalg.norm(pred - target, dim=-1).mean()


def fde(pred, target):
    return torch.linalg.norm(pred[:, -1] - target[:, -1], dim=-1).mean()
