import torch


def diffusion_x_loss(pred_x0, true_x0):
    """MSE objective for direct clean-sample (x0) prediction."""
    return torch.mean((pred_x0 - true_x0) ** 2)
