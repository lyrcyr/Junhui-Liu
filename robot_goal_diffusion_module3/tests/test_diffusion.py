import inspect

import torch
import torch.nn.functional as F

from robot_goal_diffusion_module3.src.models.conditional_unet1d import ConditionalUnet1D
from robot_goal_diffusion_module3.src.models.robot_goal_diffusion import GaussianDiffusion1D, build_beta_schedule


def test_mse_only():
    source = inspect.getsource(GaussianDiffusion1D.p_losses)
    assert "F.mse_loss(pred_x0, target_x0)" in source
    forbidden = ["smooth", "endpoint", "jerk", "goal loss", "acceleration"]
    assert not any(term in source for term in forbidden)


def test_diffusion_backward_and_ddim():
    denoiser = ConditionalUnet1D(
        input_dim=3,
        global_cond_dim=32,
        diffusion_step_embed_dim=16,
        down_dims=[16, 32],
        n_groups=4,
    )
    diffusion = GaussianDiffusion1D(denoiser, build_beta_schedule(8), prediction_type="x0")
    target_x0 = torch.randn(2, 12, 3)
    cond = torch.randn(2, 32)
    t = torch.randint(0, diffusion.timesteps, (2,))
    loss, pred_x0 = diffusion.p_losses(target_x0, cond, t)
    assert torch.allclose(loss, F.mse_loss(pred_x0, target_x0))
    loss.backward()
    sample = diffusion.ddim_sample(cond, horizon=12, traj_dim=3, steps=1, eta=0.0)
    assert sample.shape == (2, 12, 3)

