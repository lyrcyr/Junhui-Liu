import torch

from robot_goal_diffusion_module3.src.models.conditional_unet1d import ConditionalUnet1D


def test_model_output_shape():
    model = ConditionalUnet1D(
        input_dim=3,
        global_cond_dim=6400,
        diffusion_step_embed_dim=128,
        down_dims=[128, 256, 512],
    )
    sample = torch.randn(2, 60, 3)
    t = torch.randint(0, 100, (2,))
    cond = torch.randn(2, 6400)
    out = model(sample, t, cond)
    assert out.shape == (2, 60, 3)

