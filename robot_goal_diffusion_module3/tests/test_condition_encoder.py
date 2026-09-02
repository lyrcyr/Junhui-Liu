import torch

from robot_goal_diffusion_module3.src.models.condition_encoder import ConditionEncoder


def test_condition_encoder_shape():
    encoder = ConditionEncoder(input_dim=6, hist_len=50, tcn_feature_dim=128, condition_dim=6400)
    out = encoder(torch.randn(4, 50, 6))
    assert out.shape == (4, 6400)


def test_dynamic_hist_len():
    encoder = ConditionEncoder(input_dim=6, hist_len=20, tcn_feature_dim=16, condition_dim=320)
    out = encoder(torch.randn(2, 20, 6))
    assert out.shape == (2, 320)

