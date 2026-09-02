import torch
import torch.nn as nn

from .temporal_block import SimpleTCN


class ConditionEncoder(nn.Module):
    """Encodes [delta robot TCP, GT goal - robot TCP] per history step."""

    def __init__(self, input_dim=6, hist_len=50, tcn_feature_dim=128, condition_dim=None):
        super().__init__()
        self.input_dim = int(input_dim)
        self.hist_len = int(hist_len)
        self.tcn_feature_dim = int(tcn_feature_dim)
        self.condition_dim = int(condition_dim or self.hist_len * self.tcn_feature_dim)
        expected = self.hist_len * self.tcn_feature_dim
        if self.condition_dim != expected:
            raise ValueError(f"condition_dim must equal hist_len*tcn_feature_dim={expected}")
        self.tcn = SimpleTCN(
            in_ch=self.input_dim,
            channels=(self.tcn_feature_dim, self.tcn_feature_dim),
            kernel_size=3,
        )
        self.norm = nn.LayerNorm(self.tcn_feature_dim)

    def forward(self, condition_input: torch.Tensor, return_diagnostics: bool = False):
        if condition_input.ndim != 3:
            raise ValueError(f"Expected condition_input [B,H,6], got {condition_input.shape}")
        if condition_input.shape[1] != self.hist_len:
            raise ValueError(f"Expected history length {self.hist_len}, got {condition_input.shape[1]}")
        if condition_input.shape[-1] != self.input_dim:
            raise ValueError(f"Expected input_dim {self.input_dim}, got {condition_input.shape[-1]}")
        features_seq = self.tcn(condition_input.transpose(1, 2)).transpose(1, 2)
        features_seq = self.norm(features_seq)
        features = features_seq.reshape(condition_input.shape[0], -1)
        if not return_diagnostics:
            return features
        return features, {"features_seq": features_seq.detach(), "features": features.detach()}

