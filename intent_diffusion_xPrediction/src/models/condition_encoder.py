import torch
import torch.nn as nn

from .tcn import SimpleTCN


class ConditionEncoder(nn.Module):
    """
    Condition encoder.

    Input:
        F: [B, N, force_dim]
           Past interaction force sequence.

        dF: [B, N, force_dim]
           Past force-delta sequence.

    Output:
        c: [B, global_cond_dim]
           Global condition vector for the diffusion U-Net.
    """

    def __init__(
        self,
        force_dim: int,
        traj_dim: int,
        tcn_feature_dim: int = 128,
        reduced_feature_dim: int = 1280,
        condition_dim: int = 1280,
        hist_len: int = 10,
        pred_len: int = 20,
    ):
        super().__init__()

        self.force_dim = force_dim
        self.traj_dim = traj_dim
        self.condition_dim = condition_dim
        self.tcn_feature_dim = tcn_feature_dim
        self.reduced_feature_dim = reduced_feature_dim
        self.hist_len = hist_len
        self.pred_len = pred_len
        self.sequence_dim = 2 * force_dim
        self.flattened_tcn_dim = hist_len * tcn_feature_dim

        if condition_dim != self.flattened_tcn_dim:
            raise ValueError(
                f"condition_dim must equal hist_len * tcn_feature_dim = "
                f"{self.flattened_tcn_dim}, "
                f"got {condition_dim}."
            )

        self.tcn = SimpleTCN(
            in_ch=self.sequence_dim,
            channels=(tcn_feature_dim, tcn_feature_dim),
            kernel_size=3,
        )
        self.norm = nn.LayerNorm(tcn_feature_dim)

    def forward(
        self,
        F: torch.Tensor,
        dF: torch.Tensor,
        return_diagnostics: bool = False,
    ):
        """
        F:
            [B, N, force_dim]

        dF:
            [B, N, force_dim], past force delta

        return:
            c: [B, condition_dim]
        """

        if F.ndim != 3:
            raise ValueError(f"Expected F to have shape [B, N, force_dim], got {F.shape}")

        if dF.ndim != 3:
            raise ValueError(f"Expected dF to have shape [B, N, force_dim], got {dF.shape}")

        if F.shape[-1] != self.force_dim:
            raise ValueError(
                f"Expected F last dimension = {self.force_dim}, got {F.shape[-1]}"
            )

        if dF.shape[-1] != self.force_dim:
            raise ValueError(
                f"Expected dF last dimension = {self.force_dim}, got {dF.shape[-1]}"
            )

        if F.shape[1] != self.hist_len:
            raise ValueError(
                f"Expected history length = {self.hist_len}, got {F.shape[1]}"
            )

        if dF.shape[:2] != F.shape[:2]:
            raise ValueError(
                "F and dF must have the same batch and history dimensions, "
                f"got F {F.shape}, dF {dF.shape}."
            )

        sequence = torch.cat([F, dF], dim=-1)
        features = self.tcn(sequence.transpose(1, 2)).transpose(1, 2)
        features = self.norm(features).reshape(F.shape[0], -1)

        diagnostics = None
        if return_diagnostics:
            diagnostics = {
                "features": features.detach(),
            }

        if not return_diagnostics:
            return features
        return features, diagnostics
