from typing import Optional, Sequence, Union

import torch
import torch.nn as nn

from .conv1d_components import Conv1dBlock, Downsample1d, Upsample1d
from .positional_embedding import SinusoidalPosEmb


class ConditionalResidualBlock1D(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        cond_dim,
        kernel_size=3,
        n_groups=8,
        cond_predict_scale=True,
    ):
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                Conv1dBlock(in_channels, out_channels, kernel_size, n_groups),
                Conv1dBlock(out_channels, out_channels, kernel_size, n_groups),
            ]
        )
        self.cond_predict_scale = cond_predict_scale
        self.out_channels = out_channels
        cond_channels = out_channels * 2 if cond_predict_scale else out_channels
        self.cond_encoder = nn.Sequential(nn.Mish(), nn.Linear(cond_dim, cond_channels))
        self.residual_conv = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x, cond):
        out = self.blocks[0](x)
        embed = self.cond_encoder(cond)
        if self.cond_predict_scale:
            embed = embed.view(embed.shape[0], 2, self.out_channels, 1)
            out = embed[:, 0] * out + embed[:, 1]
        else:
            out = out + embed.unsqueeze(-1)
        out = self.blocks[1](out)
        return out + self.residual_conv(x)


class ConditionalUnet1D(nn.Module):
    """1D U-Net that predicts clean future delta trajectory x0."""

    def __init__(
        self,
        input_dim: int,
        global_cond_dim: Optional[int] = None,
        diffusion_step_embed_dim: int = 128,
        down_dims: Sequence[int] = (128, 256, 512),
        kernel_size: int = 3,
        n_groups: int = 8,
        cond_predict_scale: bool = True,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.global_cond_dim = global_cond_dim
        all_dims = [input_dim] + list(down_dims)
        start_dim = down_dims[0]
        self.diffusion_step_encoder = nn.Sequential(
            SinusoidalPosEmb(diffusion_step_embed_dim),
            nn.Linear(diffusion_step_embed_dim, diffusion_step_embed_dim * 4),
            nn.Mish(),
            nn.Linear(diffusion_step_embed_dim * 4, diffusion_step_embed_dim),
        )
        cond_dim = diffusion_step_embed_dim + (global_cond_dim or 0)
        in_out = list(zip(all_dims[:-1], all_dims[1:]))
        self.down_modules = nn.ModuleList()
        for ind, (dim_in, dim_out) in enumerate(in_out):
            is_last = ind >= len(in_out) - 1
            self.down_modules.append(
                nn.ModuleList(
                    [
                        ConditionalResidualBlock1D(
                            dim_in, dim_out, cond_dim, kernel_size, n_groups, cond_predict_scale
                        ),
                        ConditionalResidualBlock1D(
                            dim_out, dim_out, cond_dim, kernel_size, n_groups, cond_predict_scale
                        ),
                        Downsample1d(dim_out) if not is_last else nn.Identity(),
                    ]
                )
            )
        mid_dim = all_dims[-1]
        self.mid_modules = nn.ModuleList(
            [
                ConditionalResidualBlock1D(
                    mid_dim, mid_dim, cond_dim, kernel_size, n_groups, cond_predict_scale
                ),
                ConditionalResidualBlock1D(
                    mid_dim, mid_dim, cond_dim, kernel_size, n_groups, cond_predict_scale
                ),
            ]
        )
        self.up_modules = nn.ModuleList()
        for ind, (dim_in, dim_out) in enumerate(reversed(in_out)):
            is_last = ind >= len(in_out) - 1
            block_out_dim = start_dim if is_last else dim_in
            self.up_modules.append(
                nn.ModuleList(
                    [
                        ConditionalResidualBlock1D(
                            dim_out * 2,
                            block_out_dim,
                            cond_dim,
                            kernel_size,
                            n_groups,
                            cond_predict_scale,
                        ),
                        ConditionalResidualBlock1D(
                            block_out_dim,
                            block_out_dim,
                            cond_dim,
                            kernel_size,
                            n_groups,
                            cond_predict_scale,
                        ),
                        Upsample1d(block_out_dim) if not is_last else nn.Identity(),
                    ]
                )
            )
        self.final_conv = nn.Sequential(
            Conv1dBlock(start_dim, start_dim, kernel_size, n_groups),
            nn.Conv1d(start_dim, input_dim, kernel_size=1),
        )

    def forward(
        self,
        sample: torch.Tensor,
        timestep: Union[torch.Tensor, int],
        global_cond: Optional[torch.Tensor] = None,
    ):
        x = sample.transpose(1, 2)
        if not torch.is_tensor(timestep):
            timestep = torch.tensor([timestep], dtype=torch.long, device=x.device)
        elif timestep.ndim == 0:
            timestep = timestep[None].to(x.device)
        else:
            timestep = timestep.to(x.device)
        timestep = timestep.expand(x.shape[0])
        cond = self.diffusion_step_encoder(timestep)
        if global_cond is not None:
            if global_cond.ndim != 2:
                raise ValueError(f"Expected global_cond [B,C], got {global_cond.shape}")
            cond = torch.cat([cond, global_cond], dim=-1)

        skips = []
        for resnet, resnet2, downsample in self.down_modules:
            x = resnet(x, cond)
            x = resnet2(x, cond)
            skips.append(x)
            x = downsample(x)
        for module in self.mid_modules:
            x = module(x, cond)
        for resnet, resnet2, upsample in self.up_modules:
            skip = skips.pop()
            if x.shape[-1] != skip.shape[-1]:
                min_len = min(x.shape[-1], skip.shape[-1])
                x = x[..., :min_len]
                skip = skip[..., :min_len]
            x = torch.cat([x, skip], dim=1)
            x = resnet(x, cond)
            x = resnet2(x, cond)
            x = upsample(x)
        x = self.final_conv(x)
        x = x.transpose(1, 2)
        if x.shape[1] != sample.shape[1]:
            x = x[:, : sample.shape[1]]
        return x

