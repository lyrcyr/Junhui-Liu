from typing import Union, Optional, Sequence

import torch
import torch.nn as nn
import einops

from .conv1d_components import Downsample1d, Upsample1d, Conv1dBlock
from .positional_embedding import SinusoidalPosEmb


class ConditionalResidualBlock1D(nn.Module):
    """
    Conditional residual block with FiLM-style modulation.

    x:
        [B, C, H]

    cond:
        [B, cond_dim]
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        cond_dim: int,
        kernel_size: int = 3,
        n_groups: int = 8,
        cond_predict_scale: bool = False
    ):
        super().__init__()

        self.blocks = nn.ModuleList([
            Conv1dBlock(
                inp_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                n_groups=n_groups
            ),
            Conv1dBlock(
                inp_channels=out_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                n_groups=n_groups
            )
        ])

        self.cond_predict_scale = cond_predict_scale
        self.out_channels = out_channels

        if cond_predict_scale:
            cond_channels = out_channels * 2
        else:
            cond_channels = out_channels

        self.cond_encoder = nn.Sequential(
            nn.Mish(),
            nn.Linear(cond_dim, cond_channels)
        )

        if in_channels != out_channels:
            self.residual_conv = nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size=1
            )
        else:
            self.residual_conv = nn.Identity()

    def forward(self, x, cond):
        out = self.blocks[0](x)

        embed = self.cond_encoder(cond)

        if self.cond_predict_scale:
            embed = embed.view(
                embed.shape[0],
                2,
                self.out_channels,
                1
            )
            scale = embed[:, 0]
            bias = embed[:, 1]
            out = scale * out + bias
        else:
            embed = embed.unsqueeze(-1)
            out = out + embed

        out = self.blocks[1](out)
        out = out + self.residual_conv(x)

        return out


class ConditionalUnet1D(nn.Module):
    """
    1D Conditional U-Net for trajectory diffusion.

    Input:
        sample:
            [B, H, input_dim]
            noisy future trajectory

        timestep:
            [B] or int
            diffusion step

        global_cond:
            [B, global_cond_dim]
            condition representation from condition encoder

        local_cond:
            [B, H, local_cond_dim], optional

    Output:
        [B, H, input_dim]
        predicted clean trajectory x0
    """

    def __init__(
        self,
        input_dim: int,
        local_cond_dim: Optional[int] = None,
        global_cond_dim: Optional[int] = None,
        diffusion_step_embed_dim: int = 128,
        down_dims: Sequence[int] = (128, 256, 512),
        kernel_size: int = 3,
        n_groups: int = 8,
        cond_predict_scale: bool = True
    ):
        super().__init__()

        self.input_dim = input_dim
        self.local_cond_dim = local_cond_dim
        self.global_cond_dim = global_cond_dim

        all_dims = [input_dim] + list(down_dims)
        start_dim = down_dims[0]

        diffusion_step_encoder = nn.Sequential(
            SinusoidalPosEmb(diffusion_step_embed_dim),
            nn.Linear(diffusion_step_embed_dim, diffusion_step_embed_dim * 4),
            nn.Mish(),
            nn.Linear(diffusion_step_embed_dim * 4, diffusion_step_embed_dim)
        )

        cond_dim = diffusion_step_embed_dim

        if global_cond_dim is not None:
            cond_dim += global_cond_dim

        in_out = list(zip(all_dims[:-1], all_dims[1:]))

        self.local_cond_encoder = None

        if local_cond_dim is not None:
            _, dim_out = in_out[0]

            self.local_cond_encoder = nn.ModuleList([
                ConditionalResidualBlock1D(
                    in_channels=local_cond_dim,
                    out_channels=dim_out,
                    cond_dim=cond_dim,
                    kernel_size=kernel_size,
                    n_groups=n_groups,
                    cond_predict_scale=cond_predict_scale
                ),
                ConditionalResidualBlock1D(
                    in_channels=local_cond_dim,
                    out_channels=dim_out,
                    cond_dim=cond_dim,
                    kernel_size=kernel_size,
                    n_groups=n_groups,
                    cond_predict_scale=cond_predict_scale
                )
            ])

        mid_dim = all_dims[-1]

        self.mid_modules = nn.ModuleList([
            ConditionalResidualBlock1D(
                in_channels=mid_dim,
                out_channels=mid_dim,
                cond_dim=cond_dim,
                kernel_size=kernel_size,
                n_groups=n_groups,
                cond_predict_scale=cond_predict_scale
            ),
            ConditionalResidualBlock1D(
                in_channels=mid_dim,
                out_channels=mid_dim,
                cond_dim=cond_dim,
                kernel_size=kernel_size,
                n_groups=n_groups,
                cond_predict_scale=cond_predict_scale
            )
        ])

        down_modules = nn.ModuleList([])

        for ind, (dim_in, dim_out) in enumerate(in_out):
            is_last = ind >= len(in_out) - 1

            down_modules.append(
                nn.ModuleList([
                    ConditionalResidualBlock1D(
                        in_channels=dim_in,
                        out_channels=dim_out,
                        cond_dim=cond_dim,
                        kernel_size=kernel_size,
                        n_groups=n_groups,
                        cond_predict_scale=cond_predict_scale
                    ),
                    ConditionalResidualBlock1D(
                        in_channels=dim_out,
                        out_channels=dim_out,
                        cond_dim=cond_dim,
                        kernel_size=kernel_size,
                        n_groups=n_groups,
                        cond_predict_scale=cond_predict_scale
                    ),
                    Downsample1d(dim_out) if not is_last else nn.Identity()
                ])
            )

        up_modules = nn.ModuleList([])

        reversed_in_out = list(reversed(in_out))

        for ind, (dim_in, dim_out) in enumerate(reversed_in_out):
            is_last = ind >= len(reversed_in_out) - 1
            block_out_dim = start_dim if is_last else dim_in

            up_modules.append(
                nn.ModuleList([
                    ConditionalResidualBlock1D(
                        in_channels=dim_out * 2,
                        out_channels=block_out_dim,
                        cond_dim=cond_dim,
                        kernel_size=kernel_size,
                        n_groups=n_groups,
                        cond_predict_scale=cond_predict_scale
                    ),
                    ConditionalResidualBlock1D(
                        in_channels=block_out_dim,
                        out_channels=block_out_dim,
                        cond_dim=cond_dim,
                        kernel_size=kernel_size,
                        n_groups=n_groups,
                        cond_predict_scale=cond_predict_scale
                    ),
                    Upsample1d(block_out_dim) if not is_last else nn.Identity()
                ])
            )

        self.diffusion_step_encoder = diffusion_step_encoder
        self.down_modules = down_modules
        self.up_modules = up_modules

        self.final_conv = nn.Sequential(
            Conv1dBlock(
                inp_channels=start_dim,
                out_channels=start_dim,
                kernel_size=kernel_size,
                n_groups=n_groups
            ),
            nn.Conv1d(
                in_channels=start_dim,
                out_channels=input_dim,
                kernel_size=1
            )
        )

    def forward(
        self,
        sample: torch.Tensor,
        timestep: Union[torch.Tensor, float, int],
        local_cond: Optional[torch.Tensor] = None,
        global_cond: Optional[torch.Tensor] = None,
        **kwargs
    ):
        """
        sample:
            [B, H, input_dim]

        timestep:
            [B] or scalar

        local_cond:
            [B, H, local_cond_dim]

        global_cond:
            [B, global_cond_dim]
        """

        x = einops.rearrange(sample, "b h c -> b c h")

        if not torch.is_tensor(timestep):
            timestep = torch.tensor(
                [timestep],
                dtype=torch.long,
                device=x.device
            )
        elif timestep.ndim == 0:
            timestep = timestep[None].to(x.device)
        else:
            timestep = timestep.to(x.device)

        timestep = timestep.expand(x.shape[0])

        global_feature = self.diffusion_step_encoder(timestep)

        if global_cond is not None:
            if global_cond.ndim != 2:
                raise ValueError(
                    f"Expected global_cond to have shape [B, global_cond_dim], "
                    f"got {global_cond.shape}"
                )
            if global_cond.shape[0] != x.shape[0]:
                raise ValueError(
                    f"Expected global_cond batch size {x.shape[0]}, "
                    f"got {global_cond.shape[0]}"
                )
            if self.global_cond_dim is not None and global_cond.shape[-1] != self.global_cond_dim:
                raise ValueError(
                    f"Expected global_cond last dimension {self.global_cond_dim}, "
                    f"got {global_cond.shape[-1]}"
                )
            global_feature = torch.cat(
                [global_feature, global_cond],
                dim=-1
            )

        h_local = []

        if local_cond is not None:
            assert self.local_cond_encoder is not None, \
                "local_cond_dim must be provided when using local_cond."

            local_cond = einops.rearrange(local_cond, "b h c -> b c h")

            local_resnet_down, local_resnet_up = self.local_cond_encoder

            local_down = local_resnet_down(local_cond, global_feature)
            local_up = local_resnet_up(local_cond, global_feature)

            h_local.append(local_down)
            h_local.append(local_up)

        h = []

        for idx, (resnet, resnet2, downsample) in enumerate(self.down_modules):
            x = resnet(x, global_feature)

            if idx == 0 and len(h_local) > 0:
                x = x + h_local[0]

            x = resnet2(x, global_feature)
            h.append(x)
            x = downsample(x)

        for mid_module in self.mid_modules:
            x = mid_module(x, global_feature)

        for idx, (resnet, resnet2, upsample) in enumerate(self.up_modules):
            skip = h.pop()

            if x.shape[-1] != skip.shape[-1]:
                min_len = min(x.shape[-1], skip.shape[-1])
                x = x[..., :min_len]
                skip = skip[..., :min_len]

            x = torch.cat([x, skip], dim=1)
            x = resnet(x, global_feature)

            if idx == len(self.up_modules) - 1 and len(h_local) > 0:
                if x.shape[-1] == h_local[1].shape[-1]:
                    x = x + h_local[1]

            x = resnet2(x, global_feature)
            x = upsample(x)

        x = self.final_conv(x)
        x = einops.rearrange(x, "b c h -> b h c")

        return x
