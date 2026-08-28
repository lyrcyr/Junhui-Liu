import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import weight_norm


class Chomp1d(nn.Module):
    def __init__(self, chomp_size):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        if self.chomp_size == 0:
            return x.contiguous()
        return x[:, :, :-self.chomp_size].contiguous()


class TemporalBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, dilation=1):
        super().__init__()

        padding = (kernel_size - 1) * dilation

        self.conv1 = nn.Conv1d(
            in_ch,
            out_ch,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=padding
        )

        self.conv2 = nn.Conv1d(
            out_ch,
            out_ch,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=padding
        )

        self.relu = nn.ReLU()
        self.residual = nn.Conv1d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        """
        x: [B, C, T]
        """
        out = self.relu(self.conv1(x))
        out = out[:, :, :x.size(-1)]

        out = self.relu(self.conv2(out))
        out = out[:, :, :x.size(-1)]

        return out + self.residual(x)


class SimpleTCN(nn.Module):
    def __init__(self, in_ch, channels=(128, 128), kernel_size=3):
        super().__init__()

        layers = []
        prev_ch = in_ch

        for i, ch in enumerate(channels):
            dilation = 2 ** i
            layers.append(
                TemporalBlock(
                    in_ch=prev_ch,
                    out_ch=ch,
                    kernel_size=kernel_size,
                    dilation=dilation
                )
            )
            prev_ch = ch

        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class TCNBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, dilation=1, dropout=0.1):
        super().__init__()

        padding = (kernel_size - 1) * dilation

        self.net = nn.Sequential(
            weight_norm(
                nn.Conv1d(
                    in_ch,
                    out_ch,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    padding=padding,
                )
            ),
            Chomp1d(padding),
            nn.ReLU(),
            nn.Dropout(dropout),
            weight_norm(
                nn.Conv1d(
                    out_ch,
                    out_ch,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    padding=padding,
                )
            ),
            Chomp1d(padding),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.residual = (
            nn.Conv1d(in_ch, out_ch, kernel_size=1)
            if in_ch != out_ch
            else nn.Identity()
        )
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.net(x) + self.residual(x))


class TCN(nn.Module):
    def __init__(self, in_ch, channels=(128, 128), kernel_size=3, dropout=0.1):
        super().__init__()

        layers = []
        prev_ch = in_ch

        for i, ch in enumerate(channels):
            dilation = 2 ** i
            layers.append(
                TCNBlock(
                    in_ch=prev_ch,
                    out_ch=ch,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    dropout=dropout,
                )
            )
            prev_ch = ch

        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)
