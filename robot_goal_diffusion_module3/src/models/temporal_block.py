import torch.nn as nn


class TemporalBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, dilation=1):
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, dilation=dilation, padding=padding)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, dilation=dilation, padding=padding)
        self.relu = nn.ReLU()
        self.residual = nn.Conv1d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        out = self.relu(self.conv1(x))
        out = out[:, :, : x.size(-1)]
        out = self.relu(self.conv2(out))
        out = out[:, :, : x.size(-1)]
        return out + self.residual(x)


class SimpleTCN(nn.Module):
    def __init__(self, in_ch, channels=(128, 128), kernel_size=3):
        super().__init__()
        layers = []
        prev_ch = in_ch
        for idx, ch in enumerate(channels):
            layers.append(TemporalBlock(prev_ch, ch, kernel_size=kernel_size, dilation=2**idx))
            prev_ch = ch
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

