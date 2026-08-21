"""Low-level 3D blocks used by AtriaCore."""

from __future__ import annotations

import torch
from torch import nn


class LearnableBiasnn(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.bias.expand_as(x)


class RPReLU(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.move1 = nn.Parameter(torch.zeros(channels))
        self.prelu = nn.PReLU(channels)
        self.move2 = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(0)
        shifted = (x - self.move1).transpose(-1, -2)
        return self.prelu(shifted).transpose(-1, -2) + self.move2


class CBR(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        padding: int,
        dilate: int = 1,
        bias: bool = False,
        groups: int = 1,
    ):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(
                in_channels,
                out_channels,
                kernel_size,
                stride,
                padding,
                dilation=dilate,
                bias=bias,
                groups=groups,
            ),
            nn.BatchNorm3d(out_channels),
            nn.ReLU6(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SEBlock(nn.Module):
    def __init__(self, channel: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, _, _, _ = x.shape
        weights = self.avg_pool(x).view(batch, channels)
        weights = self.fc(weights).view(batch, channels, 1, 1, 1)
        return x * weights.expand_as(x)


class ChannelShuffleModule(nn.Module):
    def __init__(self, channels: int, groups: int = 4):
        super().__init__()
        if channels % groups != 0:
            raise ValueError("channels must be divisible by groups")
        self.groups = groups
        self.conv = nn.Conv3d(channels, channels, kernel_size=1)
        self.norm = nn.BatchNorm3d(channels)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, depth, height, width = x.shape
        group_channels = channels // self.groups
        out = x.view(batch, self.groups, group_channels, depth, height, width)
        out = out.permute(0, 2, 1, 3, 4, 5).contiguous()
        out = out.view(batch, channels, depth, height, width)
        return self.act(self.norm(self.conv(out))) + x


__all__ = [
    "CBR",
    "ChannelShuffleModule",
    "LearnableBiasnn",
    "RPReLU",
    "SEBlock",
]
