"""Adjacent-hierarchy skip recalibration used by AtriaCore."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from atriacore.blocks import (
    CBR,
    ChannelShuffleModule,
    LearnableBiasnn,
    RPReLU,
    SEBlock,
)


class AHSRDynamicMSGDC(nn.Module):
    """Three-rate 3D probing with a voxelwise, zero-initialized scale gate."""

    def __init__(
        self,
        in_chn: int,
        dilation1: int = 1,
        dilation2: int = 3,
        dilation3: int = 5,
        kernel_size: int = 3,
        stride: int = 1,
        padding: str = "same",
        enable_gate_temperature: bool = False,
        gate_temperature_scale: float = 0.35,
    ):
        super().__init__()
        self.gate_temperature_scale = float(gate_temperature_scale)
        self.move = LearnableBiasnn(in_chn)
        self.cov1 = nn.Conv3d(
            in_chn, in_chn, kernel_size, stride, padding, dilation=dilation1, bias=True
        )
        self.cov2 = nn.Conv3d(
            in_chn, in_chn, kernel_size, stride, padding, dilation=dilation2, bias=True
        )
        self.cov3 = nn.Conv3d(
            in_chn, in_chn, kernel_size, stride, padding, dilation=dilation3, bias=True
        )
        self.gate = nn.Conv3d(in_chn * 3, 3, kernel_size=1, bias=True)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        if enable_gate_temperature:
            self.gate_log_tau = nn.Parameter(torch.zeros(1))
        else:
            self.register_parameter("gate_log_tau", None)
        self.norm = nn.LayerNorm(in_chn)
        self.act1 = RPReLU(in_chn)
        self.act2 = RPReLU(in_chn)
        self.act3 = RPReLU(in_chn)

    def _branches(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.move(x)
        x1 = self.act1(self.cov1(x).permute(0, 2, 3, 4, 1).flatten(1, 3))
        x2 = self.act2(self.cov2(x).permute(0, 2, 3, 4, 1).flatten(1, 3))
        x3 = self.act3(self.cov3(x).permute(0, 2, 3, 4, 1).flatten(1, 3))
        return x1, x2, x3

    @staticmethod
    def _restore(
        x: torch.Tensor, channels: int, spatial_shape: tuple[int, int, int]
    ) -> torch.Tensor:
        return (
            x.permute(0, 2, 1).view(x.shape[0], channels, *spatial_shape).contiguous()
        )

    def gate_temperature(self) -> torch.Tensor:
        if self.gate_log_tau is None:
            return torch.ones(
                1, device=self.gate.weight.device, dtype=self.gate.weight.dtype
            )
        return torch.exp(torch.tanh(self.gate_log_tau) * self.gate_temperature_scale)

    def _gate_weights(
        self, branches_5d: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> torch.Tensor:
        logits = self.gate(torch.cat(branches_5d, dim=1))
        tau = self.gate_temperature().to(logits).view(1, 1, 1, 1, 1)
        return torch.softmax(logits / tau, dim=1) * 3.0

    def reference_hce_sum(self, x: torch.Tensor) -> torch.Tensor:
        _, channels, depth, height, width = x.shape
        branches = self._branches(x)
        out = self.norm(branches[0] + branches[1] + branches[2])
        return self._restore(out, channels, (depth, height, width))

    def forward_with_gate(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _, channels, depth, height, width = x.shape
        branches = self._branches(x)
        branches_5d = tuple(
            self._restore(branch, channels, (depth, height, width))
            for branch in branches
        )
        gate = self._gate_weights(branches_5d)
        fused_5d = sum(
            gate[:, index : index + 1] * branch
            for index, branch in enumerate(branches_5d)
        )
        fused = fused_5d.permute(0, 2, 3, 4, 1).flatten(1, 3)
        return self._restore(self.norm(fused), channels, (depth, height, width)), gate

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_with_gate(x)[0]


class AHSRContextBlock(nn.Module):
    def __init__(
        self,
        x_inc: int,
        f_in: int,
        attention_type: Optional[str] = "SE",
        reduction: int = 16,
        use_channel_shuffle: bool = False,
        use_msgdc: bool = True,
        enable_gate_temperature: bool = False,
        gate_temperature_scale: float = 0.35,
    ):
        super().__init__()
        self.x_inc = int(x_inc)
        self.f_in = int(f_in)
        self.reduction = int(reduction)
        self.fuse = CBR(x_inc + f_in, x_inc, 3, 1, 1)
        self.use_msgdc = bool(use_msgdc)
        self.msgdc = (
            AHSRDynamicMSGDC(
                x_inc,
                enable_gate_temperature=enable_gate_temperature,
                gate_temperature_scale=gate_temperature_scale,
            )
            if self.use_msgdc
            else None
        )
        self.drop = nn.Dropout(0.1)
        self.attention = (
            SEBlock(x_inc, reduction=reduction) if attention_type == "SE" else None
        )
        self.channel_shuffle = (
            ChannelShuffleModule(x_inc) if use_channel_shuffle else None
        )

    def forward_with_gate(
        self, x: torch.Tensor, adjacent: torch.Tensor
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        fused = self.fuse(torch.cat([x, adjacent], dim=1))
        if self.msgdc is not None:
            delta, gate = self.msgdc.forward_with_gate(fused)
            out = delta + x
        else:
            gate = None
            out = fused + x
        if self.attention is not None:
            out = self.attention(out)
        if self.channel_shuffle is not None:
            out = self.channel_shuffle(out)
        return self.drop(out), gate

    def forward(self, x: torch.Tensor, adjacent: torch.Tensor) -> torch.Tensor:
        return self.forward_with_gate(x, adjacent)[0]


class AHSRSkipRecalibrator(nn.Module):
    def __init__(
        self,
        channels: Optional[Sequence[int]] = None,
        attention_type: str = "SE",
        enable_msgdc: Optional[Sequence[bool]] = None,
        attention_types: Optional[Sequence[Optional[str]]] = None,
        reduction_factors: Optional[Sequence[int]] = None,
        enable_channel_shuffle: Optional[Sequence[bool]] = None,
        gate_temperature_stages: Optional[Sequence[int]] = None,
        gate_temperature_scale: float = 0.35,
    ):
        super().__init__()
        self.channels = list(channels or [32, 64, 128, 256, 320, 320, 320])
        count = len(self.channels)
        temperature_stages = set(map(int, gate_temperature_stages or ()))

        def validated(name: str, values: Sequence, expected: int) -> list:
            result = list(values)
            if len(result) != expected:
                raise ValueError(
                    f"{name} must have length {expected}, got {len(result)}"
                )
            return result

        if attention_types is None:
            attention_types = [
                None if index == 0 else attention_type for index in range(count)
            ]
        else:
            attention_types = validated("attention_types", attention_types, count)
        if reduction_factors is None:
            reduction_factors = [
                8 if attention_types[index] == "SE" and index in (1, 2) else 16
                for index in range(count)
            ]
        else:
            reduction_factors = validated("reduction_factors", reduction_factors, count)
        if enable_msgdc is None:
            enable_msgdc = [True] * count
        else:
            enable_msgdc = [
                bool(value) for value in validated("enable_msgdc", enable_msgdc, count)
            ]
        if enable_channel_shuffle is None:
            enable_channel_shuffle = [index >= 3 for index in range(count)]
        else:
            enable_channel_shuffle = [
                bool(value)
                for value in validated(
                    "enable_channel_shuffle", enable_channel_shuffle, count
                )
            ]

        self.blocks = nn.ModuleList()
        for index, channel in enumerate(self.channels):
            if index == 0:
                adjacent_channels = self.channels[index + 1]
            elif index == count - 1:
                adjacent_channels = self.channels[index - 1]
            else:
                adjacent_channels = self.channels[index - 1] + self.channels[index + 1]
            self.blocks.append(
                AHSRContextBlock(
                    x_inc=channel,
                    f_in=adjacent_channels,
                    attention_type=attention_types[index],
                    reduction=reduction_factors[index],
                    use_channel_shuffle=enable_channel_shuffle[index],
                    use_msgdc=enable_msgdc[index],
                    enable_gate_temperature=index in temperature_stages,
                    gate_temperature_scale=gate_temperature_scale,
                )
            )

    def forward_with_aux(
        self, feats: Sequence[torch.Tensor]
    ) -> tuple[list[torch.Tensor], dict]:
        feats = list(feats)
        gates = []
        temperatures = []
        for index in range(len(feats)):
            if index == 0:
                adjacent = F.interpolate(
                    feats[1],
                    feats[index].shape[2:],
                    mode="trilinear",
                    align_corners=True,
                )
            elif index == len(feats) - 1:
                adjacent = F.interpolate(
                    feats[-2],
                    feats[index].shape[2:],
                    mode="trilinear",
                    align_corners=True,
                )
            else:
                finer = F.interpolate(
                    feats[index - 1],
                    feats[index].shape[2:],
                    mode="trilinear",
                    align_corners=True,
                )
                coarser = F.interpolate(
                    feats[index + 1],
                    feats[index].shape[2:],
                    mode="trilinear",
                    align_corners=True,
                )
                adjacent = torch.cat([finer, coarser], dim=1)
            feats[index], gate = self.blocks[index].forward_with_gate(
                feats[index], adjacent
            )
            gates.append(gate)
            msgdc = self.blocks[index].msgdc
            temperatures.append(
                msgdc.gate_temperature()
                if msgdc is not None and msgdc.gate_log_tau is not None
                else None
            )
        return feats, {
            "ahsr_scale_gates": gates,
            "ahsr_gate_temperatures": temperatures,
        }

    def forward(self, feats: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        return self.forward_with_aux(feats)[0]

    def compute_conv_feature_map_size(
        self, spatial_sizes: Sequence[Sequence[int]]
    ) -> np.int64:
        total = np.int64(0)
        for channels, size in zip(self.channels, spatial_sizes, strict=True):
            total += np.int64(np.prod(size, dtype=np.int64) * channels * 4)
        return total


__all__ = ["AHSRContextBlock", "AHSRDynamicMSGDC", "AHSRSkipRecalibrator"]
