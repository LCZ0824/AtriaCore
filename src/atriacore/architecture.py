"""AtriaCore network architecture on the nnU-Net v2 encoder-decoder."""

from __future__ import annotations

from typing import List, Tuple, Type, Union

import torch
from dynamic_network_architectures.architectures.abstract_arch import (
    AbstractDynamicNetworkArchitectures,
)
from dynamic_network_architectures.building_blocks.helper import (
    convert_conv_op_to_dim,
)
from dynamic_network_architectures.building_blocks.plain_conv_encoder import (
    PlainConvEncoder,
)
from dynamic_network_architectures.building_blocks.unet_decoder import UNetDecoder
from dynamic_network_architectures.initialization.weight_init import InitWeights_He
from torch import nn
from torch.nn.modules.conv import _ConvNd
from torch.nn.modules.dropout import _DropoutNd

from atriacore.modules import AHSRSkipRecalibrator


class BottleneckChamberCoherence(nn.Module):
    """Bounded global-mean pull with identity initialization."""

    def __init__(self):
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        global_mean = x.mean(dim=(2, 3, 4), keepdim=True)
        return x + torch.tanh(self.alpha) * (global_mean - x)


class AHSRPlainConvUNet(AbstractDynamicNetworkArchitectures):
    def __init__(
        self,
        input_channels: int,
        n_stages: int,
        features_per_stage: Union[int, List[int], Tuple[int, ...]],
        conv_op: Type[_ConvNd],
        kernel_sizes: Union[int, List[int], Tuple[int, ...]],
        strides: Union[int, List[int], Tuple[int, ...]],
        n_conv_per_stage: Union[int, List[int], Tuple[int, ...]],
        num_classes: int,
        n_conv_per_stage_decoder: Union[int, Tuple[int, ...], List[int]],
        conv_bias: bool = False,
        norm_op: Union[None, Type[nn.Module]] = None,
        norm_op_kwargs: dict = None,
        dropout_op: Union[None, Type[_DropoutNd]] = None,
        dropout_op_kwargs: dict = None,
        nonlin: Union[None, Type[nn.Module]] = None,
        nonlin_kwargs: dict = None,
        deep_supervision: bool = False,
        nonlin_first: bool = False,
        enable_msgdc: Union[None, List[bool], Tuple[bool, ...]] = None,
        gate_temperature_stages: Union[None, List[int], Tuple[int, ...]] = None,
        gate_temperature_scale: float = 0.35,
    ):
        super().__init__()
        self.key_to_encoder = "encoder.stages"
        self.key_to_stem = "encoder.stages.0"
        self.keys_to_in_proj = (
            "encoder.stages.0.0.convs.0.all_modules.0",
            "encoder.stages.0.0.convs.0.conv",
        )
        if isinstance(n_conv_per_stage, int):
            n_conv_per_stage = [n_conv_per_stage] * n_stages
        if isinstance(n_conv_per_stage_decoder, int):
            n_conv_per_stage_decoder = [n_conv_per_stage_decoder] * (n_stages - 1)
        if len(n_conv_per_stage) != n_stages:
            raise ValueError("n_conv_per_stage length does not match n_stages")
        if len(n_conv_per_stage_decoder) != n_stages - 1:
            raise ValueError("decoder stage count does not match n_stages")

        self.encoder = PlainConvEncoder(
            input_channels,
            n_stages,
            features_per_stage,
            conv_op,
            kernel_sizes,
            strides,
            n_conv_per_stage,
            conv_bias,
            norm_op,
            norm_op_kwargs,
            dropout_op,
            dropout_op_kwargs,
            nonlin,
            nonlin_kwargs,
            return_skips=True,
            nonlin_first=nonlin_first,
        )
        self.decoder = UNetDecoder(
            self.encoder,
            num_classes,
            n_conv_per_stage_decoder,
            deep_supervision,
            nonlin_first=nonlin_first,
        )
        self.ahsr = AHSRSkipRecalibrator(
            features_per_stage,
            enable_msgdc=enable_msgdc,
            attention_type="SE",
            enable_channel_shuffle=[
                stage >= 3 for stage in range(len(features_per_stage))
            ],
            gate_temperature_stages=gate_temperature_stages,
            gate_temperature_scale=gate_temperature_scale,
        )

    def _encode_decode(self, x: torch.Tensor):
        skips, auxiliary = self.ahsr.forward_with_aux(list(self.encoder(x)))
        return self.decoder(skips), auxiliary

    def forward_with_aux(self, x: torch.Tensor):
        return self._encode_decode(x)

    def forward(self, x: torch.Tensor):
        return self._encode_decode(x)[0]

    def compute_conv_feature_map_size(self, input_size):
        if len(input_size) != convert_conv_op_to_dim(self.encoder.conv_op):
            raise ValueError("input_size dimensionality does not match conv_op")
        spatial_sizes = []
        current_size = list(input_size)
        for stride in self.encoder.strides:
            current_size = [
                value // factor for value, factor in zip(current_size, stride)
            ]
            spatial_sizes.append(tuple(current_size))
        return (
            self.encoder.compute_conv_feature_map_size(input_size)
            + self.ahsr.compute_conv_feature_map_size(spatial_sizes)
            + self.decoder.compute_conv_feature_map_size(input_size)
        )

    @staticmethod
    def initialize(module):
        InitWeights_He(1e-2)(module)


class AHSRBCCPlainConvUNet(AHSRPlainConvUNet):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.bottleneck_coherence = BottleneckChamberCoherence()

    def _encode_decode(self, x: torch.Tensor):
        skips = list(self.encoder(x))
        skips[-1] = self.bottleneck_coherence(skips[-1])
        skips, auxiliary = self.ahsr.forward_with_aux(skips)
        auxiliary["bcc_alpha"] = torch.tanh(self.bottleneck_coherence.alpha)
        return self.decoder(skips), auxiliary


__all__ = [
    "AHSRBCCPlainConvUNet",
    "AHSRPlainConvUNet",
    "BottleneckChamberCoherence",
]
