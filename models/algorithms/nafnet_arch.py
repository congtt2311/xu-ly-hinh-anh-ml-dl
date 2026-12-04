"""NAFNet adapted from megvii-model/NAFNet; see NAFNET_LICENSE.txt."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional as F


class LayerNorm2d(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        mean = inputs.mean(dim=1, keepdim=True)
        variance = (inputs - mean).square().mean(dim=1, keepdim=True)
        normalized = (inputs - mean) / torch.sqrt(variance + self.eps)
        return (
            normalized * self.weight.view(1, -1, 1, 1)
            + self.bias.view(1, -1, 1, 1)
        )


class SimpleGate(nn.Module):
    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        first, second = inputs.chunk(2, dim=1)
        return first * second


class NAFBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        dw_expand: int = 2,
        ffn_expand: int = 2,
        dropout_rate: float = 0.0,
    ) -> None:
        super().__init__()
        dw_channels = channels * dw_expand
        self.conv1 = nn.Conv2d(channels, dw_channels, 1, bias=True)
        self.conv2 = nn.Conv2d(
            dw_channels,
            dw_channels,
            3,
            padding=1,
            groups=dw_channels,
            bias=True,
        )
        self.conv3 = nn.Conv2d(dw_channels // 2, channels, 1, bias=True)
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dw_channels // 2, dw_channels // 2, 1, bias=True),
        )
        self.sg = SimpleGate()

        ffn_channels = channels * ffn_expand
        self.conv4 = nn.Conv2d(channels, ffn_channels, 1, bias=True)
        self.conv5 = nn.Conv2d(ffn_channels // 2, channels, 1, bias=True)
        self.norm1 = LayerNorm2d(channels)
        self.norm2 = LayerNorm2d(channels)
        self.dropout1 = nn.Dropout(dropout_rate) if dropout_rate else nn.Identity()
        self.dropout2 = nn.Dropout(dropout_rate) if dropout_rate else nn.Identity()
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = self.norm1(inputs)
        features = self.sg(self.conv2(self.conv1(features)))
        features = features * self.sca(features)
        features = self.dropout1(self.conv3(features))
        residual = inputs + features * self.beta

        features = self.sg(self.conv4(self.norm2(residual)))
        features = self.dropout2(self.conv5(features))
        return residual + features * self.gamma


class NAFNet(nn.Module):
    def __init__(
        self,
        img_channel: int = 3,
        width: int = 16,
        middle_blk_num: int = 1,
        enc_blk_nums: Sequence[int] | None = None,
        dec_blk_nums: Sequence[int] | None = None,
    ) -> None:
        super().__init__()
        enc_blk_nums = () if enc_blk_nums is None else tuple(enc_blk_nums)
        dec_blk_nums = () if dec_blk_nums is None else tuple(dec_blk_nums)
        if len(enc_blk_nums) != len(dec_blk_nums):
            raise ValueError("Encoder and decoder block counts must have equal lengths")
        if any(count < 0 for count in (*enc_blk_nums, *dec_blk_nums)):
            raise ValueError("Block counts cannot be negative")
        if middle_blk_num < 0:
            raise ValueError("middle_blk_num cannot be negative")

        self.intro = nn.Conv2d(img_channel, width, 3, padding=1, bias=True)
        self.ending = nn.Conv2d(width, img_channel, 3, padding=1, bias=True)
        self.encoders = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.downs = nn.ModuleList()

        channels = width
        for block_count in enc_blk_nums:
            self.encoders.append(
                nn.Sequential(*(NAFBlock(channels) for _ in range(block_count)))
            )
            self.downs.append(nn.Conv2d(channels, channels * 2, 2, stride=2))
            channels *= 2

        self.middle_blks = nn.Sequential(
            *(NAFBlock(channels) for _ in range(middle_blk_num))
        )

        for block_count in dec_blk_nums:
            self.ups.append(
                nn.Sequential(
                    nn.Conv2d(channels, channels * 2, 1, bias=False),
                    nn.PixelShuffle(2),
                )
            )
            channels //= 2
            self.decoders.append(
                nn.Sequential(*(NAFBlock(channels) for _ in range(block_count)))
            )

        self.padder_size = 2 ** len(self.encoders)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        _, _, height, width = inputs.shape
        pad_height = (-height) % self.padder_size
        pad_width = (-width) % self.padder_size
        padded = F.pad(inputs, (0, pad_width, 0, pad_height))
        features = self.intro(padded)

        skips = []
        for encoder, down in zip(self.encoders, self.downs):
            features = encoder(features)
            skips.append(features)
            features = down(features)

        features = self.middle_blks(features)
        for decoder, up, skip in zip(
            self.decoders, self.ups, reversed(skips)
        ):
            features = decoder(up(features) + skip)

        restored = self.ending(features) + padded
        return restored[:, :, :height, :width]
