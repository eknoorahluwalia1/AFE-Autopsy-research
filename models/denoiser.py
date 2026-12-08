"""Small residual 1D ECG denoiser for the digital-recovery experiment."""

from __future__ import annotations

import torch
from torch import nn


class _DenoisingBlock(nn.Module):
    """Depthwise-separable residual block with a wider temporal receptive field."""

    def __init__(self, channels: int, dilation: int):
        super().__init__()
        self.norm = nn.GroupNorm(num_groups=4, num_channels=channels)
        self.depthwise = nn.Conv1d(
            channels,
            channels,
            kernel_size=5,
            padding=2 * dilation,
            dilation=dilation,
            groups=channels,
            bias=False,
        )
        self.activation = nn.GELU()
        self.pointwise = nn.Conv1d(channels, channels, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        update = self.pointwise(self.activation(self.depthwise(self.norm(x))))
        return x + 0.2 * update


class ECGDenoiser(nn.Module):
    """Predict a residual correction while preserving the input waveform shape."""

    def __init__(self, channels: int = 16, blocks: int = 5):
        super().__init__()
        if channels < 4 or channels % 4 != 0:
            raise ValueError("channels must be a positive multiple of four")
        if blocks < 1:
            raise ValueError("blocks must be positive")

        self.stem = nn.Conv1d(1, channels, kernel_size=7, padding=3)
        self.activation = nn.GELU()
        self.blocks = nn.Sequential(
            *(_DenoisingBlock(channels, 2**index) for index in range(blocks))
        )
        self.head = nn.Conv1d(channels, 1, kernel_size=7, padding=3)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1] != 1:
            raise ValueError("ECGDenoiser expects input shaped (batch, 1, samples)")
        features = self.activation(self.stem(x))
        return x + self.head(self.blocks(features))


def build_denoiser(channels: int = 16, blocks: int = 5) -> ECGDenoiser:
    """Build the small denoiser used for experiment 5."""
    return ECGDenoiser(channels=channels, blocks=blocks)
