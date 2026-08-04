"""Initial lightweight depth decoder: convolutions plus five 2× bilinear upsampling stages."""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class ConvBlock(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__(nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
                         nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
                         nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
                         nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True))


class BilinearDepthDecoder(nn.Module):
    """Maps a stride-32 CNN feature tensor to a one-channel metric depth map."""
    def __init__(self, encoder_channels: int, max_depth_m: float):
        super().__init__()
        self.max_depth_m = max_depth_m
        widths = [512, 256, 128, 64, 32]
        blocks, previous = [], encoder_channels
        for width in widths:
            blocks.append(ConvBlock(previous, width)); previous = width
        self.blocks = nn.ModuleList(blocks)
        self.predictor = nn.Conv2d(widths[-1], 1, kernel_size=3, padding=1)

    def forward(self, features: torch.Tensor, output_size: tuple[int, int]) -> torch.Tensor:
        x = features
        for block in self.blocks:
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
            x = block(x)
        x = self.predictor(x)
        x = F.interpolate(x, size=output_size, mode="bilinear", align_corners=False)
        # Bounded positive metric depth; invalid pixels are excluded by the loss mask.
        return torch.sigmoid(x) * self.max_depth_m
