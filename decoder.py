"""Multi-scale bilinear decoder with encoder skip connections."""
from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn
import torch.nn.functional as F


class ConvBlock(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__(nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False), nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
                         nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False), nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True))


class ASPP(nn.Module):
    """Atrous Spatial Pyramid Pooling: parallel dilated-conv branches + global pooling, fused by 1x1 projection.

    Used both on the encoder's deepest feature map (x5, the bottleneck) and on every intermediate
    skip feature (x1-x4), so each skip connection carries multi-scale context instead of a single
    fixed receptive field before it is fused into the decoder path.
    """
    def __init__(self, in_channels: int, out_channels: int, branch_channels: int | None = None):
        super().__init__()
        branch_channels = branch_channels or out_channels
        self.aspp1 = nn.Sequential(nn.Conv2d(in_channels, branch_channels, 1, bias=False), nn.BatchNorm2d(branch_channels), nn.ReLU(inplace=True))
        self.aspp2 = nn.Sequential(nn.Conv2d(in_channels, branch_channels, 3, padding=6, dilation=6, bias=False), nn.BatchNorm2d(branch_channels), nn.ReLU(inplace=True))
        self.aspp3 = nn.Sequential(nn.Conv2d(in_channels, branch_channels, 3, padding=12, dilation=12, bias=False), nn.BatchNorm2d(branch_channels), nn.ReLU(inplace=True))
        self.aspp4 = nn.Sequential(nn.Conv2d(in_channels, branch_channels, 3, padding=18, dilation=18, bias=False), nn.BatchNorm2d(branch_channels), nn.ReLU(inplace=True))
        self.image_pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(in_channels, branch_channels, 1, bias=False), nn.BatchNorm2d(branch_channels), nn.ReLU(inplace=True))
        self.project = nn.Sequential(nn.Conv2d(branch_channels * 5, out_channels, 1, bias=False), nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True), nn.Dropout(0.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = F.interpolate(self.image_pool(x), size=x.shape[-2:], mode="bilinear", align_corners=False)
        branches = torch.cat((self.aspp1(x), self.aspp2(x), self.aspp3(x), self.aspp4(x), pooled), dim=1)
        return self.project(branches)


class SkipFusionBlock(nn.Module):
    """Bilinearly upsample the decoder path, concatenate an ASPP-projected skip, fuse."""
    def __init__(self, decoder_in: int, skip_in: int, out_channels: int):
        super().__init__()
        self.skip_projection = ASPP(skip_in, out_channels)
        self.fuse = ConvBlock(decoder_in + out_channels, out_channels)

    def forward(self, decoder_feature: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        decoder_feature = F.interpolate(decoder_feature, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat((decoder_feature, self.skip_projection(skip)), dim=1))


class BilinearDepthDecoder(nn.Module):
    """Fuse x5→x1 features (stride 32→2), each passed through ASPP for multi-scale context on the
    skip connections themselves, then bilinearly predict full-resolution depth in a single upsample."""
    def __init__(self, encoder_channels: tuple[int, int, int, int, int], max_depth_m: float):
        super().__init__()
        c1, c2, c3, c4, c5 = encoder_channels
        self.max_depth_m = max_depth_m
        self.aspp = ASPP(c5, 256)
        self.fuse4 = SkipFusionBlock(256, c4, 256)  # stride 32 -> 16
        self.fuse3 = SkipFusionBlock(256, c3, 128)  # stride 16 -> 8
        self.fuse2 = SkipFusionBlock(128, c2, 96)   # stride 8 -> 4
        self.fuse1 = SkipFusionBlock(96, c1, 64)    # stride 4 -> 2
        self.refine = ConvBlock(64, 32)             # stays at stride 2; ASPP already supplies global context
        self.predictor = nn.Conv2d(32, 1, kernel_size=3, padding=1)

    def forward(self, features: Mapping[str, torch.Tensor], output_size: tuple[int, int]) -> torch.Tensor:
        required = ("x1", "x2", "x3", "x4", "x5")
        if any(name not in features for name in required): raise ValueError(f"Decoder requires {required}; received {tuple(features.keys())}")
        x = self.aspp(features["x5"])
        x = self.fuse4(x, features["x4"])
        x = self.fuse3(x, features["x3"])
        x = self.fuse2(x, features["x2"])
        x = self.fuse1(x, features["x1"])
        x = self.refine(x)
        x = self.predictor(F.interpolate(x, size=output_size, mode="bilinear", align_corners=False))
        return torch.sigmoid(x) * self.max_depth_m
