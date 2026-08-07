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
    """Bilinearly upsample the decoder path, concatenate an ASPP-projected skip, fuse.
    Unchanged FPN-style top-down + lateral step."""
    def __init__(self, decoder_in: int, skip_in: int, out_channels: int):
        super().__init__()
        self.skip_projection = ASPP(skip_in, out_channels)
        self.fuse = ConvBlock(decoder_in + out_channels, out_channels) 
    def forward(self, decoder_feature: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        decoder_feature = F.interpolate(decoder_feature, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat((decoder_feature, self.skip_projection(skip)), dim=1))
 
 
class GridEdgeEnhancement(nn.Module):
    """Grid-sampled regional context + edge enhancement, size-agnostic by construction.
 
    Two signals are computed at THIS stage's native resolution and fused back as a residual:
      1. Edge map: a fixed, non-learnable depthwise Sobel filter (same idea as the Sobel
         kernels already used in the training loss) applied independently per channel --
         cheap, deterministic, and directly rewards sharp boundaries, which is what LPG
         was trying to achieve but through a much more fragile mechanism.
      2. Grid context: `adaptive_avg_pool2d` down to a FIXED (grid_size x grid_size) grid,
         then upsampled with nearest-neighbor back to native resolution. Nearest-neighbor
         (rather than bilinear) is deliberate -- it preserves visible grid-cell boundaries,
         giving each region a single representative context value, which is the literal
         "grid sampling" behavior requested. Because adaptive_avg_pool2d accepts ANY input
         size and always returns exactly grid_size x grid_size, there is no divisibility
         constraint anywhere -- this is what fixes the earlier row/column mismatch.
 
    `grid_size` should be small for coarse/deep stages and large for fine/shallow stages
    (see the decoder's coarse-to-fine schedule below).
    """
    def __init__(self, in_channels: int, grid_size: int):
        super().__init__()
        self.grid_size = grid_size
        sobel_x = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]).view(1, 1, 3, 3).repeat(in_channels, 1, 1, 1)
        sobel_y = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]]).view(1, 1, 3, 3).repeat(in_channels, 1, 1, 1)
        self.register_buffer("sobel_x", sobel_x)
        self.register_buffer("sobel_y", sobel_y)
        self.groups = in_channels
        self.project = nn.Sequential(nn.Conv2d(in_channels * 2, in_channels, 1, bias=False),
                                      nn.BatchNorm2d(in_channels), nn.ReLU(inplace=True))
 
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dx = F.conv2d(x, self.sobel_x, padding=1, groups=self.groups)
        dy = F.conv2d(x, self.sobel_y, padding=1, groups=self.groups)
        edge = torch.sqrt(dx * dx + dy * dy + 1e-6)  # (B, C, H, W), same size as x -- no divisibility needed
 
        grid = F.adaptive_avg_pool2d(x, output_size=(self.grid_size, self.grid_size))  # always exactly grid x grid
        grid = F.interpolate(grid, size=x.shape[-2:], mode="nearest")                  # blocky regional context
 
        return x + self.project(torch.cat((edge, grid), dim=1))  # residual enhancement
 
 
class BilinearDepthDecoder(nn.Module):
    """Fuse x5->x1 features (stride 32->2) through ASPP + FPN-style skip fusion, with a
    coarse-to-fine grid edge-enhancement block applied at every stage of the decoding path.
 
    Pipeline:
        1. ASPP on x5 (bottleneck) -- global context, unchanged.
        2. GridEdgeEnhancement(grid=4) on the ASPP output -- coarsest grid, deepest stage.
        3. fuse4 (skip with x4) -> GridEdgeEnhancement(grid=6)
        4. fuse3 (skip with x3) -> GridEdgeEnhancement(grid=9)
        5. fuse2 (skip with x2) -> GridEdgeEnhancement(grid=12)
        6. fuse1 (skip with x1) -> GridEdgeEnhancement(grid=16) -- finest grid, shallowest stage
        7. refine -> predictor -> bilinear upsample to output_size -> sigmoid * max_depth_m
    """
    def __init__(self, encoder_channels: tuple[int, int, int, int, int], max_depth_m: float,
                 grid_sizes: tuple[int, int, int, int, int] = (4, 6, 9, 12, 16)):
        super().__init__()
        c1, c2, c3, c4, c5 = encoder_channels
        self.max_depth_m = max_depth_m
        g5, g4, g3, g2, g1 = grid_sizes
 
        self.aspp = ASPP(c5, 256)
        self.edge5 = GridEdgeEnhancement(256, grid_size=g5)   # stride 32, coarsest grid
 
        self.fuse4 = SkipFusionBlock(256, c4, 256)  # stride 32 -> 16
        self.edge4 = GridEdgeEnhancement(256, grid_size=g4)
 
        self.fuse3 = SkipFusionBlock(256, c3, 128)  # stride 16 -> 8
        self.edge3 = GridEdgeEnhancement(128, grid_size=g3)
 
        self.fuse2 = SkipFusionBlock(128, c2, 96)   # stride 8 -> 4
        self.edge2 = GridEdgeEnhancement(96, grid_size=g2)
 
        self.fuse1 = SkipFusionBlock(96, c1, 64)    # stride 4 -> 2
        self.edge1 = GridEdgeEnhancement(64, grid_size=g1)     # stride 2, finest grid
 
        self.refine = ConvBlock(64, 32)
        self.predictor = nn.Conv2d(32, 1, kernel_size=3, padding=1)
 
    def forward(self, features: Mapping[str, torch.Tensor], output_size: tuple[int, int]) -> torch.Tensor:
        required = ("x1", "x2", "x3", "x4", "x5")
        if any(name not in features for name in required): raise ValueError(f"Decoder requires {required}; received {tuple(features.keys())}")
 
        x = self.aspp(features["x5"])
        x = self.edge5(x)
 
        x = self.fuse4(x, features["x4"])
        x = self.edge4(x)
 
        x = self.fuse3(x, features["x3"])
        x = self.edge3(x)
 
        x = self.fuse2(x, features["x2"])
        x = self.edge2(x)
 
        x = self.fuse1(x, features["x1"])
        x = self.edge1(x)
 
        x = self.refine(x)
        x = self.predictor(F.interpolate(x, size=output_size, mode="bilinear", align_corners=False))
        return torch.sigmoid(x) * self.max_depth_m
 