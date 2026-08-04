"""Masked L1 + gradient + SSIM depth-regression objective."""
from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn.functional as F
from torch import nn


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.to(values.dtype)
    return (values * mask).sum() / mask.sum().clamp_min(1.)


def ssim_map(prediction: torch.Tensor, target: torch.Tensor, data_range: float) -> torch.Tensor:
    """Differentiable 3×3 SSIM map, averaged only at valid pixels by the caller."""
    kernel = 3
    mu_x = F.avg_pool2d(prediction, kernel, 1, 1)
    mu_y = F.avg_pool2d(target, kernel, 1, 1)
    sigma_x = F.avg_pool2d(prediction * prediction, kernel, 1, 1) - mu_x.square()
    sigma_y = F.avg_pool2d(target * target, kernel, 1, 1) - mu_y.square()
    sigma_xy = F.avg_pool2d(prediction * target, kernel, 1, 1) - mu_x * mu_y
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    return ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / ((mu_x.square() + mu_y.square() + c1) * (sigma_x + sigma_y + c2) + 1e-8)


class DepthCompositeLoss(nn.Module):
    """L = lambda_depth * L1 + L_gradient + (1 - SSIM) / 2."""
    def __init__(self, lambda_depth: float = .1, depth_range_m: float = 1.):
        super().__init__(); self.lambda_depth, self.depth_range_m = lambda_depth, depth_range_m

    def forward(self, prediction: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        valid = valid.bool()
        depth_l1 = masked_mean((prediction - target).abs(), valid)
        dx_pred, dx_target = prediction[:, :, :, 1:] - prediction[:, :, :, :-1], target[:, :, :, 1:] - target[:, :, :, :-1]
        dy_pred, dy_target = prediction[:, :, 1:, :] - prediction[:, :, :-1, :], target[:, :, 1:, :] - target[:, :, :-1, :]
        valid_x, valid_y = valid[:, :, :, 1:] & valid[:, :, :, :-1], valid[:, :, 1:, :] & valid[:, :, :-1, :]
        gradient = masked_mean((dx_pred - dx_target).abs(), valid_x) + masked_mean((dy_pred - dy_target).abs(), valid_y)
        # Equation (4): L_SSIM = (1 - SSIM) / 2. Target invalid pixels are masked from reduction.
        ssim_loss = masked_mean((1 - ssim_map(prediction, target, self.depth_range_m)) / 2, valid)
        total = self.lambda_depth * depth_l1 + gradient + ssim_loss
        return total, {"total": total.detach(), "l1": depth_l1.detach(), "gradient": gradient.detach(), "ssim": ssim_loss.detach()}
