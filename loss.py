from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn.functional as F
from torch import nn


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.to(values.dtype)
    return (values * mask).sum() / mask.sum().clamp_min(1.)


def scale_invariant_loss(prediction: torch.Tensor, target: torch.Tensor, valid: torch.Tensor,
                          lam: float = 0.85, eps: float = 1e-6) -> torch.Tensor:
    """Eq. (5)/(6): scale-invariant loss in log space, e_i = log(pred_i) - log(target_i)."""
    mask = valid.to(prediction.dtype)
    error = (torch.log(prediction.clamp_min(eps)) - torch.log(target.clamp_min(eps))) * mask
    count = mask.sum().clamp_min(1.)
    sum_sq, sum_e = error.square().sum(), error.sum()
    return sum_sq / count - lam / count.square() * sum_e.square()


def scale_invariant_gradient_loss(prediction: torch.Tensor, target: torch.Tensor, valid: torch.Tensor,
                                   spacings: Tuple[int, ...] = (1, 2, 4, 8, 16), eps: float = 1e-6) -> torch.Tensor:
    """Eq. (7)/(8): multi-scale scale-invariant gradient loss, spacings s in {1,2,4,8,16}."""
    count = valid.sum().clamp_min(1.).to(prediction.dtype)
    total = prediction.new_zeros(())
    for s in spacings:
        base_p, base_t, base_v = prediction[:, :, :-s, :-s], target[:, :, :-s, :-s], valid[:, :, :-s, :-s]
        right_p, right_t, right_v = prediction[:, :, s:, :-s], target[:, :, s:, :-s], valid[:, :, s:, :-s]
        down_p, down_t, down_v = prediction[:, :, :-s, s:], target[:, :, :-s, s:], valid[:, :, :-s, s:]
        mask = (base_v & right_v & down_v).to(prediction.dtype)
        gx_pred = (right_p - base_p) / (right_p + base_p).abs().clamp_min(eps)
        gx_target = (right_t - base_t) / (right_t + base_t).abs().clamp_min(eps)
        gy_pred = (down_p - base_p) / (down_p + base_p).abs().clamp_min(eps)
        gy_target = (down_t - base_t) / (down_t + base_t).abs().clamp_min(eps)
        squared_norm = (gx_pred - gx_target).square() + (gy_pred - gy_target).square()
        total = total + (squared_norm * mask).sum()
    return total / count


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
    """L = lambda_depth * L1 + Ld (scale-invariant, log space) + Ls (scale-invariant gradient) + lambda_edge * L_edge + (1 - SSIM) / 2."""
    def __init__(self, lambda_depth: float = .1, lambda_edge: float = .1, depth_range_m: float = 1.):
        super().__init__(); self.lambda_depth, self.lambda_edge, self.depth_range_m = lambda_depth, lambda_edge, depth_range_m

        sobel_x = torch.tensor(
            [[-1., 0., 1.],
             [-2., 0., 2.],
             [-1., 0., 1.]],
            dtype=torch.float32,
        ).view(1, 1, 3, 3)

        sobel_y = torch.tensor(
            [[-1., -2., -1.],
             [ 0.,  0.,  0.],
             [ 1.,  2.,  1.]],
            dtype=torch.float32,
        ).view(1, 1, 3, 3)

        self.register_buffer("sobel_x", sobel_x)
        self.register_buffer("sobel_y", sobel_y)
    def sobel_edges(self, depth: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute Sobel edge maps of depth."""
        dx = F.conv2d(depth, self.sobel_x, padding=1)
        dy = F.conv2d(depth, self.sobel_y, padding=1)
        magnitude = torch.sqrt(dx ** 2 + dy ** 2+ 1e-6)
        return magnitude

    def forward(self, prediction: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        valid = valid.bool()
        depth_l1 = masked_mean((prediction - target).abs(), valid)
        # Equation (5)/(6): scale-invariant loss Ld in log space, lambda = 0.85.
        scale_invariant = scale_invariant_loss(prediction, target, valid)
        # Equation (7)/(8): scale-invariant gradient loss Ls, spacings s in {1,2,4,8,16}.
        scale_invariant_gradient = scale_invariant_gradient_loss(prediction, target, valid)
        # Equation (4): L_SSIM = (1 - SSIM) / 2. Target invalid pixels are masked from reduction.
        ssim_loss = masked_mean((1 - ssim_map(prediction, target, self.depth_range_m)) / 2, valid)
        pred_edges = self.sobel_edges(prediction)
        target_edges = self.sobel_edges(target)
        edge_loss = masked_mean((pred_edges - target_edges).abs(),valid,)
        total = self.lambda_depth * depth_l1 + scale_invariant + scale_invariant_gradient + ssim_loss + self.lambda_edge * edge_loss
        return total, {"total": total.detach(), "l1": depth_l1.detach(), "scale_invariant": scale_invariant.detach(),
                       "scale_invariant_gradient": scale_invariant_gradient.detach(), "ssim": ssim_loss.detach(), "edge": edge_loss.detach()}
