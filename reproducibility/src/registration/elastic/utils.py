# Adapted from ConvexAdam (https://github.com/multimodallearning/convexAdam); upstream reference version: commit b229e52e44b1.
# Modified by the VoxCor authors.
# Licensed under the Apache License, Version 2.0: see LICENSE-ConvexAdam in this folder and
# http://www.apache.org/licenses/LICENSE-2.0
"""Building blocks of ConvexAdam on feature tensors.

Tensors are (1, C, A, B, D) with the three spatial axes in array order. Displacements are (1, 3, A, B, D).
"""
from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn.functional as F


def correlate(feat_fix: torch.Tensor, feat_mov: torch.Tensor, disp_hw: int, grid_sp: int,
              shape: Tuple[int, int, int], n_ch: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sum-of-squared-differences cost of every discrete displacement within +-disp_hw coarse cells, aggregated by
    two 3^3 box filters. Inputs at the coarse grid; returns the cost ((2 disp_hw + 1)^3, a, b, d) and its argmin."""
    H, W, D = shape
    side = disp_hw * 2 + 1
    with torch.no_grad():
        unfold = F.unfold(F.pad(feat_mov, (disp_hw,) * 6).squeeze(0), side)
        unfold = unfold.view(n_ch, -1, side ** 2, W // grid_sp, D // grid_sp)
        ssd = torch.zeros(side ** 3, H // grid_sp, W // grid_sp, D // grid_sp, dtype=feat_fix.dtype,
                          device=feat_fix.device)
        for i in range(side):
            diff = feat_fix.permute(1, 2, 0, 3, 4) - unfold[:, i: i + H // grid_sp]
            cost = diff.pow(2).sum(0, keepdim=True)
            ssd[i::side] = F.avg_pool3d(F.avg_pool3d(cost.transpose(2, 1), 3, stride=1, padding=1),
                                        3, stride=1, padding=1).squeeze(1)
        ssd = (ssd.view(side, side, side, H // grid_sp, W // grid_sp, D // grid_sp).transpose(1, 0)
               .reshape(side ** 3, H // grid_sp, W // grid_sp, D // grid_sp))
        return ssd, ssd.argmin(dim=0)


def coupled_convex(ssd: torch.Tensor, ssd_argmin: torch.Tensor, disp_mesh: torch.Tensor, grid_sp: int,
                   shape: Tuple[int, int, int]) -> torch.Tensor:
    """The coupled convex optimization of ConvexAdam: alternate a smoothed displacement and the per-cell argmin of
    cost plus a coupling term whose weight increases over six steps. Returns (1, 3, a, b, d) in coarse cells."""
    H, W, D = shape
    on_cpu = disp_mesh.device.type == "cpu"
    mesh = disp_mesh.float() if on_cpu else disp_mesh
    coarse = (1, 3, H // grid_sp, W // grid_sp, D // grid_sp)
    disp_soft = F.avg_pool3d(mesh.view(3, -1)[:, ssd_argmin.view(-1)].reshape(coarse), 3, padding=1, stride=1)
    if on_cpu:
        disp_soft = disp_soft.half()
    coeffs = torch.tensor([0.003, 0.01, 0.03, 0.1, 0.3, 1.0], device=disp_mesh.device)
    for j in range(6):
        with torch.no_grad():
            argmin = torch.zeros_like(ssd_argmin)
            for i in range(H // grid_sp):
                coupled = ssd[:, i] + coeffs[j] * (disp_mesh - disp_soft[:, :, i].view(3, 1, -1)).pow(2).sum(0) \
                    .view(-1, W // grid_sp, D // grid_sp)
                argmin[i] = coupled.argmin(0)
        disp_soft = F.avg_pool3d(disp_mesh.view(3, -1)[:, argmin.view(-1)].reshape(coarse), 3, padding=1, stride=1)
    return disp_soft


def inverse_consistency(disp_f: torch.Tensor, disp_b: torch.Tensor, iters: int = 15) -> torch.Tensor:
    """Forward displacement made consistent with the backward one (normalized coordinates)."""
    _, _, H, W, D = disp_f.shape
    identity = F.affine_grid(torch.eye(3, 4, device=disp_f.device, dtype=disp_f.dtype).unsqueeze(0),
                             (1, 1, H, W, D), align_corners=True).permute(0, 4, 1, 2, 3)
    df, db = disp_f.clone(), disp_b.clone()
    with torch.no_grad():
        for _ in range(iters):
            df_prev, db_prev = df.clone(), db.clone()
            df = 0.5 * (df_prev - F.grid_sample(db_prev, (identity + df_prev).permute(0, 2, 3, 4, 1),
                                                align_corners=True))
            db = 0.5 * (db_prev - F.grid_sample(df_prev, (identity + db_prev).permute(0, 2, 3, 4, 1),
                                                align_corners=True))
    return df


# ----------------------------------------------------------------------------- Adam-stage helpers

class BoxSmoothing(torch.nn.Module):
    """Box filter of width k with zero padding (``avg_pool3d`` with stride 1), as a grouped convolution so that its
    gradient is deterministic on the GPU."""

    def __init__(self, kernel: int):
        super().__init__()
        self.kernel = int(kernel)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        k = self.kernel
        weight = torch.full((x.shape[1], 1, k, k, k), 1.0 / k ** 3, dtype=x.dtype, device=x.device)
        return F.conv3d(x, weight, padding=k // 2, groups=x.shape[1])


class GaussianSmoothing(torch.nn.Module):
    """Separable Gaussian filter with replicate padding (deterministic gradient)."""

    def __init__(self, sigma: float):
        super().__init__()
        n = int(math.ceil(sigma * 3.0 / 2.0)) * 2 + 1
        x = torch.linspace(-(n // 2), n // 2, n)
        w = torch.exp(-x.pow(2) / (2 * torch.tensor([sigma]).pow(2)))
        self.register_buffer("weight", w / w.sum())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c, n = x.shape[1], self.weight.shape[0]
        for dim in range(3):
            shape = [1, 1, 1, 1, 1]
            shape[2 + dim] = -1
            first, last = x.narrow(2 + dim, 0, 1), x.narrow(2 + dim, x.shape[2 + dim] - 1, 1)
            padded = torch.cat([first] * (n // 2) + [x] + [last] * (n // 2), dim=2 + dim)
            x = F.conv3d(padded, self.weight.view(*shape).repeat(c, 1, 1, 1, 1), groups=c)
        return x


def smoothing(sigma: float) -> torch.nn.Module:
    """The displacement smoothing applied in every Adam iteration: a Gaussian for sigma < 1.2, otherwise four box
    filters approximating it (Kovesi's construction)."""
    sigma = float(sigma)
    if sigma < 1.2:
        return GaussianSmoothing(sigma)
    w_ideal = (12.0 * sigma ** 2 / 4 + 1) ** 0.5
    w_u = int(math.ceil((w_ideal - 1) / 2) * 2 + 1)
    w_l = max(w_u - 2, 1)
    m = round((12 * sigma ** 2 - 4 * w_l ** 2 - 4 * 4 * w_l - 3 * 4) / (-4 * w_l - 4))
    layers = [BoxSmoothing(w_l) for _ in range(m) if w_l > 1] + [BoxSmoothing(w_u) for _ in range(4 - m)]
    return torch.nn.Sequential(*layers)


def grid_sample_trilinear(volume: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    """``F.grid_sample(volume, grid, mode="bilinear", align_corners=False)`` with zero padding for a constant volume,
    differentiable in ``grid`` only, written with gathers so that its gradient is deterministic on the GPU."""
    _, channels, depth, height, width = volume.shape
    g = grid.reshape(-1, 3)
    x = ((g[:, 0] + 1.0) * width - 1.0) / 2.0
    y = ((g[:, 1] + 1.0) * height - 1.0) / 2.0
    z = ((g[:, 2] + 1.0) * depth - 1.0) / 2.0
    x0, y0, z0 = torch.floor(x.detach()), torch.floor(y.detach()), torch.floor(z.detach())
    fx, fy, fz = x - x0, y - y0, z - z0
    flat = volume.reshape(channels, -1)
    out = None
    for dz in (0, 1):
        zi, wz = z0 + dz, (fz if dz else 1.0 - fz)
        for dy in (0, 1):
            yi, wy = y0 + dy, (fy if dy else 1.0 - fy)
            for dx in (0, 1):
                xi, wx = x0 + dx, (fx if dx else 1.0 - fx)
                valid = (zi >= 0) & (zi < depth) & (yi >= 0) & (yi < height) & (xi >= 0) & (xi < width)
                index = (zi.clamp(0, depth - 1) * (height * width) + yi.clamp(0, height - 1) * width
                         + xi.clamp(0, width - 1)).long()
                term = flat[:, index] * valid.to(flat.dtype) * (wz * wy * wx)
                out = term if out is None else out + term
    return out.reshape(1, channels, *grid.shape[1:4])


def l2_normalize(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Descriptors scaled to unit length along the channel axis."""
    return x / (x.norm(p=2, dim=1, keepdim=True) + eps)
