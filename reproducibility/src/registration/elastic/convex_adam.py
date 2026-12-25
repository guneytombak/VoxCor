# Adapted from ConvexAdam (https://github.com/multimodallearning/convexAdam); upstream reference version: commit b229e52e44b1.
# Modified by the VoxCor authors.
# Licensed under the Apache License, Version 2.0: see LICENSE-ConvexAdam in this folder and
# http://www.apache.org/licenses/LICENSE-2.0
"""ConvexAdam on voxel descriptors, optionally starting from an initial transformation (Appendix B).

1. The moving descriptors are resampled with the initial transformation, if one is given.
2. Discrete step: a sum-of-squared-differences cost for every displacement up to ``disp_hw`` cells of a grid of
   spacing ``grid_sp``, a coupled convex optimization and inverse consistency ("convex" result).
3. Adam step: the displacement on a grid of spacing ``grid_sp_adam`` is refined by Adam on the
   sum-of-squared-differences data term plus ``lambda_weight`` times a diffusion regularizer, with the field smoothed
   by a Gaussian of width ``gauss_sigma`` in every iteration. The field is saved after each of ``iters_adam``
   iterations and after each of ``iters_smooth`` further smoothing passes (three 3^3 box filters each), giving
   the results "e<N>_s<M>".
4. Every result is composed with the initial transformation: u(x) = u_e(x) + u_init(x + u_e(x)).

Results are backward voxel displacements on the fixed grid, (X, Y, Z, 3) float32 tensors.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import torch
import torch.nn.functional as F

from ..displacement import AffineDisplacement, compose
from .utils import (coupled_convex, correlate, grid_sample_trilinear, inverse_consistency, l2_normalize,
                    smoothing)


def _to_5d(features, device) -> torch.Tensor:
    """(X, Y, Z, C) descriptors as a (1, C, X, Y, Z) float32 tensor."""
    return torch.as_tensor(features).float().to(device).permute(3, 0, 1, 2).unsqueeze(0)


class ConvexAdam:
    def __init__(self, lambda_weight: float = 1.0, grid_sp: int = 3, disp_hw: int = 5, grid_sp_adam: int = 2,
                 iters_adam: Sequence[int] = (80,), iters_smooth: Sequence[int] = (1,), gauss_sigma: float = 1.6,
                 l2: bool = False, device=None):
        """Defaults are the default configuration of Appendix B. ``l2``: scale the descriptors to unit length."""
        self.lambda_weight, self.grid_sp, self.disp_hw, self.grid_sp_adam = lambda_weight, grid_sp, disp_hw, grid_sp_adam
        self.iters_adam, self.iters_smooth = sorted(iters_adam), sorted(iters_smooth)
        self.smooth = smoothing(gauss_sigma)
        self.l2 = l2
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    def __call__(self, fix, mov, init: Optional[AffineDisplacement] = None, fix_adam=None,
                 mov_adam=None) -> Dict[str, torch.Tensor]:
        """``fix``, ``mov``: (X, Y, Z, C) descriptors of the discrete step; ``fix_adam``, ``mov_adam``: those of the
        Adam step when they differ (default: the same)."""
        fix_c, mov_c = _to_5d(fix, self.device), _to_5d(mov, self.device)
        same = fix_adam is None
        fix_a, mov_a = (fix_c, mov_c) if same else (_to_5d(fix_adam, self.device), _to_5d(mov_adam, self.device))
        if init is not None:
            warp = lambda t: init.apply2feat(t.squeeze(0).permute(1, 2, 3, 0).contiguous()).permute(3, 0, 1, 2) \
                .unsqueeze(0).to(self.device)
            mov_c = warp(mov_c)
            mov_a = mov_c if same else warp(mov_a)
        raw = self._run(fix_c, mov_c, fix_a, mov_a)
        out = {}
        for key, disp in raw.items():
            field = disp.squeeze(0).permute(1, 2, 3, 0).float().contiguous()
            out[key] = compose(field, init.to_dense(field.device)) if init is not None else field
        return out

    # ------------------------------------------------------------------------- discrete step

    def _run(self, fix_c, mov_c, fix_a, mov_a) -> Dict[str, torch.Tensor]:
        device = fix_c.device
        mesh_dtype = torch.float16 if device.type != "cpu" else torch.float32
        n_ch = fix_c.shape[1]
        _, _, H, W, D = fix_c.shape
        shape, gs = (H, W, D), self.grid_sp
        if self.l2:
            fix_c, mov_c, fix_a, mov_a = (l2_normalize(t) for t in (fix_c, mov_c, fix_a, mov_a))
        with torch.no_grad():
            f_sm, m_sm = F.avg_pool3d(fix_c, gs, stride=gs), F.avg_pool3d(mov_c, gs, stride=gs)
        ssd, argmin = correlate(f_sm, m_sm, self.disp_hw, gs, shape, n_ch)
        side = self.disp_hw * 2 + 1
        if self.disp_hw == 0:
            mesh = torch.zeros(3, 1, 1, dtype=mesh_dtype, device=device)
        else:
            mesh = F.affine_grid(self.disp_hw * torch.eye(3, 4, dtype=mesh_dtype, device=device).unsqueeze(0),
                                 (1, 1, side, side, side), align_corners=True).permute(0, 4, 1, 2, 3).reshape(3, -1, 1)
        disp_f = coupled_convex(ssd, argmin, mesh, gs, shape)
        del ssd, argmin
        # inverse consistency with the backward (moving-to-fixed) discrete solution
        ssd_b, argmin_b = correlate(m_sm, f_sm, self.disp_hw, gs, shape, n_ch)
        disp_b = coupled_convex(ssd_b, argmin_b, mesh, gs, shape)
        del ssd_b, argmin_b, f_sm, m_sm
        scale = torch.tensor([(H // gs - 1) / 2.0, (W // gs - 1) / 2.0, (D // gs - 1) / 2.0], device=device,
                             dtype=torch.float32).view(1, 3, 1, 1, 1)
        df = inverse_consistency((disp_f / scale).flip(1), (disp_b / scale).flip(1), iters=15)
        disp_convex = F.interpolate(df.flip(1) * scale * gs, size=shape, mode="trilinear", align_corners=False)
        out = {"convex": disp_convex.detach().clone()}
        out.update(self._smooth_results(self._adam(fix_a, mov_a, disp_convex, shape)))
        return out

    # ------------------------------------------------------------------------- Adam step

    def _adam(self, fix, mov, disp_convex, shape) -> Dict[str, torch.Tensor]:
        H, W, D = shape
        gs, device = self.grid_sp_adam, fix.device
        small = (H // gs, W // gs, D // gs)
        with torch.no_grad():
            patch_fix, patch_mov = F.avg_pool3d(fix, gs, stride=gs), F.avg_pool3d(mov, gs, stride=gs)
        disp = F.interpolate(disp_convex, size=small, mode="trilinear", align_corners=False).float() / gs
        disp = torch.nn.Parameter(disp.clone())
        optimizer = torch.optim.Adam([disp], lr=1.0, eps=1e-8)
        smooth = self.smooth.to(device)
        grid0 = F.affine_grid(torch.eye(3, 4, device=device).unsqueeze(0), (1, 1, *small), align_corners=False)
        scale = torch.tensor([(n - 1) / 2.0 for n in small], device=device).unsqueeze(0)
        results = {}
        with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True):
            for it in range(max(self.iters_adam)):
                optimizer.zero_grad()
                disp_s = smooth(disp).permute(0, 2, 3, 4, 1)
                reg = self.lambda_weight * ((disp_s[0, :, 1:, :] - disp_s[0, :, :-1, :]).pow(2).mean()
                                            + (disp_s[0, 1:, :, :] - disp_s[0, :-1, :, :]).pow(2).mean()
                                            + (disp_s[0, :, :, 1:] - disp_s[0, :, :, :-1]).pow(2).mean())
                grid = (grid0.view(-1, 3).float() + (disp_s.view(-1, 3) / scale).flip(1).float()).view(1, *small, 3)
                warped = grid_sample_trilinear(patch_mov.float(), grid)
                loss = ((warped - patch_fix.float()).pow(2).mean(1) * 12.0).mean() + reg
                loss.backward()
                optimizer.step()
                if it + 1 in self.iters_adam:
                    results[f"e{it + 1}"] = F.interpolate(disp_s.detach().permute(0, 4, 1, 2, 3) * gs, size=shape,
                                                          mode="trilinear", align_corners=False)
        return results

    def _smooth_results(self, adam: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        out, current = {}, {k: v.clone() for k, v in adam.items()}
        if 0 in self.iters_smooth:
            out.update({f"{k}_s0": v.detach().clone() for k, v in current.items()})
        for s in range(1, max(self.iters_smooth) + 1):
            for k in current:
                for _ in range(3):
                    current[k] = F.avg_pool3d(current[k], 3, padding=1, stride=1)
            if s in self.iters_smooth:
                out.update({f"{k}_s{s}": v.detach().clone() for k, v in current.items()})
        return out
