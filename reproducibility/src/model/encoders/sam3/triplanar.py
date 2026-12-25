"""Triplanar features of an encoder with a fixed input size.

For SAM 3 the input is 1008 x 1008 and the output a 72 x 72 token grid. Such an encoder
resizes every slice itself, so there is no super-sampling factor and no padding.

Fit (:meth:`FixedTriplanar.cells`):
    Each volume is divided into a 72 x 72 x 72 grid of anisotropic cells. Along an axis
    of L voxels, one cell spans L / 72 voxels. Along each axis, the center of cell i lies
    at c_i = (i + 0.5) L / 72 - 0.5, between two voxel slices. Its tokens are the linear
    blend of the tokens of those two slices, (1 - f) T[floor(c_i)] + f T[floor(c_i) + 1]
    with f = c_i - floor(c_i). A center outside [0, L - 1] is clamped to the end slice.
    In-plane, the 72 x 72 tokens of a slice have their centers at the same c_j. The three
    planes' tokens are concatenated (3C per cell). A cell is selected when any voxel next
    to its center lies in the foreground mask, as for the other encoders.

Transform (:meth:`FixedTriplanar.dense`):
    Every slice of a plane is encoded whole. The linear map is applied to its 72 x 72
    tokens. The mapped grid is expanded by the virtual patch (nearest, to 1008 x 1008)
    and resized to the slice (bilinear). The three planes' outputs are summed.

``scale`` is stored as 0 (no super-sampling). The cell geometry is carried by
:class:`voxcor.triplanar.Cells` with a patch of 14 pixels, no padding and a per-axis scale
of 1008 / L.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from voxcor.triplanar import Cells, Triplanar, _stencil_any


class FixedTriplanar(Triplanar):
    """Triplanar features of a fixed-input encoder.

    The encoder must have ``image_size``, ``grid`` and ``patch_size`` attributes.
    """

    def __init__(
        self,
        encoder,
        scale: float = 0.0,
        *,
        device: Optional[torch.device] = None,
    ):
        super().__init__(encoder, 1.0, device=device)
        self.scale = 0.0
        self.side, self.grid = int(encoder.image_size), int(encoder.grid)
        if self.side != self.grid * self.patch:
            raise ValueError(
                f"image_size {self.side} is not grid {self.grid} x patch {self.patch}."
            )

    def centers(self, length: int) -> torch.Tensor:
        """Cell (and token) centers along an axis.

        Args:
            length: number of voxels along the axis.

        Returns:
            (grid,) float64 centers in voxel coordinates.
        """
        i = torch.arange(self.grid, dtype=torch.float64)
        return ((i + 0.5) * float(self.patch)) * (float(length) / float(self.side)) - 0.5

    @torch.no_grad()
    def cells(self, volume: np.ndarray, mask: Optional[np.ndarray] = None) -> Cells:
        """Cell features of one volume for the fit.

        Args:
            volume: (X, Y, Z) volume.
            mask: optional (X, Y, Z) foreground mask.

        Returns:
            Cells with (g, g, g, 3C) features (bfloat16 on a GPU, else float32) and a
            (g, g, g) bool selection, g = grid.
        """
        vol = torch.from_numpy(np.ascontiguousarray(volume, dtype=np.float32)).to(self.device)
        shape = tuple(int(n) for n in vol.shape)
        g = self.grid
        C = int(self.encoder.dim)
        feats = torch.zeros(
            (g, g, g, 3 * C),
            dtype=torch.bfloat16 if self.device.type == "cuda" else torch.float32,
            device=self.device,
        )

        for axis in range(3):
            n = shape[axis]
            c = self.centers(n).clamp(0.0, float(n - 1))
            lo = torch.floor(c).long()
            frac = (c - lo.to(torch.float64)).to(torch.float32)
            hi = torch.clamp(lo + 1, max=n - 1)

            # Sorted.
            picks = torch.unique(torch.cat((lo, hi)))
            where = {int(v): k for k, v in enumerate(picks.tolist())}
            # (P, g, g, C)
            tok = self.encoder(vol.movedim(axis, 0)[picks.to(self.device)], axis)

            t_lo = tok[
                torch.tensor([where[int(v)] for v in lo], device=tok.device)
            ].to(torch.float32)
            t_hi = tok[
                torch.tensor([where[int(v)] for v in hi], device=tok.device)
            ].to(torch.float32)
            f = frac.to(tok.device).view(-1, 1, 1, 1)
            feats[..., axis * C:(axis + 1) * C] = (
                ((1.0 - f) * t_lo + f * t_hi).movedim(0, axis).to(feats.dtype)
            )

        scale = tuple(self.side / n for n in shape)
        if mask is None:
            selected = torch.ones((g, g, g), dtype=torch.bool)
        else:
            centers = [self.centers(n) for n in shape]
            selected = _stencil_any(torch.from_numpy(np.asarray(mask, dtype=bool)), centers)
        return Cells(feats, selected.to(self.device), shape, scale, (0, 0, 0), self.patch)

    @torch.no_grad()
    def dense(
        self,
        volume: np.ndarray,
        maps: Sequence[Tuple[torch.Tensor, torch.Tensor]],
        slice_batch: int = 16,
    ) -> torch.Tensor:
        """Dense mapped features of one volume for the transform.

        Args:
            volume: (X, Y, Z) volume.
            maps: per plane, the linear map (W, b) with W of shape (K, C) and b of
                shape (K,).
            slice_batch: slices per encoder call, rounded down to a multiple of 16
                (at least 16).

        Returns:
            (X, Y, Z, K) float32 features, the sum of the three planes.
        """
        vol = torch.from_numpy(np.ascontiguousarray(volume, dtype=np.float32)).to(self.device)
        g = self.grid
        p = self.patch
        out = None

        for axis in range(3):
            w, b = (t.to(self.device, torch.float32) for t in maps[axis])
            stack = vol.movedim(axis, 0)
            N, H, W = stack.shape
            plane = torch.empty((N, H, W, w.shape[0]), dtype=torch.float32, device=self.device)
            step = max(1, slice_batch // 16) * 16

            for n0 in range(0, N, step):
                s = stack[n0:n0 + step]
                tok = self.encoder(s, axis).reshape(s.shape[0], g * g, -1)
                z = (
                    F.linear(tok.to(torch.float32), w, b)
                    .reshape(s.shape[0], g, g, -1)
                    .permute(0, 3, 1, 2)
                )
                up = F.interpolate(z, scale_factor=(p, p), mode="nearest")
                plane[n0:n0 + s.shape[0]] = F.interpolate(
                    up, size=(H, W), mode="bilinear", align_corners=False
                ).permute(0, 2, 3, 1)

            plane = plane.movedim(0, axis)
            out = plane if out is None else out + plane

        return out
