"""Triplanar features from a frozen 2D encoder.

The volume is super-sampled by a factor ``s`` so that one encoder patch covers less than a voxel.
The paper uses 6 for the abdomen and 4 for the brain. The volume is padded to a multiple of the
patch size with the median of its eight corner voxels. The encoder is applied to the slices of
all three planes.

- **Fit** (:meth:`Triplanar.cells`): the padded volume is cut into cubic cells of one patch side.
  For every cell and plane, the token of the slice through the cell center is taken. With an even
  patch size the center lies between two slices, and the two tokens are averaged. The three planes'
  tokens are concatenated, so a cell carries a 3C-dimensional feature. A cell is selected when any
  voxel next to its center, in the linear-interpolation stencil, lies in the foreground mask.
- **Transform** (:meth:`Triplanar.dense`): every original slice of a plane is super-sampled in-plane
  and encoded. A linear map is applied to the tokens. The mapped token grid is expanded to pixels
  (nearest), the padding removed and the result resized to the slice (bilinear). The three planes'
  outputs are summed, which equals applying the map to the concatenated 3C-dimensional feature.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .encoders import Encoder2D

__all__ = ["Triplanar", "Cells"]

Triple = Tuple[int, int, int]


def _corner_median(vol: torch.Tensor) -> float:
    c = torch.stack([vol[i, j, k] for i in (0, -1) for j in (0, -1) for k in (0, -1)])
    # torch's median of an even count is the lower middle value.
    return c.median().item()


def _pad_split(length: int, patch: int) -> Tuple[int, int]:
    """Padding (low, high) to the next multiple of ``patch``; the low side takes the larger half."""
    pad = math.ceil(length / patch) * patch - length
    return pad - pad // 2, pad // 2


@dataclass
class Cells:
    """Cell features of one volume, on the fit side.

    Attributes:
        features: (gX, gY, gZ, 3C), bfloat16 on a GPU, the three planes' tokens concatenated.
        selected: (gX, gY, gZ) bool, the cells used by the fit.
        shape: the volume's shape.
        scale: the realized super-sampling floor(n s) / n per axis.
        pad_low: the low-side padding per axis, in super-sampled voxels.
        patch: the encoder's patch size.
    """

    features: torch.Tensor
    selected: torch.Tensor
    shape: Triple
    scale: Tuple[float, float, float]
    pad_low: Triple
    patch: int

    def centers(self) -> torch.Tensor:
        """Cell centers in voxel coordinates of the volume, with voxel v at v.

        Returns:
            (gX, gY, gZ, 3) float64.
        """
        axes = [
            (
                (torch.arange(self.features.shape[a], dtype=torch.float64) + 0.5) * self.patch
                - self.pad_low[a]
            )
            / self.scale[a]
            - 0.5
            for a in range(3)
        ]
        return torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)

    def cell_index(self, points: torch.Tensor) -> torch.Tensor:
        """Continuous cell-grid coordinates, with cell j's center at j.

        Args:
            points: (M, 3) voxel coordinates.

        Returns:
            (M, 3) float64.
        """
        s = torch.tensor(self.scale, dtype=torch.float64)
        pad = torch.tensor(self.pad_low, dtype=torch.float64)
        c = ((points.to(torch.float64) + 0.5) * s + pad) / self.patch - 0.5
        r = torch.round(c)
        return torch.where((c - r).abs() < 1e-9, r, c)


def _stencil_any(mask: torch.Tensor, centers: Sequence[torch.Tensor]) -> torch.Tensor:
    """True where any voxel of the linear-interpolation stencil at the center lies in ``mask``."""
    mats = []
    for c, n in zip(centers, mask.shape):
        lo = torch.floor(c)
        on_voxel = (c - lo) == 0
        lo = lo.long()
        w = torch.zeros((c.numel(), n), dtype=torch.float64)
        rows = torch.arange(c.numel())
        for idx, use in ((lo, torch.ones_like(on_voxel)), (lo + 1, ~on_voxel)):
            ok = (idx >= 0) & (idx < n) & use
            w[rows[ok], idx[ok]] = 1.0
        mats.append(w)

    out = mask.to("cpu", torch.float64)
    for axis, m in enumerate(mats):
        out = torch.tensordot(m, out.movedim(axis, 0), dims=([1], [0])).movedim(0, axis)
    return out > 1e-9


class Triplanar:
    """Triplanar features of an encoder at a super-sampling factor.

    Args:
        encoder: the frozen 2D encoder.
        scale: super-sampling factor.
        device: torch device; by default the encoder's.
    """

    def __init__(self, encoder: Encoder2D, scale: float, *, device: Optional[torch.device] = None):
        self.encoder = encoder
        self.scale = float(scale)
        self.patch = int(encoder.patch_size)
        # Volumes and slices are padded to a multiple of ``pad_multiple``, an optional encoder
        # attribute for encoders whose input stride exceeds their token spacing. The tokens stay
        # ``patch_size`` apart.
        self.pad = int(getattr(encoder, "pad_multiple", self.patch))
        if self.pad % self.patch:
            raise ValueError(
                f"pad_multiple {self.pad} is not a multiple of patch_size {self.patch}."
            )
        self.device = torch.device(device) if device is not None else getattr(
            encoder,
            "device",
            torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        )

    # ── Fit side ──────────────────────────────────────────────

    @torch.no_grad()
    def cells(self, volume: np.ndarray, mask: Optional[np.ndarray] = None) -> Cells:
        """Cell features of a normalized volume.

        Args:
            volume: (X, Y, Z) normalized volume.
            mask: (X, Y, Z) foreground mask that selects the cells; None selects all.

        Returns:
            The ``Cells`` of the volume.
        """
        vol = torch.from_numpy(np.ascontiguousarray(volume, dtype=np.float32)).to(self.device)
        shape = tuple(int(n) for n in vol.shape)
        pad_value = _corner_median(vol)

        size = tuple(max(1, math.floor(n * self.scale)) for n in shape)
        big = F.interpolate(vol[None, None], size=size, mode="trilinear", align_corners=False)[0, 0]
        lows, highs = zip(*(_pad_split(n, self.pad) for n in size))
        big = F.pad(
            big[None],
            (lows[2], highs[2], lows[1], highs[1], lows[0], highs[0]),
            value=pad_value,
        )[0]

        grid = tuple(n // self.patch for n in big.shape)
        C = int(self.encoder.dim)
        feats = torch.zeros(
            grid + (3 * C,),
            dtype=torch.bfloat16 if self.device.type == "cuda" else torch.float32,
            device=self.device,
        )
        for axis in range(3):
            low = torch.arange(0, big.shape[axis], self.patch, device=self.device) + self.patch // 2
            if self.patch % 2 == 0:
                # The two slices around the cell center.
                picks = torch.stack((low - 1, low), dim=1).flatten()
            else:
                picks = low
            tok = self.encoder(big.movedim(axis, 0)[picks], axis)
            if self.patch % 2 == 0:
                tok = (tok[0::2] + tok[1::2]) / 2.0
            feats[..., axis * C:(axis + 1) * C] = tok.movedim(0, axis).to(feats.dtype)

        scale = tuple(size[a] / shape[a] for a in range(3))
        if mask is None:
            selected = torch.ones(grid, dtype=torch.bool)
        else:
            centers = [
                ((torch.arange(grid[a], dtype=torch.float64) + 0.5) * self.patch - lows[a])
                * (shape[a] / size[a])
                - 0.5
                for a in range(3)
            ]
            selected = _stencil_any(torch.from_numpy(np.asarray(mask, dtype=bool)), centers)
        return Cells(feats, selected.to(self.device), shape, scale, tuple(lows), self.patch)

    # ── Transform side ────────────────────────────────────────

    @torch.no_grad()
    def dense(
        self,
        volume: np.ndarray,
        maps: Sequence[Tuple[torch.Tensor, torch.Tensor]],
        slice_batch: int = 16,
    ) -> torch.Tensor:
        """Per-voxel features of a normalized volume.

        Plane ``a``'s tokens pass through the linear map ``maps[a]``, and the three planes are
        summed.

        Args:
            volume: (X, Y, Z) normalized volume.
            maps: per plane, (weight (K, C), bias (K,)), float32.
            slice_batch: slices per encoder call, rounded to whole batches of 16.

        Returns:
            (X, Y, Z, K) float32.
        """
        vol = torch.from_numpy(np.ascontiguousarray(volume, dtype=np.float32)).to(self.device)
        pad_value = _corner_median(vol)
        p = self.patch
        out = None
        for axis in range(3):
            w, b = (t.to(self.device, torch.float32) for t in maps[axis])
            # (N, H, W): the plane's slices.
            stack = vol.movedim(axis, 0)
            N, H, W = stack.shape
            Hs, Ws = max(1, math.floor(H * self.scale)), max(1, math.floor(W * self.scale))
            (t, bt), (l, r) = _pad_split(Hs, self.pad), _pad_split(Ws, self.pad)
            gh, gw = (Hs + t + bt) // p, (Ws + l + r) // p
            plane = torch.empty((N, H, W, w.shape[0]), dtype=torch.float32, device=self.device)

            # Whole encoder batches.
            step = max(1, slice_batch // 16) * 16
            for n0 in range(0, N, step):
                s = stack[n0:n0 + step]
                s = F.interpolate(
                    s[:, None],
                    size=(Hs, Ws),
                    mode="bilinear",
                    align_corners=False,
                )[:, 0]
                padded = torch.full(
                    (s.shape[0], Hs + t + bt, Ws + l + r),
                    pad_value,
                    device=self.device,
                )
                padded[:, t:t + Hs, l:l + Ws] = s

                tok = self.encoder(padded, axis).reshape(s.shape[0], gh * gw, -1)
                z = (
                    F.linear(tok.to(torch.float32), w, b)
                    .reshape(s.shape[0], gh, gw, -1)
                    .permute(0, 3, 1, 2)
                )
                up = F.interpolate(z, scale_factor=(p, p), mode="nearest")[..., t:t + Hs, l:l + Ws]
                plane[n0:n0 + s.shape[0]] = F.interpolate(
                    up,
                    size=(H, W),
                    mode="bilinear",
                    align_corners=False,
                ).permute(0, 2, 3, 1)

            plane = plane.movedim(0, axis)
            out = plane if out is None else out + plane
        return out
