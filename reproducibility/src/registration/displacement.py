"""Displacements on the fixed grid.

A displacement maps a fixed voxel x (array order, voxel units) to the moving position x + u(x).

- :class:`AffineDisplacement`: an independent scale and shift per array axis,
  moving = scale * fixed + shift. This is the transformation that BandSlice estimates.
- :func:`compose`: the dense composition u(x) = u_a(x) + u_b(x + u_a(x)), first u_a, then u_b, with
  u_b sampled trilinearly and clamped at the border.
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F


def identity_grid(shape: Tuple[int, int, int], device, dtype=torch.float32) -> torch.Tensor:
    """The voxel coordinates of a grid.

    Args:
        shape: (X, Y, Z).
        device: torch device.
        dtype: dtype of the coordinates.

    Returns:
        (X, Y, Z, 3) coordinates.
    """
    axes = [torch.arange(n, dtype=dtype, device=device) for n in shape]
    return torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)


def _to_normalized(points: torch.Tensor, shape: Tuple[int, int, int]) -> torch.Tensor:
    """Voxel positions as a ``grid_sample`` grid.

    Args:
        points: (..., 3) voxel positions.
        shape: (X, Y, Z) of the sampled grid.

    Returns:
        (1, ..., 3) coordinates in [-1, 1], last axis first.
    """
    norm = [2.0 * points[..., a] / max(shape[a] - 1, 1) - 1.0 for a in range(3)]
    return torch.stack(norm[::-1], dim=-1).unsqueeze(0)


class AffineDisplacement:
    """Per-axis scale and shift: moving[a] = scales[a] * fixed[a] + shifts[a], stored as float64."""

    def __init__(self, shifts, scales, shape: Tuple[int, int, int]):
        self.shifts = torch.as_tensor(shifts, dtype=torch.float64).cpu()
        self.scales = torch.as_tensor(scales, dtype=torch.float64).cpu()
        self.shape = tuple(int(n) for n in shape)

    @classmethod
    def identity(cls, shape: Tuple[int, int, int]) -> "AffineDisplacement":
        """The identity transformation on a grid of shape (X, Y, Z)."""
        return cls(torch.zeros(3), torch.ones(3), shape)

    def to_dense(self, device="cpu") -> torch.Tensor:
        """The dense field u(x) = (scale - 1) * x + shift.

        Args:
            device: torch device of the result.

        Returns:
            (X, Y, Z, 3) float32 field.
        """
        return (
            (self.scales.to(device).float() - 1.0) * identity_grid(self.shape, device)
            + self.shifts.to(device).float()
        )

    def apply2feat(self, features: torch.Tensor) -> torch.Tensor:
        """Moving features resampled on the fixed grid, trilinear with border clamp.

        Args:
            features: (X', Y', Z', C) moving features.

        Returns:
            (X, Y, Z, C) features on the fixed grid.
        """
        features = features.float()
        device, src = features.device, tuple(features.shape[:3])
        s, t = self.scales.to(device).float(), self.shifts.to(device).float()
        lin = [torch.linspace(-1.0, 1.0, n, device=device) for n in self.shape]
        g = torch.meshgrid(*lin, indexing="ij")

        if src == self.shape:
            coords = [
                s[a] * g[a] + (s[a] - 1.0) + 2.0 * t[a] / max(self.shape[a] - 1, 1)
                for a in range(3)
            ]
        else:
            coords = [
                s[a] * (g[a] + 1.0) * (self.shape[a] - 1) / max(src[a] - 1, 1)
                + 2.0 * t[a] / max(src[a] - 1, 1)
                - 1.0
                for a in range(3)
            ]

        grid = torch.stack(coords[::-1], dim=-1).unsqueeze(0)
        out = F.grid_sample(
            features.permute(3, 0, 1, 2).unsqueeze(0),
            grid,
            mode="bilinear",
            align_corners=True,
            padding_mode="border",
        )
        return out.squeeze(0).permute(1, 2, 3, 0)

    def then(self, other: "AffineDisplacement") -> "AffineDisplacement":
        """This transformation first, then ``other``."""
        return AffineDisplacement(
            other.scales * self.shifts + other.shifts,
            other.scales * self.scales,
            self.shape,
        )


def compose(u_a: torch.Tensor, u_b: torch.Tensor) -> torch.Tensor:
    """The composition u_a(x) + u_b(x + u_a(x)).

    Args:
        u_a: (X, Y, Z, 3) first field.
        u_b: (X, Y, Z, 3) second field, on the same grid.

    Returns:
        (X, Y, Z, 3) composed field.
    """
    shape = tuple(u_a.shape[:3])
    grid = _to_normalized(identity_grid(shape, u_a.device, u_a.dtype) + u_a, shape)
    sampled = F.grid_sample(
        u_b.to(u_a.device).permute(3, 0, 1, 2).unsqueeze(0),
        grid,
        mode="bilinear",
        align_corners=True,
        padding_mode="border",
    )
    return u_a + sampled.squeeze(0).permute(1, 2, 3, 0)
