"""Regularized canonical correlation analysis (rCCA) between two modalities, and the fitted
projection.

Fit (paper, Section 2.2 and Appendix A):

1. **Pairs of cells.** For each fixed-modality cell center p, the moving modality's features are
   read at the corresponding point q = p + u(p), by trilinear interpolation over the moving volume's
   cells. u is a displacement field on the fixed grid, in voxels, and u = 0 for aligned volumes. A
   pair is used when the fixed cell is selected by the fixed foreground mask and q lies inside the
   moving volume and its foreground mask (any voxel of the interpolation stencil at q). For aligned
   volumes on one grid, the cell pairs are the cells selected in both.
2. **Moments.** Two streaming passes over all pairs: the means mu_I, mu_J, then the covariances
   S_II, S_JJ and the cross-covariance S_IJ about those means. They are kept in double precision,
   and every pair counts once.
3. **Closed form.** Each covariance is shrunk towards a scaled identity,
   S' = (1 - gamma) S + gamma (tr S / C) I with gamma = 0.1 (``shrink``), and whitened by its
   inverse square root, with eigenvalues floored at 1e-6 of the largest. The SVD of the whitened
   cross-covariance gives the canonical directions, and the first d = 24 are kept:
   W_I = S_II'^{-1/2} U_d and W_J = S_JJ'^{-1/2} V_d.

Transform: z = W_b^T (x - mu_b) per voxel, for a volume of side b ("fixed" or "moving").
``voxcor.VoxCor`` wraps these steps (fit, transform, fit_transform, save_pt, load_pt).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .intensity import normalize
from .mask import foreground_mask
from .triplanar import Cells, Triplanar

__all__ = ["Pair", "pair_cells", "RCCA", "fit", "Projection", "Descriptor"]

SIDES = ("fixed", "moving")
# Relative eigenvalue floor of the whitening.
_EIG_FLOOR = 1e-6
_CHUNK_BYTES = 256 * 1024 ** 2


@dataclass
class Pair:
    """Two normalized volumes of different modalities of one subject, and their correspondence.

    Attributes:
        fixed: (X, Y, Z) normalized fixed-modality volume.
        moving: normalized moving-modality volume.
        displacement: (X, Y, Z, 3) voxel displacement on the fixed grid, fixed to moving
            (q = p + u(p)). None when the volumes are aligned on one grid.
        fixed_mask: (X, Y, Z) bool; None computes the foreground mask.
        moving_mask: bool, on the moving grid; None computes the foreground mask.
    """

    fixed: np.ndarray
    moving: np.ndarray
    displacement: Optional[np.ndarray] = None
    fixed_mask: Optional[np.ndarray] = None
    moving_mask: Optional[np.ndarray] = None


def _trilinear(x: torch.Tensor, coords: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Trilinear interpolation with corners at integer positions.

    Args:
        x: (D, H, W) or (D, H, W, C) array.
        coords: (M, 3) voxel coordinates.

    Returns:
        The values, float64, and ``inside``: True where every stencil corner lies in the array.
    """
    L = torch.tensor(x.shape[:3], dtype=torch.long)
    lo = torch.floor(coords)
    f = coords - lo
    lo = lo.long()
    hi = torch.where(f > 0, lo + 1, lo)
    inside = ((lo >= 0) & (hi <= L - 1)).all(dim=1)
    lo_c = torch.minimum(lo.clamp(min=0), L - 1)
    hi_c = torch.minimum(hi.clamp(min=0), L - 1)

    out = None
    for corner in range(8):
        bits = [(corner >> a) & 1 for a in range(3)]
        idx = [hi_c[:, a] if bits[a] else lo_c[:, a] for a in range(3)]
        w = torch.ones(coords.shape[0], dtype=torch.float64)
        for a in range(3):
            w = w * (f[:, a] if bits[a] else (1.0 - f[:, a]))
        v = x[idx[0], idx[1], idx[2]].to(torch.float64)
        term = v * (w[:, None] if v.ndim == 2 else w)
        out = term if out is None else out + term
    return out, inside


@torch.no_grad()
def pair_cells(
    fixed: Cells,
    moving: Cells,
    displacement: Optional[np.ndarray] = None,
    moving_mask: Optional[np.ndarray] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """The paired feature rows that enter the fit.

    Args:
        fixed: the fixed volume's cells.
        moving: the moving volume's cells.
        displacement: (X, Y, Z, 3) on the fixed grid, or None for aligned volumes.
        moving_mask: the moving volume's foreground mask, or None.

    Returns:
        (X_I, X_J), each (M, 3C).
    """
    if displacement is None:
        if fixed.features.shape != moving.features.shape:
            raise ValueError("Aligned pairs need one grid; give a displacement field otherwise.")
        sel = fixed.selected & moving.selected.to(fixed.selected.device)
        return fixed.features[sel], moving.features[sel]

    u = torch.from_numpy(np.ascontiguousarray(displacement))
    if tuple(u.shape) != tuple(fixed.shape) + (3,):
        raise ValueError(f"The displacement must be (X, Y, Z, 3) on the fixed grid {fixed.shape}.")
    p = fixed.centers().reshape(-1, 3)
    du, ok_p = _trilinear(u, p)
    q = p + torch.where(ok_p[:, None], du, torch.zeros_like(du))

    data_J = moving.features.to("cpu")
    feats = torch.zeros((p.shape[0], data_J.shape[-1]), dtype=torch.float32)
    inside = torch.zeros(p.shape[0], dtype=torch.bool)
    for m0 in range(0, p.shape[0], 8192):
        f, ok = _trilinear(data_J, moving.cell_index(q[m0:m0 + 8192]))
        feats[m0:m0 + 8192] = torch.where(ok[:, None], f, torch.zeros_like(f)).to(torch.float32)
        inside[m0:m0 + 8192] = ok

    if moving_mask is None:
        in_J = torch.ones_like(inside)
    else:
        v, ok = _trilinear(
            torch.from_numpy(np.asarray(moving_mask, dtype=bool)).to(torch.float64),
            q,
        )
        in_J = ok & (v > 0)

    keep = ok_p & inside & in_J
    sel = fixed.selected.to("cpu").reshape(-1) & keep
    X_I = fixed.features.reshape(-1, fixed.features.shape[-1])[sel.to(fixed.features.device)]
    return X_I, feats[sel].to(fixed.features.device)


def _shrink(S: torch.Tensor, s: float) -> torch.Tensor:
    C = S.shape[0]
    tau = torch.diag(S).sum() / C
    eye = torch.eye(C, dtype=S.dtype, device=S.device)
    return tau * eye if s >= 1.0 else (1.0 - s) * S + s * tau * eye


def _inv_sqrt(S: torch.Tensor) -> torch.Tensor:
    lam, Q = torch.linalg.eigh(S)
    floor = _EIG_FLOOR * float(lam.max().clamp_min(0.0))
    if floor <= 0.0:
        raise FloatingPointError("Non-positive covariance.")
    lam = lam.clamp_min(floor)
    return (Q * lam.rsqrt()) @ Q.transpose(-1, -2)


class RCCA:
    """Streaming two-pass moments of paired rows and the closed-form rCCA solve.

    Args:
        channels: feature channels per side, 3C.
        device: torch device for the moments; the GPU if available.
    """

    def __init__(self, channels: int, *, device: Optional[torch.device] = None):
        self.C = int(channels)
        self.device = torch.device(device) if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        z1 = lambda: torch.zeros(self.C, dtype=torch.float64, device=self.device)
        z2 = lambda: torch.zeros((self.C, self.C), dtype=torch.float64, device=self.device)
        self.n0, self.n1 = 0.0, 0.0
        self.sum_I, self.sum_J = z1(), z1()
        self.S_II, self.S_JJ, self.S_IJ = z2(), z2(), z2()

    def add_first(self, X_I: torch.Tensor, X_J: torch.Tensor) -> None:
        """Pass 1: the sums of one pair's rows."""
        if X_I.shape[0]:
            self.sum_I += X_I.to(self.device, torch.float64).sum(0)
            self.sum_J += X_J.to(self.device, torch.float64).sum(0)
            self.n0 += float(X_I.shape[0])

    def add_second(self, X_I: torch.Tensor, X_J: torch.Tensor) -> None:
        """Pass 2: one pair's centered second moments about the pass-1 means."""
        mu_I, mu_J = self.sum_I / self.n0, self.sum_J / self.n0
        rec = [
            torch.zeros((self.C, self.C), dtype=torch.float64, device=self.device)
            for _ in range(3)
        ]
        rows = max(1, _CHUNK_BYTES // (2 * self.C * 8))
        for m0 in range(0, X_I.shape[0], rows):
            a = X_I[m0:m0 + rows].to(self.device, torch.float64) - mu_I
            b = X_J[m0:m0 + rows].to(self.device, torch.float64) - mu_J
            rec[0].addmm_(a.T, a)
            rec[1].addmm_(b.T, b)
            rec[2].addmm_(a.T, b)
        self.S_II += rec[0]
        self.S_JJ += rec[1]
        self.S_IJ += rec[2]
        self.n1 += float(X_I.shape[0])

    def solve(self, dim: int = 24, shrink: float = 0.1) -> "Projection":
        """The closed-form solve.

        Args:
            dim: number of canonical directions kept.
            shrink: shrinkage gamma.

        Returns:
            The ``Projection``.
        """
        if self.n0 != self.n1 or self.n0 == 0:
            raise RuntimeError("Both passes must see the same, non-empty set of pairs.")
        n = self.n0
        S_II, S_JJ, S_IJ = (S.to("cpu") / n for S in (self.S_II, self.S_JJ, self.S_IJ))

        A = _inv_sqrt(_shrink(S_II, shrink))
        B = _inv_sqrt(_shrink(S_JJ, shrink))
        U, _, Vh = torch.linalg.svd(A @ S_IJ @ B, full_matrices=False)
        return Projection(
            W={"fixed": A @ U[:, :dim], "moving": B @ Vh.transpose(-1, -2)[:, :dim]},
            mu={"fixed": (self.sum_I / n).to("cpu"), "moving": (self.sum_J / n).to("cpu")},
        )


def _pair_masks(
    pair: Pair,
    mask: Optional[str],
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    if mask is None:
        return pair.fixed_mask, pair.moving_mask
    if mask != "foreground":
        raise ValueError(
            "mask is 'foreground' (the MIND-SSC foreground mask, the paper's) or None."
        )
    m_I = pair.fixed_mask if pair.fixed_mask is not None else foreground_mask(pair.fixed)
    m_J = pair.moving_mask if pair.moving_mask is not None else foreground_mask(pair.moving)
    return m_I, m_J


def fit(
    pairs: Sequence[Pair],
    triplanar: Triplanar,
    *,
    dim: int = 24,
    shrink: float = 0.1,
    mask: Optional[str] = "foreground",
) -> "Projection":
    """Fit the rCCA projection on paired, normalized volumes.

    The features are computed in each of the two passes, so memory holds one pair at a time.

    Args:
        pairs: the paired volumes.
        triplanar: the triplanar feature extractor.
        dim: output channels; 24 in the paper.
        shrink: shrinkage gamma; 0.1 in the paper.
        mask: "foreground" (the paper's) or None.

    Returns:
        The ``Projection``.
    """
    acc = None
    for stage in (0, 1):
        for pair in pairs:
            m_I, m_J = _pair_masks(pair, mask)
            c_I, c_J = triplanar.cells(pair.fixed, m_I), triplanar.cells(pair.moving, m_J)
            X_I, X_J = pair_cells(c_I, c_J, pair.displacement, m_J)
            if acc is None:
                acc = RCCA(X_I.shape[1], device=triplanar.device)
            (acc.add_first if stage == 0 else acc.add_second)(X_I, X_J)
            del c_I, c_J, X_I, X_J
    return acc.solve(dim, shrink)


class Projection:
    """A fitted rCCA projection: per side, W (3C, d) and mu (3C,), in double precision.

    The sign of each channel is arbitrary, as in any singular value decomposition. Two fits of the
    same data can differ in the signs of some channels, the same on both sides, without changing any
    distance or linear read-out.

    Args:
        W: per side, (3C, d).
        mu: per side, (3C,).
    """

    def __init__(self, W: Dict[str, torch.Tensor], mu: Dict[str, torch.Tensor]):
        self.W, self.mu = W, mu

    @property
    def dim(self) -> int:
        return int(self.W["fixed"].shape[1])

    def plane_maps(self, side: str) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """The map split per plane, in float32.

        Plane a gets (W_a^T, -(W^T mu) / 3), so the planes' sum is W^T (x - mu).

        Args:
            side: "fixed" or "moving".

        Returns:
            Three (weight (d, C), bias (d,)) pairs.
        """
        if side not in SIDES:
            raise ValueError(f"side is one of {SIDES}, got {side!r}.")
        Wt = self.W[side].T.contiguous()
        bias = (-(Wt @ self.mu[side])).to(torch.float32) / 3
        Wt = Wt.to(torch.float32)
        C = Wt.shape[1] // 3
        return [(Wt[:, a * C:(a + 1) * C], bias) for a in range(3)]

    def transform(self, volume: np.ndarray, side: str, triplanar: Triplanar) -> np.ndarray:
        """Project one normalized volume.

        Args:
            volume: (X, Y, Z) normalized volume of the ``side`` modality.
            side: "fixed" or "moving".
            triplanar: the triplanar feature extractor of the fit.

        Returns:
            (d, X, Y, Z) float32.
        """
        z = triplanar.dense(volume, self.plane_maps(side))
        return z.permute(3, 0, 1, 2).cpu().numpy()


class Descriptor:
    """One volume in, one feature map out: ``desc(volume, modality) -> (d, X, Y, Z)`` float32.

    Args:
        projection: the fitted projection.
        triplanar: the triplanar feature extractor of the fit.
        sides: the side each modality had in the fit, e.g. {"MR": "fixed", "CT": "moving"}.
        preset: the intensity normalization rule, "abdomen" or "brain".

    The input volume is the resampled volume before intensity normalization.
    """

    def __init__(
        self,
        projection: Projection,
        triplanar: Triplanar,
        sides: Dict[str, str],
        preset: str,
    ):
        self.projection, self.triplanar, self.sides, self.preset = (
            projection,
            triplanar,
            dict(sides),
            preset,
        )
        self.channels = projection.dim

    def __call__(self, volume: np.ndarray, modality: str) -> np.ndarray:
        x = normalize(volume, modality, self.preset)
        prepare = getattr(self.triplanar.encoder, "prepare", None)
        if prepare is not None:
            # An encoder with its own input intensity (see Encoder2D).
            x = prepare(volume, x, modality)
        return self.projection.transform(x, self.sides[modality], self.triplanar)
