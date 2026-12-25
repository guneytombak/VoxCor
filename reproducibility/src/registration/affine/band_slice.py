"""BandSlice: the coarse scale-translation initialization of GICA (Appendix B).

Along each array axis a, BandSlice estimates the slice mapping j = sigma_a * i + tau_a between the
fixed volume I and the moving volume J from their voxelwise descriptors:

1. The descriptors of each slice are stacked into one vector. Slices at both ends whose vectors are
   nearly identical to many others (empty or uniform slices) are left out. A further 10 % is trimmed
   at each end.
2. The cosine similarity matrix of fixed and moving slices is smoothed, rescaled to [0, 1] and
   normalized symmetrically by its row and column sums.
3. Every oblique line j = round(sigma * i + tau) is scored by the mean similarity along it. Lines
   covering fewer than ``min_overlap`` of the slices are excluded. The scores are smoothed and
   rescaled to [0, 1].
4. The objective (1 - eta) * score + eta * (1 - |log sigma| / log sigma_max) is maximized over sigma
   in ``scale_range`` (``n_scales`` values, log-spaced) and the shifts within ``diff_th`` times the
   axis length.

The axes are visited in the anatomical order axial, coronal, sagittal. After each axis, the moving
descriptors are resampled with its result. The whole pass is repeated three times on the moving
descriptors resampled with the accumulated transformation. eta is 0.99 for two volumes of the same
person and 0.1 for different persons.
"""
from __future__ import annotations

import math
from typing import Dict, Sequence, Tuple

import torch
import torch.nn.functional as F

from ..displacement import AffineDisplacement

ANATOMICAL_ORDER = ("axial", "coronal", "sagittal")
ETA_SAME_PERSON = 0.99
ETA_DIFFERENT_PERSONS = 0.1


# ── Similarity matrices ─────────────────────────────────────


def _gaussian_smooth_2d(m: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian smoothing of a 2D matrix that ignores NaN entries and keeps them NaN."""
    if sigma <= 0:
        return m
    r = max(int(math.ceil(3.0 * sigma)), 1)
    x = torch.arange(-r, r + 1, dtype=m.dtype, device=m.device)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    k = k / k.sum()
    nan = torch.isnan(m)
    vals = m.masked_fill(nan, 0.0)[None, None]
    weights = (~nan).to(torch.float32)[None, None]

    def sep(t):
        t = F.conv2d(F.pad(t, (r, r, 0, 0)), k.view(1, 1, 1, -1).to(t.dtype))
        return F.conv2d(F.pad(t, (0, 0, r, r)), k.view(1, 1, -1, 1).to(t.dtype))

    c, w = sep(vals), sep(weights)
    eps = torch.finfo(m.dtype).eps * 10.0
    out = torch.where(
        w > eps,
        c / w.clamp(min=eps).to(m.dtype),
        torch.full_like(c, float("nan")),
    )[0, 0]
    out[nan] = float("nan")
    return out


def _nanmin(m: torch.Tensor) -> torch.Tensor:
    """The minimum, ignoring NaN entries."""
    return (
        m.min()
        if not torch.isnan(m).any()
        else m.masked_fill(torch.isnan(m), float("inf")).min()
    )


def _nanmax(m: torch.Tensor) -> torch.Tensor:
    """The maximum, ignoring NaN entries."""
    return (
        m.max()
        if not torch.isnan(m).any()
        else m.masked_fill(torch.isnan(m), float("-inf")).max()
    )


def _rescale(m: torch.Tensor) -> torch.Tensor:
    """Rescale to [0, 1], ignoring NaN entries."""
    lo, hi = _nanmin(m), _nanmax(m)
    return (m - lo) / (hi - lo) if hi > lo else m


def _row_col_normalize(m: torch.Tensor, eps: float) -> torch.Tensor:
    """Symmetric row and column normalization of a similarity matrix.

    The matrix is rescaled to [0, 1]. The result is the weighted mean of the row- and
    column-normalized matrices, rescaled again.
    """
    lo, hi = m.min(), m.max()
    if hi > lo:
        m = (m - lo) / (hi - lo)
    rows = m / m.sum(dim=1, keepdim=True).clamp(min=eps)
    cols = m / m.sum(dim=0, keepdim=True).clamp(min=eps)
    s_row, s_col = rows.sum(), cols.sum()
    return _rescale((rows * s_col + cols * s_row) / (s_row + s_col).clamp(min=eps))


def _unit_rows(x: torch.Tensor, eps: float) -> torch.Tensor:
    """Rows scaled to unit length."""
    return x / (x.norm(dim=1, keepdim=True) + eps)


def _informative_slices(
    rows: torch.Tensor,
    eps: float,
    trim: float = 0.1,
) -> Tuple[torch.Tensor, int]:
    """The informative slices of one axis.

    A slice is uniform when at least five slices lie within 1 % of the cosine distance range. The
    uniform slices at both ends are left out, and a further ``trim`` at each end.

    Args:
        rows: (n, D) slice vectors.
        eps: added to the norms.
        trim: share trimmed at each end.

    Returns:
        The unit vectors of the kept slices, and the index of the first kept slice.
    """
    xn = _unit_rows(rows, 1e-8)
    dist = 1.0 - xn @ xn.T
    lo, hi = dist.min(), dist.max()
    informative = ((dist < lo + 0.01 * (hi - lo)).sum(dim=1) < 5).tolist()

    n = len(informative)
    start = next((i for i, v in enumerate(informative) if v), n)
    end = next((n - i for i, v in enumerate(reversed(informative)) if v), 0)
    start, end = start + int(n * trim), end - int(n * trim)
    if start >= end:
        return _unit_rows(rows, eps), 0
    return _unit_rows(rows[start:end], eps), start


def _slice_rows(features: torch.Tensor, axis: int) -> torch.Tensor:
    """(X, Y, Z, C) descriptors as one row per slice along ``axis``."""
    X, Y, Z, C = features.shape
    if axis == 0:
        return features.reshape(X, Y * Z * C)
    if axis == 1:
        return features.permute(1, 0, 2, 3).reshape(Y, X * Z * C)
    return features.permute(2, 0, 1, 3).reshape(Z, X * Y * C)


# ── BandSlice ───────────────────────────────────────────────


class BandSlice:
    """Iterative BandSlice. The defaults are the paper's settings.

    Args:
        axis_order: the anatomical plane normal to each array axis, e.g.
            ("sagittal", "coronal", "axial").
        eta: weight of the scale prior, 0.99 for the same person and 0.1 for different persons.
        iters: number of passes over the three axes.
        scale_range: lowest and highest scale.
        n_scales: number of log-spaced scales.
        diff_th_axial: largest shift along the axial axis, as a share of its length.
        diff_th_other: largest shift along the other axes, as a share of their length.
        min_overlap: smallest share of slices a scored line must cover.
        smooth_matrix: Gaussian sigma for the similarity matrix, in slices.
        smooth_scores: Gaussian sigma for the line scores.
        eps: small constant of the normalizations.
        device: torch device, by default the GPU when there is one.
    """

    def __init__(
        self,
        axis_order: Sequence[str],
        eta: float,
        iters: int = 3,
        scale_range=(0.8, 1.25),
        n_scales: int = 101,
        diff_th_axial: float = 0.5,
        diff_th_other: float = 0.3,
        min_overlap: float = 0.5,
        smooth_matrix: float = 1.0,
        smooth_scores: float = 1.0,
        eps: float = 1e-10,
        device=None,
    ):
        names = [a.lower() for a in axis_order]
        if sorted(names) != sorted(ANATOMICAL_ORDER):
            raise ValueError(
                f"axis_order must name axial, coronal and sagittal once each, got {axis_order}"
            )
        self.order = [names.index(a) for a in ANATOMICAL_ORDER]
        self.diff_th = [diff_th_axial if a == "axial" else diff_th_other for a in names]
        self.eta = min(max(float(eta), 0.0), 0.99)
        self.iters, self.scale_range, self.min_overlap = iters, tuple(scale_range), min_overlap
        self.smooth_matrix, self.smooth_scores, self.eps = smooth_matrix, smooth_scores, eps
        scales = torch.logspace(
            math.log10(scale_range[0]),
            math.log10(scale_range[1]),
            n_scales,
            dtype=torch.float32,
        )
        scales[(scales - 1.0).abs().argmin()] = 1.0
        self.scales = scales
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    def _axis(
        self,
        fix: Tuple[torch.Tensor, int, int],
        mov_rows: torch.Tensor,
        diff_th: float,
    ) -> Tuple[float, float]:
        """The shift and scale of one axis.

        Args:
            fix: the unit informative fixed rows, the first kept index and the slice count.
            mov_rows: (n, D) moving slice vectors.
            diff_th: largest shift, as a share of the axis length.

        Returns:
            The shift in voxels and the scale.
        """
        fix_sel, fix_start, fix_len = fix
        mov_sel, mov_start = _informative_slices(mov_rows, self.eps)
        m = _row_col_normalize(
            _gaussian_smooth_2d(fix_sel @ mov_sel.T, self.smooth_matrix),
            self.eps,
        )
        offset = mov_start - fix_start
        half = max(int(min(fix_len, mov_rows.shape[0]) * diff_th), 1)
        shifts = torch.arange(-half - offset, half - offset + 1, dtype=m.dtype, device=m.device)
        scales = self.scales.to(device=m.device, dtype=m.dtype)

        # Mean similarity along every line j = round(sigma * i + tau) within the matrix.
        nf, nm = m.shape
        i = torch.arange(nf, dtype=m.dtype, device=m.device).view(nf, 1, 1)
        j = (scales.view(1, -1, 1) * i + shifts.view(1, 1, -1)).round().long()
        valid = (j >= 0) & (j < nm)
        rows = i.long().expand_as(j).reshape(-1)
        total = (m[rows, j.clamp(0, nm - 1).reshape(-1)].view(j.shape) * valid.to(m.dtype)).sum(0)
        overlap = valid.to(m.dtype).sum(0)
        scores = torch.where(
            overlap >= self.min_overlap * min(nf, nm),
            total / overlap.clamp(min=1.0),
            torch.full_like(total, float("nan")),
        )
        scores = _gaussian_smooth_2d(scores, self.smooth_scores)
        lo, hi = _nanmin(scores), _nanmax(scores)
        scores = (scores - lo) / (hi - lo) if hi > lo else scores.nan_to_num(0.0)

        # The objective with the scale prior.
        log_abs = scales.log().abs()
        prior = (
            (log_abs.max() - log_abs) / log_abs.max()
            if log_abs.max() > 0
            else torch.ones_like(log_abs)
        )
        objective = (
            (scores * (1.0 - self.eta) + prior.view(-1, 1) * self.eta)
            .nan_to_num(nan=float("-inf"))
        )
        best = int(objective.argmax())
        s, t = best // objective.shape[1], best % objective.shape[1]
        scale = float(scales[s].item())
        return float(round(fix_start * (1.0 - scale) + float(shifts[t].item()) + offset)), scale

    def __call__(self, fixed: torch.Tensor, moving: torch.Tensor) -> AffineDisplacement:
        """The fixed-to-moving scale and shift per axis.

        Args:
            fixed: (X, Y, Z, C) fixed descriptors.
            moving: (X', Y', Z', C) moving descriptors.

        Returns:
            The scale and shift per array axis.
        """
        fixed, moving = (
            torch.as_tensor(fixed).to(self.device),
            torch.as_tensor(moving).to(self.device),
        )
        shape = tuple(fixed.shape[:3])
        with torch.inference_mode():
            fix_cache: Dict[int, Tuple[torch.Tensor, int, int]] = {}
            for a in range(3):
                rows = _slice_rows(fixed, a)
                fix_cache[a] = (*_informative_slices(rows, self.eps), rows.shape[0])

            total = None
            for _ in range(max(self.iters, 1)):
                working = moving if total is None else total.apply2feat(moving)
                shifts, scales = [0.0] * 3, [1.0] * 3
                for step, a in enumerate(self.order):
                    shifts[a], scales[a] = self._axis(
                        fix_cache[a],
                        _slice_rows(working, a),
                        self.diff_th[a],
                    )

                    # Resample along the axis just solved.
                    if step < 2:
                        s, t = (
                            torch.ones(3, dtype=torch.float64),
                            torch.zeros(3, dtype=torch.float64),
                        )
                        s[a], t[a] = scales[a], shifts[a]
                        working = AffineDisplacement(t, s, shape).apply2feat(working)
                current = AffineDisplacement(shifts, scales, shape)
                total = current if total is None else self._clamp(current.then(total))
        return total

    def _clamp(self, d: AffineDisplacement) -> AffineDisplacement:
        """The accumulated transformation clamped to the shift and scale limits."""
        t_max = (
            torch.tensor(self.diff_th, dtype=torch.float64)
            * torch.tensor(d.shape, dtype=torch.float64)
        )
        return AffineDisplacement(
            torch.max(torch.min(d.shifts, t_max), -t_max),
            d.scales.clamp(*sorted(self.scale_range)),
            d.shape,
        )
