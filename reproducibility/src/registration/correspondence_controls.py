"""Fitting-correspondence controls on AbdomenMRCT (Appendix C.4.1, Eq. C.1).

Each control replaces the registration field u of a fitting pair. The field is a backward voxel
displacement on the MR grid: the CT voxel matching MR voxel p is p + u(p). The controls are:

- array positions: u = 0, so points are paired by their array positions, without registration.
- translation: the registration's own translation t, the per-axis shift of its BandSlice
  initialization. Its scales are 1 on every fitting pair, so this is the BandSlice transform itself.
- noise: u + eps. Each of the three components of eps is white noise smoothed by a Gaussian of 16 mm
  (8 voxels at 2 mm). The noise is rescaled so that its root mean square over the grid equals
  alpha * sigma_u, with sigma_u the median of |u(p) - t| over the voxels whose mapped point p + u(p)
  lies inside the grid. alpha is 0.25, 0.5 or 1, with two realizations per size, each drawn from its
  own fixed seed.
"""
from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter

# 16 mm at the 2 mm AbdomenMRCT grid.
SIGMA_VOXELS = 8.0

# alpha -> its level in the seed.
SIZES = {0.25: 1, 0.5: 2, 1.0: 3}

SEED = 20261020


def noise_seed(alpha: float, case_number: int, realization: str) -> int:
    """The seed of one noise size, pair and realization.

    Args:
        alpha: noise size, a key of ``SIZES``.
        case_number: number of the fitting case.
        realization: "a" or "b".

    Returns:
        The seed.
    """
    return SEED + 100 * SIZES[alpha] + int(case_number) + (1000 if realization == "b" else 0)


def array_positions(shape: Sequence[int]) -> np.ndarray:
    """The zero field.

    Args:
        shape: (X, Y, Z) of the fixed grid.

    Returns:
        (X, Y, Z, 3) float32 zeros.
    """
    return np.zeros(tuple(shape) + (3,), np.float32)


def translation(
    shape: Sequence[int],
    shifts: Sequence[float],
    scales: Sequence[float],
) -> np.ndarray:
    """The BandSlice translation as a field.

    Args:
        shape: (X, Y, Z) of the fixed grid.
        shifts: per-axis shift in voxels.
        scales: per-axis scale, which must be 1.

    Returns:
        (X, Y, Z, 3) float32, the shift at every voxel.
    """
    if any(float(s) != 1.0 for s in scales):
        raise ValueError(f"the BandSlice transform is not a translation (scales {list(scales)})")
    return np.broadcast_to(np.asarray(shifts, np.float32), tuple(shape) + (3,)).copy()


def noise(
    u: np.ndarray,
    shifts: Sequence[float],
    alpha: float,
    seed: int,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """The field of one pair with smooth noise added.

    Args:
        u: (X, Y, Z, 3) registration field in voxels.
        shifts: per-axis BandSlice shift t in voxels.
        alpha: noise size relative to sigma_u.
        seed: seed of the noise, from :func:`noise_seed`.

    Returns:
        (X, Y, Z, 3) float32 field u + eps, and a record with the seed, sigma_u, the target and the
        realized root mean square of eps, and the share of voxels mapped inside the grid.
    """
    u = np.asarray(u, np.float64)
    shape = u.shape[:3]

    # The reference scale sigma_u, over the voxels mapped inside the grid.
    grid = np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing="ij"), -1)
    q = grid + u
    inside = np.all((q >= 0) & (q <= np.array(shape) - 1), axis=-1)
    sigma_u = float(np.median(np.linalg.norm(u - np.asarray(shifts, np.float64), axis=-1)[inside]))

    # Smoothed white noise, rescaled to the target root mean square.
    rng = np.random.default_rng(seed)
    g = np.stack(
        [
            gaussian_filter(rng.standard_normal(shape), SIGMA_VOXELS, mode="reflect", truncate=4.0)
            for _ in range(3)
        ],
        -1,
    )
    eps = alpha * sigma_u * g / float(np.sqrt(np.mean(np.sum(g ** 2, axis=-1))))

    record = {
        "alpha": alpha,
        "seed": seed,
        "sigma_u_voxels": sigma_u,
        "rms_voxels": alpha * sigma_u,
        "realized_rms_voxels": float(np.sqrt(np.mean(np.sum(eps ** 2, axis=-1)))),
        "inside_share": float(inside.mean()),
    }
    return (u + eps).astype(np.float32), record
