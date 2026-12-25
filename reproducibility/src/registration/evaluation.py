"""Registration metrics (Appendix B, "Measures").

A registration is a backward voxel displacement ``u`` on the fixed grid, shape (X, Y, Z, 3). The
fixed voxel ``x`` corresponds to the moving position ``x + u(x)``, in voxel units and array order.
GMR and GICA are scored with the same functions.

- Warp: the moving labels are sampled at ``x + u(x)`` by nearest neighbor
  (``scipy.ndimage.map_coordinates``, order 0), with label 0 outside the moving volume.
- Foreground Dice: per structure 1..K, where K is the largest label of either volume. A structure
  absent from the fixed or from the unwarped moving labels is skipped. The pair's value is the mean
  over the remaining structures.
- HD95: the 95th-percentile robust Hausdorff distance between label surfaces, computed in voxels,
  multiplied by the isotropic voxel spacing and averaged over structures. It is infinite for a pair
  in which a structure vanishes.
- SDlogJ (Learn2Reg): the population standard deviation of ln(clip(det J + 3, 1e-9, 1e9)), with J
  from central differences of ``u`` (zero padding), over every voxel after a two-voxel crop at each
  face, with no mask.

A field with a non-finite value is refused (``ValueError``). The GICA script records that pair as
failed.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import scipy.ndimage
import torch


# ── Fields and warps ────────────────────────────────────────────


def scale_shift_field(scales, shifts, shape) -> np.ndarray:
    """The dense field of a per-axis scale and shift, the BandSlice initialization.

    Args:
        scales: per-axis scale s.
        shifts: per-axis shift t in voxels.
        shape: (X, Y, Z).

    Returns:
        (X, Y, Z, 3) float32 field, u[..., a] = (s_a - 1) x_a + t_a.
    """
    grid = np.mgrid[0:shape[0], 0:shape[1], 0:shape[2]]
    out = np.zeros(tuple(shape) + (3,), dtype=np.float32)
    for a in range(3):
        out[..., a] = (np.asarray(scales)[a] - 1) * grid[a] + np.asarray(shifts)[a]
    return out


def _check_finite(field) -> None:
    """Raise ``ValueError`` if the field has a non-finite value."""
    ok = (
        bool(torch.isfinite(field).all())
        if isinstance(field, torch.Tensor)
        else bool(np.isfinite(field).all())
    )
    if not ok:
        raise ValueError("the displacement field has non-finite values")


def warp_labels(moving_labels: np.ndarray, field: np.ndarray) -> np.ndarray:
    """Moving labels resampled on the fixed grid at x + u(x), nearest neighbor, 0 outside.

    Args:
        moving_labels: (X, Y, Z) integer labels.
        field: (X, Y, Z, 3) displacement in voxels.

    Returns:
        (X, Y, Z) warped labels.
    """
    _check_finite(field)
    identity = np.meshgrid(*(np.arange(n) for n in moving_labels.shape), indexing="ij")
    return scipy.ndimage.map_coordinates(
        moving_labels,
        identity + field.transpose(3, 0, 1, 2),
        order=0,
    )


def warp_labels_torch(moving_labels: torch.Tensor, field: torch.Tensor) -> torch.Tensor:
    """:func:`warp_labels` on torch tensors, with identical results.

    A position c is inside when 0 <= c <= n - 1 on every axis, and then takes the label at
    floor(c + 0.5). Used for the many candidates of the parameter search.

    Args:
        moving_labels: (X, Y, Z) integer labels.
        field: (X, Y, Z, 3) displacement in voxels.

    Returns:
        (X, Y, Z) warped labels.
    """
    _check_finite(field)
    dev = moving_labels.device
    f = field.to(dev).double()
    idx, inside = [], torch.ones(moving_labels.shape, dtype=torch.bool, device=dev)

    for a, n in enumerate(moving_labels.shape):
        shape = [1, 1, 1]
        shape[a] = n
        c = torch.arange(n, device=dev, dtype=torch.float64).reshape(shape) + f[..., a]
        inside &= (c >= 0) & (c <= n - 1)
        idx.append(torch.floor(c + 0.5).clamp_(0, n - 1).long())

    out = moving_labels[idx[0], idx[1], idx[2]]
    return torch.where(inside, out, torch.zeros_like(out))


# ── Scores ──────────────────────────────────────────────────────


def present_structures(fixed_labels, moving_labels) -> List[int]:
    """The structures 1..K present in the fixed and in the unwarped moving labels.

    Args:
        fixed_labels: (X, Y, Z) integer labels.
        moving_labels: (X', Y', Z') integer labels.

    Returns:
        The label numbers present in both.
    """
    fix, mov = np.asarray(fixed_labels), np.asarray(moving_labels)
    k = int(max(fix.max(), mov.max()))
    if k == 0:
        raise ValueError("no structures in the label volumes")
    in_fix, in_mov = set(np.unique(fix).tolist()), set(np.unique(mov).tolist())
    return [i for i in range(1, k + 1) if i in in_fix and i in in_mov]


def search_dice(
    fixed_labels: torch.Tensor,
    moving_labels: torch.Tensor,
    field: torch.Tensor,
    present: List[int],
) -> float:
    """The mean foreground Dice of one search candidate, from integer counts.

    It equals the Dice of :func:`test_metrics`.

    Args:
        fixed_labels: (X, Y, Z) integer labels.
        moving_labels: (X, Y, Z) integer labels.
        field: (X, Y, Z, 3) displacement in voxels.
        present: structures to score, from :func:`present_structures`.

    Returns:
        The mean Dice over the present structures.
    """
    warped = warp_labels_torch(moving_labels, field)
    k = int(max(present)) + 1
    fix = fixed_labels.reshape(-1).long()
    war = warped.reshape(-1).long().clamp(0, k)

    a = torch.bincount(fix, minlength=k)[:k].tolist()
    b = torch.bincount(war, minlength=k + 1)[:k].tolist()
    both = torch.bincount(fix[fix == war], minlength=k)[:k].tolist()
    return float(np.mean([2 * both[i] / (a[i] + b[i]) for i in present]))


def jacobian_determinant(field: np.ndarray) -> np.ndarray:
    """det J of x + u(x) by central differences with zero padding.

    Args:
        field: (X, Y, Z, 3) displacement in voxels.

    Returns:
        (X - 4, Y - 4, Z - 4) determinants, cropped by two voxels at each face.
    """
    disp = field.transpose(3, 0, 1, 2)[np.newaxis]
    grads = []
    for axis in range(3):
        kernel = np.array([-0.5, 0, 0.5]).reshape([1] + [3 if a == axis else 1 for a in range(3)])
        grads.append(np.stack(
            [
                scipy.ndimage.correlate(disp[:, i], kernel, mode="constant", cval=0.0)
                for i in range(3)
            ],
            axis=1,
        ))

    j = np.concatenate(grads, 0) + np.eye(3).reshape(3, 3, 1, 1, 1)
    j = j[:, :, 2:-2, 2:-2, 2:-2]
    return (
        j[0, 0] * (j[1, 1] * j[2, 2] - j[1, 2] * j[2, 1])
        - j[1, 0] * (j[0, 1] * j[2, 2] - j[0, 2] * j[2, 1])
        + j[2, 0] * (j[0, 1] * j[1, 2] - j[0, 2] * j[1, 1])
    )


def _dice(a: np.ndarray, b: np.ndarray) -> float:
    """Dice of two boolean masks, NaN when both are empty."""
    total = a.sum() + b.sum()
    return float(2 * (a & b).sum() / total) if total else float("nan")


def test_metrics(
    fixed_labels: np.ndarray,
    moving_labels: np.ndarray,
    field: Optional[np.ndarray],
    spacing_mm: float,
) -> Dict[str, float]:
    """Foreground Dice, HD95 in mm and SDlogJ of one test pair.

    Args:
        fixed_labels: (X, Y, Z) integer labels.
        moving_labels: (X, Y, Z) integer labels.
        field: (X, Y, Z, 3) displacement in voxels, or None for the unregistered pair (no SDlogJ).
        spacing_mm: isotropic voxel spacing.

    Returns:
        ``dice``, ``hd95_mm`` and ``sdlogj``, and the per-structure values ``dice_<i>`` and
        ``hd95_<i>``.
    """
    from surface_distance import compute_robust_hausdorff, compute_surface_distances

    # surface_distance returns np.Inf for an empty surface, which NumPy 2 removed.
    if not hasattr(np, "Inf"):
        np.Inf = np.inf

    fix, mov = np.asarray(fixed_labels), np.asarray(moving_labels)
    k = int(max(fix.max(), mov.max()))
    if k == 0:
        raise ValueError("no structures in the label volumes")

    if field is None:
        warped, sdlogj = mov, float("nan")
    else:
        warped = warp_labels(mov, field)
        sdlogj = float(np.log((jacobian_determinant(field) + 3).clip(1e-9, 1e9)).std())

    dice, hd95 = {}, {}
    for i in range(1, k + 1):
        if not (fix == i).any() or not (mov == i).any():
            dice[i] = hd95[i] = float("nan")
            continue
        dice[i] = _dice(fix == i, warped == i)
        hd95[i] = float(compute_robust_hausdorff(
            compute_surface_distances(fix == i, warped == i, np.ones(3)),
            95.0,
        ))

    out = {
        "dice": float(np.nanmean(list(dice.values()))),
        "hd95_mm": spacing_mm * float(np.nanmean(list(hd95.values()))),
        "sdlogj": sdlogj,
    }
    out.update({f"dice_{i}": v for i, v in dice.items()})
    out.update({f"hd95_{i}": spacing_mm * v for i, v in hd95.items()})
    return out


def field_landmarks(
    field: np.ndarray,
    query_landmarks: Dict[int, np.ndarray],
    target_landmarks: Dict[int, np.ndarray],
    target_shape,
    spacing,
) -> "pd.DataFrame":
    """Landmark errors of one directed pair mapped by a backward field on the query grid.

    The target voxel matching query voxel p is p + u(p). Each landmark visible in both volumes is
    taken at its nearest query voxel p, mapped to p + u(p) and scored at the nearest target voxel.

    Args:
        field: (X, Y, Z, 3) displacement in voxels on the query grid.
        query_landmarks: landmark number -> (3,) voxel coordinates in the query volume.
        target_landmarks: landmark number -> (3,) voxel coordinates in the target volume.
        target_shape: (X', Y', Z') of the target volume.
        spacing: voxel spacing of the target volume in mm.

    Returns:
        The columns ``landmark`` and ``error_mm``.
    """
    import pandas as pd
    common = sorted(set(query_landmarks) & set(target_landmarks))
    p = np.floor(np.stack([query_landmarks[a] for a in common]) + 0.5).astype(np.int64)
    mapped = p + np.asarray(field[p[:, 0], p[:, 1], p[:, 2]], np.float64)
    vox = np.clip(
        np.floor(mapped + 0.5).astype(np.int64),
        0,
        np.asarray(target_shape[:3], np.int64) - 1,
    )
    truth = np.stack([target_landmarks[a] for a in common])
    err = np.linalg.norm((vox - truth) * np.asarray(spacing, np.float64), axis=1)
    return pd.DataFrame({"landmark": common, "error_mm": err})
