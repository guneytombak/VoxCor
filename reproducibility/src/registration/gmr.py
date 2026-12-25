"""Global-matching registration (GMR, Section 3.5, Appendix B).

GMR uses the descriptors to find correspondences over the whole volume. Nothing in it is tuned per
descriptor.

1. Keypoints: the centers of a regular lattice of cells of stride round((n_nonzero / 4096)^(1/3)),
   kept where the fixed volume is non-zero.
2. Matching: each keypoint's descriptor is matched to the voxel of the moving volume with the
   highest cosine similarity. A match is kept when the matched voxel's own best match in the fixed
   volume falls in the keypoint's lattice cell.
3. Affine: a 12-parameter affine transformation in millimeters by FAST-LTS (Rousseeuw and Van
   Driessen) at coverage h = floor((n + 5) / 2). It is reweighted at the chi-square quantile 0.98758
   (3 degrees of freedom) and refitted by least squares on its inliers.
4. Spline: an approximating thin-plate spline with U(r) = r through the inliers. Its one smoothing
   parameter is chosen by generalized cross-validation over 1e-6 to 1e6 times the median kernel
   value. With fewer than five inliers, the spline is the affine transformation.

The identity is imputed only when the affine transformation is undetermined: no keypoints, fewer
than four mutual matches, or a rank-deficient design. The pair then counts as failed and is kept.
Every other result is kept as measured. It is flagged when it has too few inliers, a non-positive
determinant or a singular value outside [0.4, 2.5].

Both volumes lie on the same isotropic evaluation grid. Millimeters are voxel indices times the
spacing.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch
from scipy.stats import chi2, norm

N_KEYPOINTS = 4096

# FAST-LTS defaults: elemental starts, C-steps per start, starts refined, C-steps when refining.
LTS_STARTS = 500
LTS_CSTEPS = 2
LTS_BEST = 10
LTS_MAX_ITER = 100

# The quantile 0.98758 of chi2 with 3 degrees of freedom.
REWEIGHT_CHI2 = float(chi2.ppf(2 * norm.cdf(2.5) - 1, 3))
GCV_GRID = np.logspace(-6, 6, 41)
SV_BAND = (0.4, 2.5)
EPS = 1e-8
CHUNK = 1 << 16


# ── Keypoints and matching ──────────────────────────────────


def keypoints(volume: np.ndarray, n: int = N_KEYPOINTS) -> Tuple[int, np.ndarray]:
    """The keypoint lattice of the fixed volume.

    Args:
        volume: (X, Y, Z) fixed volume.
        n: target number of keypoints.

    Returns:
        The lattice stride, and the (k, 3) voxel indices of the cell centers where the volume is
        non-zero.
    """
    nonzero = np.asarray(volume) != 0
    stride = max(1, int(round((int(nonzero.sum()) / n) ** (1.0 / 3.0))))
    axes = [np.arange(stride // 2, d, stride) for d in nonzero.shape]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    return stride, grid[nonzero[grid[:, 0], grid[:, 1], grid[:, 2]]].astype(np.int64)


def _rows(features: np.ndarray, device) -> torch.Tensor:
    """(C, X, Y, Z) descriptors as (X * Y * Z, C) float32 rows in C order."""
    t = torch.as_tensor(np.ascontiguousarray(features), dtype=torch.float32, device=device)
    return t.reshape(t.shape[0], -1).T


def _unit(x: torch.Tensor) -> torch.Tensor:
    """Rows scaled to unit length."""
    return x / (torch.linalg.vector_norm(x, dim=1, keepdim=True) + EPS)


def best_match(queries: torch.Tensor, keys: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
    """For each query row, the key row of highest cosine similarity.

    Ties go to the lowest index. A non-finite similarity ranks last.

    Args:
        queries: (n, C) rows.
        keys: (m, C) rows.

    Returns:
        (n,) index of the best key row, and (n,) its similarity.
    """
    q = _unit(queries)
    best_v = torch.full((q.shape[0],), -float("inf"), device=q.device)
    best_i = torch.full((q.shape[0],), -1, dtype=torch.int64, device=q.device)
    tf32 = torch.backends.cuda.matmul.allow_tf32

    # Full float32 products.
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for lo in range(0, keys.shape[0], CHUNK):
            s = torch.nan_to_num(q @ _unit(keys[lo:lo + CHUNK]).T, nan=-float("inf"))
            v, i = s.max(dim=1)
            better = v > best_v
            best_v = torch.where(better, v, best_v)
            best_i = torch.where(better, i + lo, best_i)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
    best_i = torch.where(best_i < 0, torch.zeros_like(best_i), best_i)
    return best_i.cpu().numpy(), best_v.cpu().numpy()


def mutual_matches(
    fixed_features: np.ndarray,
    moving_features: np.ndarray,
    kp: np.ndarray,
    stride: int,
    device="cpu",
) -> Tuple[np.ndarray, np.ndarray]:
    """The best match of each keypoint, and whether it is mutual.

    A match is mutual when its own best match in the fixed volume lies in the keypoint's lattice
    cell.

    Args:
        fixed_features: (C, X, Y, Z) fixed descriptors.
        moving_features: (C, X', Y', Z') moving descriptors.
        kp: (k, 3) keypoint voxel indices.
        stride: lattice stride.
        device: torch device of the matching.

    Returns:
        (k, 3) moving voxel of each match, and (k,) boolean mutual.
    """
    fshape, mshape = fixed_features.shape[1:], moving_features.shape[1:]
    frows, mrows = _rows(fixed_features, device), _rows(moving_features, device)
    m_idx, m_score = best_match(frows[np.ravel_multi_index(tuple(kp.T), fshape)], mrows)
    b_idx, _ = best_match(mrows[m_idx], frows)
    back = np.stack(np.unravel_index(b_idx, fshape), -1)
    mutual = (back // stride == kp // stride).all(1) & np.isfinite(m_score)
    return np.stack(np.unravel_index(m_idx, mshape), -1), mutual


# ── Affine (FAST-LTS) ───────────────────────────────────────


def _design(x: np.ndarray) -> np.ndarray:
    """The design matrix [x, 1]."""
    return np.hstack([np.asarray(x, np.float64), np.ones((len(x), 1))])


def _lstsq(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Least-squares solution B of X B = Y."""
    return np.linalg.lstsq(X, Y, rcond=None)[0]


def _consistency(h: int, n: int) -> float:
    """Consistency factor of the trimmed squared residual norms of 3D Gaussian errors."""
    a = h / n
    return 1.0 if a >= 1.0 else float(a / chi2.cdf(chi2.ppf(a, 3), 5))


def lts_affine(src: np.ndarray, dst: np.ndarray, seed: int = 0) -> Dict:
    """Robust affine fit dst ~ [src, 1] B.

    Args:
        src: (n, 3) fixed points in mm.
        dst: (n, 3) moving points in mm.
        seed: seed of the elemental starts.

    Returns:
        ``B`` (4, 3), the boolean ``inliers``, ``failed`` (B undetermined, so the identity is
        imputed), and the flags ``too_few_inliers`` and ``det_nonpositive``, which never change B.
    """
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    n = len(src)
    h = (n + 5) // 2
    out = {
        "B": np.vstack([np.eye(3), np.zeros((1, 3))]),
        "inliers": np.zeros(n, bool),
        "failed": False,
        "too_few_inliers": False,
        "det_nonpositive": False,
    }
    X = _design(src)
    if n < 4 or np.linalg.matrix_rank(X) < 4:
        out["failed"] = True
        return out
    rng = np.random.default_rng(seed)

    def r2(B):
        d = X @ B - dst
        return (d * d).sum(1)

    def csteps(B, k):
        obj = np.inf
        for _ in range(k):
            idx = np.argpartition(r2(B), h - 1)[:h]
            B = _lstsq(X[idx], dst[idx])
            new = float(np.sort(r2(B))[:h].sum())
            if new >= obj:
                obj = new
                break
            obj = new
        return B, obj

    # Elemental starts of four points. Coplanar ones are redrawn.
    starts, degenerate = [], 0
    while len(starts) < LTS_STARTS:
        idx = rng.choice(n, 4, replace=False)
        if np.linalg.matrix_rank(X[idx]) < 4:
            degenerate += 1
            if degenerate > 100 * LTS_STARTS:
                out["failed"] = True
                return out
            continue
        starts.append(csteps(np.linalg.solve(X[idx], dst[idx]), LTS_CSTEPS))

    starts.sort(key=lambda t: t[1])
    best = min((csteps(B, LTS_MAX_ITER) for B, _ in starts[:LTS_BEST]), key=lambda t: t[1])[0]

    # Reweighting and the final least-squares fit on the inliers.
    res = r2(best)
    sigma2 = np.sort(res)[:h].sum() / (3 * h) * _consistency(h, n)
    inl = res <= REWEIGHT_CHI2 * sigma2
    out["inliers"] = inl
    out["too_few_inliers"] = bool(inl.sum() < h)
    if np.linalg.matrix_rank(X[inl]) < 4:
        out["failed"] = True
        return out
    out["B"] = _lstsq(X[inl], dst[inl])
    out["det_nonpositive"] = bool(np.linalg.det(out["B"][:3, :3]) <= 0)
    return out


# ── Thin-plate spline ───────────────────────────────────────


def _kernel(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """-|a - b|: U(r) = r with the sign that makes the smoothing system positive definite."""
    d = a[:, None, :] - b[None, :, :]
    return -np.sqrt((d * d).sum(-1))


def tps_fit(x: np.ndarray, y: np.ndarray) -> Dict:
    """Approximating thin-plate spline f(p) = [p, 1] a + sum_i w_i U(|p - x_i|) through (x, y).

    The smoothing parameter n * lambda is chosen by generalized cross-validation over ``GCV_GRID``
    times the median |kernel| value.

    Args:
        x: (n, 3) fixed points in mm.
        y: (n, 3) moving points in mm.

    Returns:
        The centers ``x``, the kernel weights ``w`` (n, 3) and the affine part ``a`` (4, 3).
    """
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    n = len(x)
    Q, R = np.linalg.qr(_design(x), mode="complete")
    Q1, Q2, R = Q[:, :4], Q[:, 4:], R[:4]
    K = _kernel(x, x)
    M = Q2.T @ K @ Q2
    d, V = np.linalg.eigh((M + M.T) / 2)
    d = np.clip(d, 0.0, None)
    z = V.T @ (Q2.T @ y)

    # Generalized cross-validation over the grid of smoothing parameters.
    base = float(np.median(np.abs(K[np.triu_indices(n, 1)]))) if n > 1 else 1.0
    base = base if base > 0 else 1.0
    scores = []
    for g in GCV_GRID:
        f = g * base / (d + g * base)
        tr = float(f.sum())
        scores.append(n * float(((f[:, None] * z) ** 2).sum()) / (tr * tr) if tr > 0 else np.inf)

    nl = GCV_GRID[int(np.argmin(scores))] * base
    w = Q2 @ (V @ (z / (d + nl)[:, None]))
    a = np.linalg.solve(R, Q1.T @ (y - K @ w - nl * w))
    return {"x": x, "w": w, "a": a}


# ── Dense field ─────────────────────────────────────────────


def voxel_field(
    transform: Optional[Dict],
    shape,
    spacing_mm: float,
    device="cpu",
) -> np.ndarray:
    """The backward voxel displacement u(x) = T(s x) / s - x on the fixed grid.

    Args:
        transform: None (identity), {"B": affine} or a thin-plate spline from :func:`tps_fit`.
        shape: (X, Y, Z) of the fixed grid.
        spacing_mm: isotropic voxel spacing s.
        device: torch device of the evaluation.

    Returns:
        (X, Y, Z, 3) float64 field.
    """
    shape = tuple(int(n) for n in shape)
    if transform is None:
        return np.zeros(shape + (3,))
    axes = [torch.arange(n, dtype=torch.float64, device=device) for n in shape]
    vox = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    mm = vox * spacing_mm

    if "B" in transform:
        B = torch.as_tensor(transform["B"], dtype=torch.float64, device=device)
        mapped = mm @ B[:3] + B[3]
    else:
        xk, w, a = (
            torch.as_tensor(transform[k], dtype=torch.float64, device=device)
            for k in ("x", "w", "a")
        )
        mapped = torch.empty_like(mm)
        for lo in range(0, mm.shape[0], CHUNK):
            p = mm[lo:lo + CHUNK]
            mapped[lo:lo + CHUNK] = p @ a[:3] + a[3] - torch.cdist(p, xk) @ w
    return (mapped / spacing_mm - vox).reshape(shape + (3,)).cpu().numpy()


# ── One pair ────────────────────────────────────────────────


def register(
    fixed_features: np.ndarray,
    moving_features: np.ndarray,
    fixed_volume: np.ndarray,
    spacing_mm: float,
    seed: int = 0,
    device="cpu",
) -> Dict:
    """GMR of one pair.

    Args:
        fixed_features: (C, X, Y, Z) fixed descriptors.
        moving_features: (C, X', Y', Z') moving descriptors.
        fixed_volume: (X, Y, Z) fixed volume, for the keypoints.
        spacing_mm: isotropic voxel spacing.
        seed: seed of FAST-LTS.
        device: torch device of the matching.

    Returns:
        The ``affine`` and ``spline`` transformations (None for the imputed identity), ``failed``,
        the counts and the flags.
    """
    stride, kp = keypoints(fixed_volume)
    out = {
        "affine": None,
        "spline": None,
        "failed": True,
        "n_keypoints": len(kp),
        "n_mutual": 0,
        "n_inliers": 0,
        "too_few_inliers": False,
        "det_nonpositive": False,
        "sv_out_of_band": False,
    }
    if not len(kp):
        return out

    moving_vox, mutual = mutual_matches(fixed_features, moving_features, kp, stride, device)
    src, dst = kp[mutual] * spacing_mm, moving_vox[mutual] * spacing_mm
    lts = lts_affine(src, dst, seed)
    out.update(
        n_mutual=int(mutual.sum()),
        n_inliers=int(lts["inliers"].sum()),
        failed=lts["failed"],
        too_few_inliers=lts["too_few_inliers"],
        det_nonpositive=lts["det_nonpositive"],
    )
    if lts["failed"]:
        return out

    sv = np.linalg.svd(lts["B"][:3, :3], compute_uv=False)
    out["sv_out_of_band"] = bool((sv < SV_BAND[0]).any() or (sv > SV_BAND[1]).any())
    out["affine"] = {"B": lts["B"]}
    inl = lts["inliers"]
    out["spline"] = out["affine"] if inl.sum() < 5 else tps_fit(src[inl], dst[inl])
    return out
