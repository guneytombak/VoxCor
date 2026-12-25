"""The spectral family of the VoxCor fit (Appendix A.4, Fig. C.9 and C.10).

Every member is solved from the saved moments of one fit. So the family, the shrinkage grid, the
single-plane fits and the output widths need no second pass over the data.

    # model.projection is the rCCA fit, as after model.fit(pairs).
    moments = fit_with_moments(model, pairs)
    save_moments(moments, "moments.pt")
    save_member(load_moments("moments.pt"), "projection_pls.pt", member="PLS")
    # Plane 2 on an RAS or ALS array: axial.
    save_member(moments, "projection_axial.pt", member="rCCA", plane=2)

Members. The fixed side is I and the moving side J. Sigma are the covariances of the paired cells
(Section 2.2).

    PLS         PLS-SVD                  gamma = 1: Gamma_V = s_V^{-1/2} I
    PLSC        PLS correlation          diag(Sigma~_V)^{-1/2}, gamma = 1e-3, Sigma~ the shrunk
                                         covariance
    CCA         near-CCA                 Sigma~_V^{-1/2}, gamma = 1e-3
    rCCA        regularized CCA          Sigma~_V^{-1/2}, gamma = 0.1 (``shrink`` sets the grid's
                                         other values)
    PCA-CCA     PCA-truncated CCA        P_V E_V^{-1/2} P_V^T, k = min(3d, C/2) leading
                                         eigenvectors of Sigma_V
    Procrustes  PCA + Procrustes         W_I = P_I, W_J = P_J B A^T with
                                         P_I^T Sigma_IJ P_J = A S B^T, P_V the d leading
                                         eigenvectors of Sigma_V

Every eigenvalue below 1e-6 of the largest of the decomposed matrix is raised to that value. For
PLSC the same holds for every diagonal entry. A single-plane member is solved on that plane's
channel block of the moments. It is written with zero rows for the other two planes, so
``voxcor.Projection`` applies it unchanged. A member is written as a VoxCor ``projection.pt`` that
``voxcor.VoxCor.load_pt`` and ``get_descriptor(name="voxcor")`` read.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import torch

import voxcor
from voxcor.rcca import RCCA, _inv_sqrt, _shrink, pair_cells

EIG_FLOOR = 1e-6
MEMBERS = {
    "PLS": {"kind": "cross", "shrink": 1.0, "diag": False},
    "PLSC": {"kind": "cross", "shrink": 1e-3, "diag": True},
    "CCA": {"kind": "cross", "shrink": 1e-3, "diag": False},
    "rCCA": {"kind": "cross", "shrink": 0.1, "diag": False},
    "PCA-CCA": {"kind": "PCA-CCA"},
    "Procrustes": {"kind": "Procrustes"},
}


# ── Moments ───────────────────────────────────────────────────


def fit_with_moments(model: "voxcor.VoxCor", pairs: Sequence["voxcor.Pair"]) -> Dict[str, object]:
    """Fit as ``model.fit(pairs)`` and also return the fit's moments.

    The same two passes run over the same cells, so the projection is the same. The pass-1 sums and
    the pass-2 centered second moments are kept.

    Args:
        model: an unfitted ``voxcor.VoxCor``; its projection is set.
        pairs: the paired volumes.

    Returns:
        The moments: the pair count of each pass, the sums and the second moments per side and the
        cross moments, with the model's scale, patch size and mask setting.
    """
    tri = model.triplanar
    mask = model.mask
    acc = None
    for stage in (0, 1):
        for pair in pairs:
            m_I, m_J = pair.fixed_mask, pair.moving_mask
            if mask == "foreground":
                m_I = m_I if m_I is not None else voxcor.foreground_mask(pair.fixed)
                m_J = m_J if m_J is not None else voxcor.foreground_mask(pair.moving)
            elif mask is not None:
                raise ValueError("mask is 'foreground' or None.")

            c_I, c_J = tri.cells(pair.fixed, m_I), tri.cells(pair.moving, m_J)
            X_I, X_J = pair_cells(c_I, c_J, pair.displacement, m_J)
            if acc is None:
                acc = RCCA(X_I.shape[1], device=tri.device)
            (acc.add_first if stage == 0 else acc.add_second)(X_I, X_J)
            del c_I, c_J, X_I, X_J

    model.projection = acc.solve(model.dim, model.shrink)
    return {
        "kind": "VoxCorMoments",
        "scale": tri.scale,
        "patch": tri.patch,
        "mask": mask,
        "n": acc.n0,
        "n_second": acc.n1,
        "sum": {"fixed": acc.sum_I.cpu(), "moving": acc.sum_J.cpu()},
        "S": {"fixed": acc.S_II.cpu(), "moving": acc.S_JJ.cpu(), "cross": acc.S_IJ.cpu()},
    }


def save_moments(moments: Dict[str, object], path: str) -> None:
    torch.save(moments, path)


def load_moments(path: str) -> Dict[str, object]:
    blob = torch.load(path, map_location="cpu", weights_only=True)
    if blob.get("kind") != "VoxCorMoments":
        raise ValueError(f"{path} is not a VoxCor moments file.")
    if blob["n"] != blob["n_second"] or blob["n"] <= 0:
        raise ValueError("Both passes must have seen the same, non-empty set of pairs.")
    return blob


# ── Members ───────────────────────────────────────────────────


def _floored_eigh(S: torch.Tensor):
    lam, Q = torch.linalg.eigh(S)
    floor = EIG_FLOOR * float(lam.max().clamp_min(0.0))
    if floor <= 0.0:
        raise FloatingPointError("Non-positive covariance.")
    # Ascending.
    return lam.clamp_min(floor), Q


def _diag_inv_sqrt(S: torch.Tensor) -> torch.Tensor:
    d = torch.diag(S)
    floor = EIG_FLOOR * float(d.max().clamp_min(0.0))
    if floor <= 0.0:
        raise FloatingPointError("Non-positive variances.")
    return torch.diag(d.clamp_min(floor).rsqrt())


def solve(
    moments: Dict[str, object],
    member: str = "rCCA",
    *,
    dim: int = 24,
    shrink: Optional[float] = None,
    plane: Optional[int] = None,
) -> "voxcor.Projection":
    """One member of the family, from the moments.

    Args:
        moments: the moments of one fit.
        member: a key of ``MEMBERS``.
        dim: output channels.
        shrink: replaces a cross member's gamma.
        plane: 0, 1 or 2, the plane whose slices cross that array axis, to solve on that plane's
            channels only.

    Returns:
        The ``voxcor.Projection``.
    """
    if member not in MEMBERS:
        raise KeyError(f"unknown member {member!r}; known: {sorted(MEMBERS)}")
    p = dict(MEMBERS[member])
    if shrink is not None:
        if p["kind"] != "cross":
            raise ValueError(f"{member} has no shrinkage.")
        p["shrink"] = float(shrink)

    n = float(moments["n"])
    S_II, S_JJ, S_IJ = (
        moments["S"][k].to("cpu", torch.float64) / n for k in ("fixed", "moving", "cross")
    )
    mu_I, mu_J = (moments["sum"][k].to("cpu", torch.float64) / n for k in ("fixed", "moving"))
    C3 = S_II.shape[0]
    sl = slice(0, C3)
    if plane is not None:
        if plane not in (0, 1, 2) or C3 % 3:
            raise ValueError("plane is 0, 1 or 2 of a triplanar (3C-channel) fit.")
        C = C3 // 3
        sl = slice(plane * C, (plane + 1) * C)
        S_II, S_JJ, S_IJ = S_II[sl, sl], S_JJ[sl, sl], S_IJ[sl, sl]
    width = S_II.shape[0]
    if not 0 < dim <= width:
        raise ValueError(f"dim must be in [1, {width}], got {dim}.")

    if p["kind"] == "cross":
        if p["diag"]:
            A, B = (
                _diag_inv_sqrt(_shrink(S_II, p["shrink"])),
                _diag_inv_sqrt(_shrink(S_JJ, p["shrink"])),
            )
        else:
            A, B = _inv_sqrt(_shrink(S_II, p["shrink"])), _inv_sqrt(_shrink(S_JJ, p["shrink"]))
        U, _, Vh = torch.linalg.svd(A @ S_IJ @ B, full_matrices=False)
        W_I, W_J = A @ U[:, :dim], B @ Vh.transpose(-1, -2)[:, :dim]
    elif p["kind"] == "PCA-CCA":
        k = int(min(3 * dim, width // 2))
        if not dim <= k:
            raise ValueError(f"PCA-truncated CCA needs dim <= k, got dim={dim}, k={k}.")
        lam_I, Q_I = _floored_eigh(S_II)
        lam_J, Q_J = _floored_eigh(S_JJ)
        A = Q_I[:, -k:].flip(-1) * lam_I[-k:].flip(-1).rsqrt()
        B = Q_J[:, -k:].flip(-1) * lam_J[-k:].flip(-1).rsqrt()
        U, _, Vh = torch.linalg.svd(A.T @ S_IJ @ B, full_matrices=False)
        W_I, W_J = A @ U[:, :dim], B @ Vh.transpose(-1, -2)[:, :dim]
    else:
        # Procrustes.
        _, Q_I = _floored_eigh(S_II)
        _, Q_J = _floored_eigh(S_JJ)
        P_I, P_J = Q_I[:, -dim:].flip(-1), Q_J[:, -dim:].flip(-1)
        U, _, Vh = torch.linalg.svd(P_I.T @ S_IJ @ P_J, full_matrices=False)
        W_I, W_J = P_I, P_J @ Vh.transpose(-1, -2) @ U.transpose(-1, -2)

    if plane is not None:
        # Zero rows for the other planes' channels.
        full_I = torch.zeros((C3, dim), dtype=torch.float64)
        full_J = torch.zeros((C3, dim), dtype=torch.float64)
        full_I[sl], full_J[sl] = W_I, W_J
        W_I, W_J = full_I, full_J
    return voxcor.Projection(
        W={"fixed": W_I.contiguous(), "moving": W_J.contiguous()},
        mu={"fixed": mu_I, "moving": mu_J},
    )


def save_member(
    moments: Dict[str, object],
    path: str,
    *,
    member: str = "rCCA",
    dim: int = 24,
    shrink: Optional[float] = None,
    plane: Optional[int] = None,
) -> None:
    """Solve one member and write it as a VoxCor ``projection.pt``.

    Args:
        moments: the moments of one fit.
        path: output file.
        member: a key of ``MEMBERS``.
        dim: output channels.
        shrink: a cross member's gamma; written as 0 for the members without one.
        plane: 0, 1 or 2 for a single-plane member, or None.
    """
    proj = solve(moments, member, dim=dim, shrink=shrink, plane=plane)
    p = MEMBERS[member]
    gamma = float(shrink) if shrink is not None else float(p.get("shrink", 0.0))
    torch.save(
        {
            "kind": "VoxCor",
            "scale": moments["scale"],
            "patch": moments["patch"],
            "dim": int(dim),
            "shrink": gamma,
            "mask": moments["mask"],
            "member": member,
            "plane": plane,
            "W": proj.W,
            "mu": proj.mu,
        },
        path,
    )
