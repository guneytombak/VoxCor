"""Globally-Initialized ConvexAdam (GICA, Section 3.5, Appendix B).

GICA is BandSlice followed by ConvexAdam on the same descriptors. ConvexAdam alone starts from the
identity. For one configuration, a registration returns its candidates: the discrete result, the 16
Adam results (60, 80, 100 or 120 iterations, then 0 to 3 smoothing passes) and, for GICA, the
BandSlice result alone. Outside this module a candidate is written as Table B.3 names it
(:func:`result_of`).

The 24-channel descriptors are scaled to unit length inside ConvexAdam, and the regularization
weight lambda is applied as 0.1 lambda. MIND-SSC and Anatomix are used as they are.

Settings are selected per descriptor on search pairs disjoint from the test pairs (:func:`select`).
"""
from __future__ import annotations

import re
import time
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from ..affine.band_slice import ETA_DIFFERENT_PERSONS, ETA_SAME_PERSON, BandSlice
from ..displacement import AffineDisplacement
from ..evaluation import scale_shift_field
from .convex_adam import ConvexAdam

REFINEMENTS = {"iters_adam": (60, 80, 100, 120), "iters_smooth": (0, 1, 2, 3)}
STRUCTURAL = ("lambda_weight", "grid_sp", "disp_hw", "grid_sp_adam", "gauss_sigma")
DEFAULT = {"lambda_weight": 1.0, "grid_sp": 3, "disp_hw": 5, "grid_sp_adam": 2, "gauss_sigma": 1.6}
DEFAULT_RESULT = {"result": "adam", "adam_iterations": 80, "smoothing_passes": 1}


# ── Registration ────────────────────────────────────────────


class GICA:
    """GICA or ConvexAdam alone, for one configuration.

    Args:
        kind: "gica" (BandSlice, then ConvexAdam) or "ca" (ConvexAdam alone).
        configuration: the five settings of :data:`STRUCTURAL`.
        l2: True for the 24-channel descriptors.
        axis_order: the anatomical plane normal to each array axis.
        same_person: sets BandSlice's eta, 0.99 for the abdominal MR-CT pairs and 0.1 for pairs of
            different persons.
        refinements: Adam iterations and smoothing passes of the candidates.
        device: torch device.
    """

    def __init__(
        self,
        kind: str,
        configuration: Mapping[str, float],
        l2: bool,
        axis_order: Sequence[str],
        same_person: bool,
        refinements: Mapping[str, Sequence[int]] = REFINEMENTS,
        device=None,
    ):
        if kind not in ("gica", "ca"):
            raise ValueError(f"kind must be 'gica' or 'ca', got {kind!r}")
        self.kind = kind
        c = {k: configuration[k] for k in STRUCTURAL}
        c["lambda_weight"] = (0.1 if l2 else 1.0) * float(c["lambda_weight"])
        self.convex_adam = ConvexAdam(
            **c,
            iters_adam=refinements["iters_adam"],
            iters_smooth=refinements["iters_smooth"],
            l2=l2,
            device=device,
        )
        self.band_slice = BandSlice(
            axis_order,
            eta=ETA_SAME_PERSON if same_person else ETA_DIFFERENT_PERSONS,
            device=device,
        )

    def initialization(self, fixed, moving) -> AffineDisplacement:
        """BandSlice of one pair.

        It does not depend on the configuration, so it is computed once per pair.
        """
        return self.band_slice(torch.as_tensor(fixed), torch.as_tensor(moving))

    def __call__(
        self,
        fixed,
        moving,
        init: Optional[AffineDisplacement] = None,
        fixed_adam=None,
        moving_adam=None,
    ) -> Dict[str, torch.Tensor]:
        """The candidates of one pair.

        Args:
            fixed: (X, Y, Z, C) fixed descriptors.
            moving: (X', Y', Z', C) moving descriptors.
            init: the BandSlice result, computed here if None.
            fixed_adam: other fixed descriptors for the Adam step (searched MIND-SSC).
            moving_adam: other moving descriptors for the Adam step.

        Returns:
            Candidate name -> (X, Y, Z, 3) backward voxel displacement.
        """
        if self.kind == "ca":
            return self.convex_adam(fixed, moving, None, fixed_adam, moving_adam)
        init = init if init is not None else self.initialization(fixed, moving)
        out = self.convex_adam(fixed, moving, init, fixed_adam, moving_adam)

        # float64 arithmetic.
        affine = scale_shift_field(init.scales.numpy(), init.shifts.numpy(), init.shape)
        return {"affine": torch.from_numpy(affine), **out}


# ── Selection ───────────────────────────────────────────────

RESULT_KEYS = ("result", "adam_iterations", "smoothing_passes")


def result_of(candidate: str) -> Dict[str, object]:
    """A candidate as Table B.3 names it.

    Args:
        candidate: "affine", "convex" or "e<iterations>_s<passes>".

    Returns:
        The BandSlice result alone, the discrete result, or the Adam result after a number of
        iterations and smoothing passes.
    """
    if candidate == "affine":
        return {"result": "bandslice"}
    if candidate == "convex":
        return {"result": "discrete"}
    m = re.fullmatch(r"e(\d+)_s(\d+)", candidate)
    if m is None:
        raise ValueError(f"unknown candidate {candidate!r}")
    return {
        "result": "adam",
        "adam_iterations": int(m.group(1)),
        "smoothing_passes": int(m.group(2)),
    }


def candidate_of(setting: Mapping[str, object]) -> str:
    """The inverse of :func:`result_of`.

    Args:
        setting: a mapping with ``result``, and for Adam the iterations and smoothing passes.

    Returns:
        The candidate name.
    """
    kind = setting["result"]
    if kind == "bandslice":
        return "affine"
    if kind == "discrete":
        return "convex"
    if kind == "adam":
        return f"e{int(setting['adam_iterations'])}_s{int(setting['smoothing_passes'])}"
    raise ValueError(f"unknown result {kind!r}")


def candidate_rank(candidate: str) -> Tuple[int, int, int]:
    """Cost order of the candidates.

    Affine first, then convex, then the Adam results by iterations and smoothing passes.
    """
    if candidate == "affine":
        return (0, 0, 0)
    if candidate == "convex":
        return (1, 0, 0)
    m = re.fullmatch(r"e(\d+)_s(\d+)", candidate)
    if m is None:
        raise ValueError(f"unknown candidate {candidate!r}")
    return (2, int(m.group(1)), int(m.group(2)))


def structural_rank(configuration: Mapping[str, float]) -> Tuple[int, int, int]:
    """Cost order of the configurations.

    Coarser discrete grid first, then coarser Adam grid, then smaller half-width.
    """
    return (
        -int(configuration["grid_sp"]),
        -int(configuration["grid_sp_adam"]),
        int(configuration["disp_hw"]),
    )


def select(
    rows: Iterable[Mapping],
    search_pairs: Sequence[str],
    configurations: Sequence[Mapping],
) -> Dict:
    """The selected configuration and candidate, by the highest mean Dice on the search pairs.

    A candidate that fails, or has a non-finite Dice, on any search pair is not selectable. An exact
    tie goes to the cheaper candidate, then the cheaper configuration, then the lower configuration
    index.

    Args:
        rows: dicts with ``pair``, ``configuration`` (index), ``candidate``, ``dice`` and
            ``failed``.
        search_pairs: the search pairs.
        configurations: the configurations, by index.

    Returns:
        ``configuration`` (index), ``candidate`` and ``mean_search_dice``.
    """
    pairs = set(search_pairs)
    scores: Dict[Tuple[int, str], Dict[str, float]] = {}
    dropped = set()
    for r in rows:
        if r["pair"] not in pairs:
            raise ValueError(f"{r['pair']!r} is not a search pair")
        key = (int(r["configuration"]), str(r["candidate"]))
        if r["failed"] or not np.isfinite(r["dice"]):
            dropped.add(key)
        else:
            scores.setdefault(key, {})[r["pair"]] = float(r["dice"])

    means = {
        k: float(np.mean([v[p] for p in sorted(pairs)]))
        for k, v in scores.items()
        if k not in dropped and set(v) == pairs
    }
    if not means:
        raise ValueError("no selectable candidate")

    top = max(means.values())
    tied = [k for k, v in means.items() if v == top]
    for rank in (
        lambda k: candidate_rank(k[1]),
        lambda k: structural_rank(configurations[k[0]]),
        lambda k: k[0],
    ):
        best = min(rank(k) for k in tied)
        tied = [k for k in tied if rank(k) == best]
    return {"configuration": tied[0][0], "candidate": tied[0][1], "mean_search_dice": top}


# ── Fitting correspondences ─────────────────────────────────

# The 12 neighbor pairs of MIND-SSC as offsets in {0, 1, 2} of a 3 x 3 x 3 kernel.
_SIX = ((0, 1, 1), (1, 1, 0), (1, 0, 1), (1, 1, 2), (2, 1, 1), (1, 2, 1))
_PAIRS = [
    (a, b)
    for i, a in enumerate(_SIX)
    for j, b in enumerate(_SIX)
    if i > j and sum((p - q) ** 2 for p, q in zip(a, b)) == 2
]

# The output channel order.
_MIND_ORDER = [6, 8, 1, 11, 2, 10, 0, 7, 9, 4, 5, 3]


def mind_ssc_conv(img: torch.Tensor, radius: int = 2, dilation: int = 2) -> torch.Tensor:
    """MIND-SSC with the shifted images taken by dilated convolutions with one-hot kernels.

    This is how the paper computed the fitting correspondences. On a GPU the convolutions run with
    the default cuDNN settings, so the result differs from that of exact shifts
    (``voxcor.mask.mind_ssc``) at floating-point level. On a CPU the two are equal.

    Args:
        img: (N, 1, D, H, W) volume.
        radius: radius of the patch.
        dilation: distance of the neighbors.

    Returns:
        (N, 12, D, H, W) descriptors.
    """
    kernels = [torch.zeros(12, 1, 3, 3, 3, device=img.device, dtype=img.dtype) for _ in range(2)]
    for c, pair in enumerate(_PAIRS):
        for k, (x, y, z) in zip(kernels, pair):
            k[c, 0, x, y, z] = 1

    padded = F.pad(img, (dilation,) * 6, mode="replicate")
    diff = (
        F.conv3d(padded, kernels[0], dilation=dilation)
        - F.conv3d(padded, kernels[1], dilation=dilation)
    )
    ssd = F.avg_pool3d(F.pad(diff ** 2, (radius,) * 6, mode="replicate"), 2 * radius + 1, stride=1)

    mind = ssd - torch.min(ssd, 1, keepdim=True)[0]
    var = torch.mean(mind, 1, keepdim=True)
    mv = max(var.mean().item(), torch.finfo(var.dtype).eps)
    var = torch.clamp(var, mv * 0.001, mv * 1000.0)
    return torch.exp(-(mind / var))[:, _MIND_ORDER]


def fill_outside(volume: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Voxels outside ``mask`` replaced by the value of the nearest voxel inside it.

    The nearest voxel comes from a Euclidean distance transform on every second voxel, interpolated
    back. This keeps the background out of MIND-SSC near the boundary.

    Args:
        volume: (X, Y, Z) volume.
        mask: (X, Y, Z) foreground mask.

    Returns:
        (1, 1, X, Y, Z) filled volume.
    """
    from scipy.ndimage import distance_transform_edt

    shape = volume.shape
    pad = [0 if s % 2 == 0 else 1 for s in shape]
    pad_dims = [0, pad[2], 0, pad[1], 0, pad[0]]
    vol = F.pad(volume[None, None], pad_dims, mode="replicate")
    msk = F.pad(mask[None, None].float(), pad_dims, mode="constant", value=0)
    inside = (F.avg_pool3d(F.pad(msk, (1,) * 6, mode="replicate"), 3, stride=1) > 0.9)[0, 0]

    nearest = distance_transform_edt(
        (inside[::2, ::2, ::2] == 0).cpu().numpy(),
        return_indices=True,
    )[1]
    sub = vol[0, 0, ::2, ::2, ::2].contiguous()
    A, B, C = sub.shape
    flat = torch.as_tensor(nearest[0] * (B * C) + nearest[1] * C + nearest[2], device=volume.device)
    filled = F.interpolate(
        sub.reshape(-1)[flat.reshape(-1)].view(1, 1, A, B, C),
        scale_factor=2,
        mode="trilinear",
        align_corners=False,
    ).to(volume.dtype)

    ff, src, mm = filled.view(-1), vol.view(-1), inside.reshape(-1)
    ff[mm] = src[mm]
    return filled[0, 0][: shape[0], : shape[1], : shape[2]][None, None]


def fitting_correspondence(
    fixed: np.ndarray,
    moving: np.ndarray,
    axis_order: Sequence[str],
    modalities: Tuple[str, str] = ("MR", "CT"),
    device=None,
) -> Tuple[np.ndarray, Dict]:
    """The correspondence field of one AbdomenMRCT pair of the same subject (Appendix A.6).

    GICA with MIND-SSC (radius 2, dilation 2) on the volumes filled outside their MIND-SSC
    foreground masks (threshold 0.99). BandSlice with eta = 0.99, ConvexAdam in the default
    configuration, and the result after 80 Adam iterations and one smoothing pass.

    Args:
        fixed: raw fixed volume on the evaluation grid (MR bias-corrected).
        moving: raw moving volume on the evaluation grid.
        axis_order: the anatomical plane normal to each array axis.
        modalities: (fixed, moving). MR is fixed for the fitting pairs. The same-subject reference
            on the labeled pairs uses either direction.
        device: torch device, by default the GPU when there is one.

    Returns:
        (X, Y, Z, 3) float32 field in voxels on the fixed grid: the moving voxel matching fixed
        voxel p is p + u(p). And a record with the BandSlice ``shifts`` and ``scales`` per array
        axis (moving = scale * fixed + shift, in voxels), the registration time ``seconds`` and
        the peak GPU memory ``gpu_peak_gib`` (NaN on CPU).
    """
    import voxcor

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    cuda = torch.device(device).type == "cuda"
    prepared = []
    for vol, modality in zip((fixed, moving), modalities):
        norm = voxcor.normalize(vol, modality, "abdomen")
        prepared.append((norm, voxcor.foreground_mask(norm, threshold=0.99, device=device)))

    # Timed as in the paper: the registration (masked MIND-SSC, BandSlice, ConvexAdam), up to the
    # field on the host.
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    feats = []
    for norm, mask in prepared:
        img = fill_outside(
            torch.as_tensor(np.asarray(norm), dtype=torch.float32, device=device),
            torch.as_tensor(np.asarray(mask), device=device),
        )
        with torch.no_grad():
            feats.append(mind_ssc_conv(img, radius=2, dilation=2)[0].permute(1, 2, 3, 0).float())

    g = GICA(
        "gica",
        DEFAULT,
        l2=False,
        axis_order=axis_order,
        same_person=True,
        refinements={"iters_adam": (80,), "iters_smooth": (1,)},
        device=device,
    )
    init = g.initialization(feats[0], feats[1])
    field = g(feats[0], feats[1], init=init)[candidate_of(DEFAULT_RESULT)].cpu()
    if cuda:
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if cuda else float("nan")

    return field.numpy().astype(np.float32), {
        "shifts": init.shifts.tolist(),
        "scales": init.scales.tolist(),
        "seconds": seconds,
        "gpu_peak_gib": peak,
    }
