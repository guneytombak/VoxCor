"""Shared helpers of the compared descriptors.

Modality names, intensity normalizations, axis codes and float32 inference.
"""
from __future__ import annotations

import contextlib
import os
import sys
from typing import Iterator, Sequence, Tuple

import numpy as np
import torch

# ── Modalities and axis codes ──────────────────────────────────

# Modality names of the cohorts and their anatomical family.
FAMILY = {"MR": "abdomen", "CT": "abdomen", "T1w": "brain", "T2w": "brain"}

# Axis codes: per array axis, the anatomical direction in which the index
# increases (R/L right/left, A/P anterior/posterior, S/I superior/inferior).
_OPPOSITE = {"R": "L", "L": "R", "A": "P", "P": "A", "S": "I", "I": "S"}


def check_modality(modality: str) -> str:
    """Return the modality name unchanged, or raise if it is unknown.

    Args:
        modality: "MR", "CT", "T1w" or "T2w".

    Returns:
        The same modality name.
    """
    if modality not in FAMILY:
        raise ValueError(
            f"unknown modality {modality!r}; expected one of {sorted(FAMILY)}"
        )
    return modality


# ── Runtime ────────────────────────────────────────────────────


def add_to_path(code_dir: str | None) -> None:
    """Make a cloned repository importable.

    Its folder is put first on the Python path.

    Args:
        code_dir: folder of the cloned repository, or None to do nothing.
    """
    if code_dir and os.path.abspath(code_dir) not in sys.path:
        sys.path.insert(0, os.path.abspath(code_dir))


def default_device() -> torch.device:
    """CUDA if it is available, else the CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@contextlib.contextmanager
def float32_inference() -> Iterator[None]:
    """Deterministic float32 inference, without gradients.

    cuDNN runs deterministic without autotuning, and TF32 is off. On Ampere
    GPUs, PyTorch otherwise runs convolutions in TF32. The previous settings
    are restored afterwards.
    """
    b = torch.backends
    prev = (
        b.cudnn.deterministic,
        b.cudnn.benchmark,
        b.cudnn.allow_tf32,
        b.cuda.matmul.allow_tf32,
    )
    b.cudnn.deterministic, b.cudnn.benchmark = True, False
    b.cudnn.allow_tf32 = b.cuda.matmul.allow_tf32 = False

    try:
        with torch.no_grad():
            yield
    finally:
        (
            b.cudnn.deterministic,
            b.cudnn.benchmark,
            b.cudnn.allow_tf32,
            b.cuda.matmul.allow_tf32,
        ) = prev


# ── Intensity ──────────────────────────────────────────────────


def minmax(
    x: torch.Tensor,
    clip: Tuple[float, float] | None = None,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Per-volume min-max normalization to [0, 1], after an optional clip.

    Args:
        x: tensor of any shape, normalized as a whole.
        clip: optional (lo, hi) intensity range applied first.
        eps: added to the range to avoid a division by zero.

    Returns:
        Tensor of the same shape, in [0, 1].
    """
    if clip is not None:
        x = torch.clamp(x, clip[0], clip[1])
    return (x - x.min()) / (x.max() - x.min() + eps)


def window(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    """A fixed intensity window mapped to [0, 1], with clipping.

    Args:
        x: tensor of any shape.
        lo: intensity mapped to 0.
        hi: intensity mapped to 1.

    Returns:
        Tensor of the same shape, in [0, 1].
    """
    return torch.clamp((x - lo) / (hi - lo), 0.0, 1.0)


def foreground_zscore_minmax(
    x: torch.Tensor,
    lo_pct: float = 0.05,
    hi_pct: float = 99.95,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Foreground z-score, then min-max to [0, 1].

    The foreground is the voxels above the volume mean. The volume is clipped
    to the foreground's percentiles, z-scored with the foreground's mean and
    standard deviation, then min-max normalized to [0, 1]. A constant volume
    gives zeros.

    Args:
        x: tensor of any shape, normalized as a whole.
        lo_pct: lower clip percentile of the foreground.
        hi_pct: upper clip percentile of the foreground.
        eps: lower bound of the standard deviation.

    Returns:
        Tensor of the same shape, in [0, 1].
    """
    flat = x.reshape(-1)
    fg = flat[flat > flat.mean()]
    # A constant volume.
    if fg.numel() == 0:
        return torch.zeros_like(x)

    q = torch.tensor(
        [lo_pct / 100.0, hi_pct / 100.0], dtype=torch.float64, device=x.device
    )
    lo, hi = torch.quantile(fg.double(), q).to(x.dtype)
    y = torch.clamp(x, lo, hi)

    y = (y - fg.mean()) / torch.clamp(fg.std(unbiased=False), min=eps)
    y = y - y.min()
    return y / torch.clamp(y.max(), min=1e-8)


# ── Axis codes ─────────────────────────────────────────────────


def _check_axcodes(axcodes: str) -> Tuple[str, str, str]:
    """Validate three axis codes, one of each of R/L, A/P and S/I.

    Args:
        axcodes: e.g. "RAS" (case is ignored).

    Returns:
        The three codes, upper case, as a tuple.
    """
    a = tuple(axcodes.upper())
    if (
        len(a) != 3
        or any(c not in _OPPOSITE for c in a)
        or len({frozenset((c, _OPPOSITE[c])) for c in a}) != 3
    ):
        raise ValueError(
            f"bad axis codes {axcodes!r}: need one of each of R/L, A/P, S/I"
        )
    return a


def _mapping(src: str, dst: str) -> Tuple[Tuple[int, ...], Tuple[bool, ...]]:
    """Axis permutation and flips from axis codes ``src`` to ``dst``.

    Output axis i is input axis perm[i], reversed when flips[i].

    Args:
        src: axis codes of the input.
        dst: axis codes of the output.

    Returns:
        (perm, flips), each a tuple of three entries.
    """
    s, d = _check_axcodes(src), _check_axcodes(dst)
    perm, flips = [], []
    for want in d:
        j = next(j for j, have in enumerate(s) if have in (want, _OPPOSITE[want]))
        perm.append(j)
        flips.append(s[j] != want)
    return tuple(perm), tuple(flips)


def reorient(
    x: torch.Tensor,
    src: str,
    dst: str,
    spatial: Sequence[int] = (2, 3, 4),
) -> torch.Tensor:
    """Permute and flip the three spatial axes of ``x`` from ``src`` to ``dst``.

    Args:
        x: tensor, e.g. (B, C, X, Y, Z).
        src: axis codes of ``x``.
        dst: axis codes of the result.
        spatial: indices of the three spatial axes of ``x``.

    Returns:
        The reoriented tensor (a view when no flip is needed).
    """
    perm, flips = _mapping(src, dst)
    axes = list(spatial)

    order = list(range(x.ndim))
    for out_i, in_i in enumerate(perm):
        order[axes[out_i]] = axes[in_i]
    y = x.permute(*order)

    flip_axes = [axes[i] for i, f in enumerate(flips) if f]
    return torch.flip(y, flip_axes) if flip_axes else y


def to_numpy(feat: torch.Tensor) -> np.ndarray:
    """Convert a batched feature map to a numpy array.

    Args:
        feat: (1, C, X, Y, Z) tensor.

    Returns:
        (C, X, Y, Z) float32 numpy array.
    """
    return feat[0].float().cpu().numpy()
