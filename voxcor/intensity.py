"""Intensity normalization of the paper: every volume on its own, to [0, 1].

- ``preset="abdomen"``: MR is clipped at its 0th and 97th percentiles. CT is windowed at level
  50 HU, width 400 HU.
- ``preset="brain"``: T1w and T2w are clipped at their 1st and 99th percentiles.

The input is the resampled volume. MR is bias-field corrected (N4) beforehand, outside this package.
"""
from __future__ import annotations

import numpy as np

__all__ = ["normalize", "PRESETS"]

_EPS = 1e-8
PRESETS = {
    "abdomen": {"MR": ("percentile", 0.0, 97.0), "CT": ("window", 50.0, 400.0)},
    "brain": {"T1w": ("percentile", 1.0, 99.0), "T2w": ("percentile", 1.0, 99.0)},
}


def normalize(volume: np.ndarray, modality: str, preset: str) -> np.ndarray:
    """Normalize one volume by the paper's rule for this preset and modality.

    Args:
        volume: (X, Y, Z) intensities.
        modality: "MR" or "CT" (abdomen), "T1w" or "T2w" (brain).
        preset: "abdomen" or "brain".

    Returns:
        (X, Y, Z) float32 in [0, 1].
    """
    if preset not in PRESETS or modality not in PRESETS[preset]:
        raise ValueError(
            f"No rule for preset {preset!r}, modality {modality!r}; known: {PRESETS}."
        )
    kind, a, b = PRESETS[preset][modality]
    x = np.asarray(volume, dtype=np.float32)

    if kind == "percentile":
        lo, hi = float(np.percentile(x.reshape(-1), a)), float(np.percentile(x.reshape(-1), b))
        if abs(hi - lo) < _EPS:
            raise ValueError(f"Degenerate intensity range [{lo}, {hi}].")
        return np.clip((x - lo) / (hi - lo + _EPS), 0.0, 1.0).astype(np.float32, copy=False)

    # The CT window.
    lo, hi = a - b / 2.0, a + b / 2.0
    return ((np.clip(x, lo, hi) - lo) / (hi - lo + _EPS)).astype(np.float32, copy=False)
