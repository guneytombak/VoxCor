"""Small synthetic paired volumes with a known displacement, and a tiny random 2D encoder.

Neither needs restricted data or encoder weights. Together they let the examples and the test run
anywhere.

- :func:`make_pair`: a smooth random "anatomy" seen through two different intensity mappings, two
  "modalities". The second one is shifted by a whole-voxel displacement.
- :class:`TinyEncoder`: a fixed random two-layer patch network that satisfies the
  ``voxcor.Encoder2D`` interface.
"""
from __future__ import annotations

from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import sys
for path in (ROOT,):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F


def make_pair(
    shape: Tuple[int, int, int] = (32, 32, 32),
    shift: Tuple[int, int, int] = (2, -2, 2),
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A pair of synthetic volumes and their displacement.

    moving(p + shift) = g(fixed(p)) inside the volume, and the displacement is ``shift``
    everywhere. Both volumes lie in [0, 1].

    Args:
        shape: (X, Y, Z).
        shift: the whole-voxel displacement, fixed to moving.
        seed: random seed of the anatomy.

    Returns:
        (fixed, moving, displacement): two (X, Y, Z) float32 volumes and an (X, Y, Z, 3) field.
    """
    rng = np.random.default_rng(seed)
    grid = np.stack(
        np.meshgrid(*[np.arange(n, dtype=np.float32) for n in shape], indexing="ij"),
        axis=-1,
    )

    # A sum of random Gaussian blobs.
    anatomy = np.zeros(shape, dtype=np.float32)
    for _ in range(24):
        c = rng.uniform(4, np.array(shape) - 4)
        r = rng.uniform(2.0, 5.0)
        anatomy += rng.uniform(0.3, 1.0) * np.exp(-((grid - c) ** 2).sum(-1) / (2 * r * r))
    anatomy /= anatomy.max()
    fixed = anatomy

    # A different, monotone intensity mapping.
    contrast = 1.0 - np.sqrt(anatomy)
    moving = np.zeros(shape, dtype=np.float32)
    src = tuple(slice(max(0, -s), n - max(0, s)) for s, n in zip(shift, shape))
    dst = tuple(slice(max(0, s), n - max(0, -s)) for s, n in zip(shift, shape))
    moving[dst] = contrast[src]
    displacement = np.broadcast_to(np.array(shift, dtype=np.float32), shape + (3,)).copy()
    return fixed.astype(np.float32), moving, displacement


class TinyEncoder:
    """A frozen random patch network: 4-pixel patches to 16 channels (``voxcor.Encoder2D``).

    Args:
        seed: random seed of the weights.
        device: torch device.
    """

    patch_size = 4
    dim = 16

    def __init__(self, seed: int = 0, device: str = "cpu"):
        g = torch.Generator().manual_seed(seed)
        self.device = torch.device(device)
        self.w1 = torch.randn(32, 1, 4, 4, generator=g).to(self.device)
        self.w2 = torch.randn(self.dim, 32, 1, 1, generator=g).to(self.device) / 32 ** 0.5

    @torch.no_grad()
    def __call__(self, slices: torch.Tensor, plane: int) -> torch.Tensor:
        x = slices.to(self.device, torch.float32)[:, None]
        h = torch.tanh(F.conv2d(x, self.w1, stride=4))
        # (B, H/4, W/4, dim)
        return F.conv2d(h, self.w2).permute(0, 2, 3, 1)
