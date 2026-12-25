"""Correspondences by nearest-neighbor search in the projected space.

For a query point in the source volume, the descriptor at its nearest voxel is compared with the
descriptor of every voxel of the target volume by Euclidean distance. No mask is applied. The
closest voxel is the match. Descriptors are used as they are, not normalized to unit length. Ties go
to the smallest flat index.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch

__all__ = ["match"]


@torch.no_grad()
def match(
    source: np.ndarray,
    target: np.ndarray,
    points: np.ndarray,
    *,
    chunk: int = 1 << 16,
    device: Optional[torch.device] = None,
) -> np.ndarray:
    """Find the nearest target voxel, in descriptor space, of each query point.

    A query point is read at its nearest voxel, floor(x + 0.5) per axis (2.5 -> 3).

    Args:
        source: (d, X, Y, Z) descriptor of the source volume.
        target: (d, X', Y', Z') descriptor of the target volume.
        points: (N, 3) voxel coordinates in the source.
        chunk: number of target voxels compared at a time.
        device: torch device; the GPU if available.

    Returns:
        (N, 3) integer voxel coordinates of the matches in the target.
    """
    dev = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    src = torch.from_numpy(np.asarray(source, dtype=np.float32))
    tgt = torch.from_numpy(np.asarray(target, dtype=np.float32))

    # Halves round up, as in the paper.
    idx = np.floor(np.asarray(points, dtype=np.float64) + 0.5).astype(np.int64)
    idx = np.clip(idx, 0, np.array(src.shape[1:]) - 1)
    # (N, d) queries and (d, V) keys.
    q = src[:, idx[:, 0], idx[:, 1], idx[:, 2]].T.contiguous().to(dev)
    keys = tgt.reshape(tgt.shape[0], -1)

    best = torch.full((q.shape[0],), float("inf"), device=dev)
    arg = torch.zeros(q.shape[0], dtype=torch.long, device=dev)
    for v0 in range(0, keys.shape[1], chunk):
        # (v, d) keys of this chunk; squared Euclidean distances from exact differences.
        k = keys[:, v0:v0 + chunk].T.to(dev)
        dist = ((q[:, None, :] - k[None, :, :]) ** 2).sum(-1)
        d_min = dist.min(dim=1).values
        # The first minimum in this chunk.
        a = (dist == d_min[:, None]).to(torch.int8).argmax(dim=1)
        # Strict: an earlier chunk wins ties.
        better = d_min < best
        best = torch.where(better, d_min, best)
        arg = torch.where(better, a + v0, arg)
    return np.stack(np.unravel_index(arg.cpu().numpy(), tgt.shape[1:]), axis=1)
