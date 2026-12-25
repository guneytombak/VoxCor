"""The foreground mask: voxels with local structure, from the MIND-SSC descriptor.

A voxel is foreground unless all 12 MIND-SSC channels exceed 0.99, a flat neighborhood as in air
or a uniform background. Enclosed background is then filled (6-connectivity). MIND-SSC uses
radius 2 and dilation 2 on the normalized volume.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

__all__ = ["foreground_mask", "mind_ssc"]


# MIND-SSC compares the six face neighbors of a voxel in pairs: the 12 pairs at distance sqrt(2)
# from each other (Heinrich et al., 2013, the self-similarity context). Offsets are in voxels before
# dilation, in the channel order used for the paper.
_PAIRS = (
    ((1, 0, 0), (0, -1, 0)),
    ((0, 1, 0), (-1, 0, 0)),
    ((0, -1, 0), (-1, 0, 0)),
    ((0, 1, 0), (1, 0, 0)),
    ((0, -1, 0), (0, 0, -1)),
    ((0, 1, 0), (0, 0, 1)),
    ((0, 0, -1), (-1, 0, 0)),
    ((1, 0, 0), (0, 0, 1)),
    ((0, 1, 0), (0, 0, -1)),
    ((0, 0, 1), (0, -1, 0)),
    ((1, 0, 0), (0, 0, -1)),
    ((0, 0, 1), (-1, 0, 0)),
)
# The channel statistics are accumulated in the order of the reference implementation and the
# channels reordered at the end, so that the floating point sums, and hence the descriptor, are the
# same as there.
_ORDER = (6, 8, 1, 11, 2, 10, 0, 7, 9, 4, 5, 3)
_ACCUMULATE = tuple(_PAIRS[_ORDER.index(j)] for j in range(12))


def mind_ssc(img: torch.Tensor, radius: int = 2, dilation: int = 2) -> torch.Tensor:
    """The MIND-SSC descriptor.

    For each neighbor pair (a, b), the squared difference of the image shifted by dilation * a and
    by dilation * b, with edges replicated, is averaged over a (2 radius + 1)^3 box. The 12
    distances D_c are then turned into exp(-(D_c - min_c D_c) / V). V is the mean of
    (D_c - min_c D_c) over the channels, clamped to [0.001, 1000] times its volume mean.

    Args:
        img: (N, 1, D, H, W) image.
        radius: half width of the averaging box.
        dilation: neighbor distance in voxels.

    Returns:
        (N, 12, D, H, W) descriptor.
    """
    d = int(dilation)
    padded = F.pad(img, (d,) * 6, mode="replicate")
    D, H, W = img.shape[2:]

    def shifted(o: Tuple[int, int, int]) -> torch.Tensor:
        x, y, z = (d + d * k for k in o)
        return padded[:, :, x:x + D, y:y + H, z:z + W]

    ssd = torch.cat([(shifted(a) - shifted(b)) ** 2 for a, b in _ACCUMULATE], dim=1)
    ssd = F.avg_pool3d(F.pad(ssd, (radius,) * 6, mode="replicate"), 2 * radius + 1, stride=1)

    dist = ssd - ssd.min(dim=1, keepdim=True).values
    var = dist.mean(dim=1, keepdim=True)
    mv = var.mean().item()
    var = var.clamp(mv * 0.001, mv * 1000.0)
    return torch.exp(-(dist / var))[:, list(_ORDER)]


def _fill_holes(fg: torch.Tensor) -> torch.Tensor:
    """Background not 6-connected to the array border becomes foreground."""
    bg = ~fg
    reach = torch.zeros_like(bg)
    for axis in range(3):
        for end in (0, -1):
            idx = [slice(None)] * 3
            idx[axis] = end
            reach[tuple(idx)] |= bg[tuple(idx)]

    while True:
        nxt = reach.clone()
        nxt[1:] |= reach[:-1]
        nxt[:-1] |= reach[1:]
        nxt[:, 1:] |= reach[:, :-1]
        nxt[:, :-1] |= reach[:, 1:]
        nxt[:, :, 1:] |= reach[:, :, :-1]
        nxt[:, :, :-1] |= reach[:, :, 1:]
        nxt &= bg
        if torch.equal(nxt, reach):
            return fg | (bg & ~reach)
        reach = nxt


@torch.no_grad()
def foreground_mask(
    volume: np.ndarray,
    *,
    threshold: float = 0.99,
    device: Optional[torch.device] = None,
) -> np.ndarray:
    """The foreground mask of one normalized volume.

    Args:
        volume: (X, Y, Z) normalized volume.
        threshold: a voxel whose 12 MIND-SSC channels all exceed it is background.
        device: torch device; the GPU if available.

    Returns:
        (X, Y, Z) bool mask.
    """
    dev = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    img = torch.from_numpy(np.ascontiguousarray(volume, dtype=np.float32))[None, None].to(dev)
    # (12, X, Y, Z)
    mind = mind_ssc(img)[0]
    fg = ~torch.all(mind > float(threshold), dim=0)
    return _fill_holes(fg).cpu().numpy()
