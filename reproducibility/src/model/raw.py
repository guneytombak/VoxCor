"""The uncompressed triplanar features (Table C.4).

Every voxel's 3C encoder channels, the three planes' blocks in array-axis order, as the rCCA map
reads them, with no projection and no centering. Plane a holds the slices across array axis a. A
field has 3C = 2,304 (Curia-B) or 3,072 (DINOv3-L) channels at every voxel, about 54 GB for one
AbdomenMRCT volume, so it is never held whole. The descriptor returns a ``ChannelSource`` that
encodes every plane once, keeps its tokens, and builds the voxel features of any channel block on
request.

    raw = get_descriptor({"name": "raw", "encoder": "dinov3-l", "family": "abdomen"})
    # ChannelSource: src.shape (X, Y, Z), src.channels 3C.
    src = raw(volume, "CT")
    # (96, X, Y, Z) float32.
    block = src.block(0, 96)

The voxel features of a plane are its tokens taken to the voxel grid exactly as
``voxcor.Triplanar.dense`` takes a map's output there: nearest-neighbor unpatchify, crop of the
padding, bilinear resize with align_corners False. The identity replaces the map.
"""
from __future__ import annotations

import math
from typing import List

import numpy as np
import torch
import torch.nn.functional as F

import voxcor
from voxcor.triplanar import _corner_median, _pad_split


class ChannelSource:
    """The uncompressed features of one volume.

    Args:
        triplanar: the triplanar feature extractor.
        volume: (X, Y, Z) normalized volume.
        slice_batch: slices per encoder call, rounded to whole batches of 16.

    Attributes:
        shape: (X, Y, Z).
        channels: 3C.
    """

    def __init__(self, triplanar: "voxcor.Triplanar", volume: np.ndarray, slice_batch: int = 16):
        self.triplanar = triplanar
        self.shape = tuple(int(n) for n in volume.shape)
        self._step = max(1, slice_batch // 16) * 16
        tri = triplanar
        dev = triplanar.device
        p = triplanar.patch
        vol = torch.from_numpy(np.ascontiguousarray(volume, dtype=np.float32)).to(dev)
        pad_value = _corner_median(vol)

        # Per plane: (N, gh, gw, C) on the host.
        self._tokens: List[torch.Tensor] = []
        self._geom = []
        with torch.no_grad():
            for axis in range(3):
                stack = vol.movedim(axis, 0)
                N, H, W = stack.shape
                Hs, Ws = max(1, math.floor(H * tri.scale)), max(1, math.floor(W * tri.scale))
                (t, bt), (l, r) = _pad_split(Hs, tri.pad), _pad_split(Ws, tri.pad)
                gh, gw = (Hs + t + bt) // p, (Ws + l + r) // p

                parts = []
                for n0 in range(0, N, self._step):
                    s = stack[n0:n0 + self._step]
                    s = F.interpolate(
                        s[:, None],
                        size=(Hs, Ws),
                        mode="bilinear",
                        align_corners=False,
                    )[:, 0]
                    padded = torch.full(
                        (s.shape[0], Hs + t + bt, Ws + l + r),
                        pad_value,
                        device=dev,
                    )
                    padded[:, t:t + Hs, l:l + Ws] = s
                    tok = tri.encoder(padded, axis).reshape(s.shape[0], gh, gw, -1)
                    parts.append(tok.to("cpu"))
                self._tokens.append(torch.cat(parts))
                self._geom.append((N, H, W, Hs, Ws, t, l))

        self.C = int(self._tokens[0].shape[-1])
        self.channels = 3 * self.C

    @torch.no_grad()
    def block(self, c0: int, c1: int) -> np.ndarray:
        """Channels [c0, c1) at every voxel.

        Args:
            c0: first channel.
            c1: one past the last channel.

        Returns:
            (c1 - c0, X, Y, Z) float32.
        """
        if not 0 <= c0 < c1 <= self.channels:
            raise ValueError(f"channel block [{c0}, {c1}) outside [0, {self.channels}).")
        dev = self.triplanar.device
        p = self.triplanar.patch
        out = np.empty((c1 - c0,) + self.shape, dtype=np.float32)

        for axis in range(3):
            lo, hi = max(c0, axis * self.C), min(c1, (axis + 1) * self.C)
            if lo >= hi:
                continue
            N, H, W, Hs, Ws, t, l = self._geom[axis]
            # (k, N, H, W) view.
            dst = np.moveaxis(out[lo - c0:hi - c0], axis + 1, 1)
            for n0 in range(0, N, self._step):
                tok = self._tokens[axis][
                    n0:n0 + self._step, ..., lo - axis * self.C:hi - axis * self.C
                ]
                z = tok.to(dev, torch.float32).permute(0, 3, 1, 2)
                up = F.interpolate(z, scale_factor=(p, p), mode="nearest")[..., t:t + Hs, l:l + Ws]
                v = F.interpolate(up, size=(H, W), mode="bilinear", align_corners=False)
                dst[:, n0:n0 + v.shape[0]] = v.permute(1, 0, 2, 3).cpu().numpy()
        return out


class Raw:
    """Descriptor of the uncompressed features: ``raw(volume, modality) -> ChannelSource``.

    Args:
        triplanar: the triplanar feature extractor.
        family: the intensity preset, "abdomen" or "brain".
    """

    def __init__(self, triplanar: "voxcor.Triplanar", family: str):
        self.triplanar, self.family = triplanar, family

    def __call__(self, volume: np.ndarray, modality: str) -> ChannelSource:
        x = voxcor.normalize(volume, modality, self.family)
        prepare = getattr(self.triplanar.encoder, "prepare", None)
        if prepare is not None:
            x = prepare(volume, x, modality)
        return ChannelSource(self.triplanar, x)
