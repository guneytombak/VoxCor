"""The blank-input control (Appendix B.3 and C.5.2): the descriptor of a spatially constant volume
on the grid of a real one, with the projection fitted on real volumes.

    blank = BlankInput(get_descriptor({"name": "voxcor", "projection": ".../projection.pt", ...}))
    # (d, X, Y, Z): the field of a constant volume of volume's shape.
    features = blank(volume, "CT")

The input is the lowest normalized intensity, 0, everywhere. The modality's intensity normalization
is not run, since a constant volume has no percentile range. The encoder's own input normalization
still applies inside the encoder. An encoder's ``prepare`` hook, which sets its input from the
original volume, is not used. The control is reported for Curia-B and DINOv3-L, which have none.
Only the shape of ``volume`` is used, never its values. The field depends on nothing but the grid
shape and the modality's side of the projection. So one field is kept per (shape, modality) and
returned as a fresh copy on every call.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


class BlankInput:
    """The descriptor of a spatially constant volume on the same grid.

    Args:
        descriptor: a VoxCor descriptor, from ``get_descriptor({"name": "voxcor", ...})``.
    """

    def __init__(self, descriptor):
        for attr in ("projection", "triplanar", "sides"):
            if not hasattr(descriptor, attr):
                raise TypeError(
                    f"BlankInput needs a VoxCor descriptor (get_descriptor(name='voxcor', ...)); "
                    f"it has no {attr!r}"
                )
        self.descriptor = descriptor
        self.channels = descriptor.projection.dim
        self._fields: Dict[Tuple[Tuple[int, ...], str], np.ndarray] = {}

    def __call__(self, volume: np.ndarray, modality: str) -> np.ndarray:
        """The field of a constant volume on the grid of ``volume``.

        Args:
            volume: a 3D volume; only its shape is used.
            modality: its modality, which sets the side of the projection.

        Returns:
            (d, X, Y, Z) float32.
        """
        shape = tuple(int(n) for n in np.shape(volume))
        if len(shape) != 3:
            raise ValueError(f"expected a 3D volume, got shape {shape}")
        side = self.descriptor.sides[modality]
        key = (shape, modality)

        if key not in self._fields:
            zeros = np.zeros(shape, np.float32)
            self._fields[key] = self.descriptor.projection.transform(
                zeros,
                side,
                self.descriptor.triplanar,
            )
        return self._fields[key].copy()
