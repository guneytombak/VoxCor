"""MIND-SSC as a compared descriptor.

MIND-SSC is the modality-independent neighborhood descriptor with
self-similarity context: 12 channels, radius 2 and dilation 2, on the raw
volume, in float32. The descriptor itself is VoxCor's implementation
(``voxcor.mask.mind_ssc``), which also gives the foreground mask of the fit.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from voxcor.mask import mind_ssc

from .._common import check_modality, default_device, float32_inference, to_numpy


class MindSSC:
    """MIND-SSC descriptor: ``desc(volume, modality) -> (12, X, Y, Z)``.

    MIND-SSC is computed along the array axes and is invariant to intensity
    offset and scale. So it needs no normalization and no reorientation.

    Args:
        radius: MIND-SSC radius.
        dilation: MIND-SSC dilation.
        device: torch device name. By default CUDA when available, else the CPU.
    """

    channels = 12

    def __init__(
        self,
        radius: int = 2,
        dilation: int = 2,
        device: Optional[str] = None,
    ):
        self.radius, self.dilation = int(radius), int(dilation)
        self.device = torch.device(device) if device else default_device()

    def __call__(self, volume: np.ndarray, modality: str) -> np.ndarray:
        """Describe one volume.

        Args:
            volume: (X, Y, Z) raw volume.
            modality: "MR", "CT", "T1w" or "T2w".

        Returns:
            (12, X, Y, Z) float32 feature map.
        """
        check_modality(modality)
        x = torch.from_numpy(
            np.ascontiguousarray(volume, dtype=np.float32)
        )[None, None].to(self.device)
        with float32_inference():
            return to_numpy(mind_ssc(x, self.radius, self.dilation))
