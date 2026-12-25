"""Anatomix + MIND-SSC: 28 channels.

This is the descriptor the Anatomix paper uses for registration (its Section
4.1 and Appendix B.4.2). MIND-SSC at ConvexAdam's default settings (radius 1,
dilation 2) is computed on the Anatomix input, then the Anatomix channels,
scaled by 0.1, are appended. It is a concatenation, not a separately trained
model.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch

from voxcor.mask import mind_ssc

from .._common import check_modality, float32_inference, to_numpy
from ..anatomix import Anatomix, anatomix_input


class AnatomixMindSSC:
    """Concatenated descriptor: ``desc(volume, modality) -> (28, X, Y, Z)``.

    The 12 MIND-SSC channels come first, then the 16 Anatomix channels.

    Args:
        weights: maps the family ("abdomen", "brain") to its checkpoint file.
        code_dir: the cloned Anatomix repository, if it is not importable.
        mind_radius: MIND-SSC radius.
        mind_dilation: MIND-SSC dilation.
        device: torch device name. By default CUDA when available, else the CPU.
    """

    channels = 28

    def __init__(
        self,
        weights: Dict[str, str],
        code_dir: Optional[str] = None,
        mind_radius: int = 1,
        mind_dilation: int = 2,
        device: Optional[str] = None,
    ):
        self.anatomix = Anatomix(weights, code_dir, device)
        self.radius, self.dilation = int(mind_radius), int(mind_dilation)

    def __call__(self, volume: np.ndarray, modality: str) -> np.ndarray:
        """Describe one volume.

        Args:
            volume: (X, Y, Z) raw volume.
            modality: "MR", "CT", "T1w" or "T2w".

        Returns:
            (28, X, Y, Z) float32 feature map.
        """
        check_modality(modality)
        with float32_inference():
            x = anatomix_input(volume, modality, self.anatomix.device)
            feat = torch.cat(
                [
                    mind_ssc(x, self.radius, self.dilation),
                    self.anatomix.features(x, modality),
                ],
                dim=1,
            )
            return to_numpy(feat)
