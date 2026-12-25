"""Anatomix: the 16-channel features of its pretrained 3D U-Net, used frozen.

- Weights: the released abdominal checkpoint (``anatomix.pth``) for MR and
  CT, and the brain checkpoint (``anatomix+brains.pth``) for T1w and T2w.
- Intensity: per-volume min-max. CT is first clipped to [-450, 450] HU.
- Inference: MONAI's sliding window, 128^3 patches, batch 2, overlap 0.8,
  Gaussian blending (sigma scale 0.25), float32.
- Orientation: the volume is fed in array order. Anatomix is pretrained on
  randomly rotated and reflected volumes, so it has no canonical orientation
  to restore.
- Scale: the features are multiplied by 0.1, the scale the Anatomix authors
  use when they combine them with MIND-SSC.

Requires the Anatomix repository (``code_dir``, or importable as
``anatomix``, see README).
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch

from .._common import (
    FAMILY,
    add_to_path,
    check_modality,
    default_device,
    float32_inference,
    minmax,
    to_numpy,
)

# ── Settings ───────────────────────────────────────────────────

CT_CLIP = (-450.0, 450.0)
SCALE = 0.1
SLIDING_WINDOW = dict(
    roi_size=(128, 128, 128),
    sw_batch_size=2,
    overlap=0.8,
    mode="gaussian",
    sigma_scale=0.25,
)


# ── Input ──────────────────────────────────────────────────────


def anatomix_input(
    volume: np.ndarray,
    modality: str,
    device: torch.device,
) -> torch.Tensor:
    """Prepare the network input: min-max, with CT clipped first.

    Args:
        volume: (X, Y, Z) raw volume.
        modality: "MR", "CT", "T1w" or "T2w".
        device: device of the returned tensor.

    Returns:
        (1, 1, X, Y, Z) float32 tensor in [0, 1].
    """
    x = torch.from_numpy(
        np.ascontiguousarray(volume, dtype=np.float32)
    )[None, None].to(device)
    return minmax(x, CT_CLIP if modality == "CT" else None)


# ── Descriptor ─────────────────────────────────────────────────


class Anatomix:
    """Anatomix descriptor: ``desc(volume, modality) -> (16, X, Y, Z)``.

    Args:
        weights: maps the family ("abdomen", "brain") to its checkpoint file.
        code_dir: the cloned Anatomix repository, if it is not importable.
        device: torch device name. By default CUDA when available, else the CPU.
    """

    channels = 16

    def __init__(
        self,
        weights: Dict[str, str],
        code_dir: Optional[str] = None,
        device: Optional[str] = None,
    ):
        # The cloned Anatomix repository.
        add_to_path(code_dir)
        from anatomix.model.network import Unet

        self.device = torch.device(device) if device else default_device()
        self.nets = {}
        for family, path in weights.items():
            net = Unet(dimension=3, input_nc=1, output_nc=16, num_downs=4, ngf=16)
            net.load_state_dict(torch.load(path, map_location="cpu"), strict=True)
            self.nets[family] = net.eval().to(self.device).float()

    def features(self, x: torch.Tensor, modality: str) -> torch.Tensor:
        """Scaled features of a prepared input.

        Args:
            x: (1, 1, X, Y, Z) input from :func:`anatomix_input`.
            modality: selects the checkpoint by its family.

        Returns:
            (1, 16, X, Y, Z) float32 features, multiplied by 0.1.
        """
        from monai.inferers import sliding_window_inference

        net = self.nets[FAMILY[modality]]
        return SCALE * sliding_window_inference(
            inputs=x, predictor=net, **SLIDING_WINDOW
        ).float()

    def __call__(self, volume: np.ndarray, modality: str) -> np.ndarray:
        """Describe one volume.

        Args:
            volume: (X, Y, Z) raw volume.
            modality: "MR", "CT", "T1w" or "T2w".

        Returns:
            (16, X, Y, Z) float32 feature map.
        """
        check_modality(modality)
        with float32_inference():
            return to_numpy(
                self.features(anatomix_input(volume, modality, self.device), modality)
            )
