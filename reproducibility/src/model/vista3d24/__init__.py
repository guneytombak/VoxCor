"""VISTA3D-24: VISTA3D encoder features reduced to 24 channels by joint-modality PCA.

The encoder (SegResNetDS2) of the released VISTA3D checkpoint is run frozen with
the model's own sliding window (128^3 patches, overlap 0.625, Gaussian blending).
Its full-resolution class-branch feature map (48 channels) is returned on the
input grid. It is projected per voxel onto the 24 components of a joint-modality
PCA (:mod:`jointpca`), fitted on every voxel of the fitting volumes.

- Intensity: CT uses VISTA3D's fixed window. The model never saw MR, so MR, T1w
  and T2w are min-max normalized per volume.
- Orientation: the network is fed in RAS. The features are mapped back to the
  array's own axis codes.
- Spacing: the volume's own grid (no resampling). The volume is zero-padded at
  the far end to a multiple of the network's shape factor. The padding is cropped
  from the features.

Requires the VISTA repository's ``vista3d`` folder (``code_dir``, or on the
Python path; see README).

Upstream inference (VISTA at the commit in README.md):

- ``vista3d/configs/infer.yaml`` resamples to 1.5 mm (line 14) with ``Spacingd``,
  bilinear (lines 35-39), after ``Orientationd`` RAS (lines 32-34) and
  ``ScaleIntensityRanged`` over [-963.8247715525971, 1053.678477684517] with
  clipping (lines 25-31). It uses a 128^3 window (line 3) and mixed precision
  (``infer.yaml:1``).
- ``vista3d/scripts/infer.py:211-217`` runs the sliding window with Gaussian mode,
  overlap 0.625 and window batch 1.
- Here the resampling to 1.5 mm is not done. The window covers 256 mm on the 2 mm
  abdominal grid and 89.6 mm on the 0.7 mm brain grid. The network runs in float32.
- The features are the second output of ``image_encoder`` called with
  ``with_label=True``: the full-resolution class-branch decoder output that enters
  VISTA3D's class head (``vista3d/vista3d/modeling/vista3d.py:298-308``).
"""
from __future__ import annotations

from typing import Iterable, Optional, Tuple

import numpy as np
import torch

from .._common import (
    add_to_path,
    check_modality,
    default_device,
    float32_inference,
    minmax,
    reorient,
    to_numpy,
    window,
)
from ..jointpca import JointPCA

# ── Constants ────────────────────────────────────────────────────

# VISTA3D's inference window for CT (HU).
CT_WINDOW = (-963.8247715525971, 1053.678477684517)
PATCH = (128, 128, 128)
OVERLAP = 0.625
ENCODER_CHANNELS = 48
MODEL_AXCODES = "RAS"


# ── The descriptor ───────────────────────────────────────────────


class VISTA3D24:
    """VISTA3D-24 descriptor: ``desc(volume, modality) -> (24, X, Y, Z)``.

    Args:
        checkpoint: the released VISTA3D checkpoint file.
        pca: a fitted :class:`JointPCA` or its file. Without one, only
            :meth:`fit_pca` can be used.
        axcodes: axis codes of the input arrays.
        code_dir: the VISTA repository's ``vista3d`` folder, if not on the
            Python path.
        device: torch device. The default device is used when not given.
    """

    channels = 24

    def __init__(
        self,
        checkpoint: str,
        pca: JointPCA | str | None = None,
        axcodes: str = "RAS",
        code_dir: Optional[str] = None,
        device: Optional[str] = None,
    ):
        # The VISTA repository's vista3d folder.
        add_to_path(code_dir)
        from vista3d import vista_model_registry

        self.device = torch.device(device) if device else default_device()
        self.axcodes = axcodes
        net = vista_model_registry["vista3d_segresnet_d"](
            in_channels=1, image_size=list(PATCH)
        )
        net.load_state_dict(
            torch.load(checkpoint, map_location="cpu", weights_only=True),
            strict=True,
        )
        self.net = net.to(self.device).eval()
        self.pca = JointPCA.load(pca) if isinstance(pca, str) else pca

    def _normalize(self, x: torch.Tensor, modality: str) -> torch.Tensor:
        """Window CT with the CT window. Min-max normalize the other modalities."""
        return window(x, *CT_WINDOW) if modality == "CT" else minmax(x)

    def _encoder_features(self, volume: np.ndarray, modality: str) -> torch.Tensor:
        """Compute the class-branch features on the input grid (the PCA's input).

        Args:
            volume: (X, Y, Z) image array.
            modality: "MR", "CT", "T1w" or "T2w".

        Returns:
            (1, 48, X, Y, Z) float32 features.
        """
        from monai.inferers import sliding_window_inference

        check_modality(modality)
        x = torch.from_numpy(
            np.ascontiguousarray(volume, dtype=np.float32)
        )[None, None].to(self.device)
        x = reorient(self._normalize(x, modality), self.axcodes, MODEL_AXCODES).contiguous()
        x, crop = _pad_to_multiple(x, self.net.image_encoder.shape_factor())

        feat = sliding_window_inference(
            inputs=x,
            roi_size=PATCH,
            sw_batch_size=1,
            overlap=OVERLAP,
            mode="gaussian",
            predictor=lambda patch: self.net.image_encoder(
                patch, with_point=True, with_label=True
            )[1],
            sw_device=self.device,
            device=self.device,
        ).float()
        return reorient(feat[crop], MODEL_AXCODES, self.axcodes).contiguous()

    def __call__(self, volume: np.ndarray, modality: str) -> np.ndarray:
        """Compute the descriptor.

        Args:
            volume: (X, Y, Z) image array.
            modality: "MR", "CT", "T1w" or "T2w".

        Returns:
            (24, X, Y, Z) float32 feature map.
        """
        if self.pca is None:
            raise RuntimeError("no PCA: fit one with fit_pca() on the fitting volumes")
        with float32_inference():
            return to_numpy(self.pca.apply(self._encoder_features(volume, modality)))

    def fit_pca(
        self,
        volumes: Iterable[Tuple[np.ndarray, str]],
        components: int = 24,
    ) -> JointPCA:
        """Fit the joint-modality PCA on every voxel, and use it from now on.

        Args:
            volumes: (volume, modality) pairs of the fitting volumes, both
                modalities, in a fixed order.
            components: number of PCA components.

        Returns:
            The fitted :class:`JointPCA`.
        """
        pca = JointPCA(ENCODER_CHANNELS, components)
        with float32_inference():
            for volume, modality in volumes:
                f = self._encoder_features(volume, modality)
                pca.add(f[0].reshape(ENCODER_CHANNELS, -1).T.cpu().numpy())
        self.pca = pca.finish()
        return self.pca


# ── Helpers ──────────────────────────────────────────────────────


def _pad_to_multiple(x: torch.Tensor, factor) -> Tuple[torch.Tensor, tuple]:
    """Zero-pad the spatial dims at the far end to a multiple of ``factor``.

    Args:
        x: (B, C, X, Y, Z) tensor.
        factor: the multiple, per spatial axis.

    Returns:
        (padded tensor, crop that removes the padding).
    """
    dims = x.shape[2:]
    pads = []
    for n, f in zip(reversed(dims), reversed(tuple(factor))):
        pads += [0, (-n) % int(f)]
    crop = (slice(None), slice(None)) + tuple(slice(0, n) for n in dims)
    return (torch.nn.functional.pad(x, pads) if any(pads) else x), crop
