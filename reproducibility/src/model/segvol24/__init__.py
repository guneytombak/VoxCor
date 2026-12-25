"""SegVol-24: SegVol encoder features reduced to 24 channels by joint-modality PCA.

SegVol's image encoder is a 3D ViT-B on fixed windows of (32, 256, 256) voxels
with (4, 16, 16) patches. Each window gives 2048 tokens of 768 channels. The
positional embedding is tied to the window. Per window, the order is

    encode -> PCA to 24 channels at token resolution
           -> trilinear upsampling to the window.

MONAI's sliding window tiles the volume into windows and stitches the features
back onto the input grid. The PCA (:mod:`jointpca`) is fitted on the tokens of
the fitting volumes.

- Intensity: SegVol's own recipe (foreground z-score, then min-max). The model
  never saw MR. MR, T1w and T2w receive the same recipe.
- Orientation: SegVol's data handling orients to RAS and swaps the first and last
  axes. So its 32-voxel window axis is the inferior-superior axis. The network is
  fed in SAR, and the features are mapped back.
- Spacing: the volume's own grid (no resampling). The volume is zero-padded so
  that the window axis is a multiple of 32 and the in-plane axes are at least
  256. The padding is cropped from the features.

The encoder is built by SegVol's own builder from the repository cloned into
``models/`` (a MONAI ``ViT`` with SegVol's settings). It is loaded with the
``image_encoder`` weights of SegVol's released checkpoint (see README.md).

Upstream inference (SegVol at the commit in README.md):

- ``inference_demo.py`` runs two passes with spatial size (32, 256, 256) (line 19),
  after the transforms of ``data_process/demo_data_process.py:55-60``. A zoom-out
  pass resizes the foreground-cropped volume to (32, 256, 256)
  (``demo_data_process.py:64``, nearest-exact). A zoom-in pass slides a (32, 256,
  256) window with overlap 0.5 over a region cropped at the original grid
  (``inference_demo.py:18``, ``inference_demo.py:137-139``).
- Here only the sliding-window pass is run, with the image encoder only, over the
  whole volume and with overlap 0. There is no zoom-out pass, no region crop and no
  ``CropForegroundd``.
- Padding: 192 x 160 x 192 abdominal volumes become 192 x 256 x 256 in SAR. 311 x
  260 x 260 AFIDs-HCP volumes (ALS) become 288 x 311 x 260.
- With overlap 0, MONAI shifts the last window back to the volume's end on an
  in-plane axis that is longer than 256 voxels and not a multiple of 256. On
  AFIDs-HCP the A windows start at 0 and 55 and the R windows at 0 and 4. On
  BraTS-Reg (320 x 256 x 256, ALS) the A windows start at 0 and 64. The abdominal
  volumes and 256^3 brain volumes have no overlap.
- Overlapping outputs are a Gaussian-weighted mean (sigma 0.125 of the window size).
  The PCA is fitted on the fitting subjects only. Every window's tokens over real
  voxels enter the fit, so a token in an overlap enters once per window.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .._common import (
    add_to_path,
    check_modality,
    default_device,
    float32_inference,
    foreground_zscore_minmax,
    reorient,
    to_numpy,
)
from ..jointpca import JointPCA

# ── Constants ────────────────────────────────────────────────────

CODE_DIR = "models/segvol"
WINDOW = (32, 256, 256)
PATCH = (4, 16, 16)
# The token grid of one window: (8, 16, 16).
TOKEN_GRID = tuple(w // p for w, p in zip(WINDOW, PATCH))
ENCODER_CHANNELS = 768
MODEL_AXCODES = "SAR"


# ── Encoder ──────────────────────────────────────────────────────


def build_encoder(checkpoint: str, code_dir: str = CODE_DIR) -> torch.nn.Module:
    """Build SegVol's image encoder.

    The encoder is built by the cloned repository's own builder for SegVol's
    window and patch sizes. It gets the encoder weights of the released
    checkpoint, loaded strictly.

    Args:
        checkpoint: SegVol's released checkpoint file.
        code_dir: the cloned SegVol repository.

    Returns:
        The image encoder in eval mode, on the CPU.
    """
    add_to_path(code_dir)
    from segment_anything_volumetric import sam_model_registry

    enc = sam_model_registry["vit"](
        SimpleNamespace(patch_size=PATCH, spatial_size=WINDOW), checkpoint=None
    ).image_encoder
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["model"]
    prefix = "module.image_encoder."
    enc.load_state_dict(
        {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)},
        strict=True,
    )
    return enc.eval()


# ── The descriptor ───────────────────────────────────────────────


class SegVol24:
    """SegVol-24 descriptor: ``desc(volume, modality) -> (24, X, Y, Z)``.

    Args:
        checkpoint: SegVol's released checkpoint file.
        pca: a fitted :class:`JointPCA` or its file. Without one, only
            :meth:`fit_pca` can be used.
        axcodes: axis codes of the input arrays.
        code_dir: the cloned SegVol repository.
        device: torch device. The default device is used when not given.
    """

    channels = 24

    def __init__(
        self,
        checkpoint: str,
        pca: JointPCA | str | None = None,
        axcodes: str = "RAS",
        code_dir: str = CODE_DIR,
        device: Optional[str] = None,
    ):
        self.device = torch.device(device) if device else default_device()
        self.axcodes = axcodes
        self.encoder = build_encoder(checkpoint, code_dir).to(self.device)
        self.pca = JointPCA.load(pca) if isinstance(pca, str) else pca

    # ── Network input and tokens ─────────────────────────────────

    def _prepared(
        self,
        volume: np.ndarray,
        modality: str,
    ) -> Tuple[torch.Tensor, tuple, tuple]:
        """Prepare the network input.

        Args:
            volume: (X, Y, Z) image array.
            modality: "MR", "CT", "T1w" or "T2w".

        Returns:
            (x, crop, shape): the padded network input (1, 1, S, A, R), the crop
            of the padding, and the unpadded SAR shape.
        """
        check_modality(modality)
        x = torch.from_numpy(
            np.ascontiguousarray(volume, dtype=np.float32)
        )[None, None].to(self.device)
        x = reorient(foreground_zscore_minmax(x), self.axcodes, MODEL_AXCODES).contiguous()

        shape = tuple(x.shape[2:])
        want = (
            int(np.ceil(shape[0] / WINDOW[0]) * WINDOW[0]),
            max(shape[1], WINDOW[1]),
            max(shape[2], WINDOW[2]),
        )
        pads = []
        for n, w in zip(reversed(shape), reversed(want)):
            pads += [0, w - n]
        crop = (slice(None), slice(None)) + tuple(slice(0, n) for n in shape)
        return (F.pad(x, pads) if any(pads) else x), crop, shape

    def _tokens(self, window: torch.Tensor) -> torch.Tensor:
        """Encode windows into token features.

        Args:
            window: (B, 1, 32, 256, 256) float32 windows.

        Returns:
            (B, 768, 8, 16, 16) token features.
        """
        # (B, 2048, 768)
        out = self.encoder(window)[0]
        return out.reshape(
            out.shape[0], *TOKEN_GRID, ENCODER_CHANNELS
        ).permute(0, 4, 1, 2, 3).contiguous()

    def _window_features(self, window: torch.Tensor) -> torch.Tensor:
        """Compute the features of one window.

        Encode, apply the PCA at token resolution, then upsample trilinearly to
        the window.

        Args:
            window: (B, 1, 32, 256, 256) float32 windows.

        Returns:
            (B, 24, 32, 256, 256) features (24 = the PCA's components).
        """
        red = self.pca.apply(self._tokens(window))
        return F.interpolate(
            red, size=tuple(window.shape[2:]), mode="trilinear", align_corners=False
        )

    # ── Descriptor ───────────────────────────────────────────────

    def __call__(self, volume: np.ndarray, modality: str) -> np.ndarray:
        """Compute the descriptor.

        Args:
            volume: (X, Y, Z) image array.
            modality: "MR", "CT", "T1w" or "T2w".

        Returns:
            (24, X, Y, Z) float32 feature map.
        """
        from monai.inferers import sliding_window_inference

        if self.pca is None:
            raise RuntimeError("no PCA: fit one with fit_pca() on the fitting volumes")
        with float32_inference():
            x, crop, _ = self._prepared(volume, modality)
            feat = sliding_window_inference(
                inputs=x,
                roi_size=WINDOW,
                sw_batch_size=1,
                overlap=0.0,
                mode="gaussian",
                predictor=self._window_features,
                sw_device=self.device,
                device=self.device,
            ).float()
            return to_numpy(reorient(feat[crop], MODEL_AXCODES, self.axcodes))

    # ── PCA fit ──────────────────────────────────────────────────

    def _fit_tokens(self, volume: np.ndarray, modality: str) -> np.ndarray:
        """Collect the tokens of every window the sliding window feeds the encoder.

        The tokens are cropped to those over real voxels. A token inside an
        overlap of two windows counts once per window.

        Args:
            volume: (X, Y, Z) image array.
            modality: "MR", "CT", "T1w" or "T2w".

        Returns:
            (N, 768) float32 tokens.
        """
        x, _, shape = self._prepared(volume, modality)
        valid = [int(np.ceil(n / p)) for n, p in zip(shape, PATCH)]

        rows = []
        for s in range(0, x.shape[2], WINDOW[0]):
            keep_s = min(TOKEN_GRID[0], valid[0] - s // PATCH[0])
            if keep_s <= 0:
                break
            for a in _window_starts(x.shape[3], WINDOW[1]):
                keep_a = min(TOKEN_GRID[1], valid[1] - a // PATCH[1])
                for r in _window_starts(x.shape[4], WINDOW[2]):
                    keep_r = min(TOKEN_GRID[2], valid[2] - r // PATCH[2])
                    tok = self._tokens(
                        x[:, :, s:s + WINDOW[0], a:a + WINDOW[1], r:r + WINDOW[2]]
                    )
                    tok = tok[0, :, :keep_s, :keep_a, :keep_r]
                    rows.append(
                        tok.permute(1, 2, 3, 0).reshape(-1, ENCODER_CHANNELS).cpu().numpy()
                    )
        return np.concatenate(rows, 0)

    def fit_pca(
        self,
        volumes: Iterable[Tuple[np.ndarray, str]],
        components: int = 24,
    ) -> JointPCA:
        """Fit the joint-modality PCA on the tokens, and use it from now on.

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
                pca.add(self._fit_tokens(volume, modality))
        self.pca = pca.finish()
        return self.pca


# ── Helpers ──────────────────────────────────────────────────────


def _window_starts(n: int, roi: int) -> List[int]:
    """Place windows along an axis as MONAI's sliding window does without overlap.

    The windows are consecutive, and the last one ends at the axis's end.

    Args:
        n: length of the axis.
        roi: window length.

    Returns:
        The window starts.
    """
    if n <= roi:
        return [0]
    num = int(np.ceil((n - roi) / roi)) + 1
    return [min(i * roi, n - roi) for i in range(num)]
