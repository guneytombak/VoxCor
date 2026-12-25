"""MedDINOv3 (ViT-B/16, pretrained on CT) as a VoxCor 2D encoder.

The network is ``vit_base`` of the DINOv3 code (the file that MedDINOv3's own training
code uses), with MedDINOv3's arguments. It is imported from a local clone of the DINOv3
repository. The weights of the checkpoint's EMA network (the target network of its
self-distillation) are loaded strictly, with ``backbone.`` stripped and the iBOT and DINO
heads dropped. Features: the final layer's patch tokens after the final norm
(``x_norm_patchtokens``).

Intensity follows MedDINOv3's own rule instead of VoxCor's preset (``prepare``, once per
volume, before scaling and padding):
    - CT: HU clipped to [-1000, 1000] and standardized with MedDINOv3's fixed CT mean and
      standard deviation.
    - MR, T1w and T2w: z-scored per volume from VoxCor's normalized volume.

The gray slice is repeated to three channels, without ImageNet normalization. The model
runs in bfloat16 under autocast with the flash attention kernel on a GPU.
"""
from __future__ import annotations

import os
import sys
from typing import Optional

import numpy as np
import torch
from voxcor.encoders import _ViTBase

# ── Constants ───────────────────────────────────────────────

BUILD = {
    "drop_path_rate": 0.2,
    "layerscale_init": 1.0e-05,
    "n_storage_tokens": 4,
    "qkv_bias": False,
    "mask_k_bias": True,
}
CT_CLIP = (-1000.0, 1000.0)
CT_MEAN = 65.1084213256836
CT_STD = 178.01663208007812
CT_EPS = 1e-8


# ── Encoder ─────────────────────────────────────────────────


class MedDINOv3(_ViTBase):
    """MedDINOv3 patch tokens of 2D slices of the prepared volume.

    Input: ``(B, H, W)`` slices, H and W multiples of 16.
    Output: ``(B, H / 16, W / 16, 768)`` patch tokens.
    """

    patch_size = 16

    def __init__(
        self,
        repo_dir: str,
        weights: str,
        *,
        device: Optional[torch.device] = None,
        batch_size: int = 16,
        bfloat16: Optional[bool] = None,
    ):
        super().__init__(device, batch_size, bfloat16)

        root = os.path.abspath(repo_dir)
        if root not in sys.path:
            # The DINOv3 clone's ``dinov3`` package.
            sys.path.insert(0, root)
        from dinov3.models.vision_transformer import vit_base

        model = vit_base(**BUILD)
        ckpt = torch.load(weights, map_location="cpu", weights_only=True)
        if not isinstance(ckpt, dict) or len(ckpt) != 1:
            raise ValueError(
                f"{weights}: expected MedDINOv3's released checkpoint, a dict with one "
                f"entry (the EMA network's state dict); got {type(ckpt).__name__}"
                f"{f' with {len(ckpt)} entries' if isinstance(ckpt, dict) else ''}"
            )

        (ema,) = ckpt.values()
        state = {
            k.replace("backbone.", ""): v
            for k, v in ema.items()
            if "ibot" not in k and "dino_head" not in k
        }
        model.load_state_dict(state, strict=True)
        self.dim = int(model.embed_dim)
        self.model = model.float().eval().to(self.device, self.dtype)

    @staticmethod
    def prepare(raw: np.ndarray, normalized: np.ndarray, modality: str) -> np.ndarray:
        """MedDINOv3's intensity rule, applied once per volume.

        CT starts from the raw HU. MR, T1w and T2w start from VoxCor's normalized volume:
        a z-score with float64 mean and sample standard deviation, applied in float32.

        Args:
            raw: (X, Y, Z) volume in its original intensities (HU for CT).
            normalized: (X, Y, Z) volume after VoxCor's normalization.
            modality: "CT", or an MR modality ("MR", "T1w", "T2w").

        Returns:
            (X, Y, Z) float32 volume.
        """
        if modality == "CT":
            x = np.clip(
                np.array(raw, dtype=np.float32, copy=True),
                np.float32(CT_CLIP[0]),
                np.float32(CT_CLIP[1]),
            )
            x -= np.float32(CT_MEAN)
            x /= np.float32(CT_STD + CT_EPS)
            return x

        x = np.array(normalized, dtype=np.float32, copy=True)
        mean, std = float(x.mean(dtype=np.float64)), float(x.std(dtype=np.float64, ddof=1))
        x -= np.float32(mean)
        x /= np.float32(std)
        return x

    def _tokens(self, x: torch.Tensor, plane: int) -> torch.Tensor:
        b, h, w = x.shape
        x = x[:, None].repeat(1, 3, 1, 1).to(self.dtype)

        with self._context():
            # (B, gh*gw, 768), after the final norm
            tokens = self.model.forward_features(x)["x_norm_patchtokens"]

        return tokens.reshape(b, h // 16, w // 16, -1)
