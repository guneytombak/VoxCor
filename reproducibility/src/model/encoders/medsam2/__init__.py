"""MedSAM2 as a VoxCor 2D encoder.

The features are the stride-16 level of its image encoder's feature pyramid, 256
channels.

The model is built by the MedSAM2 repository's own ``build_sam2`` from a local clone,
with its ``sam2.1_hiera_t512`` config and the ``MedSAM2_latest.pt`` checkpoint. Only the
image encoder is used (no prompts, masks or memory).

The gray slice is repeated to three channels and normalized with ImageNet's mean and
standard deviation. There is no resizing to 512: the whole scaled slice is used, padded
to a multiple of 32 (Hiera's input stride, ``pad_multiple``). The tokens of the stride-16
level (``backbone_fpn[-1]``) lie on 16-pixel cells. The model runs in bfloat16 under
autocast with the flash attention kernel on a GPU, and the tokens are returned in the
compute dtype.
"""
from __future__ import annotations

import os
import sys
from typing import Optional

import torch
from voxcor.encoders import _IMAGENET_MEAN, _IMAGENET_STD, _ViTBase

CONFIG = "configs/sam2.1_hiera_t512.yaml"


class MedSAM2(_ViTBase):
    """MedSAM2 stride-16 tokens of 2D slices.

    Input: ``(B, H, W)`` slices, H and W multiples of 32.
    Output: ``(B, H / 16, W / 16, 256)`` tokens.
    """

    patch_size = 16
    pad_multiple = 32

    def __init__(
        self,
        repo_dir: str,
        weights: str,
        *,
        device: Optional[torch.device] = None,
        batch_size: int = 16,
        bfloat16: Optional[bool] = None,
        config: str = CONFIG,
    ):
        super().__init__(device, batch_size, bfloat16)

        root = os.path.abspath(repo_dir)
        if root not in sys.path:
            # Appended, so that it never shadows this repository's packages.
            sys.path.append(root)
        from sam2.build_sam import build_sam2

        model = build_sam2(
            config_file=config, ckpt_path=weights, device=str(self.device), mode="eval"
        )
        self.model = model.to(device=self.device, dtype=self.dtype)
        self.dim = 256

        self.mean = torch.tensor(_IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(_IMAGENET_STD, device=self.device).view(1, 3, 1, 1)

    def _tokens(self, x: torch.Tensor, plane: int) -> torch.Tensor:
        if x.shape[1] % self.pad_multiple or x.shape[2] % self.pad_multiple:
            raise ValueError(
                f"MedSAM2 needs slices padded to multiples of {self.pad_multiple}; "
                f"got {tuple(x.shape)}"
            )

        x = ((x[:, None].repeat(1, 3, 1, 1) - self.mean) / self.std).to(self.dtype)

        with self._context():
            # (B, 256, H / 16, W / 16)
            fpn = self.model.forward_image(x)["backbone_fpn"][-1]

        return fpn.permute(0, 2, 3, 1)
