"""DINOv2 ViT-L/14 as a VoxCor 2D encoder.

The network is built by the DINOv2 repository's own ``torch.hub`` entry
(``dinov2_vitl14``, without its download) from a local clone. The checkpoint is loaded
strictly.

As for VoxCor's DINOv3 encoder:
    - the gray slice is repeated to three channels;
    - ImageNet mean and standard deviation;
    - the features are the post-norm patch tokens (``x_norm_patchtokens``);
    - the model runs in bfloat16 under autocast on a GPU;
    - tokens are returned in the compute dtype.

Patches are 14 pixels. The positional embedding is interpolated to the slice by DINOv2's
own code. The paper's runs used xformers' memory-efficient attention, which DINOv2 selects
itself when xformers is installed. Without it, DINOv2 falls back to its plain attention,
which gives slightly different features.
"""
from __future__ import annotations

from typing import Optional

import torch
from voxcor.encoders import _IMAGENET_MEAN, _IMAGENET_STD, _ViTBase


class DINOv2L(_ViTBase):
    """DINOv2 ViT-L/14 patch tokens of 2D slices.

    Input: ``(B, H, W)`` slices, H and W multiples of 14.
    Output: ``(B, H / 14, W / 14, 1024)`` patch tokens.
    """

    patch_size = 14

    def __init__(
        self,
        repo_dir: str,
        weights: str,
        *,
        device: Optional[torch.device] = None,
        batch_size: int = 16,
        bfloat16: Optional[bool] = None,
        hub_name: str = "dinov2_vitl14",
    ):
        super().__init__(device, batch_size, bfloat16)

        model = torch.hub.load(repo_dir, hub_name, source="local", pretrained=False)
        model.load_state_dict(
            torch.load(weights, map_location="cpu", weights_only=True), strict=True
        )
        self.dim = int(model.embed_dim)
        self.model = model.eval().to(self.device, self.dtype)

        self.mean = torch.tensor(_IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(_IMAGENET_STD, device=self.device).view(1, 3, 1, 1)

    def _context(self):
        """Autocast to bfloat16 on a GPU.

        The attention kernel is chosen inside DINOv2 (xformers if installed).
        """
        from contextlib import ExitStack

        stack = ExitStack()
        if self.device.type == "cuda" and self.dtype == torch.bfloat16:
            stack.enter_context(torch.autocast("cuda", dtype=self.dtype))
        return stack

    def _tokens(self, x: torch.Tensor, plane: int) -> torch.Tensor:
        b, h, w = x.shape
        x = ((x[:, None].repeat(1, 3, 1, 1) - self.mean) / self.std).to(self.dtype)

        with self._context():
            # (B, gh*gw, 1024), after the final norm
            tokens = self.model.forward_features(x)["x_norm_patchtokens"]

        return tokens.reshape(b, h // self.patch_size, w // self.patch_size, -1)
