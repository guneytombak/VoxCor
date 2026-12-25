"""V-JEPA 2.1 ViT-L/16 as a VoxCor 2D encoder.

This is the video encoder, with one slice per clip. The checkpoint is
``vjepa2_1_vitl_dist_vitG_384.pt`` (ViT-L distilled from ViT-G). Its ``ema_encoder`` is
loaded strictly into the encoder that V-JEPA 2.1's ``vjepa2_1_vit_large_384`` builds.

Each slice is one clip ``(B, 3, T = 1, H, W)``. It goes through the release's image
tokenizer (a patch embedding of one frame) and its image-modality token. The rotary
position embedding is interpolated onto the pretrained 16-token grid, as released. The
tokens are the patch tokens of the final layer after the last norm.

Input: the gray slice repeated to three channels, ImageNet mean and standard deviation,
16-pixel patches (super-sampling as for DINOv3). On a GPU the model is in bfloat16 under
autocast. The attention kernel is the release's own choice: its attention re-enables
every scaled-dot-product backend internally, so none is pinned here.

The repository's modules import their siblings as top-level ``src.`` and ``app.``
packages, which clash with this repository's ``src``. The five modules the encoder needs
are therefore executed from the clone's unmodified files under a private package name.
Only the import lines in ``IMPORT_REWRITES`` are rewritten in memory, and each must occur
once. Nothing is added to ``sys.path`` and no file of the clone is changed.
"""
from __future__ import annotations

import importlib.util
import os
import sys
import types
from typing import Dict, Optional

import torch
from voxcor.encoders import _IMAGENET_MEAN, _IMAGENET_STD, _ViTBase

# ── Constants ───────────────────────────────────────────────

CHECKPOINT_KEY = "ema_encoder"
PACKAGE = "_vjepa21_encoder"
ARCH = "vit_large"
# The encoder arguments of vjepa2_1_vit_large_384 (src/hub/backbones.py).
ENCODER_KWARGS = dict(
    patch_size=16,
    img_size=(384, 384),
    num_frames=64,
    tubelet_size=2,
    use_sdpa=True,
    use_SiLU=False,
    wide_SiLU=True,
    uniform_power=False,
    use_rope=True,
    img_temporal_dim_size=1,
    interpolate_rope=True,
)
MODULES = (
    "src/utils/tensors.py",
    "src/masks/utils.py",
    "app/vjepa_2_1/models/utils/patch_embed.py",
    "app/vjepa_2_1/models/utils/modules.py",
    "app/vjepa_2_1/models/vision_transformer.py",
)
IMPORT_REWRITES = {
    "app/vjepa_2_1/models/vision_transformer.py": (
        "from src.masks.utils import apply_masks",
        "from src.utils.tensors import trunc_normal_",
        "from app.vjepa_2_1.models.utils.modules import Block",
        "from app.vjepa_2_1.models.utils.patch_embed import PatchEmbed, PatchEmbed3D",
    ),
}


# ── Loading the clone's modules ─────────────────────────────


def _package(name: str, path: str) -> types.ModuleType:
    if name not in sys.modules:
        mod = types.ModuleType(name)
        mod.__path__ = [path]
        sys.modules[name] = mod
    return sys.modules[name]


def encoder_module(repo_dir: str) -> types.ModuleType:
    """Load ``app/vjepa_2_1/models/vision_transformer.py`` of the clone.

    The module and the modules it needs are loaded under the private package name.

    Args:
        repo_dir: local clone of the V-JEPA 2 repository.

    Returns:
        The loaded ``vision_transformer`` module.
    """
    leaf = f"{PACKAGE}.app.vjepa_2_1.models.vision_transformer"
    if leaf in sys.modules:
        return sys.modules[leaf]

    for rel in MODULES:
        parts = rel[:-3].split("/")
        for i in range(len(parts)):
            _package(".".join([PACKAGE, *parts[:i]]), os.path.join(repo_dir, *parts[:i]))

        path = os.path.join(repo_dir, rel)
        with open(path) as fh:
            source = fh.read()
        for line in IMPORT_REWRITES.get(rel, ()):
            if source.count(line + "\n") != 1:
                raise RuntimeError(
                    f"{rel}: the import line {line!r} does not occur once; another commit?"
                )
            source = source.replace(
                line + "\n", line.replace("from ", f"from {PACKAGE}.", 1) + "\n"
            )

        name = ".".join([PACKAGE, *parts])
        mod = importlib.util.module_from_spec(importlib.util.spec_from_file_location(name, path))
        sys.modules[name] = mod
        exec(compile(source, path, "exec"), mod.__dict__)

    return sys.modules[leaf]


def _clean(state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Remove the ``module.`` and ``backbone.`` prefixes, as the release's loader does."""
    return {k.replace("module.", "").replace("backbone.", ""): v for k, v in state.items()}


# ── Encoder ─────────────────────────────────────────────────


class VJEPA21(_ViTBase):
    """V-JEPA 2.1 ViT-L/16 patch tokens of 2D slices.

    Input: ``(B, H, W)`` slices, H and W multiples of 16.
    Output: ``(B, H / 16, W / 16, 1024)`` patch tokens.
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

        model = encoder_module(repo_dir).__dict__[ARCH](**ENCODER_KWARGS)
        state = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
        model.load_state_dict(_clean(state[CHECKPOINT_KEY]), strict=True)
        self.dim = int(model.embed_dim)
        self.model = model.eval().to(self.device, self.dtype)

        self.mean = torch.tensor(_IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(_IMAGENET_STD, device=self.device).view(1, 3, 1, 1)

    def _context(self):
        """Autocast to bfloat16 on a GPU; the attention kernel is left to the release."""
        from contextlib import ExitStack

        stack = ExitStack()
        if self.device.type == "cuda" and self.dtype == torch.bfloat16:
            stack.enter_context(torch.autocast("cuda", dtype=self.dtype))
        return stack

    def _tokens(self, x: torch.Tensor, plane: int) -> torch.Tensor:
        b, h, w = x.shape
        x = ((x[:, None].repeat(1, 3, 1, 1) - self.mean) / self.std).to(self.dtype)

        with self._context():
            # (B, 3, 1, H, W) -> (B, gh*gw, 1024)
            tokens = self.model(x.unsqueeze(2))

        return tokens.reshape(b, h // 16, w // 16, -1)
