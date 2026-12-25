"""SAM 3's image encoder as a VoxCor 2D encoder.

SAM 3 takes every image at a fixed 1008 x 1008 input and gives a 72 x 72 grid of tokens
(a virtual 14-pixel patch). The feature is the release's ``vision_features``: the
256-channel output of the image encoder's neck at scale 1.0.

Only the ViT trunk and this neck level are built. They come from three modules of the
SAM 3 repository (``vitdet``, ``necks``, ``position_encoding``, with ``model_misc``
through a relative import), loaded from the clone under a private package name. This way
the package's ``__init__``, which imports the whole video and training stack, is not run.
The weights are the checkpoint's ``detector.backbone.vision_backbone.*`` entries, loaded
strictly. The copy of the neck for SAM 2 style interaction (``sam2_convs.*``) is not
built.

Input: the gray slice repeated to three channels, resized bilinearly in float32 to
1008 x 1008 (``align_corners=False``), normalized with mean = std = 0.5. On a GPU the
model runs in bfloat16 under autocast with the flash attention kernel. The ViT's rotary
position table (complex) stays complex64.

Because the input size is fixed, the triplanar sampling of the other encoders
(super-sampling and padding to the patch) does not apply. ``triplanar_class``
(:class:`FixedTriplanar`) gives SAM 3's own: a 72^3 grid of anisotropic cells for the
fit, and per-slice features resized back to the slice for the transform.
"""
from __future__ import annotations

import importlib
import importlib.util
import os
import sys
from typing import Optional

import torch
import torch.nn.functional as F
from voxcor.encoders import _ViTBase

from .triplanar import FixedTriplanar

# ── Constants ───────────────────────────────────────────────

IMAGE_SIZE = 1008
GRID = 72
CHECKPOINT_PREFIX = "detector.backbone.vision_backbone."
UNUSED_PREFIX = "sam2_convs."
FEATURE_SCALE = 1.0
PACKAGE = "_sam3_image_encoder"

# As SAM 3's model builder makes the image encoder: position encoding precomputed at
# 1008, ViT-L/14 trunk, neck without the SAM 2 copy.
POSITION_ENCODING_KWARGS = dict(
    num_pos_feats=256,
    normalize=True,
    scale=None,
    temperature=10000,
    precompute_resolution=1008,
)
VIT_KWARGS = dict(
    img_size=1008,
    pretrain_img_size=336,
    patch_size=14,
    embed_dim=1024,
    depth=32,
    num_heads=16,
    mlp_ratio=4.625,
    norm_layer="LayerNorm",
    drop_path_rate=0.1,
    qkv_bias=True,
    use_abs_pos=True,
    tile_abs_pos=True,
    global_att_blocks=(7, 15, 23, 31),
    rel_pos_blocks=(),
    use_rope=True,
    use_interp_rope=True,
    window_size=24,
    pretrain_use_cls_token=True,
    retain_cls_token=False,
    ln_pre=True,
    ln_post=False,
    return_interm_layers=False,
    bias_patch_embed=False,
    compile_mode=None,
)
NECK_KWARGS = dict(d_model=256, scale_factors=[4.0, 2.0, 1.0, 0.5], add_sam2_neck=False)


# ── Building the image encoder ──────────────────────────────


def _module(repo_dir: str, name: str):
    """Import ``sam3.model.<name>`` of the clone.

    The ``sam3`` package's ``__init__`` is not run.
    """
    if PACKAGE not in sys.modules:
        spec = importlib.util.spec_from_loader(PACKAGE, loader=None, is_package=True)
        pkg = importlib.util.module_from_spec(spec)
        pkg.__path__ = [os.path.join(repo_dir, "sam3")]
        sys.modules[PACKAGE] = pkg

    tf32 = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    try:
        return importlib.import_module(f"{PACKAGE}.model.{name}")
    finally:
        # Importing the modules must not change the TF32 settings.
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32


def build_image_encoder(repo_dir: str, weights: str) -> torch.nn.Module:
    """Build the ViT trunk with its neck and load the image-encoder weights (strict).

    Args:
        repo_dir: local clone of the SAM 3 repository.
        weights: SAM 3 checkpoint file.

    Returns:
        The neck module (with its trunk) in eval mode.
    """
    ViT = _module(repo_dir, "vitdet").ViT
    Neck = _module(repo_dir, "necks").Sam3DualViTDetNeck
    PositionEmbeddingSine = _module(repo_dir, "position_encoding").PositionEmbeddingSine
    neck = Neck(
        position_encoding=PositionEmbeddingSine(**POSITION_ENCODING_KWARGS),
        trunk=ViT(**VIT_KWARGS),
        **NECK_KWARGS,
    )

    state = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
    if "model" in state and isinstance(state["model"], dict):
        state = state["model"]
    vision = {
        k[len(CHECKPOINT_PREFIX):]: v
        for k, v in state.items()
        if k.startswith(CHECKPOINT_PREFIX)
    }
    if not any(k.startswith(UNUSED_PREFIX) for k in vision):
        raise ValueError(
            f"{weights}: not a SAM 3 checkpoint "
            f"(no {CHECKPOINT_PREFIX}{UNUSED_PREFIX}* entries)."
        )

    neck.load_state_dict(
        {k: v for k, v in vision.items() if not k.startswith(UNUSED_PREFIX)}, strict=True
    )
    return neck.eval()


# ── Encoder ─────────────────────────────────────────────────


class SAM3(_ViTBase):
    """SAM 3 tokens of 2D slices resized to 1008 x 1008.

    Input: ``(B, H, W)`` slices of any size.
    Output: ``(B, 72, 72, 256)`` tokens.
    """

    # 14, the virtual patch of the resized slice.
    patch_size = IMAGE_SIZE // GRID
    image_size = IMAGE_SIZE
    grid = GRID
    triplanar_class = FixedTriplanar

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

        model = build_image_encoder(repo_dir, weights)
        self.level = list(model.scale_factors).index(FEATURE_SCALE)
        self.dim = int(model.convs[self.level].conv_3x3.out_channels)

        tables = {
            (mod, n): b.detach().clone()
            for mod in model.modules()
            for n, b in mod.named_buffers(recurse=False)
            if b is not None and b.is_complex()
        }
        self.model = model.to(self.device, self.dtype)
        # Put the rotary tables back as complex64.
        for (mod, n), b in tables.items():
            mod._buffers[n] = b.to(self.device)

    @torch.inference_mode()
    def __call__(self, slices: torch.Tensor, plane: int) -> torch.Tensor:
        """Encode slices in batches; each batch is moved to the device in float32.

        Args:
            slices: (B, H, W) slices of any size.
            plane: index of the slicing axis.

        Returns:
            (B, 72, 72, 256) tokens in the compute dtype.
        """
        if slices.ndim != 3:
            raise ValueError(f"Expected (B, H, W) slices; got {tuple(slices.shape)}.")

        out = []
        for start in range(0, slices.shape[0], self.batch_size):
            x = slices[start:start + self.batch_size].to(self.device, torch.float32)
            out.append(self._tokens(x, plane).to(self.dtype))
        return torch.cat(out)

    def _tokens(self, x: torch.Tensor, plane: int) -> torch.Tensor:
        x = F.interpolate(
            x[:, None].repeat(1, 3, 1, 1),
            size=(IMAGE_SIZE, IMAGE_SIZE),
            mode="bilinear",
            align_corners=False,
        )
        x = ((x - 0.5) / 0.5).to(self.dtype)

        with self._context():
            # (B, 256, 72, 72)
            feat = self.model.convs[self.level](self.model.trunk(x)[-1])

        if tuple(feat.shape[2:]) != (GRID, GRID):
            raise RuntimeError(
                f"SAM 3 feature map {tuple(feat.shape[2:])}, expected {(GRID, GRID)}."
            )
        return feat.permute(0, 2, 3, 1)
