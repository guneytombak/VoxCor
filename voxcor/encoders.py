"""Frozen 2D encoders.

VoxCor reads patch tokens from a frozen 2D vision transformer applied to the slices of a volume. An
encoder is any object with this interface (:class:`Encoder2D`):

- ``patch_size``: pixels per patch side, 16 for both documented encoders.
- ``dim``: channels per patch token.
- ``__call__(slices, plane)``: slices ``(B, H, W)`` float32, ``H`` and ``W`` multiples of
  ``patch_size``, all taken with array axis ``plane`` (0, 1 or 2) held fixed. It returns the
  final-layer patch tokens ``(B, H/p, W/p, dim)``.

Each encoder applies its own input convention: channels, intensity standardization and slice
orientation. Volumes are arrays in RAS+ voxel order by default: increasing index along the three
axes points to the patient's right, anterior and superior. ``nibabel.as_closest_canonical`` gives
this order. Curia-B also accepts other axis codes.

Axis codes (``axcodes``) name the direction in which each array index increases, e.g. "RAS" for
right, anterior, superior. Curia-B uses them to present every slice in the orientation its release
specifies for its input. DINOv3-L ignores them. In the paper, the abdominal arrays are RAS and the
brain arrays ALS. A wrong code changes the features without any error.

Documented encoders. Their weights are not distributed with this package. Download them from their
providers under their licenses.

- ``"curia-b"``: Curia-B, a ViT-B/16 trained on CT and MR slices, with one input channel. Each slice
  is z-scored on its own and presented in the plane orientation of its release, as set by
  ``axcodes`` (default "RAS").
- ``"dinov3-l"``: DINOv3 ViT-L/16, trained on natural images. The slice is repeated over three
  channels and standardized with the ImageNet mean and standard deviation.

Both run in bfloat16 with the flash scaled-dot-product attention kernel on a GPU, as in the paper.
"""
from __future__ import annotations

from contextlib import ExitStack
from typing import Callable, Dict, Optional, Protocol, Sequence, Tuple

import torch

__all__ = ["Encoder2D", "CuriaB", "DINOv3L", "load_encoder", "register_encoder"]


class Encoder2D(Protocol):
    """A frozen 2D encoder.

    Two members are optional. ``pad_multiple`` (int, default ``patch_size``) is the multiple that
    volumes and slices are padded to, for an encoder whose input stride exceeds its token spacing.
    ``prepare(raw, normalized, modality) -> volume`` is for an encoder that sets its input intensity
    itself from the raw volume. ``Descriptor`` and the fitting script call it after the preset
    normalization.
    """

    patch_size: int
    dim: int

    def __call__(self, slices: torch.Tensor, plane: int) -> torch.Tensor:
        """Encode the slices of one plane.

        Args:
            slices: (B, H, W) float32.
            plane: the array axis held fixed, 0, 1 or 2.

        Returns:
            (B, H / patch_size, W / patch_size, dim) patch tokens.
        """
        ...


def _default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class _ViTBase:
    """Shared batching, precision and attention-kernel handling of the two documented encoders."""

    patch_size: int = 16
    dim: int = 0

    def __init__(self, device: Optional[torch.device], batch_size: int, bfloat16: Optional[bool]):
        self.device = torch.device(device) if device is not None else _default_device()
        self.batch_size = int(batch_size)
        on_gpu = self.device.type == "cuda"
        self.dtype = torch.bfloat16 if (on_gpu if bfloat16 is None else bfloat16) else torch.float32

    def _context(self) -> ExitStack:
        """Autocast to bfloat16 and the flash attention kernel on a GPU; nothing on the CPU."""
        stack = ExitStack()
        if self.device.type == "cuda" and self.dtype == torch.bfloat16:
            from torch.nn.attention import SDPBackend, sdpa_kernel
            stack.enter_context(torch.autocast("cuda", dtype=self.dtype))
            stack.enter_context(sdpa_kernel(SDPBackend.FLASH_ATTENTION))
        return stack

    def _tokens(self, x: torch.Tensor, plane: int) -> torch.Tensor:
        raise NotImplementedError

    @torch.inference_mode()
    def __call__(self, slices: torch.Tensor, plane: int) -> torch.Tensor:
        if (
            slices.ndim != 3
            or slices.shape[1] % self.patch_size
            or slices.shape[2] % self.patch_size
        ):
            raise ValueError(
                f"Expected (B, H, W) with H, W multiples of {self.patch_size}; "
                f"got {tuple(slices.shape)}."
            )

        out = []
        for start in range(0, slices.shape[0], self.batch_size):
            x = slices[start:start + self.batch_size].to(self.device, torch.float32)
            # Tokens in the compute dtype, batch by batch.
            out.append(self._tokens(x, plane).to(self.dtype))
        return torch.cat(out)


# ── Curia-B ───────────────────────────────────────────────────

# The slice orientation of Curia-B's preprocessing. A slice of a plane is shown with rows and
# columns increasing towards these directions, keyed by the anatomical axis the plane holds fixed.
# A slice of our array (rows along the lower remaining array axis, columns along the higher) is
# transposed and flipped to match. The tokens are turned back afterwards, so they stay on the
# slice's own patch grid.
_CURIA_PLANE = {"LR": "IP", "AP": "IL", "SI": "PL"}
_AXIS = {"L": "LR", "R": "LR", "A": "AP", "P": "AP", "S": "SI", "I": "SI"}


def slice_ops(axcodes: str, plane: int) -> Tuple[str, ...]:
    """The operations that take an array slice to Curia-B's view of that plane.

    Args:
        axcodes: the direction in which each array index increases, e.g. "RAS".
        plane: the array axis held fixed, 0, 1 or 2.

    Returns:
        The operations, in order, among "transpose", "flip_rows" and "flip_cols".
    """
    codes = axcodes.upper()
    if len(codes) != 3 or len({_AXIS.get(c) for c in codes} - {None}) != 3:
        raise ValueError(
            f"Axis codes name one direction per anatomical axis, e.g. 'RAS'; got {axcodes!r}."
        )
    rows, cols = (codes[k] for k in range(3) if k != plane)
    want_rows, want_cols = _CURIA_PLANE[_AXIS[codes[plane]]]

    ops = []
    if _AXIS[rows] != _AXIS[want_rows]:
        ops.append("transpose")
        rows, cols = cols, rows
    if rows != want_rows:
        ops.append("flip_rows")
    if cols != want_cols:
        ops.append("flip_cols")
    return tuple(ops)


# The encoder's preprocessing epsilon: a flatter slice is only centered.
_ZSCORE_EPS = 1e-6


def _orient(x: torch.Tensor, ops: Sequence[str], dims: Tuple[int, int]) -> torch.Tensor:
    for op in ops:
        if op == "transpose":
            x = x.transpose(*dims)
        elif op == "flip_rows":
            x = x.flip(dims[0])
        else:
            x = x.flip(dims[1])
    return x.contiguous()


class CuriaB(_ViTBase):
    """Curia-B through Hugging Face ``transformers``, from a local copy of the release.

    Args:
        weights_dir: the local copy of the Curia-B release.
        axcodes: the direction in which each array index increases, e.g. "RAS" (right, anterior,
            superior). Curia-B uses it to present every slice in the orientation its release
            specifies. The paper's abdominal arrays are RAS and its brain arrays ALS. A wrong code
            changes the features without any error.
        device: torch device; the GPU if available.
        batch_size: slices per encoder call.
        bfloat16: compute in bfloat16; by default on a GPU only.
    """

    def __init__(
        self,
        weights_dir: str,
        *,
        axcodes: str = "RAS",
        device: Optional[torch.device] = None,
        batch_size: int = 16,
        bfloat16: Optional[bool] = None,
    ):
        super().__init__(device, batch_size, bfloat16)
        self.ops = [slice_ops(axcodes, plane) for plane in range(3)]

        from transformers import AutoModel
        model = AutoModel.from_pretrained(
            weights_dir,
            local_files_only=True,
            dtype=torch.float32,
        ).eval()
        cfg = model.config
        if int(cfg.num_channels) != 1 or int(cfg.patch_size) != 16:
            raise ValueError("Expected the one-channel, 16-pixel-patch Curia-B release.")
        self.n_register = int(getattr(cfg, "num_register_tokens", 0) or 0)
        self.dim = int(cfg.hidden_size)
        self.model = model.to(self.device).to(self.dtype)

    @staticmethod
    def _zscore(x: torch.Tensor) -> torch.Tensor:
        """Each slice standardized by its own mean and sample standard deviation."""
        out = torch.empty_like(x)
        for k in range(x.shape[0]):
            t = x[k, 0]
            mean, std = float(t.mean()), float(t.std())
            out[k, 0] = t - mean if std < _ZSCORE_EPS else (t - mean) / std
        return out

    def _tokens(self, x: torch.Tensor, plane: int) -> torch.Tensor:
        b, h, w = x.shape
        ops = self.ops[plane]
        gh, gw = h // 16, w // 16
        x = _orient(x, ops, dims=(-2, -1))[:, None]
        x = self._zscore(x).to(self.dtype)

        with self._context():
            # (B, 1 + R + tokens, C), after the final layer norm.
            hidden = self.model(pixel_values=x).last_hidden_state

        # The turned slice's patch grid, then back to (B, gh, gw, C).
        grid = (gw, gh) if "transpose" in ops else (gh, gw)
        tokens = hidden[:, 1 + self.n_register:].reshape(b, *grid, -1)
        return _orient(tokens, ops[::-1], dims=(1, 2))


# ── DINOv3-L ──────────────────────────────────────────────────

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


class DINOv3L(_ViTBase):
    """DINOv3 ViT-L/16 through ``torch.hub``, from a local clone of its repository.

    Args:
        repo_dir: the local clone of the DINOv3 repository.
        weights: the downloaded checkpoint.
        device: torch device; the GPU if available.
        batch_size: slices per encoder call.
        bfloat16: compute in bfloat16; by default on a GPU only.
        hub_name: another ViT size of the same repository, with its checkpoint.
    """

    def __init__(
        self,
        repo_dir: str,
        weights: str,
        *,
        device: Optional[torch.device] = None,
        batch_size: int = 16,
        bfloat16: Optional[bool] = None,
        hub_name: str = "dinov3_vitl16",
    ):
        super().__init__(device, batch_size, bfloat16)
        model = torch.hub.load(repo_dir, hub_name, source="local", weights=weights)
        self.dim = int(model.embed_dim)
        self.model = model.to(self.device).eval().to(self.dtype)
        self.mean = torch.tensor(_IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(_IMAGENET_STD, device=self.device).view(1, 3, 1, 1)

    def _tokens(self, x: torch.Tensor, plane: int) -> torch.Tensor:
        b, h, w = x.shape
        x = ((x[:, None].repeat(1, 3, 1, 1) - self.mean) / self.std).to(self.dtype)
        with self._context():
            # (B, gh * gw, C), after the final norm.
            tokens = self.model.forward_features(x, None)["x_norm_patchtokens"]
        return tokens.reshape(b, h // 16, w // 16, -1)


# ── Registry ──────────────────────────────────────────────────

_REGISTRY: Dict[str, Callable[..., Encoder2D]] = {"curia-b": CuriaB, "dinov3-l": DINOv3L}


def register_encoder(name: str, factory: Callable[..., Encoder2D]) -> None:
    """Make ``load_encoder(name, ...)`` build an encoder with ``factory(...)``.

    Any 2D encoder that maps slices (B, H, W) to patch tokens (B, H/p, W/p, C) can be used.

    Args:
        name: the encoder's name.
        factory: a callable that returns an ``Encoder2D``.
    """
    _REGISTRY[name] = factory


def load_encoder(name: str, *args, **kwargs) -> Encoder2D:
    """Build a registered encoder.

    ``load_encoder("curia-b", weights_dir)`` or ``load_encoder("dinov3-l", repo_dir, weights)``.

    Args:
        name: a registered name.
        *args: positional arguments of the encoder.
        **kwargs: keyword arguments of the encoder.

    Returns:
        The encoder.
    """
    if name not in _REGISTRY:
        raise KeyError(f"Unknown encoder {name!r}; registered: {sorted(_REGISTRY)}.")
    return _REGISTRY[name](*args, **kwargs)
