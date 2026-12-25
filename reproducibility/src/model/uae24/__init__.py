"""UAE-24: UAE embeddings reduced to 24 channels by joint-modality PCA.

UAE-M is UAE's cross-modality CT-MR model. The network is UAE's own, imported
from its repository cloned into ``models/`` (see README.md). This file holds our
wrapper only.

UAE-M's appearance head gives two embeddings of 128 channels each, both
l2-normalized: a fine one (stride 2) and a coarse one (stride (4, 16, 16)). As in
UAE's own matcher, the coarse map is upsampled trilinearly to the fine lattice
and normalized again. The two halves (256 channels) are upsampled trilinearly to
the input grid, and each half is l2-normalized again. The result is projected per
voxel onto the 24 components of a joint-modality PCA (:mod:`jointpca`). The PCA is
fitted on the 256-channel fine-lattice tokens of the fitting volumes.

- Intensity (UAE's rules): CT is clipped to [-1024, 3071] HU and rescaled to
  [0, 255]. MR is clipped to its (0.2, 99.8) percentiles (upper bound at least 1)
  and rescaled with the bounds truncated to integers. Then 50 is subtracted. T1w
  and T2w take the MR rule.
- Orientation: the network sees (S, P, L) arrays, as UAE's reader produces them.
  The features are mapped back.
- Spacing: UAE works on a 2 mm grid. The abdominal volumes are on 2 mm grids
  already. No brain model of UAE was available, so on the brain the abdominal
  model is applied unchanged, outside its training domain. Each volume is
  resampled to 2 mm as UAE's MR pipeline does (torchio's ``Resample(2)``: linear,
  output size ceil(n s / 2), the corner of the field of view kept). The fine
  lattice is then sampled back linearly at every input voxel.
- The network runs in float32. Its modules are called directly, so the maps are
  not rounded to float16 as UAE's ``extract_feat`` does.

UAE's code needs its own environment (Python 3.9, PyTorch 1.9, mmcv-full 1.4.7,
mmdetection 2.20). This wrapper runs in it. See README.md.

Upstream inference (UAE at the commit in README.md):

- UAE resamples every image to 2 mm: ``tools/utils.py:15`` (``norm_spacing=(2., 2.,
  2.)``) and ``tools/utils.py:86-87``, with ``tio.Resample``
  (``sam/datasets/piplines/process3d.py:621,642``).
- Intensity is rescaled after resampling. CT uses ``RescaleIntensity`` over [-1024,
  3071] (``process3d.py:953-965``). MR uses ``DynamicRescaleIntensity`` over the 0.2
  and 99.8 percentiles (``process3d.py:897-913``). ``is_MRI`` selects the rule
  (``tools/utils.py:89-92``).
- The inference config initializes the backbone from ImageNet ResNet-18
  (``configs/samv2/samv2_ct_mri_infer.py:11``). The UAE-M checkpoint then replaces
  these weights.
- Abdomen: 192 x 160 x 192 volumes at 2 mm are seen as (S, P, L) 192 x 160 x 192, a
  multiple of (4, 16, 16). No resampling or padding is needed.
- Brain: a 311 x 260 x 260 AFIDs-HCP volume at 0.7 mm becomes 109 x 91 x 91 at 2 mm,
  seen as (S, P, L) 91 x 109 x 91. It is padded at the far end of each axis with its
  minimum to 92 x 112 x 96. Upstream has no padding step. The padding is cropped
  from the maps.
- Upstream keeps its embeddings on its lattice and matches there
  (``tools/interfaces.py``, ``get_sim_embed_loc``). Here the maps are interpolated
  to the input grid.
"""
from __future__ import annotations

import os
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .._common import (
    _mapping,
    add_to_path,
    check_modality,
    default_device,
    float32_inference,
    reorient,
)
from ..jointpca import JointPCA

# ── Constants ────────────────────────────────────────────────────

CODE_DIR = "models/uae/self-supervised-anatomical-embedding-v2"
CONFIG = "configs/samv2/samv2_ct_mri_infer.py"
CHECKPOINT = "models/uae/CrossSAM_iter_20000_ct_mr_inter_1.pth"
MODEL_AXCODES = "SPL"
# The coarse stride, in (S, P, L).
SHAPE_FACTOR = (4, 16, 16)
FINE_STRIDE = 2
EMB_DIM = 128
SPACING_MM = 2.0
RULE = {"MR": "MR", "CT": "CT", "T1w": "MR", "T2w": "MR"}


# ── Network ──────────────────────────────────────────────────────


def build_network(
    code_dir: str = CODE_DIR,
    checkpoint: str = CHECKPOINT,
) -> torch.nn.Module:
    """Build UAE-M from the cloned repository.

    Uses the repository's inference config and model builder. The checkpoint is
    loaded strictly.

    Args:
        code_dir: the cloned UAE repository.
        checkpoint: the UAE-M checkpoint file.

    Returns:
        The network in eval mode, on the CPU.
    """
    add_to_path(code_dir)
    from mmcv import Config
    from mmcv.runner import load_checkpoint
    from mmdet.models import build_detector

    # Registers UAE's modules with mmdetection.
    import sam  # noqa: F401

    cfg = Config.fromfile(os.path.join(code_dir, CONFIG))
    net = build_detector(cfg.model, test_cfg=cfg.get("test_cfg"))
    load_checkpoint(net, checkpoint, map_location="cpu", strict=True)
    return net.eval()


def uae_maps(
    net: torch.nn.Module,
    img: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute the l2-normalized fine and coarse maps of UAE-M, in float32.

    Args:
        net: the UAE-M network.
        img: (1, 1, S, P, L) float32 input, padded to a multiple of (4, 16, 16).

    Returns:
        (fine, coarse): (1, 128, ...) maps at stride 2 and at stride (4, 16, 16).
    """
    x = net.backbone(img)
    fine = F.normalize(net.neck(x[:net.neck.end_level])[0], dim=1)
    coarse = F.normalize(net.read_out_head([x[-1]])[0], dim=1)
    return fine, coarse


# ── UAE's input rules ────────────────────────────────────────────


def uae_intensity(volume: np.ndarray, rule: str) -> np.ndarray:
    """Apply UAE's intensity rules, as torchio computes them.

    Args:
        volume: the image array.
        rule: "CT" or "MR".

    Returns:
        float32 array of the same shape.
    """
    x = np.array(volume, dtype=np.float32, copy=True)
    if rule == "CT":
        lo, hi = -1024, 3071
        x[x < lo] = lo
        x[x > hi] = hi
    else:
        p = np.percentile(x, [0.2, 99.8])
        if p[1] < 1:
            p[1] = 1
        x[x < p[0]] = p[0]
        x[x > p[1]] = p[1]
        lo, hi = int(p[0]), int(p[1])

    x -= lo
    x /= (hi - lo)
    x *= 255
    return x - np.float32(50)


def _linear_1d(x: np.ndarray, axis: int, pos: np.ndarray) -> np.ndarray:
    """Interpolate linearly along one axis at continuous indices ``pos``.

    The result is 0 outside [-0.5, n - 0.5]. Inside, the neighbors are clamped to
    the border.

    Args:
        x: the array.
        axis: the axis to sample along.
        pos: (m,) float64 continuous indices.

    Returns:
        The array with ``axis`` of length m.
    """
    n = x.shape[axis]
    lo = np.floor(pos)
    w = pos - lo
    i0 = np.clip(lo.astype(np.int64), 0, n - 1)
    i1 = np.clip(lo.astype(np.int64) + 1, 0, n - 1)

    shape = [1] * x.ndim
    shape[axis] = len(pos)
    w = w.reshape(shape)
    out = np.take(x, i0, axis=axis) * (1.0 - w) + np.take(x, i1, axis=axis) * w

    outside = (pos < -0.5) | (pos > n - 0.5)
    if outside.any():
        idx = [slice(None)] * x.ndim
        idx[axis] = outside
        out[tuple(idx)] = 0.0
    return out


def _grid_2mm(n: int, s: float) -> Tuple[int, float, float]:
    """Describe the 2 mm grid along one axis.

    Args:
        n: number of input voxels along the axis.
        s: input spacing in mm.

    Returns:
        (size, input index of the first output voxel, step in input voxels).
    """
    step = SPACING_MM / float(s)
    size = int(np.ceil(np.float64(n) * np.float64(s) / SPACING_MM))
    return max(size, 1), 0.5 * (step - 1.0), step


def resample_2mm(volume: np.ndarray, spacing: Sequence[float]) -> np.ndarray:
    """Resample the volume to the 2 mm grid.

    Each axis is resampled in float64. The result is cast to float32.

    Args:
        volume: (X, Y, Z) image array.
        spacing: the input spacing in mm, per axis.

    Returns:
        float32 volume on the 2 mm grid.
    """
    x = np.asarray(volume, dtype=np.float64)
    for axis, (n, s) in enumerate(zip(volume.shape, spacing)):
        size, first, step = _grid_2mm(n, s)
        if size == n and abs(step - 1.0) < 1e-12 and abs(first) < 1e-12:
            continue
        x = _linear_1d(x, axis, first + step * np.arange(size, dtype=np.float64))
    return x.astype(np.float32)


def _halves_l2(x: torch.Tensor) -> torch.Tensor:
    """L2-normalize each 128-channel half (fine, coarse) of (B, 256, ...)."""
    return torch.cat(
        [F.normalize(x[:, :EMB_DIM], dim=1), F.normalize(x[:, EMB_DIM:], dim=1)],
        dim=1,
    )


# ── The descriptor ───────────────────────────────────────────────


class UAE24:
    """UAE-24 descriptor: ``desc(volume, modality) -> (24, X, Y, Z)``.

    Args:
        checkpoint: the UAE-M checkpoint file.
        pca: a fitted :class:`JointPCA` or its file. Without one, only
            :meth:`fit_pca` can be used.
        axcodes: axis codes of the input arrays.
        spacing: the volume grid's spacing in mm (2 mm for the abdominal grids).
        code_dir: the cloned UAE repository.
        device: torch device. The default device is used when not given.
    """

    channels = 24

    def __init__(
        self,
        checkpoint: str = CHECKPOINT,
        pca: JointPCA | str | None = None,
        axcodes: str = "RAS",
        spacing: Sequence[float] = (2.0, 2.0, 2.0),
        code_dir: str = CODE_DIR,
        device: Optional[str] = None,
    ):
        self.device = torch.device(device) if device else default_device()
        self.axcodes, self.spacing = axcodes, tuple(float(s) for s in spacing)
        self.on_2mm = all(abs(s - SPACING_MM) < 1e-6 for s in self.spacing)
        self.net = build_network(code_dir, checkpoint).to(self.device)
        self.pca = JointPCA.load(pca) if isinstance(pca, str) else pca

    def _lattice(
        self,
        volume: np.ndarray,
        modality: str,
    ) -> Tuple[torch.Tensor, tuple, tuple]:
        """Compute the 256-channel fine lattice.

        Args:
            volume: (X, Y, Z) image array.
            modality: "MR", "CT", "T1w" or "T2w".

        Returns:
            (lattice, grid2, crop): the (1, 256, fz, fy, fx) fine lattice in
            (S, P, L), the 2 mm grid's shape (array order), and the crop of the
            padding (model order).
        """
        vol2 = volume if self.on_2mm else resample_2mm(volume, self.spacing)
        x = torch.from_numpy(
            uae_intensity(vol2, RULE[check_modality(modality)])
        )[None, None].to(self.device)
        x = reorient(x, self.axcodes, MODEL_AXCODES).contiguous()

        dims = x.shape[2:]
        pads = []
        for n, f in zip(reversed(dims), reversed(SHAPE_FACTOR)):
            pads += [0, (-n) % f]
        crop = tuple(slice(0, n) for n in dims)
        # Padded with the volume's minimum (the background).
        if any(pads):
            x = F.pad(x, pads, mode="constant", value=float(x.min()))

        fine, coarse = uae_maps(self.net, x)
        coarse = F.normalize(
            F.interpolate(
                coarse, size=fine.shape[2:], mode="trilinear", align_corners=False
            ),
            dim=1,
        )
        return torch.cat([fine, coarse], dim=1), vol2.shape, crop

    def _fit_tokens(self, volume: np.ndarray, modality: str) -> np.ndarray:
        """Collect the fine-lattice tokens over real voxels (the PCA's input).

        Args:
            volume: (X, Y, Z) image array.
            modality: "MR", "CT", "T1w" or "T2w".

        Returns:
            (N, 256) float32 tokens.
        """
        lat, _, crop = self._lattice(volume, modality)
        valid = [int(np.ceil(c.stop / FINE_STRIDE)) for c in crop]
        lat = lat[:, :, :valid[0], :valid[1], :valid[2]]
        return lat[0].permute(1, 2, 3, 0).reshape(-1, 2 * EMB_DIM).cpu().numpy()

    def fit_pca(
        self,
        volumes: Iterable[Tuple[np.ndarray, str]],
        components: int = 24,
    ) -> JointPCA:
        """Fit the joint-modality PCA on fine-lattice tokens and use it from now on.

        Args:
            volumes: (volume, modality) pairs of the fitting volumes, both
                modalities, in a fixed order.
            components: number of PCA components.

        Returns:
            The fitted :class:`JointPCA`.
        """
        pca = JointPCA(2 * EMB_DIM, components)
        with float32_inference():
            for volume, modality in volumes:
                pca.add(self._fit_tokens(volume, modality))
        self.pca = pca.finish()
        return self.pca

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
        volume = np.asarray(volume, dtype=np.float32)
        with float32_inference():
            if self.on_2mm:
                return self._on_grid(volume, modality)
            return self._resampled(volume, modality)

    def _on_grid(self, volume: np.ndarray, modality: str) -> np.ndarray:
        """Compute the descriptor on a 2 mm grid.

        The lattice is upsampled trilinearly to the padded grid. Each half is
        l2-normalized, then projected.
        """
        lat, _, crop = self._lattice(volume, modality)
        size = tuple(f * FINE_STRIDE for f in lat.shape[2:])
        full = F.interpolate(lat, size=size, mode="trilinear", align_corners=False)
        del lat

        out = torch.empty((1, self.pca.basis.shape[0]) + size, device=self.device)
        # In slabs of planes (memory only).
        for z0 in range(0, size[0], 16):
            sl = slice(z0, min(z0 + 16, size[0]))
            out[:, :, sl] = self.pca.apply(_halves_l2(full[:, :, sl]))
        del full

        feat = out[(slice(None), slice(None)) + crop]
        return reorient(feat, MODEL_AXCODES, self.axcodes)[0].contiguous().cpu().numpy()

    def _resampled(self, volume: np.ndarray, modality: str) -> np.ndarray:
        """Compute the descriptor on other grids.

        The 2 mm lattice is sampled linearly per axis at every input voxel's
        position. Each half is l2-normalized, then projected.
        """
        lat, grid2, _ = self._lattice(volume, modality)
        coords = self._lattice_coords(volume.shape, grid2)
        weights = [_weights(c, s, self.device) for c, s in zip(coords, lat.shape[2:])]
        nz = len(coords[0])
        out = torch.empty(
            (1, self.pca.basis.shape[0]) + tuple(len(c) for c in coords),
            device=self.device,
        )

        (z0w, z1w, wz), (y0, y1, wy), (x0, x1, wx) = weights
        # In slabs of planes (memory only).
        for a in range(0, nz, 8):
            sl = slice(a, min(a + 8, nz))
            t = (
                lat[:, :, z0w[sl]] * (1 - wz[sl])[:, None, None]
                + lat[:, :, z1w[sl]] * wz[sl][:, None, None]
            )
            t = t[:, :, :, y0] * (1 - wy)[:, None] + t[:, :, :, y1] * wy[:, None]
            t = t[..., x0] * (1 - wx) + t[..., x1] * wx
            out[:, :, sl] = self.pca.apply(_halves_l2(t))
        return reorient(out, MODEL_AXCODES, self.axcodes)[0].contiguous().cpu().numpy()

    def _lattice_coords(
        self,
        shape: Sequence[int],
        grid2: Sequence[int],
    ) -> List[np.ndarray]:
        """Find the fine-lattice position of every input voxel, per model axis.

        Input voxel i lies at u = (i s - (1 - s / 2)) / 2 on the 2 mm grid
        (mirrored where the model flips the axis). Lattice cell k is centered at
        2 mm index 2k + 0.5.

        Args:
            shape: the input array's shape.
            grid2: the 2 mm grid's shape (array order).

        Returns:
            Three float64 arrays of continuous fine-lattice indices, in model order.
        """
        perm, flips = _mapping(self.axcodes, MODEL_AXCODES)
        out = []
        for b in range(3):
            a = perm[b]
            n = int(shape[a])
            s = self.spacing[a]
            m = int(grid2[a])
            i = np.arange(n, dtype=np.float64)
            if flips[b]:
                i = (n - 1) - i
            u = (i * s - (1.0 - s / 2.0)) / SPACING_MM
            if flips[b]:
                u = (m - 1) - u
            out.append((u - 0.5) / FINE_STRIDE)
        return out


# ── Helpers ──────────────────────────────────────────────────────


def _weights(
    v: np.ndarray,
    size: int,
    device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute linear interpolation indices and weights (align_corners=False).

    A negative index is clamped to 0. The upper neighbor is clamped to the last
    cell.

    Args:
        v: continuous lattice indices.
        size: number of lattice cells along the axis.
        device: torch device of the results.

    Returns:
        (lower index, upper index, float32 weight of the upper neighbor).
    """
    v = np.maximum(v, 0.0)
    lo = np.minimum(np.floor(v).astype(np.int64), size - 1)
    hi = np.minimum(lo + 1, size - 1)
    w = np.where(lo < size - 1, v - lo, 0.0)
    return (
        torch.from_numpy(lo).to(device),
        torch.from_numpy(hi).to(device),
        torch.from_numpy(w.astype(np.float32)).to(device),
    )
