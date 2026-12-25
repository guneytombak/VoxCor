"""The descriptors compared in the paper, behind one interface:
``desc(volume, modality) -> (C, X, Y, Z)``.

``volume`` is a float32 (X, Y, Z) array on the evaluation grid, resampled and, for MR, bias-field
corrected, but not intensity normalized. ``modality`` is "MR", "CT", "T1w" or "T2w". Every
descriptor applies its own intensity normalization and returns float32 features on the same grid.

    desc = get_descriptor(
        {"name": "vista3d24", "projection": "outputs/fitting/abdomenmrct/vista3d24/projection.pt"}
    )
    features = desc(volume, "CT")

Names: ``voxcor``, ``pca24``, ``infonce24`` (VoxCor's triplanar features with the rCCA, PCA or
InfoNCE projection), ``mindssc``, ``anatomix``, ``anatomix_mindssc``, ``uae24``, ``segvol24``,
``vista3d24``. Each has its folder here, with a README naming the upstream repository, commit and
checkpoint. External repositories and checkpoints live in ``models/``. Paths under ``models/`` are
taken from the repository root, wherever the code is run from.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Optional

import numpy as np

Descriptor = Callable[[np.ndarray, str], np.ndarray]

# Axis codes of the cohorts' arrays (the direction in which each array index increases), per family.
AXCODES = {"abdomen": "RAS", "brain": "ALS"}
# The fixed side of every fit is MR (abdomen) or T1w (brain).
SIDES = {"abdomen": {"MR": "fixed", "CT": "moving"}, "brain": {"T1w": "fixed", "T2w": "moving"}}
ENCODERS = {
    "curia-b": {"weights_dir": "models/curia"},
    "dinov3-l": {
        "repo_dir": "models/dinov3",
        "weights": "models/dinov3/ckpts/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth",
    },
}
ANATOMIX = {
    "code_dir": "models/anatomix",
    "weights": {
        "abdomen": "models/anatomix/model-weights/anatomix.pth",
        "brain": "models/anatomix/model-weights/anatomix+brains.pth",
    },
}
SEGVOL = {"code_dir": "models/segvol", "checkpoint": "models/segvol/SegVol_v1.pth"}
UAE = {
    "code_dir": "models/uae/self-supervised-anatomical-embedding-v2",
    "checkpoint": "models/uae/CrossSAM_iter_20000_ct_mr_inter_1.pth",
}
# Grid spacing (mm) of the evaluation volumes, per family. UAE-24 resamples to its 2 mm grid.
SPACING = {"abdomen": 2.0, "brain": 0.7}
VISTA3D = {
    "code_dir": "models/VISTA/vista3d",
    "checkpoint": "models/vista3d/vista3d_pretrained_model/model_monai1.3.pt",
}


# The repository root.
ROOT = Path(__file__).resolve().parents[3]


# ── Helpers ───────────────────────────────────────────────────


def _at_root(v: Any) -> Any:
    """Paths under ``models/`` are taken from the repository root, wherever the code is run from."""
    if isinstance(v, str) and v.startswith("models/"):
        return str(ROOT / v)
    if isinstance(v, dict):
        return {k: _at_root(x) for k, x in v.items()}
    return v


def _encoder(encoder: str | Dict[str, Any], axcodes: str, device: Optional[str]):
    """A VoxCor 2D encoder.

    Args:
        encoder: a name ("curia-b", "dinov3-l", or one of the encoder comparison in ``encoders/``),
            or a dict with its name and arguments.
        axcodes: the arrays' axis codes, for Curia-B.
        device: torch device.

    Returns:
        The encoder.
    """
    import voxcor

    # Registers the encoders of the encoder comparison.
    from .encoders import DEFAULTS

    spec = {"name": encoder} if isinstance(encoder, str) else dict(encoder)
    name = spec.pop("name")
    kwargs = _at_root({**ENCODERS.get(name, DEFAULTS.get(name, {})), **spec, "device": device})
    if name == "curia-b":
        # Curia-B's slice orientation follows the array's axis codes.
        kwargs.setdefault("axcodes", axcodes)
    return voxcor.load_encoder(name, **kwargs)


def encoder_triplanar(encoder, scale: Optional[float], device: Optional[str]):
    """The triplanar sampling of an encoder.

    It is the encoder's own when the encoder defines ``triplanar_class`` (an encoder with a fixed
    input size), else ``voxcor.Triplanar`` at super-sampling ``scale``. A ``VoxCor`` model takes it
    as ``model.triplanar``.

    Args:
        encoder: the 2D encoder.
        scale: super-sampling factor, for ``voxcor.Triplanar``.
        device: torch device.

    Returns:
        The triplanar feature extractor.
    """
    import voxcor

    own = getattr(encoder, "triplanar_class", None)
    if own is not None:
        return own(encoder, device=device)
    return voxcor.Triplanar(encoder, float(scale), device=device)


# ── Descriptors ───────────────────────────────────────────────


def get_descriptor(spec: Optional[Dict[str, Any]] = None, /, **kwargs: Any) -> Descriptor:
    """Build a descriptor from its settings, a dict as in the YAML configs or keyword arguments.

    Common keys: ``name``; ``projection``, the fitted file of voxcor, pca24, infonce24, uae24,
    segvol24 and vista3d24; ``family``, "abdomen" or "brain", which sets VoxCor's intensity preset
    and the sides of the fit; ``axcodes``, the arrays' axis codes, by default RAS for the abdomen
    and ALS for the brain; ``device``.

    VoxCor's projections also take ``encoder`` and ``scale``. pca24 and infonce24 use 6 for the
    abdomen and 4 for the brain. voxcor reads it from its file. raw, the uncompressed features,
    defaults to 6 or 4. uae24 takes the grid ``spacing``, by default 2 mm for the abdomen and
    0.7 mm for the brain, and runs in UAE's own environment (see uae24/README.md).

    Args:
        spec: the settings.
        **kwargs: more settings; they override ``spec``.

    Returns:
        The descriptor, ``desc(volume, modality)``.
    """
    s = _at_root({**(spec or {}), **kwargs})
    name = s.pop("name")
    device = s.pop("device", None)
    family = s.pop("family", "abdomen")
    axcodes = s.pop("axcodes", AXCODES[family])

    if name == "mindssc":
        from .mindssc import MindSSC
        return MindSSC(device=device, **s)
    if name in ("anatomix", "anatomix_mindssc"):
        from .anatomix import Anatomix
        from .anatomix_mindssc import AnatomixMindSSC
        cls = Anatomix if name == "anatomix" else AnatomixMindSSC
        return cls(**{**_at_root(ANATOMIX), **s}, device=device)
    if name == "segvol24":
        from .segvol24 import SegVol24
        opts = {**_at_root(SEGVOL), **s}
        return SegVol24(
            opts.pop("checkpoint"),
            pca=opts.pop("projection", None),
            axcodes=axcodes,
            device=device,
            **opts,
        )
    if name == "uae24":
        from .uae24 import UAE24
        opts = {"spacing": (SPACING[family],) * 3, **_at_root(UAE), **s}
        return UAE24(
            opts.pop("checkpoint"),
            pca=opts.pop("projection", None),
            axcodes=axcodes,
            device=device,
            **opts,
        )
    if name == "vista3d24":
        from .vista3d24 import VISTA3D24
        opts = {**_at_root(VISTA3D), **s}
        return VISTA3D24(
            opts.pop("checkpoint"),
            pca=opts.pop("projection", None),
            axcodes=axcodes,
            device=device,
            **opts,
        )

    if name in ("voxcor", "pca24", "infonce24", "raw"):
        import voxcor

        encoder = _encoder(s.pop("encoder"), axcodes, device)
        sides = s.pop("sides", SIDES[family])
        if name == "voxcor":
            model = voxcor.VoxCor.load_pt(s.pop("projection"), encoder, device=device)
            model.triplanar = encoder_triplanar(encoder, model.triplanar.scale, device)
            return model.descriptor(sides, family)
        if name == "raw":
            # The uncompressed features (Table C.4), at the cohort's scale.
            from .raw import Raw
            return Raw(
                encoder_triplanar(
                    encoder,
                    s.pop("scale", {"abdomen": 6, "brain": 4}[family]),
                    device,
                ),
                family,
            )
        triplanar = encoder_triplanar(encoder, s.pop("scale", None), device)
        if name == "pca24":
            from .pca24 import PCA24
            return PCA24(triplanar, family, pca=s.pop("projection", None))
        from .infonce24 import InfoNCE24
        return InfoNCE24(triplanar, family, sides, maps=s.pop("projection", None))

    raise ValueError(f"unknown descriptor {name!r}")


FITTED = ("pca24", "infonce24", "uae24", "segvol24", "vista3d24")


def fit_descriptor(spec: Dict[str, Any], data: Iterable, path: str, seed: int = 0) -> None:
    """Fit a descriptor's projection and save it.

    Args:
        spec: the descriptor's settings, as for ``get_descriptor``.
        data: for pca24, uae24, segvol24 and vista3d24, the fitting volumes as (volume, modality)
            pairs, raw, both modalities, in a fixed order. For infonce24, the fitting pairs
            (``voxcor.Pair`` with normalized volumes and their correspondences, as for the rCCA
            fit).
        path: output file, the file the descriptor's ``projection`` key then names.
        seed: the training seed of infonce24.
    """
    s = {k: v for k, v in spec.items() if k != "projection"}
    if s["name"] not in FITTED:
        raise ValueError(f"{s['name']!r} has nothing to fit; fitted descriptors: {FITTED}")
    desc = get_descriptor(s)
    if s["name"] == "infonce24":
        desc.fit(list(data), seed=seed)
        desc.save(path)
    elif s["name"] == "pca24":
        desc.fit(data).save(path)
    else:
        desc.fit_pca(data).save(path)


__all__ = ["Descriptor", "get_descriptor", "fit_descriptor", "encoder_triplanar", "FITTED"]
