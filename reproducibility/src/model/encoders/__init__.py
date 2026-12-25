"""The further encoders of the encoder comparison, as VoxCor 2D encoders.

Each one is a ``voxcor.Encoder2D``. Importing this package registers them with
``voxcor.register_encoder``, so that ``voxcor.load_encoder`` and the descriptor
configurations reach them by name. Each folder holds our wrapper and a README that names
the upstream repository, commit, checkpoint and license. The networks are imported from
the clones in ``models/``.

Names:
    ``dinov3-s``, ``dinov3-b``, ``dinov3-h+``: DINOv3 ViT-S/16, ViT-B/16, ViT-H+/16.
    ``dinov2-l``: DINOv2 ViT-L/14.
    ``meddinov3``: MedDINOv3 ViT-B/16.
    ``medsam2``: MedSAM2.
    ``sam3``: SAM 3's image encoder.
    ``vjepa21``: V-JEPA 2.1 ViT-L/16.

Curia-B and DINOv3-L are part of ``voxcor``. SAM 3 brings its own triplanar sampling
(``triplanar_class``), which the fit and the descriptors use in place of
``voxcor.Triplanar``.
"""
from __future__ import annotations

from functools import partial

import voxcor

from .dinov2 import DINOv2L
from .dinov3 import CHECKPOINTS as _DINOV3
from .meddinov3 import MedDINOv3
from .medsam2 import MedSAM2
from .sam3 import SAM3
from .vjepa21 import VJEPA21

# ── Registration ────────────────────────────────────────────

for _name, (_hub, _weights) in _DINOV3.items():
    voxcor.register_encoder(_name, partial(voxcor.DINOv3L, hub_name=_hub))
voxcor.register_encoder("dinov2-l", DINOv2L)
voxcor.register_encoder("meddinov3", MedDINOv3)
voxcor.register_encoder("medsam2", MedSAM2)
voxcor.register_encoder("sam3", SAM3)
voxcor.register_encoder("vjepa21", VJEPA21)

# ── Default arguments ───────────────────────────────────────

# Paths are relative to the repository root, as for Curia-B and DINOv3-L in
# ``src.model.ENCODERS``.
DEFAULTS = {
    name: {"repo_dir": "models/dinov3", "weights": weights}
    for name, (_, weights) in _DINOV3.items()
}
DEFAULTS["dinov2-l"] = {
    "repo_dir": "models/dinov2",
    "weights": "models/dinov2/dinov2_vitl14_pretrain.pth",
}
DEFAULTS["meddinov3"] = {
    "repo_dir": "models/dinov3",
    "weights": "models/meddinov3/model.pth",
}
DEFAULTS["medsam2"] = {
    "repo_dir": "models/medsam2",
    "weights": "models/medsam2/checkpoints/MedSAM2_latest.pt",
}
DEFAULTS["sam3"] = {
    "repo_dir": "models/sam3",
    "weights": "models/sam3/checkpoints/sam3.pt",
}
DEFAULTS["vjepa21"] = {
    "repo_dir": "models/vjepa2",
    "weights": "models/vjepa2/checkpoints/vjepa2_1_vitl_dist_vitG_384.pt",
}

__all__ = ["DINOv2L", "MedDINOv3", "MedSAM2", "SAM3", "VJEPA21", "DEFAULTS"]
