"""VoxCor: cross-modal voxel descriptors from frozen 2D encoders and a regularized CCA
projection."""
from .core import VoxCor
from .encoders import CuriaB, DINOv3L, Encoder2D, load_encoder, register_encoder
from .intensity import normalize
from .mask import foreground_mask
from .match import match
from .rcca import RCCA, Descriptor, Pair, Projection, fit, pair_cells
from .triplanar import Cells, Triplanar

__all__ = [
    "VoxCor",
    "Encoder2D",
    "CuriaB",
    "DINOv3L",
    "load_encoder",
    "register_encoder",
    "normalize",
    "foreground_mask",
    "Triplanar",
    "Cells",
    "Pair",
    "pair_cells",
    "RCCA",
    "fit",
    "Projection",
    "Descriptor",
    "match",
]
__version__ = "1.0.0"
