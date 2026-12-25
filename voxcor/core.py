"""The VoxCor model: triplanar features of a frozen 2D encoder and a fitted rCCA projection.

    # The paper uses scale 6 for the abdomen and 4 for the brain.
    model = VoxCor(encoder, scale=6.0)
    # Paired, normalized volumes (Pair); d = 24, gamma = 0.1.
    model.fit(pairs)
    # (24, X, Y, Z) float32.
    z = model.transform(volume, side="fixed")
    model.save_pt("voxcor.pt")
    model = VoxCor.load_pt("voxcor.pt", encoder)

The encoder weights are never stored in the file. ``load_pt`` takes the encoder again.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .encoders import Encoder2D
from .rcca import Descriptor, Pair, Projection, fit as _fit
from .triplanar import Triplanar

__all__ = ["VoxCor"]


class VoxCor:
    """Fit and apply VoxCor with a frozen 2D encoder.

    Args:
        encoder: an ``Encoder2D``, e.g. ``load_encoder("curia-b", ...)``. Curia-B needs the arrays'
            axis codes (see ``CuriaB``).
        scale: super-sampling factor of the slices before encoding.
        dim: number of output channels.
        shrink: rCCA shrinkage gamma.
        mask: "foreground" to fit only on cells inside the foreground of both volumes, or None.
        device: torch device.
    """

    def __init__(
        self,
        encoder: Encoder2D,
        scale: float,
        *,
        dim: int = 24,
        shrink: float = 0.1,
        mask: Optional[str] = "foreground",
        device: Optional[torch.device] = None,
    ):
        self.triplanar = Triplanar(encoder, scale, device=device)
        self.dim, self.shrink, self.mask = int(dim), float(shrink), mask
        self.projection: Optional[Projection] = None

    def is_fitted(self) -> bool:
        return self.projection is not None

    def fit(self, pairs: Sequence[Pair]) -> "VoxCor":
        """Fit the rCCA projection on paired volumes.

        The sign of each projected channel is arbitrary, as in any singular value decomposition.
        Two fits of the same data can differ in the signs of some channels. The signs are the
        same on both sides, so no distance or linear read-out changes.

        Args:
            pairs: the fixed and moving volume of each subject, normalized.

        Returns:
            The fitted model.
        """
        self.projection = _fit(
            pairs,
            self.triplanar,
            dim=self.dim,
            shrink=self.shrink,
            mask=self.mask,
        )
        return self

    def transform(self, volume: np.ndarray, side: str) -> np.ndarray:
        """Project one normalized volume.

        Args:
            volume: (X, Y, Z) normalized volume of the ``side`` modality.
            side: "fixed" or "moving".

        Returns:
            (d, X, Y, Z) float32.
        """
        if self.projection is None:
            raise RuntimeError("VoxCor is not fitted; call fit() or load_pt() first.")
        return self.projection.transform(volume, side, self.triplanar)

    def fit_transform(self, pairs: Sequence[Pair]) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Fit, then transform both volumes of every pair.

        Args:
            pairs: the fixed and moving volume of each subject, normalized.

        Returns:
            One (fixed, moving) pair of (d, X, Y, Z) float32 arrays per input pair.
        """
        self.fit(pairs)
        return [
            (self.transform(p.fixed, "fixed"), self.transform(p.moving, "moving"))
            for p in pairs
        ]

    def descriptor(self, sides: Dict[str, str], preset: str) -> Descriptor:
        """The per-volume descriptor, with the intensity normalization included.

        ``model.descriptor(sides={"MR": "fixed", "CT": "moving"}, preset="abdomen")`` gives a
        function ``desc(volume, modality) -> (24, X, Y, Z)`` that normalizes the raw volume
        itself. The experiments of the paper use this form.

        Args:
            sides: the side of each modality, e.g. {"MR": "fixed", "CT": "moving"}.
            preset: the intensity preset, "abdomen" or "brain" (see ``normalize``).

        Returns:
            A ``Descriptor``.
        """
        if self.projection is None:
            raise RuntimeError("VoxCor is not fitted.")
        return Descriptor(self.projection, self.triplanar, sides, preset)

    def save_pt(self, path: str) -> None:
        """Save the fitted projection and the settings, not the encoder, to a .pt file.

        Args:
            path: output file.
        """
        if self.projection is None:
            raise RuntimeError("Nothing to save: VoxCor is not fitted.")
        p = self.projection
        torch.save(
            {
                "kind": "VoxCor",
                "scale": self.triplanar.scale,
                "patch": self.triplanar.patch,
                "dim": self.dim,
                "shrink": self.shrink,
                "mask": self.mask,
                "W": {s: p.W[s].cpu() for s in p.W},
                "mu": {s: p.mu[s].cpu() for s in p.mu},
            },
            path,
        )

    @classmethod
    def load_pt(
        cls,
        path: str,
        encoder: Encoder2D,
        *,
        device: Optional[torch.device] = None,
    ) -> "VoxCor":
        """Load a VoxCor saved by ``save_pt``.

        Args:
            path: the .pt file.
            encoder: the encoder the file was fitted with.
            device: torch device.

        Returns:
            The fitted model.
        """
        blob = torch.load(path, map_location="cpu", weights_only=True)
        if blob.get("kind") != "VoxCor":
            raise ValueError(f"{path} is not a VoxCor file.")
        if int(blob["patch"]) != int(encoder.patch_size):
            raise ValueError(
                f"The file was fitted with patch size {blob['patch']}, the encoder has "
                f"{encoder.patch_size}."
            )

        model = cls(
            encoder,
            blob["scale"],
            dim=blob["dim"],
            shrink=blob["shrink"],
            mask=blob["mask"],
            device=device,
        )
        model.projection = Projection(W=blob["W"], mu=blob["mu"])
        return model
