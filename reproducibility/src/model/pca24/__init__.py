"""PCA-24: the correspondence-agnostic comparison of the VoxCor fit.

It uses the same encoder, triplanar features, fitting volumes and output
dimensionality as the rCCA projection. The difference: the foreground features
of each fitting volume are used on their own, without spatial
correspondences. The cells selected by each volume's own MIND-SSC foreground
mask, from both modalities, are pooled around one common mean. One projection
matrix is shared by both modalities: the leading 24 principal components of
the 3C-channel triplanar features. This extends DINO-Reg's PCA compression to
triplanar features and a basis fitted once.

The fitted map is applied to a new volume exactly as the rCCA map is: plane
by plane on the per-voxel triplanar features (``voxcor.Projection``).
"""
from __future__ import annotations

from typing import Iterable, Tuple

import numpy as np
import torch

from voxcor import Projection, Triplanar, foreground_mask, normalize

from .._common import check_modality
from ..jointpca import JointPCA


class PCA24:
    """PCA-24 descriptor: ``desc(volume, modality) -> (24, X, Y, Z)``.

    Without a fitted PCA, only :meth:`fit` can be used.

    Args:
        triplanar: the VoxCor triplanar feature extractor.
        preset: VoxCor's intensity normalization, "abdomen" or "brain".
        pca: a fitted :class:`JointPCA`, its file, or None.
    """

    channels = 24

    def __init__(
        self,
        triplanar: Triplanar,
        preset: str,
        pca: JointPCA | str | None = None,
    ):
        self.triplanar, self.preset = triplanar, preset
        self.pca = JointPCA.load(pca) if isinstance(pca, str) else pca

    def fit(
        self,
        volumes: Iterable[Tuple[np.ndarray, str]],
        components: int = 24,
    ) -> JointPCA:
        """Fit on the foreground cells of each fitting volume.

        The cells are selected as the rCCA fit selects them.

        Args:
            volumes: (volume, modality) pairs of both modalities, raw, in a
                fixed order.
            components: number of principal components.

        Returns:
            The fitted PCA (also stored as ``self.pca``).
        """
        pca = None
        for volume, modality in volumes:
            x = normalize(volume, check_modality(modality), self.preset)
            cells = self.triplanar.cells(x, foreground_mask(x))
            # (n, 3C)
            rows = cells.features[cells.selected]
            if pca is None:
                pca = JointPCA(rows.shape[1], components, dtype=np.float64)
            pca.add(rows.float().cpu().numpy())

        self.pca = pca.finish()
        return self.pca

    def projection(self) -> Projection:
        """The fitted PCA as a VoxCor projection.

        Both sides use the same W = basis^T and the same mean.

        Returns:
            A :class:`voxcor.Projection` with float64 W (3C, k) and mean (3C,).
        """
        if self.pca is None:
            raise RuntimeError("PCA-24 is not fitted (call fit() or pass a fitted PCA)")

        W = torch.as_tensor(self.pca.basis.T, dtype=torch.float64)
        mu = torch.as_tensor(self.pca.mean, dtype=torch.float64)
        return Projection({"fixed": W, "moving": W}, {"fixed": mu, "moving": mu})

    def __call__(self, volume: np.ndarray, modality: str) -> np.ndarray:
        """Describe one volume.

        Args:
            volume: (X, Y, Z) raw volume.
            modality: modality name, e.g. "MR" or "CT".

        Returns:
            (24, X, Y, Z) feature map.
        """
        x = normalize(volume, check_modality(modality), self.preset)
        return self.projection().transform(x, "fixed", self.triplanar)
