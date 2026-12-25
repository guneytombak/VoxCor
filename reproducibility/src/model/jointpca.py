"""Joint-modality PCA of a pretrained network's features.

Used for UAE-24, SegVol-24 and VISTA3D-24. Following DINO-Reg, the features
of both modalities are compressed jointly by a principal component analysis.
Here the basis is fitted once: on every feature location of the network's
output (tokens for SegVol and UAE, voxels for VISTA3D), over both modalities
of the designated fitting subjects, around one mean. The fit uses no mask, no
correspondences and no labels. The stored basis is then applied to each new
volume on its own.

The covariance is accumulated exactly in float64 (sum and sum of outer
products), so the fit never holds all features in memory. The components are
the leading eigenvectors of the covariance. Each has its largest-magnitude
entry made positive, which gives a deterministic sign.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch


class JointPCA:
    """Streaming PCA fit, storage and projection of (N, C) feature rows.

    Args:
        channels: C, the number of input feature channels.
        components: k, the number of principal components kept.
        dtype: precision of the stored mean and basis.
    """

    def __init__(self, channels: int, components: int = 24, dtype: type = np.float32):
        self.channels = int(channels)
        self.components = int(components)
        # Precision of the stored mean and basis.
        self.dtype = dtype
        self._s1 = np.zeros(self.channels, dtype=np.float64)
        self._s2 = np.zeros((self.channels, self.channels), dtype=np.float64)
        self.n = 0
        # (C,)
        self.mean: Optional[np.ndarray] = None
        # (k, C), rows = components.
        self.basis: Optional[np.ndarray] = None

    # ── Fit ────────────────────────────────────────────────────

    def add(self, rows: np.ndarray, chunk: int = 1 << 21) -> None:
        """Add the feature rows of one volume, in a fixed order.

        Args:
            rows: (N, C) features (any shape that reshapes to it).
            chunk: number of rows accumulated at a time.
        """
        rows = np.asarray(rows).reshape(-1, self.channels)
        for a in range(0, rows.shape[0], chunk):
            x = rows[a:a + chunk].astype(np.float64)
            self._s1 += x.sum(0)
            self._s2 += x.T @ x
        self.n += rows.shape[0]

    def finish(self) -> "JointPCA":
        """Compute the mean, the unbiased covariance and the top components.

        Returns:
            This object, fitted: ``mean`` (C,), ``basis`` (k, C) and
            ``explained_variance_ratio`` (k,).
        """
        if self.n < 2:
            raise RuntimeError("the PCA needs at least two feature rows")

        mean = self._s1 / self.n
        cov = (self._s2 - self.n * np.outer(mean, mean)) / (self.n - 1)
        cov = (cov + cov.T) / 2

        w, v = np.linalg.eigh(cov)
        order = np.argsort(w)[::-1]
        basis = v[:, order[:self.components]].T.copy()
        for j in range(basis.shape[0]):
            if basis[j, np.argmax(np.abs(basis[j]))] < 0:
                basis[j] = -basis[j]

        self.mean, self.basis = mean.astype(self.dtype), basis.astype(self.dtype)
        self.explained_variance_ratio = (w[order[:self.components]] / w.sum()).astype(
            np.float64
        )
        return self

    # ── Apply ──────────────────────────────────────────────────

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        """Project features at every location, in float32.

        Computes (x - mean) @ basis.T at every location.

        Args:
            x: (B, C, ...) features.

        Returns:
            (B, k, ...) float32 projected features.
        """
        if self.basis is None:
            raise RuntimeError("the PCA is not fitted (call finish() or load())")

        mean = torch.as_tensor(self.mean, device=x.device, dtype=torch.float32)
        basis = torch.as_tensor(self.basis, device=x.device, dtype=torch.float32)

        b, c = x.shape[:2]
        flat = x.movedim(1, -1).reshape(-1, c).float()
        out = (flat - mean) @ basis.T
        return out.reshape(b, *x.shape[2:], basis.shape[0]).movedim(-1, 1).contiguous()

    # ── Storage ────────────────────────────────────────────────

    def save(self, path: str) -> None:
        """Save the fitted PCA as an .npz archive.

        Args:
            path: written exactly as given, whatever its extension.
        """
        if self.basis is None:
            raise RuntimeError("nothing to save: the PCA is not fitted")

        # Exactly this path, whatever its extension.
        with open(path, "wb") as f:
            np.savez(
                f,
                mean=self.mean,
                components=self.basis,
                explained_variance_ratio=self.explained_variance_ratio,
                n=np.int64(self.n),
            )

    @classmethod
    def load(cls, path: str) -> "JointPCA":
        """Load a PCA saved by :meth:`save`.

        The stored dtype of the basis becomes ``dtype``. Archives without
        ``explained_variance_ratio`` or ``n`` load with None and 0.

        Args:
            path: the .npz archive.

        Returns:
            The fitted PCA.
        """
        z = np.load(path)
        pca = cls(
            channels=z["components"].shape[1],
            components=z["components"].shape[0],
        )
        pca.mean, pca.basis = z["mean"], z["components"]
        pca.dtype = pca.basis.dtype.type
        pca.explained_variance_ratio = (
            z["explained_variance_ratio"] if "explained_variance_ratio" in z else None
        )
        pca.n = int(z["n"]) if "n" in z else 0
        return pca
