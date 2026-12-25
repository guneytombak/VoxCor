"""
src/landmarking/landmark_matcher.py

Nearest-neighbor landmark matching.

The query descriptor is taken at the voxel nearest to the landmark. It is compared with
the descriptor of every voxel of the target volume by Euclidean distance, without
masking. The best match (rank 1) is the predicted position, and the error is its
distance in millimeters from the target's reference landmark. When several voxels share
the smallest distance, the match is the first of them in search order, the lowest flat
index of the (X, Y, Z) array.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np
import pandas as pd


# ── Matching on feature arrays ───────────────────────────────

def nearest_voxel(points: np.ndarray) -> np.ndarray:
    """Round continuous voxel coordinates to the nearest voxel, halves rounded up.

    Args:
        points: (n, 3) voxel coordinates, voxel centers at integers.

    Returns:
        (n, 3) int64 voxel indices.
    """
    return np.floor(np.asarray(points, np.float64) + 0.5).astype(np.int64)


def best_match(
    target: np.ndarray,
    queries: np.ndarray,
    exclude: Optional[np.ndarray] = None,
    budget: int = 1 << 26,
) -> np.ndarray:
    """Find the nearest target voxel (Euclidean, rank 1) for each query descriptor.

    Scores are squared distances in single precision. Among voxels at the smallest
    distance, the lowest flat index is returned, whatever the block size.

    Args:
        target: (C, X, Y, Z) target features, read one block of voxels at a time.
        queries: (n, C) query descriptors.
        exclude: (n,) flat index excluded for each query, or None. In untransformed
            SC this is the query voxel itself.
        budget: largest number of single-precision values held for one block of
            squared differences.

    Returns:
        (n,) flat indices of the matches.
    """
    c = target.shape[0]
    # A view, also of an array on disk.
    flat = target.reshape(c, -1)
    q = np.asarray(queries, np.float32)
    chunk = max(1, budget // max(1, len(q) * c))

    best_d = np.full(len(q), np.inf, np.float32)
    best_i = np.zeros(len(q), np.int64)
    for lo in range(0, flat.shape[1], chunk):
        # (m, C): only this block is held in memory.
        block = np.asarray(flat[:, lo:lo + chunk], np.float32).T
        # (n, m) squared distances.
        d = ((block[None, :, :] - q[:, None, :]) ** 2).sum(-1)
        if exclude is not None:
            rows = np.flatnonzero((exclude >= lo) & (exclude < lo + len(block)))
            d[rows, exclude[rows] - lo] = np.inf

        i = d.argmin(1)
        di = d[np.arange(len(q)), i]
        better = di < best_d
        best_d[better], best_i[better] = di[better], i[better] + lo
    return best_i


def tied_voxels(
    target: np.ndarray,
    queries: np.ndarray,
    exclude: Optional[np.ndarray] = None,
    budget: int = 1 << 26,
) -> list:
    """Find all target voxels at the smallest distance from each query descriptor.

    Used on blank input, where a match is a tie over many voxels. The first tied voxel
    is the match of :func:`best_match`.

    Args:
        target: (C, X, Y, Z) target features.
        queries: (n, C) query descriptors.
        exclude: (n,) flat index excluded for each query, or None.
        budget: largest number of single-precision values held for one block.

    Returns:
        Per query, the flat indices of its tied voxels in search order.
    """
    c = target.shape[0]
    flat = target.reshape(c, -1)
    q = np.asarray(queries, np.float32)
    chunk = max(1, budget // max(1, len(q) * c))

    best_d = np.full(len(q), np.inf, np.float32)
    tied = [[] for _ in range(len(q))]
    for lo in range(0, flat.shape[1], chunk):
        block = np.asarray(flat[:, lo:lo + chunk], np.float32).T
        d = ((block[None, :, :] - q[:, None, :]) ** 2).sum(-1)
        if exclude is not None:
            rows = np.flatnonzero((exclude >= lo) & (exclude < lo + len(block)))
            d[rows, exclude[rows] - lo] = np.inf

        m = d.min(1)
        for j in range(len(q)):
            if m[j] < best_d[j]:
                best_d[j], tied[j] = m[j], [np.flatnonzero(d[j] == m[j]) + lo]
            elif m[j] == best_d[j] and np.isfinite(m[j]):
                tied[j].append(np.flatnonzero(d[j] == m[j]) + lo)
    return [np.concatenate(t) for t in tied]


def match_ties(
    query: Dict[int, np.ndarray],
    query_landmarks: Dict[int, np.ndarray],
    target_features: np.ndarray,
    target_landmarks: Dict[int, np.ndarray],
    spacing: Sequence[float],
    exclude_self: bool = False,
) -> pd.DataFrame:
    """Compute the errors of one directed pair with statistics over the tied voxels.

    Args:
        query: the query's landmark descriptors, from :func:`query_descriptors`.
        query_landmarks: landmark number to (3,) voxel coordinates in the query.
        target_features: (C, X, Y, Z) target features.
        target_landmarks: landmark number to (3,) voxel coordinates in the target.
        spacing: (3,) voxel spacing in mm.
        exclude_self: exclude the query voxel (untransformed SC).

    Returns:
        One row per landmark: ``error_mm`` of the first tied voxel (the reported
        match), ``n_tied``, and the errors of the centroid of the tied voxels
        (``centroid_mm``) and of the best and worst tied voxel (``best_mm``,
        ``worst_mm``). The best and worst use the target's reference landmark.
    """
    common = sorted(set(query) & set(target_landmarks))
    cols = ["landmark", "error_mm", "n_tied", "centroid_mm", "best_mm", "worst_mm"]
    if not common:
        return pd.DataFrame({c: pd.Series(dtype=float) for c in cols})

    qf = np.stack([query[a] for a in common])
    shape = target_features.shape[1:]
    qv = nearest_voxel(np.stack([query_landmarks[a] for a in common]))
    exclude = np.ravel_multi_index(tuple(qv.T), shape) if exclude_self else None
    sp = np.asarray(spacing, np.float64)

    rows = []
    for a, idx in zip(common, tied_voxels(target_features, qf, exclude)):
        vox = np.stack(np.unravel_index(idx, shape), axis=1).astype(np.float64)
        e = np.linalg.norm((vox - target_landmarks[a]) * sp, axis=1)
        cen = np.linalg.norm((vox.mean(0) - target_landmarks[a]) * sp)
        rows.append((a, float(e[0]), len(idx), float(cen), float(e.min()), float(e.max())))
    return pd.DataFrame(rows, columns=cols)


# ── Features produced a block of channels at a time ──────────

class ChannelSource(Protocol):
    """Features too large to hold, produced a block of channels at a time.

    Used for the uncompressed encoder features, 2,304 or 3,072 channels at every voxel.

    Attributes:
        shape: (X, Y, Z) grid shape.
        channels: number of channels C.
    """

    shape: Tuple[int, int, int]
    channels: int

    def block(self, c0: int, c1: int) -> np.ndarray: ...


def is_streamed(features) -> bool:
    """Return True for a :class:`ChannelSource`, False for a feature array."""
    return hasattr(features, "block")


def streamed_queries(source: ChannelSource, voxels: np.ndarray, c_chunk: int = 96) -> np.ndarray:
    """Read the descriptors of a channel source at integer voxels.

    Args:
        source: the channel source.
        voxels: (n, 3) voxel indices.
        c_chunk: channels read at a time.

    Returns:
        (n, C) float32 descriptors.
    """
    out = np.empty((len(voxels), source.channels), np.float32)
    for c0 in range(0, source.channels, c_chunk):
        c1 = min(c0 + c_chunk, source.channels)
        b = np.asarray(source.block(c0, c1), np.float32)
        out[:, c0:c1] = b[:, voxels[:, 0], voxels[:, 1], voxels[:, 2]].T
    return out


def streamed_best_match(
    source: ChannelSource,
    queries: np.ndarray,
    exclude: Optional[np.ndarray] = None,
    c_chunk: int = 96,
    q_batch: int = 176,
    device: str = "cpu",
) -> np.ndarray:
    """Find the nearest voxel for each query in a channel source, never holding the field.

    Over the channel blocks, the dot products S of every voxel with a batch of queries
    and every voxel's squared norm N are summed in double precision. The squared
    distance is N - 2 S + |q|^2, and among voxels at the smallest distance the lowest
    flat index is returned. Only the rounding of the sums depends on ``c_chunk`` and
    ``q_batch``. Memory: (number of voxels) x (q_batch + 1) doubles and one channel
    block.

    Args:
        source: the target's channel source.
        queries: (n, C) query descriptors.
        exclude: (n,) flat index excluded for each query, or None.
        c_chunk: channels per block.
        q_batch: queries per pass over the blocks.
        device: torch device for the sums.

    Returns:
        (n,) flat indices of the matches.
    """
    import torch

    q_all = np.asarray(queries, np.float32)
    n_vox = int(np.prod(source.shape))
    out = np.zeros(len(q_all), np.int64)
    for b0 in range(0, len(q_all), q_batch):
        qb = torch.from_numpy(q_all[b0:b0 + q_batch]).to(device, torch.float64)
        s_acc = torch.zeros((n_vox, len(qb)), dtype=torch.float64, device=device)
        nrm = torch.zeros(n_vox, dtype=torch.float64, device=device)

        for c0 in range(0, source.channels, c_chunk):
            c1 = min(c0 + c_chunk, source.channels)
            blk = torch.as_tensor(np.asarray(source.block(c0, c1), np.float32)).to(
                device, torch.float64
            )
            blk = blk.reshape(c1 - c0, n_vox)
            s_acc += blk.T @ qb[:, c0:c1].T
            nrm += (blk * blk).sum(0)
            del blk

        # (n_vox, batch) squared distances.
        d = nrm[:, None] - 2.0 * s_acc + (qb * qb).sum(1)[None, :]
        if exclude is not None:
            for j in range(len(qb)):
                if 0 <= int(exclude[b0 + j]) < n_vox:
                    d[int(exclude[b0 + j]), j] = float("inf")

        # The first minimum is the lowest flat index.
        out[b0:b0 + len(qb)] = d.argmin(0).cpu().numpy()
        del s_acc, nrm, d
    return out


def _match(target_features, queries: np.ndarray, exclude: Optional[np.ndarray]) -> np.ndarray:
    """Search a feature array or a channel source."""
    if is_streamed(target_features):
        return streamed_best_match(target_features, queries, exclude)
    return best_match(target_features, queries, exclude)


# ── Errors of directed pairs ─────────────────────────────────

def query_descriptors(
    features: np.ndarray,
    landmarks: Dict[int, np.ndarray],
) -> Dict[int, np.ndarray]:
    """Read the descriptor at the voxel nearest to each landmark.

    Only these values of a query volume are needed, so its full features can be
    released afterwards.

    Args:
        features: (C, X, Y, Z) features or a :class:`ChannelSource`.
        landmarks: landmark number to (3,) voxel coordinates.

    Returns:
        Landmark number to its (C,) descriptor.
    """
    if not landmarks:
        return {}

    keys = sorted(landmarks)
    v = nearest_voxel(np.stack([landmarks[a] for a in keys]))
    if is_streamed(features):
        return dict(zip(keys, streamed_queries(features, v)))
    d = np.asarray(features[:, v[:, 0], v[:, 1], v[:, 2]], np.float32).T
    return dict(zip(keys, d))


def match_target(
    queries: Sequence[Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray], bool]],
    target_features,
    target_landmarks: Dict[int, np.ndarray],
    spacing: Sequence[float],
) -> List[pd.DataFrame]:
    """Compute the errors of several directed pairs into one target in one search.

    Args:
        queries: per pair, the query's landmark descriptors (from
            :func:`query_descriptors`), the query's landmarks, and whether the query
            voxel is excluded (untransformed SC).
        target_features: (C, X, Y, Z) features or a :class:`ChannelSource`.
        target_landmarks: landmark number to (3,) voxel coordinates in the target.
        spacing: (3,) voxel spacing in mm.

    Returns:
        One table per pair, one row per landmark valid in both volumes, with
        ``landmark`` and ``error_mm``.
    """
    shape = tuple(
        target_features.shape if is_streamed(target_features) else target_features.shape[1:]
    )
    plan = []
    qf = []
    ex = []
    for qdesc, qland, excl in queries:
        common = sorted(set(qdesc) & set(target_landmarks))
        plan.append(common)
        if common:
            qf.append(np.stack([qdesc[a] for a in common]))
            qv = nearest_voxel(np.stack([qland[a] for a in common]))
            ex.append(
                np.ravel_multi_index(tuple(qv.T), shape)
                if excl
                else np.full(len(common), -1, np.int64)
            )

    flat = np.zeros(0, np.int64)
    if qf:
        q = np.concatenate(qf)
        e = np.concatenate(ex)
        if (e < 0).all():
            flat = _match(target_features, q, None)
        else:
            # Rows without an exclusion get an index outside the grid.
            flat = _match(target_features, q, np.where(e >= 0, e, int(np.prod(shape)) + 1))

    out = []
    k = 0
    sp = np.asarray(spacing, np.float64)
    for common in plan:
        if not common:
            out.append(
                pd.DataFrame({"landmark": pd.Series(dtype=int), "error_mm": pd.Series(dtype=float)})
            )
            continue
        match = np.stack(np.unravel_index(flat[k:k + len(common)], shape), axis=1)
        k += len(common)
        truth = np.stack([target_landmarks[a] for a in common])
        out.append(
            pd.DataFrame(
                {"landmark": common, "error_mm": np.linalg.norm((match - truth) * sp, axis=1)}
            )
        )
    return out


def match_descriptors(
    query: Dict[int, np.ndarray],
    query_landmarks: Dict[int, np.ndarray],
    target_features,
    target_landmarks: Dict[int, np.ndarray],
    spacing: Sequence[float],
    exclude_self: bool = False,
) -> pd.DataFrame:
    """Compute the errors of one directed pair from the query's landmark descriptors.

    Args:
        query: the query's landmark descriptors, from :func:`query_descriptors`.
        query_landmarks: landmark number to (3,) voxel coordinates in the query.
        target_features: (C, X, Y, Z) features or a :class:`ChannelSource`.
        target_landmarks: landmark number to (3,) voxel coordinates in the target.
        spacing: (3,) voxel spacing in mm.
        exclude_self: exclude the query voxel (untransformed SC).

    Returns:
        One row per landmark valid in both volumes, with ``landmark`` and ``error_mm``.
    """
    return match_target(
        [(query, query_landmarks, exclude_self)], target_features, target_landmarks, spacing
    )[0]


def match_landmarks(
    query_features: np.ndarray,
    query_landmarks: Dict[int, np.ndarray],
    target_features: np.ndarray,
    target_landmarks: Dict[int, np.ndarray],
    spacing: Sequence[float],
    exclude_self: bool = False,
) -> pd.DataFrame:
    """Compute the errors of one directed pair from the two volumes' features.

    A landmark that is missing or not visible in either volume gives no row.

    Args:
        query_features: (C, X, Y, Z) query features.
        query_landmarks: landmark number to (3,) voxel coordinates in the query.
        target_features: (C, X, Y, Z) target features.
        target_landmarks: landmark number to (3,) voxel coordinates in the target.
        spacing: (3,) voxel spacing in mm.
        exclude_self: exclude the query voxel, for untransformed SC where query and
            target are the same volume.

    Returns:
        One row per landmark valid in both volumes, with ``landmark`` and ``error_mm``.
    """
    common = {a: query_landmarks[a] for a in query_landmarks if a in target_landmarks}
    return match_descriptors(
        query_descriptors(query_features, common),
        query_landmarks,
        target_features,
        target_landmarks,
        spacing,
        exclude_self,
    )


def identity_landmarks(
    query_landmarks: Dict[int, np.ndarray],
    target_landmarks: Dict[int, np.ndarray],
    spacing: Sequence[float],
) -> pd.DataFrame:
    """Compute the errors of the identity reference for one directed pair.

    The predicted target position is the query landmark's own array coordinate,
    without any image features.

    Args:
        query_landmarks: landmark number to (3,) voxel coordinates in the query.
        target_landmarks: landmark number to (3,) voxel coordinates in the target.
        spacing: (3,) voxel spacing in mm.

    Returns:
        One row per landmark valid in both volumes, with ``landmark`` and ``error_mm``.
    """
    common = sorted(set(query_landmarks) & set(target_landmarks))
    q = np.stack([query_landmarks[a] for a in common]) if common else np.zeros((0, 3))
    t = np.stack([target_landmarks[a] for a in common]) if common else np.zeros((0, 3))
    err = np.linalg.norm((q - t) * np.asarray(spacing, np.float64), axis=1)
    return pd.DataFrame({"landmark": common, "error_mm": err})
