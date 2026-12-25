"""
src/landmarking/evaluation.py

Landmark localization of one cohort: volumes, pairs and categories, transformed targets,
and summaries.

The query volume holds the given landmark, and the target volume is where the
corresponding landmark is sought.

Categories: SC (the same volume), DS (different subjects, same modality), DM (same
subject, different modalities) and G (different subjects and modalities, the primary
category). BraTS-Reg uses DM (same visit, different modalities), TS (same modality,
different visits) and TM (different modalities and visits), always within one patient.
On AFIDs-HCP, pairs stay within a subject-pair block.

Transformed targets: each target volume is moved by one affine transform per level, a
rotation about each array axis, a translation and an isotropic scale about the volume
center. The transform is drawn from a seed fixed by the level, the cohort and the
target volume, and the two AFIDs-HCP variants share it. The image is resampled once,
trilinearly, with zero outside. Its landmarks are mapped exactly, and a landmark mapped
outside the grid is dropped from every pair with that target.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from itertools import permutations
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import ndimage

from src import statistics
from src.data import get_dataset
from src.landmarking.landmark_matcher import (
    identity_landmarks,
    match_target,
    match_ties,
    query_descriptors,
)
from src.model import Descriptor

# The stripped AFIDs-HCP variant is seeded as AFIDs-HCP, so both share one transform
# per target volume and level.
SEED_COHORT: Dict[str, str] = {"afids_hcp_stripped": "afids_hcp"}

LEVELS: Dict[str, Dict] = {
    "moderate": {"rotation_deg": 10.0, "translation_mm": 10.0, "scale": (0.9, 1.1)},
    "strong": {"rotation_deg": 20.0, "translation_mm": 20.0, "scale": (0.8, 1.25)},
}


# ── Volumes ──────────────────────────────────────────────────

@dataclass
class Volume:
    """One evaluation volume: its image on the evaluation grid and its reference landmarks.

    Attributes:
        name: volume name, ``<case id>_<modality>``.
        subject: subject, or the patient on BraTS-Reg.
        modality: modality name.
        image: (X, Y, Z) image.
        spacing: (3,) voxel spacing in mm.
        landmarks: landmark number to (3,) continuous voxel coordinates, voxel centers
            at integers. Landmarks that are missing or not visible are absent.
        visit: visit on BraTS-Reg, else None.
        block: subject-pair block on AFIDs-HCP, else None.
        features: the descriptor's features, once computed.
    """

    name: str
    subject: str
    modality: str
    image: np.ndarray
    spacing: Tuple[float, float, float]
    landmarks: Dict[int, np.ndarray]
    visit: Optional[str] = None
    block: Optional[str] = None
    features: Optional[np.ndarray] = field(default=None, repr=False)


def load_volumes(dataset: Dict) -> List[Volume]:
    """Load the evaluation volumes of a landmark cohort through the cohort loader.

    Args:
        dataset: ``{"name": ..., "split": "test", ...}``. Further keys override
            ``config/data/<name>.yaml``.

    Returns:
        One volume per case of the split and modality, with its landmarks on the
        evaluation grid.
    """
    spec = dict(dataset)
    name = spec.pop("name")
    split = spec.pop("split", "test")
    ds = get_dataset(name, **spec)

    volumes = []
    for case in ds.cases(split):
        for m in case["modalities"]:
            item = ds.load(case["case_id"], m)
            volumes.append(
                Volume(
                    f"{case['case_id']}_{m}",
                    str(case["subject"]),
                    m,
                    item["volume"],
                    tuple(float(x) for x in item["spacing"]),
                    item["landmarks"],
                    visit=_given(case.get("visit")),
                    block=_given(case.get("block")),
                )
            )
    return volumes


def _given(value: object) -> Optional[str]:
    """Return a block or visit label, or None where the split leaves it empty."""
    return None if value is None or pd.isna(value) or str(value) == "" else str(value)


# ── Pairs ────────────────────────────────────────────────────

def category(q: Volume, t: Volume) -> str:
    """Return the category of a directed (query, target) pair."""
    if q.visit is not None:
        if q.visit == t.visit:
            return "SC" if q.modality == t.modality else "DM"
        return "TS" if q.modality == t.modality else "TM"
    if q.name == t.name:
        return "SC"
    if q.subject == t.subject:
        return "DM"
    return "DS" if q.modality == t.modality else "G"


def pairs(
    volumes: Sequence[Volume],
    categories: Sequence[str],
) -> Iterator[Tuple[Volume, Volume, str]]:
    """Yield the directed pairs of the requested categories.

    Pairs stay within a subject-pair block (AFIDs-HCP) or a patient (BraTS-Reg).

    Args:
        volumes: the cohort's volumes.
        categories: categories to include.

    Yields:
        (query, target, category).
    """
    if "SC" in categories:
        for q in volumes:
            yield q, q, "SC"
    for q, t in permutations(volumes, 2):
        if q.block is not None and q.block != t.block:
            continue
        if q.visit is not None and q.subject != t.subject:
            continue
        c = category(q, t)
        if c in categories and c != "SC":
            yield q, t, c


# ── Transformed targets ──────────────────────────────────────

def draw_affine(level: str, seed_text: str) -> Dict:
    """Draw the transform of one target volume at one level.

    Rotation angles about each array axis and translations along each axis are uniform
    in their ranges. The isotropic scale is log-uniform.

    Args:
        level: "moderate" or "strong".
        seed_text: the only input of the seed.

    Returns:
        ``rotation_deg`` (3,), ``translation_mm`` (3,) and ``scale``.
    """
    s = LEVELS[level]
    seed = int.from_bytes(hashlib.sha256(seed_text.encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    rot = rng.uniform(-s["rotation_deg"], s["rotation_deg"], 3)
    trans = rng.uniform(-s["translation_mm"], s["translation_mm"], 3)
    lo, hi = s["scale"]
    return {
        "rotation_deg": rot,
        "translation_mm": trans,
        "scale": float(np.exp(rng.uniform(np.log(lo), np.log(hi)))),
    }


def _rotation(axis: int, deg: float) -> np.ndarray:
    """3x3 rotation about one array axis."""
    a = np.deg2rad(deg)
    i, j = [k for k in range(3) if k != axis]
    r = np.eye(3)
    r[i, i], r[i, j], r[j, i], r[j, j] = np.cos(a), -np.sin(a), np.sin(a), np.cos(a)
    return r


def affine_voxels(params: Dict, shape: Sequence[int], spacing: Sequence[float]) -> np.ndarray:
    """Map voxel coordinates of the original target to those of the transformed target.

    In millimeters, about the volume center c: x' = c + s R (x - c) + t, with
    R = R2 R1 R0 (rotation about axis 0 first).

    Args:
        params: the transform, from :func:`draw_affine`.
        shape: grid shape.
        spacing: (3,) voxel spacing in mm.

    Returns:
        4x4 matrix in voxel coordinates.
    """
    sp = np.asarray(spacing, np.float64)
    c = (np.asarray(shape[:3], np.float64) - 1) / 2 * sp
    rot = params["rotation_deg"]
    r = _rotation(2, rot[2]) @ _rotation(1, rot[1]) @ _rotation(0, rot[0])

    a = np.eye(4)
    a[:3, :3] = params["scale"] * r
    a[:3, 3] = c - params["scale"] * r @ c + np.asarray(params["translation_mm"], np.float64)
    s = np.diag(list(sp) + [1.0])
    return np.linalg.inv(s) @ a @ s


def transform_target(target: Volume, params: Dict) -> Tuple[Volume, List[int]]:
    """Transform a target volume and its landmarks.

    Args:
        target: the target volume.
        params: the transform, from :func:`draw_affine`.

    Returns:
        The transformed target and the landmarks dropped because they left the grid.
    """
    m = affine_voxels(params, target.image.shape, target.spacing)
    inv = np.linalg.inv(m)
    image = ndimage.affine_transform(
        target.image.astype(np.float32),
        inv[:3, :3],
        offset=inv[:3, 3],
        order=1,
        mode="constant",
        cval=0.0,
        prefilter=False,
    )

    hi = np.asarray(target.image.shape, np.float64) - 1
    moved = {}
    dropped = []
    for a, p in target.landmarks.items():
        x = m[:3, :3] @ p + m[:3, 3]
        if np.all(x >= 0) and np.all(x <= hi):
            moved[a] = x
        else:
            dropped.append(a)

    out = Volume(
        target.name,
        target.subject,
        target.modality,
        image,
        target.spacing,
        moved,
        target.visit,
        target.block,
    )
    return out, dropped


# ── One cohort ───────────────────────────────────────────────

def evaluate(
    volumes: Sequence[Volume],
    descriptor: Optional[Descriptor],
    categories: Sequence[str],
    level: str = "untransformed",
    cohort: str = "",
    keep_features: bool = True,
    ties: bool = False,
) -> pd.DataFrame:
    """Compute all errors of one cohort, descriptor and target level.

    At a transformed level, each target is transformed once with the seed text
    ``f"affine|{level}|{SEED_COHORT.get(cohort, cohort)}|{target.name}"``, and its
    features are computed on the transformed image. All queries into one target are
    searched in one pass over its features.

    Args:
        volumes: the cohort's volumes.
        descriptor: the descriptor, or None for the identity reference.
        categories: categories to evaluate.
        level: "untransformed", "moderate" or "strong".
        cohort: cohort name, used in the seed text.
        keep_features: False selects the path for wide features (the uncompressed
            2,304 or 3,072 channels). A first pass keeps only each query's
            descriptors at its landmarks. Each target's features are then computed,
            searched and released, so one volume's features exist at a time. A
            descriptor may also return a
            :class:`~src.landmarking.landmark_matcher.ChannelSource`, whose features
            are never held. The errors do not depend on the path.
        ties: add the statistics over tied voxels (blank input): ``n_tied`` and the
            errors of the centroid, the best and the worst tied voxel
            (``centroid_mm``, ``best_mm``, ``worst_mm``). ``error_mm`` stays the first
            tied voxel.

    Returns:
        One row per (category, query, target, landmark) with ``error_mm``.
    """
    plan = list(pairs(volumes, categories))
    by_name = {v.name: v for v in volumes}
    targets = list(dict.fromkeys(t.name for _, t, _ in plan))

    def target_of(t: Volume) -> Volume:
        """The target at this level."""
        if level == "untransformed":
            return t
        seed_text = f"affine|{level}|{SEED_COHORT.get(cohort, cohort)}|{t.name}"
        return transform_target(t, draw_affine(level, seed_text))[0]

    def search(
        tt: Volume,
        tfeat,
        qd: Dict[str, Dict[int, np.ndarray]],
        out: Dict[int, pd.DataFrame],
    ) -> None:
        """Search one target for all of its pairs and store their errors in ``out``."""
        ks = [k for k, (_, t, _) in enumerate(plan) if t.name == tt.name]
        if descriptor is None:
            for k in ks:
                out[k] = identity_landmarks(plan[k][0].landmarks, tt.landmarks, tt.spacing)
            return

        excl = {k: plan[k][2] == "SC" and level == "untransformed" for k in ks}
        if ties:
            for k in ks:
                q = plan[k][0]
                out[k] = match_ties(
                    qd[q.name], q.landmarks, tfeat, tt.landmarks, tt.spacing, excl[k]
                )
            return

        res = match_target(
            [(qd[plan[k][0].name], plan[k][0].landmarks, excl[k]) for k in ks],
            tfeat,
            tt.landmarks,
            tt.spacing,
        )
        out.update(zip(ks, res))

    out: Dict[int, pd.DataFrame] = {}
    if descriptor is None:
        for name in targets:
            search(target_of(by_name[name]), None, {}, out)
    elif keep_features:
        for v in volumes:
            if v.features is None:
                v.features = descriptor(v.image, v.modality)
        qd = {v.name: query_descriptors(v.features, v.landmarks) for v in volumes}
        for name in targets:
            tt = target_of(by_name[name])
            if level != "untransformed":
                tt.features = descriptor(tt.image, tt.modality)
            search(tt, tt.features, qd, out)
            if level != "untransformed":
                tt.features = None
    else:
        qd = {}
        # Pass 1: the queries' landmark descriptors only.
        for name in dict.fromkeys(q.name for q, _, _ in plan):
            v = by_name[name]
            qd[name] = query_descriptors(descriptor(v.image, v.modality), v.landmarks)
        # Pass 2: one target's features at a time.
        for name in targets:
            tt = target_of(by_name[name])
            tfeat = descriptor(tt.image, tt.modality)
            search(tt, tfeat, qd, out)
            del tfeat

    rows = []
    for k, (q, t, c) in enumerate(plan):
        rows.append(
            out[k].assign(
                category=c,
                query=q.name,
                target=t.name,
                pair=f"{c}:{q.name}>{t.name}",
                query_subject=q.subject,
                query_modality=q.modality,
                block=q.block,
            )
        )
    return pd.concat(rows, ignore_index=True)


# ── Summaries ────────────────────────────────────────────────

UNITS = {
    "query_subject": "query_subject",
    "subject_pair_block": "block",
    "patient": "query_subject",
}


def to_rows(
    errors: pd.DataFrame,
    unit: str,
    strata: Optional[Sequence[str]] = None,
    column: str = "error_mm",
) -> pd.DataFrame:
    """Turn errors into the rows the statistics read.

    Args:
        errors: output of :func:`evaluate`.
        unit: resampling unit: "query_subject" (AbdomenMRCT, AMOS22),
            "subject_pair_block" (AFIDs-HCP) or "patient" (BraTS-Reg).
        strata: query modalities resampled separately (AMOS22), or None.
        column: the error summarized, ``error_mm`` or a statistic over tied voxels
            (``centroid_mm``, ``best_mm``, ``worst_mm``).

    Returns:
        Columns ``unit``, ``stratum``, ``pair``, ``landmark`` and ``error_mm``.
    """
    return pd.DataFrame(
        {
            "unit": errors[UNITS[unit]].to_numpy(),
            "stratum": errors.query_modality.to_numpy() if strata else "all",
            "pair": errors.pair.to_numpy(),
            "landmark": errors.landmark.to_numpy(),
            "error_mm": errors[column].to_numpy(float),
        }
    )


def summarize(
    errors: pd.DataFrame,
    statistics_: Sequence[str],
    unit: str,
    strata: Optional[Sequence[str]],
    draws: statistics.Draws,
) -> pd.DataFrame:
    """Summarize errors per category and statistic with 95 % percentile bootstrap intervals.

    With tie statistics present, the centroid, best and worst tied voxel are summarized
    too, named in the column ``error``.

    Args:
        errors: output of :func:`evaluate`.
        statistics_: statistics to compute, "medmean" and/or "mean".
        unit: resampling unit, as in :func:`to_rows`.
        strata: query modalities resampled separately, or None.
        draws: the cohort's draws, from :func:`cohort_draws`.

    Returns:
        One row per category (and error) and statistic, with ``value``, ``lo``, ``hi``
        and ``n``.
    """
    columns = ["error_mm"] + [c for c in ("centroid_mm", "best_mm", "worst_mm") if c in errors]
    out = []
    for c, g in errors.groupby("category", sort=False):
        for col in columns:
            rows = to_rows(g, unit, strata, col)
            for s in statistics_:
                label = {"error": col} if len(columns) > 1 else {}
                out.append(
                    {"category": c, **label, "statistic": s, **statistics.estimate(rows, draws, s)}
                )
    return pd.DataFrame(out)


def cohort_draws(
    errors: pd.DataFrame,
    unit: str,
    strata: Optional[Sequence[str]],
    n_boot: int,
    seed: int,
) -> statistics.Draws:
    """Make the bootstrap draws of a cohort, shared by every method, category and level.

    Args:
        errors: output of :func:`evaluate` for one descriptor.
        unit: resampling unit, as in :func:`to_rows`.
        strata: query modalities resampled separately, or None.
        n_boot: number of draws.
        seed: seed of the draws.

    Returns:
        The draws.
    """
    rows = to_rows(errors, unit, strata)
    if strata:
        return statistics.make_draws(
            {s: rows.unit[rows.stratum == s] for s in strata}, n_boot, seed
        )
    return statistics.make_draws({"all": rows.unit}, n_boot, seed)
