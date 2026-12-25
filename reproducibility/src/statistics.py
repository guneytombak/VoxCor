"""
src/statistics.py

Summary statistics, percentile bootstrap and t intervals, and paired differences,
shared by every task.

Landmark results are rows of ``(unit, pair, landmark, error_mm)``. A unit is what the
bootstrap resamples. It is a query subject on AbdomenMRCT and AMOS22, a subject-pair
block on AFIDs-HCP and a patient on BraTS-Reg. Units can be grouped into strata that
are resampled separately, such as the two directions of AMOS22. A drawn unit
contributes all of its valid rows, and a unit drawn twice contributes them twice.

Two statistics are used:

  - ``medmean``: for each landmark the median error over the pairs in which it is
    valid, then the mean over the landmarks.
  - ``mean``: the mean over all valid pair-landmark errors.

Every interval is a 95 % percentile interval. The draws are made once per cohort and
shared by every method, category and estimate of that cohort, so a paired difference
uses the same draws for both methods.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

N_BOOT = 10_000
SEED = 20260917
LEVEL = 95.0


# ── Bootstrap draws ──────────────────────────────────────────

@dataclass(frozen=True)
class Draws:
    """Bootstrap draws of one cohort.

    Attributes:
        units: per stratum, its units in sorted order.
        index: per stratum, a (n_boot, n_units) matrix of drawn unit positions.
    """

    units: Dict[str, List]
    index: Dict[str, np.ndarray]


def make_draws(units: Dict[str, Sequence], n_boot: int = N_BOOT, seed: int = SEED) -> Draws:
    """Draw bootstrap samples of the units, stratum by stratum in the order given.

    Args:
        units: per stratum, its units. Use one stratum (for example "all") when there
            are no strata.
        n_boot: number of bootstrap draws.
        seed: seed of the one generator used for every stratum in turn.

    Returns:
        The draws, with the units sorted within each stratum.
    """
    rng = np.random.default_rng(seed)
    sorted_units = {s: sorted(set(u)) for s, u in units.items()}
    index = {s: rng.integers(0, len(u), size=(n_boot, len(u))) for s, u in sorted_units.items()}
    return Draws(sorted_units, index)


# ── Statistics on arrays of errors ───────────────────────────

def _cube(rows: pd.DataFrame, units: List, landmarks: List) -> np.ndarray:
    """Arrange errors as (unit, observation within the unit, landmark), NaN where there is none."""
    by_unit = {u: g for u, g in rows.groupby("unit", sort=False)}
    size = max((g.pair.nunique() for g in by_unit.values()), default=1)
    lm = {a: j for j, a in enumerate(landmarks)}

    out = np.full((len(units), size, len(landmarks)), np.nan)
    for i, u in enumerate(units):
        g = by_unit.get(u)
        if g is None:
            continue
        pairs = {p: k for k, p in enumerate(sorted(g.pair.unique()))}
        out[i, g.pair.map(pairs).to_numpy(), g.landmark.map(lm).to_numpy()] = (
            g.error_mm.to_numpy(float)
        )
    return out


def _medmean(x: np.ndarray) -> np.ndarray:
    """medmean over the last two axes, (..., observations, landmarks)."""
    with warnings.catch_warnings():
        # A landmark without any observation is left out.
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(np.nanmedian(x, axis=-2), axis=-1)


def _mean(x: np.ndarray) -> np.ndarray:
    """Mean over the last two axes, (..., observations, landmarks)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(x.reshape(x.shape[:-2] + (-1,)), axis=-1)


STATISTICS = {"medmean": _medmean, "mean": _mean}


def _replicates(
    rows: pd.DataFrame,
    draws: Draws,
    statistic: str,
    strata: Sequence[str],
    chunk: int = 500,
) -> Tuple[float, np.ndarray]:
    """Compute the estimate on all rows and its bootstrap replicates.

    Args:
        rows: valid rows with a ``stratum`` column.
        draws: the cohort's draws.
        statistic: "medmean" or "mean".
        strata: the strata to pool.
        chunk: number of draws evaluated at a time.

    Returns:
        The estimate and the (n_boot,) replicates.
    """
    f = STATISTICS[statistic]
    landmarks = sorted(rows.landmark.unique())
    cubes = [_cube(rows[rows.stratum == s], draws.units[s], landmarks) for s in strata]
    full = np.concatenate([c.reshape(-1, len(landmarks)) for c in cubes], axis=0)

    n_boot = next(iter(draws.index.values())).shape[0]
    reps = []
    for i in range(0, n_boot, chunk):
        drawn = [c[draws.index[s][i:i + chunk]] for c, s in zip(cubes, strata)]
        pooled = np.concatenate([d.reshape(d.shape[0], -1, len(landmarks)) for d in drawn], axis=1)
        reps.append(f(pooled))
    return float(f(full)), np.concatenate(reps)


def _interval(reps: np.ndarray) -> Tuple[float, float]:
    """Percentile interval at ``LEVEL`` of bootstrap replicates."""
    tail = (100.0 - LEVEL) / 2
    lo, hi = np.percentile(reps, [tail, 100.0 - tail])
    return float(lo), float(hi)


def _with_stratum(rows: pd.DataFrame) -> pd.DataFrame:
    """Add the stratum "all" to rows that have none."""
    return rows if "stratum" in rows else rows.assign(stratum="all")


# ── Estimates and differences ────────────────────────────────

def estimate(
    rows: pd.DataFrame,
    draws: Draws,
    statistic: str = "medmean",
    strata: Sequence[str] | None = None,
) -> Dict[str, float]:
    """Compute a marginal estimate with its interval.

    Args:
        rows: valid rows with columns ``unit``, ``pair``, ``landmark``, ``error_mm``
            and, with strata, ``stratum``.
        draws: the cohort's draws.
        statistic: "medmean" or "mean".
        strata: the strata to pool, for example one direction on AMOS22.
            Default: all strata present.

    Returns:
        ``value``, ``lo``, ``hi`` and the number of rows ``n``.
    """
    rows = _with_stratum(rows)
    strata = (
        list(strata)
        if strata is not None
        else [s for s in draws.units if s in set(rows.stratum)]
    )
    value, reps = _replicates(rows, draws, statistic, strata)
    lo, hi = _interval(reps)
    return {"value": value, "lo": lo, "hi": hi, "n": int(len(rows))}


def paired(
    rows_a: pd.DataFrame,
    rows_b: pd.DataFrame,
    draws: Draws,
    statistic: str = "medmean",
    strata: Sequence[str] | None = None,
) -> Dict[str, float]:
    """Compute the paired difference a minus b.

    Each method's statistic is computed on the rows valid for both methods, with the
    same draws.

    Args:
        rows_a: rows of method a, as in :func:`estimate`.
        rows_b: rows of method b.
        draws: the cohort's draws.
        statistic: "medmean" or "mean".
        strata: the strata to pool. Default: all strata present.

    Returns:
        ``value``, ``lo``, ``hi`` and the number of common rows ``n``.
    """
    rows_a, rows_b = _with_stratum(rows_a), _with_stratum(rows_b)
    key = ["stratum", "unit", "pair", "landmark"]
    common = rows_a[key].merge(rows_b[key], on=key)
    a = rows_a.merge(common, on=key)
    b = rows_b.merge(common, on=key)

    strata = (
        list(strata)
        if strata is not None
        else [s for s in draws.units if s in set(common.stratum)]
    )
    va, ra = _replicates(a, draws, statistic, strata)
    vb, rb = _replicates(b, draws, statistic, strata)
    lo, hi = _interval(ra - rb)
    return {"value": va - vb, "lo": lo, "hi": hi, "n": int(len(common))}


def change(
    level_a: pd.DataFrame,
    none_a: pd.DataFrame,
    draws: Draws,
    statistic: str = "medmean",
    level_b: pd.DataFrame | None = None,
    none_b: pd.DataFrame | None = None,
    strata: Sequence[str] | None = None,
) -> Dict[str, float]:
    """Compute the change from the untransformed target to a transformed level L.

    One method gives A_L - A_none, two methods give (A_L - A_none) - (B_L - B_none).
    Every term uses the same rows, those valid at level L for every series, and the
    same draws.

    Args:
        level_a: rows of method a at level L.
        none_a: rows of method a on the untransformed target.
        draws: the cohort's draws.
        statistic: "medmean" or "mean".
        level_b: rows of method b at level L, or None.
        none_b: rows of method b on the untransformed target, or None.
        strata: the strata to pool. Default: all strata present.

    Returns:
        ``value``, ``lo``, ``hi`` and the number of common rows ``n``.
    """
    series = [_with_stratum(r) for r in (level_a, none_a, level_b, none_b) if r is not None]
    key = ["stratum", "unit", "pair", "landmark"]
    common = series[0][key]
    for r in series[1:]:
        common = common.merge(r[key], on=key)

    strata = (
        list(strata)
        if strata is not None
        else [s for s in draws.units if s in set(common.stratum)]
    )
    terms = [_replicates(r.merge(common, on=key), draws, statistic, strata) for r in series]
    value = terms[0][0] - terms[1][0] - (terms[2][0] - terms[3][0] if len(terms) == 4 else 0.0)
    reps = terms[0][1] - terms[1][1] - (terms[2][1] - terms[3][1] if len(terms) == 4 else 0.0)
    lo, hi = _interval(reps)
    return {"value": value, "lo": lo, "hi": hi, "n": int(len(common))}


# ── Per-unit scores (segmentation, registration) ─────────────

def t_interval(scores: Sequence[float]) -> Dict[str, float]:
    """Compute the mean of per-unit scores with a 95 % Student t interval.

    A paired difference between two methods is this function applied to the per-unit
    differences.

    Args:
        scores: one score per unit. Non-finite scores are left out.

    Returns:
        ``value``, ``lo``, ``hi`` and the number of units ``n``.
    """
    from scipy.stats import t

    x = np.asarray([s for s in scores if np.isfinite(s)], np.float64)
    m = float(x.mean())
    half = float(t.ppf(0.5 + LEVEL / 200, x.size - 1)) * float(x.std(ddof=1)) / np.sqrt(x.size)
    return {"value": m, "lo": m - half, "hi": m + half, "n": int(x.size)}


def stratified_mean(scores: Dict[str, pd.Series], draws: Draws) -> Dict[str, float]:
    """Compute the equal-weight mean of the strata's mean scores with a percentile bootstrap.

    Units are resampled within each stratum. A paired difference is this function
    applied to the per-unit differences.

    Args:
        scores: per stratum, a Series of scores indexed by unit.
        draws: from :func:`make_draws` over the same strata and units.

    Returns:
        ``value``, ``lo``, ``hi`` and the number of units ``n``.
    """
    means = []
    reps = []
    for s, x in scores.items():
        v = x.loc[draws.units[s]].to_numpy(np.float64)
        means.append(v.mean())
        reps.append(v[draws.index[s]].mean(axis=1))

    lo, hi = _interval(np.mean(reps, axis=0))
    return {
        "value": float(np.mean(means)),
        "lo": lo,
        "hi": hi,
        "n": int(sum(len(x) for x in scores.values())),
    }
