"""Summaries of the registration results (Section 3.8, Appendix C.3).

Per-pair results are rows with the columns ``pair``, ``unit``, ``block`` and a metric. The
bootstrap unit is the test pair on AbdomenMRCT and the subject-pair block on HCP and Cam-CAN. The
block of a paired difference is the fold on AbdomenMRCT, whose two test pairs share the selected
setting, and the subject-pair block on the brain.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from src import statistics


def marginal(rows: pd.DataFrame, metric: str = "dice") -> Dict[str, float]:
    """The mean over units of the per-unit mean, with a 95 % percentile bootstrap interval.

    Units are resampled 10,000 times, drawn in the order of their labels sorted as strings.

    Args:
        rows: per-pair results with the columns ``unit`` and ``metric``.
        metric: the column to summarize.

    Returns:
        ``value``, ``lo``, ``hi`` and ``n``.
    """
    per_unit = rows.groupby(rows["unit"].astype(str))[metric].mean()
    draws = statistics.make_draws({"all": list(per_unit.index)})
    return statistics.stratified_mean({"all": per_unit}, draws)


def paired(a: pd.DataFrame, b: pd.DataFrame, metric: str = "dice") -> Dict[str, float]:
    """The mean over blocks of the per-block mean difference a minus b, with a Student t interval.

    A pair whose value is not finite on either side is left out.

    Args:
        a: per-pair results of method a, with the columns ``pair``, ``block`` and ``metric``.
        b: per-pair results of method b, with the columns ``pair`` and ``metric``.
        metric: the column to compare.

    Returns:
        The estimate and its 95 % interval.
    """
    m = a[["pair", "block", metric]].merge(b[["pair", metric]], on="pair", suffixes=("_a", "_b"))

    # For example, an infinite HD95 is left out.
    m = m[np.isfinite(m[f"{metric}_a"]) & np.isfinite(m[f"{metric}_b"])]
    diff = (m[f"{metric}_a"] - m[f"{metric}_b"]).groupby(m["block"].astype(str)).mean()
    return statistics.t_interval(diff.sort_index().to_list())


def paired_table(
    a: pd.DataFrame,
    b: pd.DataFrame,
    by: List[str],
    groups: List[List[str]],
    metrics: List[str],
) -> pd.DataFrame:
    """Paired differences a minus b for each listed group and metric.

    Args:
        a: per-pair results of method a.
        b: per-pair results of method b.
        by: columns that define a group.
        groups: the values of ``by`` for each group to compare.
        metrics: the metrics to compare.

    Returns:
        One row per group and metric, with the estimate and its interval.
    """
    rows = []
    for group in groups:
        key = pd.DataFrame([list(group)], columns=by)
        ga, gb = a.merge(key, on=by), b.merge(key, on=by)
        for metric in metrics:
            rows.append({**dict(zip(by, group)), "metric": metric, **paired(ga, gb, metric)})
    return pd.DataFrame(rows)
