"""Evaluation of the linear segmentation.

Class counts, foreground macro-Dice, scores per test subject and their intervals.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
import torch

from src.statistics import Draws, make_draws, stratified_mean, t_interval

# Reference label of a voxel that is left out of every score.
IGNORE = -1


# ── Classes and Dice of one volume ──────────────────────────────

def to_classes(labels: Optional[np.ndarray], values: Sequence[int]) -> np.ndarray:
    """Convert a label map to class indices.

    Args:
        labels: (X, Y, Z) label map.
        values: ``values[k]`` is the label value of class ``k``. Every other value becomes
            background.

    Returns:
        (X, Y, Z) int64 class indices.
    """
    if labels is None:
        raise ValueError("this case has no label map")

    out = np.zeros(labels.shape, np.int64)
    for k, value in enumerate(values):
        out[labels == value] = k
    return out


def class_counts(
    reference: torch.Tensor,
    predicted: torch.Tensor,
    n_classes: int,
) -> np.ndarray:
    """Count the voxels of every pair of reference and predicted class.

    Args:
        reference: (N,) reference classes. ``IGNORE`` voxels are not counted.
        predicted: (N,) predicted classes.
        n_classes: number of classes K, background included.

    Returns:
        (K, K) counts, with the reference classes in rows and the predicted ones in columns.
    """
    keep = reference != IGNORE
    index = reference[keep] * n_classes + predicted[keep]
    return (
        torch.bincount(index, minlength=n_classes ** 2)
        .reshape(n_classes, n_classes)
        .cpu()
        .numpy()
    )


def foreground_dice(counts: np.ndarray) -> float:
    """Compute the foreground macro-Dice of one volume.

    This is the mean Dice over the foreground classes present in the reference. The background
    (class 0) is predicted but not scored.

    Args:
        counts: (K, K) voxel counts from :func:`class_counts`.

    Returns:
        The macro-Dice, or NaN when the reference has no foreground class.
    """
    reference = counts.sum(1)[1:]
    predicted = counts.sum(0)[1:]
    present = reference > 0
    if not present.any():
        return math.nan
    return float((2 * np.diag(counts)[1:][present] / (reference + predicted)[present]).mean())


# ── Test cohorts with other classes ─────────────────────────────

@dataclass(frozen=True)
class ClassMapping:
    """Map the training classes to the classes of a test cohort.

    On BraTS 2023, the 33 SynthSeg classes are mapped to the L2SAL classes. A training class
    without a counterpart (the ventral diencephalon) gets an extra class that never occurs in
    the reference, so that predicting it is wrong wherever it falls.

    Args:
        target: ``target[i]`` is the test class of training class ``i``, or None when it has
            no counterpart.
        n_classes: number of test classes.
        excluded: test class that is left out of every score (the lesion).
    """

    target: Sequence[Optional[int]]
    n_classes: int
    excluded: int

    def _table(self) -> np.ndarray:
        """The test class of every training class, with ``n_classes`` for no counterpart."""
        return np.array([self.n_classes if t is None else t for t in self.target])

    def prediction(self, predicted: np.ndarray) -> np.ndarray:
        """Map predicted training classes to test classes, voxel by voxel."""
        return self._table()[predicted]

    def reference(self, labels: np.ndarray, synthseg: np.ndarray) -> np.ndarray:
        """Prepare the reference labels to score.

        Voxels of the excluded class are set to ``IGNORE``, and so are the voxels whose own
        SynthSeg class has no counterpart.

        Args:
            labels: (X, Y, Z) manual labels.
            synthseg: (X, Y, Z) SynthSeg classes of the same volume.

        Returns:
            (X, Y, Z) reference classes.
        """
        out = (self._table()[synthseg] == self.n_classes) | (labels == self.excluded)
        return np.where(out, IGNORE, labels)


# ── Subjects and intervals ──────────────────────────────────────

def subject_scores(volumes: pd.DataFrame) -> pd.DataFrame:
    """Average the scores of the test volumes per subject.

    A volume's scores are first averaged over the layers that test it. These are the three
    folds on HCP, Cam-CAN and BraTS 2023, and the one fold that holds the pair out on
    AbdomenMRCT. The result is then averaged over the cases of the same subject (AMOS22).

    Args:
        volumes: one row per layer and test volume, with the columns train_modality,
            test_modality, subject, case and dice.

    Returns:
        One row per training modality, test modality and subject.
    """
    key = ["train_modality", "test_modality"]
    if volumes.groupby([*key, "case"]).size().nunique() != 1:
        raise ValueError("the test volumes are not all scored by the same number of layers")

    per_case = volumes.groupby([*key, "subject", "case"], as_index=False).dice.mean()
    return per_case.groupby([*key, "subject"], as_index=False).dice.mean()


def direction(scores: pd.Series) -> Dict[str, float]:
    """Mean of one direction with its 95 % t interval over the test subjects."""
    return t_interval(scores)


def pooled(
    first: pd.Series,
    second: pd.Series,
    draws: Optional[Draws] = None,
) -> Dict[str, float]:
    """Compute the mean of two directions, D_same or D_cross, with its 95 % interval.

    Without ``draws``, every subject is tested in both modalities. The two directions are
    averaged per subject, and the interval is a t interval over subjects.

    With ``draws``, the MR and CT subjects differ (AMOS22). The two directional means are
    weighted equally, and the interval is a percentile bootstrap over subjects, stratified by
    modality.

    Args:
        first: scores of the first direction by subject. On AMOS22, the MR-tested one.
        second: scores of the second direction by subject. On AMOS22, the CT-tested one.
        draws: ``make_draws({"MR": mr_subjects, "CT": ct_subjects})``, shared by all methods.

    Returns:
        The mean and its interval.
    """
    if draws is not None:
        return stratified_mean(dict(zip(draws.units, (first, second))), draws)
    _same_subjects(first, second)
    return t_interval((first + second) / 2)


def summarize(
    subjects: pd.DataFrame,
    modalities: Sequence[str],
    pooling: Dict[str, str],
    minus: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Summarize every direction, D_same and D_cross of each test cohort.

    Args:
        subjects: scores with the columns test_cohort, train_modality, test_modality, subject
            and dice.
        modalities: the two modality names.
        pooling: "per_subject" or "by_modality" (AMOS22) for each test cohort, see
            :func:`pooled`.
        minus: scores of a second method. The summary is then of the paired difference per
            subject, the first method minus the second.

    Returns:
        One row per test cohort and direction, with the mean and its 95 % interval.
    """
    i, j = modalities
    rows = []
    for cohort, how in pooling.items():

        def scores(train: str, test: str) -> pd.Series:
            """Scores of one direction by subject, or their paired difference."""
            a, b = (
                None
                if t is None
                else t[
                    (t.test_cohort == cohort)
                    & (t.train_modality == train)
                    & (t.test_modality == test)
                ].set_index("subject").dice
                for t in (subjects, minus)
            )
            if b is None:
                return a
            _same_subjects(a, b)
            return a - b

        s = {(a, b): scores(a, b) for a in modalities for b in modalities}

        draws = (
            make_draws({i: s[i, i].index, j: s[j, j].index}) if how == "by_modality" else None
        )
        rows += [(cohort, f"{a} to {b}", direction(x)) for (a, b), x in s.items()]
        rows += [
            (cohort, "D_same", pooled(s[i, i], s[j, j], draws)),
            (cohort, "D_cross", pooled(s[j, i], s[i, j], draws)),
        ]
    return pd.DataFrame([{"test_cohort": c, "direction": d, **r} for c, d, r in rows])


def _same_subjects(a: pd.Series, b: pd.Series) -> None:
    """Refuse two sets of scores with different test subjects."""
    if set(a.index) != set(b.index):
        raise ValueError("the two sets of scores have different test subjects")
