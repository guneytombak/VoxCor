"""
Landmark localization and its evaluation.

:mod:`src.landmarking.landmark_matcher` finds the nearest target voxel for each query
landmark. :mod:`src.landmarking.evaluation` builds the pairs and transformed targets of
a cohort and summarizes the errors.
"""

from src.landmarking.evaluation import (
    Volume,
    category,
    cohort_draws,
    evaluate,
    load_volumes,
    pairs,
    summarize,
    to_rows,
)
from src.landmarking.landmark_matcher import (
    ChannelSource,
    best_match,
    identity_landmarks,
    match_descriptors,
    match_landmarks,
    match_target,
    match_ties,
    nearest_voxel,
    query_descriptors,
    streamed_best_match,
    tied_voxels,
)

__all__ = [
    "ChannelSource",
    "Volume",
    "best_match",
    "category",
    "cohort_draws",
    "evaluate",
    "identity_landmarks",
    "load_volumes",
    "match_descriptors",
    "match_landmarks",
    "match_target",
    "match_ties",
    "nearest_voxel",
    "pairs",
    "query_descriptors",
    "streamed_best_match",
    "summarize",
    "tied_voxels",
    "to_rows",
]
