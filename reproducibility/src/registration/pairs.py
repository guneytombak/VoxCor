"""The registration pairs of a cohort, read from ``splits/<cohort>.csv`` (Section 3.5, Appendix B).

AbdomenMRCT: in each of the four folds, two test subjects and six search subjects. Each subject is
registered with MR fixed and CT moving.

HCP and Cam-CAN: the rows of role test and search carry a ``block`` that names their subject pair.
Each subject pair is registered in both directions, T2w fixed and T1w moving. The search pairs serve
every test pair.

Each pair has a ``unit`` and a ``block``. The unit is the bootstrap unit: the test pair on
AbdomenMRCT, written as its case number, and the subject-pair block on the brain. The block is the
unit of paired differences: the fold on AbdomenMRCT and the subject pair on the brain.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd


def registration_pairs(cohort: str, splits_dir: Path, fixed: str, moving: str) -> pd.DataFrame:
    """The search and test pairs of a cohort.

    Args:
        cohort: cohort name, the stem of its split file.
        splits_dir: folder of the split files.
        fixed: modality of the fixed volume.
        moving: modality of the moving volume.

    Returns:
        One row per pair, with the columns pair, role, fold, fixed_case, moving_case, unit, block.
    """
    s = pd.read_csv(Path(splits_dir) / f"{cohort}.csv", dtype=str).fillna("")
    rows = []

    # Same-subject pairs in folds (AbdomenMRCT).
    if "block" not in s or not (s["block"] != "").any():
        for role in ("search", "test"):
            part = s[s.role == role]
            for (fold, subject), g in part.groupby(["fold", "subject"]):
                case = dict(zip(g.modality, g.case_id))
                number = str(int(re.sub(r"\D", "", subject)))
                rows.append(dict(
                    pair=f"{case[fixed]}<-{case[moving]}",
                    role=role,
                    fold=fold,
                    fixed_case=case[fixed],
                    moving_case=case[moving],
                    unit=number,
                    block=fold,
                ))

    # Subject pairs in both directions (brain).
    else:
        for role in ("search", "test"):
            part = s[(s.role == role) & (s.block != "")]
            for block, g in part.groupby("block"):
                subjects = sorted(set(g.subject))
                if len(subjects) != 2:
                    raise ValueError(f"block {block} of {cohort} has {len(subjects)} subjects")
                case = {(r.subject, r.modality): r.case_id for r in g.itertuples()}
                for a, b in (subjects, subjects[::-1]):
                    rows.append(dict(
                        pair=f"{case[(a, fixed)]}<-{case[(b, moving)]}",
                        role=role,
                        fold="",
                        fixed_case=case[(a, fixed)],
                        moving_case=case[(b, moving)],
                        unit=block,
                        block=block,
                    ))
    return pd.DataFrame(rows)
