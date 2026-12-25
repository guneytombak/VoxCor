"""Collect the released landmark files of AFIDs-HCP or BraTS-Reg in one table.

Usage::

    python scripts/data/landmark_table.py afids_hcp --source <folder with the .fcsv files>
    python scripts/data/landmark_table.py bratsreg --source <folder with the _landmarks.csv files>

Each file is found by the case id in its name. The AFIDs files are the ground truth, the mean of
the raters' placements. The table holds world coordinates (RAS) in mm.
"""
from __future__ import annotations

from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
import sys
for path in (ROOT, ROOT / "reproducibility"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import argparse

import pandas as pd

from src.data import get_dataset

FILES = {"afids_hcp": "*{}*groundtruth*.fcsv", "bratsreg": "*{}*_landmarks.csv"}


def read_landmarks(path: Path) -> pd.DataFrame:
    """Read one released landmark file.

    Args:
        path: a .fcsv file of AFIDs (RAS) or a .csv file of BraTS-Reg (LPS).

    Returns:
        One row per landmark with the columns landmark, x_mm, y_mm, z_mm (RAS).
    """
    if path.suffix == ".fcsv":
        table = pd.read_csv(path, comment="#", header=None, usecols=[1, 2, 3, 11])
        table.columns = ["x_mm", "y_mm", "z_mm", "landmark"]
    else:
        # BraTS-Reg stores LPS, so x and y change sign.
        table = pd.read_csv(path, skipinitialspace=True)
        table.columns = ["landmark", "x_mm", "y_mm", "z_mm"]
        table[["x_mm", "y_mm"]] *= -1
    return table[["landmark", "x_mm", "y_mm", "z_mm"]].astype({"landmark": int})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("cohort", choices=sorted(FILES))
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()

    dataset = get_dataset(args.cohort, landmarks=None)
    tables = []
    for case_id in dataset.split.case_id.unique():
        (path,) = args.source.rglob(FILES[args.cohort].format(case_id))
        tables.append(read_landmarks(path).assign(case_id=case_id))

    out = dataset.root / "landmarks.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(tables)[["case_id", "landmark", "x_mm", "y_mm", "z_mm"]].to_csv(out, index=False)
    print(f"{out}: {len(tables)} files")
