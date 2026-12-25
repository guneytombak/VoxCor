r"""Registration correspondences of AbdomenMRCT pairs of the same subject (Appendix A.6).

    python scripts/registration/fitting_correspondences.py \
        config/registration/abdomenmrct_fitting_correspondences.yaml
    python scripts/registration/fitting_correspondences.py \
        config/registration/abdomenmrct_labeled_correspondences.yaml

For every subject of the configured roles and every configured direction (fixed, moving), GICA with
MIND-SSC registers the moving volume to the fixed volume. It writes ``<__output_dir__>/<fixed case
id>.npy``: the backward displacement on the fixed grid, (X, Y, Z, 3) float32 in voxels, so that the
moving voxel matching fixed voxel p is p + u(p).

The BandSlice transform of each pair goes to ``<__output_dir__>/bandslice.csv``. The registration
time and the peak GPU memory go to ``<__output_dir__>/timing.csv``. The time runs from the masked
MIND-SSC to the field on the host; reading, masks and writing are excluded.

The fitting pairs (MR fixed) give the fitting correspondences that the VoxCor fit reads. The labeled
pairs in both directions give the same-subject reference of Appendix C.4.1
(scripts/registration/correspondence_reference.py).
"""
from __future__ import annotations

from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
import sys
for path in (ROOT, ROOT / "reproducibility"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import argparse
from typing import List, Optional

import numpy as np
import pandas as pd

from scripts.utils import load_yaml_config
from src.data import get_dataset
from src.registration.elastic.gica import fitting_correspondence


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config")
    a = ap.parse_args(argv)
    settings = load_yaml_config(a.config)

    out = ROOT / "reproducibility" / settings["__output_dir__"]
    out.mkdir(parents=True, exist_ok=True)
    table, timing = out / "bandslice.csv", out / "timing.csv"
    rows = (
        pd.read_csv(table, dtype={"case_id": str}).to_dict("records")
        if table.exists()
        else []
    )
    times = (
        pd.read_csv(timing, dtype={"case_id": str}).to_dict("records")
        if timing.exists()
        else []
    )

    dataset = get_dataset(settings["cohort"])
    splits = pd.read_csv(
        ROOT / "reproducibility" / "splits" / f"{settings['cohort']}.csv",
        dtype=str,
    )
    cases = splits[splits.role.isin(settings["roles"])].drop_duplicates(["subject", "modality"])

    for subject, g in cases.groupby("subject"):
        case = dict(zip(g.modality, g.case_id))
        for fixed, moving in settings["directions"]:
            path = out / f"{case[fixed]}.npy"
            if path.exists():
                continue
            field, record = fitting_correspondence(
                dataset.load(case[fixed], fixed)["volume"],
                dataset.load(case[moving], moving)["volume"],
                dataset.axis_order,
                (fixed, moving),
                device=settings["device"],
            )
            np.save(path, field.astype(np.float32))
            rows.append({
                "case_id": case[fixed],
                "moving_case_id": case[moving],
                **{f"shift_{k}": v for k, v in enumerate(record["shifts"])},
                **{f"scale_{k}": v for k, v in enumerate(record["scales"])},
            })
            times.append({
                "case_id": case[fixed],
                "seconds": record["seconds"],
                "gpu_peak_gib": record["gpu_peak_gib"],
            })
            pd.DataFrame(rows).to_csv(table, index=False)
            pd.DataFrame(times).to_csv(timing, index=False)


if __name__ == "__main__":
    main()
