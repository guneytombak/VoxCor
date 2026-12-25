r"""Same-subject reference of Appendix C.4.1: landmark error of the registration correspondences.

    python scripts/registration/correspondence_reference.py \
        config/registration/abdomenmrct_labeled_correspondences.yaml

Reads the fields that fitting_correspondences.py wrote for the labeled AbdomenMRCT pairs, in both
directions (``<__output_dir__>/<fixed case id>.npy``). Every DM pair is scored with the fixed volume
as query and the moving volume as target. Each landmark visible in both volumes is taken at its
nearest query voxel p, mapped to p + u(p) and scored at the nearest target voxel. The errors are
summarized as the landmark results are.

Writes ``<__output_dir__>/errors.csv``, one row per pair and landmark, and
``<__output_dir__>/summary.csv``.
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
from src.landmarking import cohort_draws, load_volumes, summarize
from src.landmarking.evaluation import pairs
from src.registration.evaluation import field_landmarks


def score(volumes, field_dir: Path, categories: List[str]) -> pd.DataFrame:
    """The landmark errors of every directed pair of ``categories``.

    Args:
        volumes: the labeled volumes.
        field_dir: folder of the fields, one per query (fixed) volume.
        categories: pair categories to score.

    Returns:
        One row per pair and landmark.
    """
    rows = []
    for q, t, c in pairs(volumes, categories):
        case_id = q.name[: -len(q.modality) - 1]
        field = np.load(field_dir / f"{case_id}.npy", mmap_mode="r")
        e = field_landmarks(field, q.landmarks, t.landmarks, t.image.shape, t.spacing)
        rows.append(e.assign(
            category=c,
            query=q.name,
            target=t.name,
            pair=f"{c}:{q.name}>{t.name}",
            query_subject=q.subject,
            query_modality=q.modality,
            block=q.block,
        ))
    return pd.concat(rows, ignore_index=True)


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config")
    a = ap.parse_args(argv)
    settings = load_yaml_config(a.config)
    spec = settings["landmarks"]
    out = ROOT / "reproducibility" / settings["__output_dir__"]

    errors = score(load_volumes(spec["dataset"]), out, spec["categories"])
    errors.to_csv(out / "errors.csv", index=False)

    draws = cohort_draws(
        errors,
        spec["unit"],
        None,
        spec["bootstrap"]["draws"],
        spec["bootstrap"]["seed"],
    )
    summarize(errors, spec["statistics"], spec["unit"], None, draws).to_csv(
        out / "summary.csv",
        index=False,
    )


if __name__ == "__main__":
    main()
