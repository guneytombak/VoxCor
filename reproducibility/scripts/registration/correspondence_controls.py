r"""Fitting-correspondence controls on AbdomenMRCT (Appendix C.4.1).

    python scripts/registration/correspondence_controls.py \
        config/registration/abdomenmrct_correspondence_controls.yaml

Reads ``<__output_dir__>/<MR case id>.npy`` and ``<__output_dir__>/bandslice.csv``, written by
fitting_correspondences.py. For every control it writes
``<__output_dir__>_<control>/<MR case id>.npy`` in the same layout. The noise controls also write
``noise.csv``, with the reference scale, the seed and the realized RMS of each pair. No
registration is run.
"""
from __future__ import annotations

from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
import sys
for path in (ROOT, ROOT / "reproducibility"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import argparse
import re
from typing import List, Optional

import numpy as np
import pandas as pd

from scripts.utils import load_yaml_config
from src.registration import correspondence_controls as cc


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config")
    a = ap.parse_args(argv)
    settings = load_yaml_config(a.config)

    source = ROOT / "reproducibility" / settings["__output_dir__"]
    bandslice = pd.read_csv(source / "bandslice.csv", dtype={"case_id": str}).set_index("case_id")
    splits = pd.read_csv(
        ROOT / "reproducibility" / "splits" / f"{settings['cohort']}.csv",
        dtype=str,
    )
    cases = sorted(
        splits[(splits.role == settings["role"]) & (splits.modality == settings["fixed"])].case_id
    )

    for name, control in settings["controls"].items():
        out = source.parent / f"{source.name}_{name}"
        out.mkdir(parents=True, exist_ok=True)
        records = []
        for case in cases:
            u = np.load(source / f"{case}.npy")
            b = bandslice.loc[case]
            shifts = [float(b[f"shift_{k}"]) for k in range(3)]
            scales = [float(b[f"scale_{k}"]) for k in range(3)]
            if control["kind"] == "array_positions":
                field = cc.array_positions(u.shape[:3])
            elif control["kind"] == "translation":
                field = cc.translation(u.shape[:3], shifts, scales)
            else:
                number = int(re.search(r"\d+", case).group())
                seed = cc.noise_seed(control["alpha"], number, control["realization"])
                field, record = cc.noise(u, shifts, control["alpha"], seed)
                records.append({"case_id": case, **record})
            np.save(out / f"{case}.npy", field)
        if records:
            pd.DataFrame(records).to_csv(out / "noise.csv", index=False)


if __name__ == "__main__":
    main()
