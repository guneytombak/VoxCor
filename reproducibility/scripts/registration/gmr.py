"""Global-matching registration (GMR) on the test pairs (Section 3.5, Appendix B).

    python scripts/registration/gmr.py config/registration/hcp.yaml [--only curia_rcca24]

Writes to ``<__output_dir__>/<experiment>/``:

  gmr_test.csv      per test pair and stage (affine, spline): Dice, HD95 in mm, SDlogJ, the failure
                    and the flags
  gmr_summary.csv   per stage: mean Dice with its 95 % interval, mean HD95 with the number of
                    infinite pairs, and SDlogJ

``--only`` runs a subset of the experiments, for example UAE-24 in UAE's own environment. The paired
differences of ``__paired__: gmr`` read the results of both sides. They are written to
gmr_paired_<a>_minus_<b>.csv: a minus b for the listed stages and metrics, with a t interval over
the blocks.

GMR has no parameter that is set per descriptor or on the test pairs. A pair fails when its affine
transformation is undetermined. The identity is then imputed and the pair is kept.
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

from scripts.registration.gica import Volumes, write_paired
from scripts.utils import load_yaml_config, parse_experiments
from src.registration import gmr
from src.registration.evaluation import test_metrics
from src.registration.pairs import registration_pairs
from src.registration.summary import marginal

FLAGS = ("too_few_inliers", "det_nonpositive", "sv_out_of_band")


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config")
    ap.add_argument(
        "--only",
        nargs="+",
        metavar="EXPERIMENT",
        help="run only these experiments; paired differences read the others' stored results",
    )
    ap.add_argument("--seed", type=int, default=0, help="seed of the FAST-LTS random starts")
    a = ap.parse_args(argv)
    config = load_yaml_config(a.config)

    for name, settings, out_dir in parse_experiments(config):
        if a.only and name not in a.only:
            continue
        out = ROOT / "reproducibility" / out_dir / name
        out.mkdir(parents=True, exist_ok=True)
        vols = Volumes(settings)
        spec, spacing = dict(settings["descriptor"]), settings["spacing_mm"]
        pairs = registration_pairs(
            settings["cohort"],
            ROOT / "reproducibility" / "splits",
            settings["fixed"],
            settings["moving"],
        )

        # Register and score every test pair.
        rows = []
        for pair in pairs[pairs.role == "test"].itertuples():
            fixed = vols.item(pair.fixed_case, settings["fixed"])
            moving = vols.item(pair.moving_case, settings["moving"])
            f = vols.features(spec, pair.fixed_case, settings["fixed"]).permute(3, 0, 1, 2).numpy()
            m = (
                vols.features(spec, pair.moving_case, settings["moving"])
                .permute(3, 0, 1, 2)
                .numpy()
            )
            result = gmr.register(
                f,
                m,
                fixed["volume"],
                spacing,
                seed=a.seed,
                device=settings["device"],
            )
            for stage in ("affine", "spline"):
                field = gmr.voxel_field(
                    result[stage],
                    fixed["volume"].shape,
                    spacing,
                    settings["device"],
                )
                rows.append(dict(
                    stage=stage,
                    pair=pair.pair,
                    unit=pair.unit,
                    block=pair.block,
                    failed=result["failed"],
                    **{k: result[k] for k in FLAGS},
                    **test_metrics(fixed["labels"], moving["labels"], field, spacing),
                ))
        test = pd.DataFrame(rows)
        test.to_csv(out / "gmr_test.csv", index=False)

        # Summaries per stage.
        summary = []
        for stage, g in test.groupby("stage", sort=False):
            finite = g[np.isfinite(g.hd95_mm)]
            summary.append({
                "stage": stage,
                "n_pairs": len(g),
                "n_failed": int(g.failed.sum()),
                **{f"dice_{k}": v for k, v in marginal(g, "dice").items() if k != "n"},
                "hd95_mm_mean": g.hd95_mm.mean(),
                "n_infinite_hd95": int(len(g) - len(finite)),
                "hd95_mm_mean_finite_only": finite.hd95_mm.mean(),
                "sdlogj_mean": g.sdlogj.mean(),
            })
        pd.DataFrame(summary).to_csv(out / "gmr_summary.csv", index=False)

    write_paired(config, "gmr", "gmr_test.csv", ["stage"])


if __name__ == "__main__":
    main()
