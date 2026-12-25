"""
evaluate_landmarks.py

YAML-driven landmark localization of one cohort for every configured descriptor.

Reads a YAML config (``config/landmark/<cohort>.yaml`` or
``config/landmark/<study>/<cohort>.yaml``) where:
  - ``__output_dir__`` : base directory for all experiments' outputs.
  - ``__otherwise__``  : defaults of every experiment: dataset, categories, target
                         levels, statistics, resampling unit and strata, bootstrap.
  - ``__paired__``     : optional list of ``[a, b]`` experiment names. Each gives the
                         paired difference a minus b.
  - ``__change__``     : optional list of ``{a, b, categories}``, b optional. Each gives
                         the change from the untransformed target to each transformed
                         level, A_L - A_none or (A_L - A_none) - (B_L - B_none), with the
                         cohort's primary statistic.
  - every other key    : an experiment, i.e. one descriptor. ``keep_features: false``
                         holds one volume's features at a time (wide features).
                         ``blank: true`` replaces query and target by blank images.
                         ``ties: true`` adds the statistics over tied voxels.
  - the sentinel ``"__none__"`` is converted to ``None`` anywhere in the config.

For each experiment and target level the script writes to
``<output_dir>/<experiment>/``:
  - ``errors_<level>.csv``  : one row per (category, query, target, landmark) with the
                              error in mm.
  - ``summary_<level>.csv`` : per category and statistic, the estimate and its 95 %
                              interval.
  - ``config.json``         : the resolved config.

Paired differences go to ``<output_dir>/paired_<a>_minus_<b>_<level>.csv`` and change
contrasts to ``<output_dir>/change_<a>[_minus_<b>]_<level>.csv``. The bootstrap draws are
made once per cohort and shared by every experiment, category and level.

    python scripts/landmarking/evaluate_landmarks.py config/landmark/abdomenmrct.yaml
    python scripts/landmarking/evaluate_landmarks.py config/landmark/abdomenmrct.yaml --only uae24

``--only`` runs a subset of the experiments, for example UAE-24 in its own environment.
Paired differences then read the errors that the other experiments wrote earlier.
"""

from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
import sys
for path in (ROOT, ROOT / "reproducibility"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import argparse
import json
from typing import Dict, List, Optional, Tuple

import pandas as pd

from scripts.utils import load_yaml_config, parse_experiments
from src import statistics
from src.landmarking import cohort_draws, evaluate, load_volumes, summarize, to_rows
from src.model import get_descriptor
from src.model.blank import BlankInput


def run_from_yaml(yaml_path: str, only: Optional[List[str]] = None) -> None:
    """Run every experiment of one config, then its summaries, paired differences and changes.

    Args:
        yaml_path: path of the config.
        only: experiment names to run, or None for all.
    """
    cfg = load_yaml_config(yaml_path)
    out_root = Path(cfg["__output_dir__"])
    experiments = {name: ex for name, ex, _ in parse_experiments(cfg)}
    first = next(iter(experiments.values()))
    volumes = load_volumes(first["dataset"])

    errors: Dict[Tuple[str, str], pd.DataFrame] = {}

    def stored(name: str, level: str) -> Optional[pd.DataFrame]:
        """Return the errors of this run, or those an earlier run wrote, or None."""
        if (name, level) not in errors:
            path = out_root / name / f"errors_{level}.csv"
            if not path.exists():
                return None
            ids = [
                "category",
                "query",
                "target",
                "pair",
                "query_subject",
                "query_modality",
                "block",
            ]
            errors[(name, level)] = pd.read_csv(path, dtype={c: str for c in ids})
        return errors[(name, level)]

    for name, ex in experiments.items():
        if only and name not in only:
            continue
        out = out_root / name
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(json.dumps(ex, indent=2))
        # None evaluates the identity reference.
        descriptor = get_descriptor(ex["descriptor"]) if ex.get("descriptor") else None
        if descriptor is not None and ex.get("blank", False):
            descriptor = BlankInput(descriptor)
        for v in volumes:
            v.features = None
        for level in ex["levels"]:
            e = evaluate(
                volumes,
                descriptor,
                ex["categories"],
                level,
                cohort=ex["dataset"]["name"],
                keep_features=ex.get("keep_features", True),
                ties=ex.get("ties", False),
            )
            e.to_csv(out / f"errors_{level}.csv", index=False)
            errors[(name, level)] = e
            print(f"{name} {level}: {len(e)} errors", flush=True)

    b = first["bootstrap"]
    unit = first["unit"]
    strata = first["strata"]
    reference = next(iter(errors.values()))
    draws = cohort_draws(reference, unit, strata, b["draws"], b["seed"])
    for (name, level), e in list(errors.items()):
        s = summarize(e, experiments[name]["statistics"], unit, strata, draws)
        s.to_csv(out_root / name / f"summary_{level}.csv", index=False)

    for a, bname in cfg.get("__paired__") or []:
        if only and a not in only and bname not in only:
            continue
        for level in experiments[a]["levels"]:
            rows = []
            ea = stored(a, level)
            eb = stored(bname, level)
            if ea is None or eb is None:
                print(
                    f"paired {a} minus {bname} {level}: skipped, errors of both are needed",
                    flush=True,
                )
                continue
            for c in ea.category.unique():
                ra = to_rows(ea[ea.category == c], unit, strata)
                rb = to_rows(eb[eb.category == c], unit, strata)
                for stat in experiments[a]["statistics"]:
                    rows.append(
                        {
                            "a": a,
                            "b": bname,
                            "category": c,
                            "statistic": stat,
                            **statistics.paired(ra, rb, draws, stat),
                        }
                    )
            pd.DataFrame(rows).to_csv(
                out_root / f"paired_{a}_minus_{bname}_{level}.csv", index=False
            )

    # Change from the untransformed target to each transformed level.
    for spec in cfg.get("__change__") or []:
        a = spec["a"]
        bname = spec.get("b")
        if only and a not in only and bname not in only:
            continue
        # The cohort's primary statistic.
        stat = experiments[a]["statistics"][0]
        tag = f"{a}_minus_{bname}" if bname else a
        for level in [lv for lv in experiments[a]["levels"] if lv != "untransformed"]:
            frames = [
                stored(n, lv)
                for n in ([a, bname] if bname else [a])
                for lv in (level, "untransformed")
            ]
            if any(f is None for f in frames):
                print(
                    f"change {tag} {level}: skipped, errors at both levels are needed",
                    flush=True,
                )
                continue
            rows = []
            for c in spec["categories"]:
                r = [to_rows(f[f.category == c], unit, strata) for f in frames]
                rows.append(
                    {
                        "a": a,
                        "b": bname,
                        "category": c,
                        "level": level,
                        "statistic": stat,
                        **statistics.change(r[0], r[1], draws, stat, *(r[2:] or [None, None])),
                    }
                )
            pd.DataFrame(rows).to_csv(out_root / f"change_{tag}_{level}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Landmark localization of one cohort for every configured descriptor."
    )
    parser.add_argument("yaml_path", help="config/landmark/<cohort>.yaml")
    parser.add_argument(
        "--only",
        nargs="+",
        metavar="EXPERIMENT",
        help="run only these experiments; paired differences read the others' stored errors",
    )
    args = parser.parse_args()
    run_from_yaml(args.yaml_path, args.only)
