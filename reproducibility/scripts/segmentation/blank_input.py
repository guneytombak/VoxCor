"""Blank-input control of the linear segmentation: trained layers on constant volumes.

Usage::

    python scripts/segmentation/blank_input.py config/segmentation/blank_input.yaml

Nothing is fitted or trained. Each experiment names a finished experiment of
``linear_segmentation.py`` and uses its fitted projection and its layers unchanged. Only the test
volumes are replaced by constant volumes on the same grid. The predictions are compared with the
unchanged reference labels.

Outputs in ``<__output_dir__>/<experiment>/``:

  - ``volume_scores.csv``: foreground macro-Dice per layer and test volume.
  - ``subject_scores.csv``: Dice per test subject and direction.
  - ``summary.csv``: every direction with its 95 % interval.

The scores with the original volumes are in the ``summary.csv`` of the named experiment.
"""
from __future__ import annotations

from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
import sys
for path in (ROOT, ROOT / "reproducibility"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import argparse
from typing import Any, Dict

from scripts.segmentation.linear_segmentation import test_cohort
from scripts.utils import load_yaml_config, parse_experiments
from src.model import get_descriptor
from src.model.blank import BlankInput
from src.segmentation import LinearLayer
from src.segmentation.evaluation import subject_scores, summarize


def trained_layers(folder: Path, settings: Dict[str, Any]) -> Dict[tuple, LinearLayer]:
    """Load the layers of a finished experiment.

    Args:
        folder: output folder of the experiment.
        settings: settings of the experiment.

    Returns:
        The layers by (fold, training modality).
    """
    layers = {}
    for modality in settings["modalities"]:
        for fold in settings["train"]["folds"]:
            path = folder / "layers" / f"{fold}_{modality}.pt"
            if not path.exists():
                raise FileNotFoundError(
                    f"{path} is missing: run scripts/segmentation/linear_segmentation.py first"
                )
            layers[fold, modality] = LinearLayer.load(path)
    return layers


def run(name: str, control: Dict[str, Any], output_dir: str) -> None:
    """Test the layers of one experiment on blank volumes and write the scores.

    Args:
        name: name of the control.
        control: the finished experiment (``config`` and ``experiment``) and the cohort to
            ``test``.
        output_dir: output directory of the configuration.
    """
    out = ROOT / "reproducibility" / output_dir / name
    cohort = control["test"]
    if (out / "summary.csv").exists():
        print(f"{name}: finished")
        return

    # The finished experiment and its layers.
    experiments = {
        e: (s, o)
        for e, s, o in parse_experiments(
            load_yaml_config(ROOT / "reproducibility" / control["config"])
        )
    }
    settings, trained_dir = experiments[control["experiment"]]
    layers = trained_layers(
        ROOT / "reproducibility" / trained_dir / control["experiment"],
        settings,
    )

    descriptor = BlankInput(get_descriptor(**settings["descriptor"]))
    volumes = test_cohort(
        cohort,
        settings["test"][cohort]["labels"],
        settings,
        descriptor,
        layers,
    )
    subjects = subject_scores(volumes).assign(test_cohort=cohort)
    summary = summarize(
        subjects,
        settings["modalities"],
        {cohort: settings["test"][cohort]["pooled"]},
    )
    summary = summary[~summary.direction.isin(["D_same", "D_cross"])]

    out.mkdir(parents=True, exist_ok=True)
    volumes.to_csv(out / "volume_scores.csv", index=False)
    subjects.to_csv(out / "subject_scores.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    print(f"{name}\n{summary.to_string(index=False)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "yaml_path",
        help="configuration file: config/segmentation/blank_input.yaml",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        metavar="EXPERIMENT",
        help="run only these experiments",
    )
    args = parser.parse_args()

    for experiment in parse_experiments(load_yaml_config(args.yaml_path)):
        if not args.only or experiment[0] in args.only:
            run(*experiment)
