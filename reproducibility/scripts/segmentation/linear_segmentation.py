"""Train and test the linear segmentation of one or more descriptors.

Usage::

    python scripts/segmentation/linear_segmentation.py config/segmentation/abdomenmrct.yaml

Every experiment of the configuration trains one layer per fold and training modality and tests
each layer on both modalities of every test cohort.

Outputs in ``<__output_dir__>/<experiment>/``:

  - ``config.yaml``: the settings of the experiment.
  - ``layers/<fold>_<modality>.pt``: the trained layers. A layer that exists is not trained again.
  - ``volume_scores.csv``: foreground macro-Dice per layer and test volume.
  - ``subject_scores.csv``: Dice per test subject and direction.
  - ``summary.csv``: every direction, D_same and D_cross with 95 % intervals.

The paired differences listed under ``__paired__`` go to
``<__output_dir__>/paired_<a>_minus_<b>.csv``.

``--only`` runs a subset of the experiments, for example UAE-24 in UAE's own environment. Its
paired differences read the stored scores of the other experiment.
"""
from __future__ import annotations

from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
import sys
for path in (ROOT, ROOT / "reproducibility"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import argparse
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
import yaml

from scripts.utils import load_yaml_config, parse_experiments
from src.data import get_dataset
from src.model import get_descriptor
from src.segmentation import (
    ClassMapping,
    LinearLayer,
    Training,
    foreground_dice,
    predict,
    train_layer,
)
from src.segmentation.evaluation import class_counts, subject_scores, summarize, to_classes
from src.segmentation.linear import as_voxels

CLASSES = ROOT / "reproducibility" / "config/segmentation/classes.yaml"


# ── Training ────────────────────────────────────────────────────

def train_layers(
    settings: Dict[str, Any],
    descriptor,
    n_classes: int,
    out: Path,
) -> Dict[tuple, LinearLayer]:
    """Train the layers of every fold and training modality, or load those that exist.

    Args:
        settings: settings of the experiment.
        descriptor: maps a volume (X, Y, Z) and its modality to features (C, X, Y, Z).
        n_classes: number of classes, background included.
        out: output folder of the experiment.

    Returns:
        The layers by (fold, training modality).
    """
    cohort = settings["train"]["cohort"]
    folds = settings["train"]["folds"]
    dataset = get_dataset(cohort)
    values = [c[settings["train"]["labels"]] for c in class_table(settings)]
    training = Training(**load_yaml_config(ROOT / "reproducibility" / settings["training"]))

    layers = {}
    for modality in settings["modalities"]:
        # The features of this modality are shared by the folds.
        voxels = {}
        for fold in folds:
            path = out / "layers" / f"{fold}_{modality}.pt"
            if not path.exists():
                roles = {
                    role: [c["case_id"] for c in dataset.cases(role, fold, modality)]
                    for role in ("train", "val")
                }
                for case in roles["train"] + roles["val"]:
                    if case not in voxels:
                        item = dataset.load(case, modality)
                        voxels[case] = as_voxels(
                            descriptor(item["volume"], modality),
                            to_classes(item["labels"], values),
                        )

                layer = train_layer(
                    [voxels[c] for c in roles["train"]],
                    [voxels[c] for c in roles["val"]],
                    n_classes,
                    training,
                    settings["seed"],
                    settings["device"],
                )
                path.parent.mkdir(parents=True, exist_ok=True)
                layer.save(path)
            layers[fold, modality] = LinearLayer.load(path)
    return layers


# ── Classes ─────────────────────────────────────────────────────

def class_table(settings: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The training classes of an experiment, with their label values in each cohort."""
    return load_yaml_config(CLASSES)[settings["classes"]]


def l2sal_mapping() -> ClassMapping:
    """The mapping from the SynthSeg classes to the L2SAL classes of BraTS 2023."""
    table = load_yaml_config(CLASSES)
    names = table["l2sal"]["classes"]
    target = [None if c["l2sal"] is None else names.index(c["l2sal"]) for c in table["brain"]]
    return ClassMapping(target, len(names), names.index(table["l2sal"]["excluded"]))


# ── Test ────────────────────────────────────────────────────────

def test_cohort(
    cohort: str,
    labels: str,
    settings: Dict[str, Any],
    descriptor,
    layers: Dict[tuple, LinearLayer],
) -> pd.DataFrame:
    """Test every layer on the test volumes of one cohort.

    Args:
        cohort: name of the test cohort.
        labels: column of the class table with the label values of this cohort, or "l2sal".
        settings: settings of the experiment.
        descriptor: maps a volume (X, Y, Z) and its modality to features (C, X, Y, Z).
        layers: the layers by (fold, training modality).

    Returns:
        One row per layer and test volume with its foreground macro-Dice.
    """
    dataset = get_dataset(cohort)
    table = class_table(settings)
    mapping = l2sal_mapping() if labels == "l2sal" else None
    n_classes = len(table) if mapping is None else mapping.n_classes + 1

    rows = []
    for case, modality in [(c, m) for c in dataset.cases("test") for m in c["modalities"]]:
        item = dataset.load(case["case_id"], modality)
        if mapping is None:
            reference = to_classes(item["labels"], [c[labels] for c in table])
        else:
            reference = mapping.reference(
                item["labels"],
                to_classes(item["synthseg"], [c["synthseg"] for c in table]),
            )

        features = descriptor(item["volume"], modality)
        for (fold, train_modality), layer in layers.items():
            # On AbdomenMRCT, a pair is tested by the fold that holds it out.
            if case["folds"] != [""] and fold not in case["folds"]:
                continue

            predicted = predict(layer, features, settings["device"])
            if mapping is not None:
                predicted = mapping.prediction(predicted)
            counts = class_counts(
                torch.from_numpy(reference.astype(np.int64)).flatten(),
                torch.from_numpy(predicted.astype(np.int64)).flatten(),
                n_classes,
            )
            rows.append(
                (
                    cohort,
                    fold,
                    train_modality,
                    modality,
                    case["case_id"],
                    case["subject"],
                    foreground_dice(counts),
                )
            )
    return pd.DataFrame(
        rows,
        columns=[
            "test_cohort",
            "fold",
            "train_modality",
            "test_modality",
            "case",
            "subject",
            "dice",
        ],
    )


# ── Experiments ─────────────────────────────────────────────────

def run(name: str, settings: Dict[str, Any], output_dir: str) -> None:
    """Train and test one experiment and write its scores.

    Args:
        name: name of the experiment.
        settings: settings of the experiment.
        output_dir: output directory of the configuration.
    """
    out = ROOT / "reproducibility" / output_dir / name
    if (out / "summary.csv").exists():
        print(f"{name}: finished")
        return
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(settings, sort_keys=False))

    descriptor = get_descriptor(**settings["descriptor"])
    layers = train_layers(settings, descriptor, len(class_table(settings)), out)

    # Scores per test volume, then per subject, then the summary.
    volumes = pd.concat(
        [
            test_cohort(cohort, test["labels"], settings, descriptor, layers)
            for cohort, test in settings["test"].items()
        ],
        ignore_index=True,
    )
    volumes.to_csv(out / "volume_scores.csv", index=False)

    subjects = pd.concat(
        [subject_scores(v).assign(test_cohort=c) for c, v in volumes.groupby("test_cohort")]
    )
    subjects.to_csv(out / "subject_scores.csv", index=False)

    summary = summarize(
        subjects,
        settings["modalities"],
        {c: t["pooled"] for c, t in settings["test"].items()},
    )
    summary.to_csv(out / "summary.csv", index=False)
    print(f"{name}\n{summary.to_string(index=False)}")


def compare(a: str, b: str, settings: Dict[str, Any], output_dir: str) -> None:
    """Write the paired differences of two finished experiments, a minus b.

    Args:
        a: name of the first experiment.
        b: name of the second experiment, tested on the same subjects.
        settings: default settings of the configuration.
        output_dir: output directory of the configuration.
    """
    scores = [
        ROOT / "reproducibility" / output_dir / name / "subject_scores.csv" for name in (a, b)
    ]
    if not all(path.exists() for path in scores):
        print(f"paired {a} minus {b}: skipped, the scores of both are needed")
        return

    first, second = (pd.read_csv(path, dtype={"subject": str}) for path in scores)
    pooled = {c: t["pooled"] for c, t in settings["test"].items()}
    difference = summarize(first, settings["modalities"], pooled, minus=second)
    difference.to_csv(
        ROOT / "reproducibility" / output_dir / f"paired_{a}_minus_{b}.csv",
        index=False,
    )
    print(f"{a} minus {b}\n{difference.to_string(index=False)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "yaml_path",
        help="configuration file, for example config/segmentation/abdomenmrct.yaml",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        metavar="EXPERIMENT",
        help="run only these experiments; paired differences read the others' stored scores",
    )
    args = parser.parse_args()

    config = load_yaml_config(args.yaml_path)
    for experiment in parse_experiments(config):
        if not args.only or experiment[0] in args.only:
            run(*experiment)
    for first, second in config.get("__paired__") or []:
        if not args.only or first in args.only or second in args.only:
            compare(first, second, config["__otherwise__"], config["__output_dir__"])
