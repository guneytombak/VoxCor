"""Bring the source volumes of a cohort to the evaluation grid.

Usage::

    python scripts/data/prepare.py hcp --source <folder>

The source folder has the layout of the prepared one (``config/data/<cohort>.yaml``). Files are
named by the case ids of ``splits/``:

  - ``volumes/``: the released volumes.
  - ``labels/`` and ``synthseg/``: the label maps on the grid of the released volumes, where the
    cohort has them. Cases that are only used for fitting need none.
  - ``masks/``: the brain masks of HCP, AFIDs-HCP and Cam-CAN, under the names of the volumes.
  - ``stripped/``: the skull-stripped volumes of AFIDs-HCP, under the names of the volumes.

The settings are in ``config/data/preparation.yaml``.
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

import nibabel as nib
import numpy as np

from scripts.utils import load_yaml_config
from src.data import Dataset, get_dataset
from src.data.preparation import bias_field, body_mask, crop, organ_window, resample, scale


def prepare(
    dataset: Dataset,
    settings: Dict[str, Any],
    source: Path,
    case_id: str,
    modality: str,
) -> Dict[str, nib.Nifti1Image]:
    """Bring the volume and the label maps of one case to the evaluation grid.

    Args:
        dataset: the cohort.
        settings: settings of the cohort in ``config/data/preparation.yaml``.
        source: the source folder.
        case_id: the case.
        modality: the modality of the volume.

    Returns:
        The images under "volume" and, where the source has them, "labels" and "synthseg".
    """

    def read(pattern: str) -> nib.Nifti1Image:
        """Load one source file of this case."""
        return nib.load(source / pattern.format(case_id=case_id, modality=modality))

    target = settings.get("resample")
    grid = {
        "axcodes": dataset.axcodes,
        **({"spacing": target} if isinstance(target, float) else {"shape": target}),
    }

    image = read(dataset.volume)
    mask = None
    array = np.asarray(image.dataobj)

    # Correct the bias field of MR volumes. CT is left as it is.
    if modality != "CT":
        seen = read(
            dataset.volume.replace("volumes/", settings.get("n4_volume", "volumes") + "/")
        )
        seen = np.asarray(seen.dataobj)
        if settings["n4_mask"] == "file":
            mask = read(dataset.volume.replace("volumes/", "masks/"))
            inside = np.asarray(mask.dataobj) > 0
        else:
            inside = (
                body_mask(seen.astype(np.float64)) if settings["n4_mask"] == "body" else seen != 0
            )
        array = array / bias_field(seen, inside, image.header.get_zooms()[:3])

    # Resample images linearly and label maps by nearest neighbor.
    out = {"volume": resample(nib.Nifti1Image(array.astype(np.float32), image.affine), **grid)}
    for name in ("labels", "synthseg"):
        pattern = getattr(dataset, name)
        if (
            pattern is not None
            and (source / pattern.format(case_id=case_id, modality=modality)).exists()
        ):
            out[name] = resample(read(pattern), nearest=True, **grid)

    # Scale brain volumes to [0, 1].
    if "percentiles" in settings:
        if settings["percentiles"] == "mask":
            mask = np.asarray(resample(mask, nearest=True, **grid).dataobj)
        volume = scale(np.asarray(out["volume"].dataobj), settings["percentiles"], mask)
        out["volume"] = nib.Nifti1Image(volume, out["volume"].affine)

    # Crop or pad to the window of the cohort.
    if "shape" in settings:
        shape = settings["shape"]
        start = settings.get("start_of", {}).get(case_id, settings["start"])
        if start == "organs":
            if "labels" not in out:
                raise FileNotFoundError(
                    f"{case_id}: the crop is centered on the organs and needs the label map"
                )
            start = organ_window(out["labels"], shape)
        fill = float(np.asarray(out["volume"].dataobj).min()) if modality == "CT" else 0.0
        out = {
            name: crop(x, start, shape, fill if name == "volume" else 0)
            for name, x in out.items()
        }
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("cohort", help="name of a configuration in config/data")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--cases", nargs="*", help="case ids (default: every case of the split)")
    args = parser.parse_args()

    dataset = get_dataset(args.cohort)
    settings = load_yaml_config(
        ROOT / "reproducibility" / "config/data/preparation.yaml"
    )[args.cohort]

    for case_id, modality in (
        dataset.split[["case_id", "modality"]].drop_duplicates().itertuples(index=False)
    ):
        if args.cases and case_id not in args.cases:
            continue
        for name, image in prepare(dataset, settings, args.source, case_id, modality).items():
            path = dataset.path(getattr(dataset, name), case_id, modality)
            path.parent.mkdir(parents=True, exist_ok=True)
            nib.save(image, path)
        print(case_id, modality, flush=True)
