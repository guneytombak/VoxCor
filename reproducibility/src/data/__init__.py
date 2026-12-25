"""Cohorts: volumes and label maps on the evaluation grid.

``get_dataset("hcp").cases("test")`` lists the test cases, and
``get_dataset("hcp").load(case_id, "T1w")`` returns the volume of one case.

The folder and the file names of a cohort are in ``config/data/<cohort>.yaml``. Its cases and
their roles are in ``splits/``. The volumes are not part of this repository.
``scripts/data/prepare.py`` brings the released volumes to the evaluation grid.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
import pandas as pd
import yaml

# The folder reproducibility/. Paths in the configurations start here.
ROOT = Path(__file__).resolve().parents[2]


# ── Dataset ─────────────────────────────────────────────────────

class Dataset:
    """One cohort.

    Args:
        root: folder of the cohort.
        split: CSV file with the columns case_id, subject, modality, fold, role and, where
            they apply, block and visit. ``fold`` is empty where a role is shared by all
            folds. The user supplies the files of HCP and AFIDs-HCP.
        volume: file name pattern of the volumes under ``root``, with ``{case_id}`` and
            ``{modality}``.
        modalities: the modality names of the cohort.
        axcodes: anatomical directions in which the three array axes increase, for example
            "RAS". Files are brought to this order from their header. None keeps the array
            as it is stored.
        spacing: nominal voxel size of the evaluation grid in mm. A file on another grid is
            refused.
        labels: file name pattern of the label maps. None where the cohort has none.
        synthseg: file name pattern of the SynthSeg label maps. None where the cohort has
            none.
        landmarks: CSV file with the columns case_id, landmark, x_mm, y_mm, z_mm (world
            coordinates, RAS) and, where they apply, modality and visible. None where the
            cohort has none.
    """

    def __init__(
        self,
        root: str,
        split: str,
        volume: str,
        modalities: Sequence[str],
        axcodes: Optional[str],
        spacing: float,
        labels: Optional[str] = None,
        synthseg: Optional[str] = None,
        landmarks: Optional[str] = None,
    ):
        self.root, self.volume, self.labels, self.synthseg = ROOT / root, volume, labels, synthseg

        if not (ROOT / split).exists():
            raise FileNotFoundError(
                f"{ROOT / split} is missing. The subject lists of HCP and AFIDs-HCP are not in "
                "this repository: ask the authors for them, or write a file with your own "
                "subjects and the columns case_id, subject, modality, fold, role (see "
                "splits/README.md)."
            )
        self.split = pd.read_csv(ROOT / split, dtype=str, keep_default_na=False)

        self.landmarks = None if landmarks is None else ROOT / landmarks
        self.modalities, self.axcodes, self.spacing = tuple(modalities), axcodes, spacing

    def cases(
        self,
        role: str = "test",
        fold: Optional[str] = None,
        modality: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """List the cases of one role.

        Args:
            role: a role of the split file, for example "fit", "train", "val" or "test".
            fold: keep the cases of this fold and those shared by all folds.
            modality: keep the cases that have this modality.

        Returns:
            One dictionary per case with case_id, subject, modalities, folds and, where they
            apply, block and visit.
        """
        rows = self.split[self.split.role == role]
        if fold is not None:
            rows = rows[rows.fold.isin([fold, ""])]
        if modality is not None:
            rows = rows[rows.modality == modality]

        out = []
        for case_id, g in rows.groupby("case_id", sort=False):
            case = {
                "case_id": case_id,
                "subject": g.subject.iloc[0],
                "modalities": list(dict.fromkeys(g.modality)),
                "folds": list(dict.fromkeys(g.fold)),
            }
            out.append({**case, **{k: g[k].iloc[0] for k in ("block", "visit") if k in g}})
        return out

    @property
    def axis_order(self) -> Tuple[str, ...]:
        """The anatomical plane normal to each array axis.

        Returns:
            One plane per axis, for example ("sagittal", "coronal", "axial") for "RAS".
        """
        plane = {
            "R": "sagittal",
            "L": "sagittal",
            "A": "coronal",
            "P": "coronal",
            "S": "axial",
            "I": "axial",
        }
        return tuple(plane[c] for c in self.axcodes)

    def _landmarks(
        self,
        case_id: str,
        modality: str,
        image: nib.Nifti1Image,
    ) -> Dict[int, np.ndarray]:
        """Select the visible landmarks that lie inside the volume.

        Args:
            case_id: the case.
            modality: the modality of the volume.
            image: the volume in the axis order of the cohort.

        Returns:
            Voxel coordinates (3,) by landmark number. Voxel centers are at integers.
        """
        t = pd.read_csv(self.landmarks, dtype={"case_id": str})
        t = t[t.case_id == case_id]
        if "modality" in t:
            t = t[t.modality == modality]
        if "visible" in t:
            t = t[t.visible == 1]

        # World coordinates in mm to voxel coordinates of the array.
        world = t[["x_mm", "y_mm", "z_mm"]].to_numpy(np.float64)
        ijk = nib.affines.apply_affine(np.linalg.inv(image.affine), world)

        inside = np.all((ijk >= -0.5) & (ijk < np.array(image.shape[:3]) - 0.5), axis=1)
        return {int(n): x for n, x, i in zip(t.landmark, ijk, inside) if i}

    def path(self, pattern: str, case_id: str, modality: str) -> Path:
        """The file of one case for a file name pattern of the cohort."""
        return self.root / pattern.format(case_id=case_id, modality=modality)

    def _read(self, pattern: str, case_id: str, modality: str) -> nib.Nifti1Image:
        """Read one file in the axis order of the cohort and check its voxel size."""
        image = nib.load(self.path(pattern, case_id, modality))

        if self.axcodes is not None:
            order = nib.orientations.ornt_transform(
                nib.io_orientation(image.affine),
                nib.orientations.axcodes2ornt(self.axcodes),
            )
            image = image.as_reoriented(order)

        if not np.allclose(image.header.get_zooms()[:3], self.spacing, rtol=0, atol=0.1):
            raise ValueError(
                f"{case_id} {modality}: voxel size {image.header.get_zooms()[:3]}, "
                f"not {self.spacing} mm"
            )
        return image

    def load(self, case_id: str, modality: str) -> Dict[str, Any]:
        """Load the volume of one case and its label maps, all on one grid.

        Args:
            case_id: the case, as named in the split.
            modality: one of the modalities of the cohort.

        Returns:
            A dictionary with:

              - ``volume``: (X, Y, Z) float32, as stored.
              - ``labels``: (X, Y, Z) int64, the stored label values. None for a case without
                a label map, such as the fitting pairs of AbdomenMRCT.
              - ``spacing``: the nominal voxel size in mm, one value per axis.
              - ``axcodes``: the directions of the array axes.
              - ``affine``: (4, 4), voxel to world coordinates.
              - ``synthseg``: (X, Y, Z) int64, the SynthSeg labels. Only on BraTS 2023.
              - ``landmarks``: voxel coordinates (3,) by landmark number. Only on the landmark
                cohorts, once their table exists.
        """
        if modality not in self.modalities:
            raise ValueError(f"modality {modality!r}: this cohort has {self.modalities}")

        image = self._read(self.volume, case_id, modality)
        item = {
            "volume": np.asarray(image.dataobj, np.float32),
            "labels": None,
            "spacing": (float(self.spacing),) * 3,
            "axcodes": self.axcodes,
            "affine": image.affine,
        }

        for name in ("labels", "synthseg"):
            pattern = getattr(self, name)
            if pattern is not None and self.path(pattern, case_id, modality).exists():
                item[name] = np.asarray(
                    self._read(pattern, case_id, modality).dataobj
                ).astype(np.int64)
                if item[name].shape != item["volume"].shape:
                    raise ValueError(
                        f"{case_id} {modality}: {name} and volume are not on the same grid"
                    )

        if self.landmarks is not None and self.landmarks.exists():
            item["landmarks"] = self._landmarks(case_id, modality, image)
        return item


# ── Access by name ──────────────────────────────────────────────

def get_dataset(name: str, **config: Any) -> Dataset:
    """Create a cohort from its configuration file.

    Args:
        name: name of a file in ``config/data``, without ``.yaml``.
        **config: settings that override those of the file.

    Returns:
        The cohort.
    """
    with open(ROOT / "config/data" / f"{name}.yaml") as f:
        settings = yaml.safe_load(f)
    return Dataset(**{**settings, **config})
