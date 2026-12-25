"""
fit.py

YAML-driven fitting of the projections: VoxCor's rCCA-24 projection of each cohort and encoder, and
the fitted compared descriptors (PCA-24, InfoNCE-24, SegVol-24, VISTA3D-24). Run from
reproducibility/:

    python scripts/fitting/fit.py config/fitting/<cohort>.yaml

Reads a YAML config where:
  - ``__output_dir__`` : base directory for all experiments' outputs.
  - ``__otherwise__``  : default values inherited by every experiment.
  - every other key    : an experiment (one fitted projection), overriding the defaults.
  - the sentinel ``"__none__"`` is converted to ``None`` anywhere in the config.

An experiment fits on the cohort's subjects of the split role ``role`` (``reproducibility/splits``),
each with its fixed and its moving case. ``subjects`` keeps only the listed ones (the fitting-set
subsets). ``dataset`` is the cohort's name, or a mapping with its name and settings overriding
``config/data/<name>.yaml`` (e.g. ``root``).

  - VoxCor (no ``descriptor`` block): both modalities of every case are normalized with the
    family's preset and paired. The fixed side is MR (abdomen) or T1w (brain). Brain pairs are
    aligned on one grid. Abdominal pairs are related by a displacement field read from
    ``<displacements>/<case_id>.npy``: (X, Y, Z, 3) float32, in voxels on the MR grid, from MR to
    CT. The CT voxel matching MR voxel p is p + u(p). The field comes from the registration of
    Appendix A.6 (GICA with MIND-SSC, ``src/registration``). With ``moments: true`` the fit also
    writes its moments (``moments.pt``, ``src/model/family.py``).
  - A member of the spectral family (Appendix A.4, Fig. C.9 and C.10). ``from_moments`` names a
    VoxCor experiment of the same config that wrote its moments. The member is solved from those
    moments, without the encoder or the data. ``member`` is PLS, PLSC, CCA, rCCA, PCA-CCA or
    Procrustes (default rCCA), ``dim`` the output width, and ``shrink`` the gamma of rCCA (the
    other members keep their own). ``plane`` 0, 1 or 2 fits only the plane whose slices cross that
    array axis.
  - A fitted compared descriptor (a ``descriptor`` block whose name is in ``src.model.FITTED``):
    fitted by its own module on the same cases.

Outputs in ``<output_dir>/<experiment>/``, relative to the working directory. From
reproducibility/ this is ``./outputs/fitting/<cohort>``, where the evaluation configs read them:
  - ``projection.pt``: the file a descriptor's ``projection`` key names.
  - ``config.json``: the resolved experiment.
  - ``fit_cases.txt``: the fixed and moving case of every pair fitted on.
  - ``moments.pt``: with ``moments: true``.
"""
from __future__ import annotations

from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
import sys
for path in (ROOT, ROOT / "reproducibility"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import json
import traceback
from typing import Any, Dict, List, Tuple

import numpy as np

from src.data import get_dataset
from src.model import ENCODERS, FITTED, SIDES, encoder_triplanar, fit_descriptor
from scripts.utils import load_yaml_config, parse_experiments


# ── Data ──────────────────────────────────────────────────────


def open_dataset(spec: Any):
    """A cohort.

    Args:
        spec: its name ("hcp"), or a mapping with its name and settings that override its data
            config (e.g. {"name": "hcp", "root": "<path to HCP data>"}).

    Returns:
        The dataset.
    """
    if isinstance(spec, str):
        return get_dataset(spec)
    spec = dict(spec)
    return get_dataset(spec.pop("name"), **spec)


def sides(family: str) -> Tuple[str, str]:
    """The (fixed, moving) modalities of a family."""
    s = SIDES[family]
    return (
        next(m for m, v in s.items() if v == "fixed"),
        next(m for m, v in s.items() if v == "moving"),
    )


def build_encoder(encoder: Any, axcodes: str, device: str) -> "voxcor.Encoder2D":
    """A VoxCor 2D encoder.

    Curia-B and DINOv3-L are in ``src.model.ENCODERS``. The encoder comparison's dinov3-s, dinov3-b,
    dinov3-h+, dinov2-l, meddinov3 and medsam2 are in ``src.model.encoders.DEFAULTS``. Paths under
    ``models/`` are taken from the repository root.

    Args:
        encoder: a name, or a mapping with its name and arguments overriding the defaults.
        axcodes: the arrays' axis codes, for Curia-B.
        device: torch device.

    Returns:
        The encoder.
    """
    import voxcor
    # Registers the encoders of the encoder comparison.
    from src.model.encoders import DEFAULTS

    spec = {"name": encoder} if isinstance(encoder, str) else dict(encoder)
    name = spec.pop("name")
    if name not in ENCODERS and name not in DEFAULTS:
        raise KeyError(f"unknown encoder {name!r}; known: {sorted(ENCODERS) + sorted(DEFAULTS)}")

    kwargs = {**ENCODERS.get(name, DEFAULTS.get(name, {})), **spec, "device": device}
    for k, v in kwargs.items():
        if isinstance(v, str) and v.startswith("models/"):
            kwargs[k] = str(ROOT / v)
    if name == "curia-b":
        # Curia-B's slice orientation follows the arrays' axis codes.
        kwargs.setdefault("axcodes", axcodes)
    return voxcor.load_encoder(name, **kwargs)


def paired_cases(cfg: Dict[str, Any], ds) -> List[Tuple[str, str, str]]:
    """The fitting pairs of an experiment.

    Every subject of the split role ``role`` that has both modalities, in split order. A cohort
    with one case per modality (AbdomenMRCT) is paired by subject. ``subjects`` keeps only the
    listed subjects (a fitting subset), each of which must be there.

    Args:
        cfg: the experiment.
        ds: the dataset.

    Returns:
        (subject, fixed case_id, moving case_id) per pair.
    """
    fixed_mod, moving_mod = sides(cfg["family"])
    by_subject: Dict[str, Dict[str, str]] = {}
    for c in ds.cases(cfg["role"]):
        for m in c["modalities"]:
            by_subject.setdefault(str(c["subject"]), {})[m] = c["case_id"]
    out = [
        (s, d[fixed_mod], d[moving_mod])
        for s, d in by_subject.items()
        if fixed_mod in d and moving_mod in d
    ]

    keep = cfg.get("subjects")
    if keep is not None:
        keep = [str(k) for k in keep]
        missing = sorted(set(keep) - {s for s, _, _ in out})
        if missing:
            raise ValueError(f"subjects not among the {cfg['role']!r} pairs: {missing}")
        out = [t for t in out if t[0] in set(keep)]
    if not out:
        raise ValueError(f"no {fixed_mod}-{moving_mod} pairs in role {cfg['role']!r}.")
    return out


def voxcor_pairs(
    cfg: Dict[str, Any],
    ds,
    cases: List[Tuple[str, str, str]],
    encoder: Any = None,
) -> List["voxcor.Pair"]:
    """The normalized (fixed, moving) volumes of every pair.

    Each pair has its displacement field if the config names a folder
    (``<displacements>/<fixed case_id>.npy``). An encoder with a ``prepare`` method sets its input
    intensity from the raw and the normalized volume.

    Args:
        cfg: the experiment.
        ds: the dataset.
        cases: the pairs, from ``paired_cases``.
        encoder: the 2D encoder, or None.

    Returns:
        One ``voxcor.Pair`` per pair.
    """
    import voxcor
    fixed_mod, moving_mod = sides(cfg["family"])
    prepare = getattr(encoder, "prepare", None)

    def volume(case: str, modality: str) -> np.ndarray:
        raw = ds.load(case, modality)["volume"]
        x = voxcor.normalize(raw, modality, cfg["family"])
        return prepare(raw, x, modality) if prepare is not None else x

    pairs = []
    for _, fixed_case, moving_case in cases:
        fixed, moving = volume(fixed_case, fixed_mod), volume(moving_case, moving_mod)
        u = None
        if cfg.get("displacements") is not None:
            u = np.load(Path(cfg["displacements"]) / f"{fixed_case}.npy").astype(np.float32)
        pairs.append(voxcor.Pair(fixed, moving, displacement=u))
    return pairs


# ── Experiments ───────────────────────────────────────────────


def run_experiment(name: str, cfg: Dict[str, Any], out_root: str) -> None:
    """Fit one experiment and write its outputs to ``<out_root>/<name>/``."""
    out = Path(out_root) / name
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "config.json", "w") as f:
        json.dump(cfg, f, indent=2)
    path = out / "projection.pt"

    if cfg.get("from_moments") is not None:
        # A member of the spectral family, from a fit's moments.
        from src.model.family import load_moments, save_member
        src = Path(out_root) / cfg["from_moments"]
        member = cfg.get("member", "rCCA")
        save_member(
            load_moments(str(src / "moments.pt")),
            str(path),
            member=member,
            dim=int(cfg["dim"]),
            shrink=float(cfg["shrink"]) if member == "rCCA" else None,
            plane=cfg.get("plane"),
        )
        (out / "fit_cases.txt").write_text((src / "fit_cases.txt").read_text())
        return

    ds = open_dataset(cfg["dataset"])
    cases = paired_cases(cfg, ds)
    (out / "fit_cases.txt").write_text("".join(f"{f} {m}\n" for _, f, m in cases))

    desc = cfg.get("descriptor")
    if desc is not None:
        # A fitted compared descriptor.
        spec = {
            "family": cfg["family"],
            "axcodes": cfg["axcodes"],
            "device": cfg.get("device"),
            **desc,
        }
        if spec["name"] in ("pca24", "infonce24"):
            # VoxCor's triplanar features at the cohort's scale.
            spec.setdefault("scale", cfg["scale"])
        if spec["name"] not in FITTED:
            raise ValueError(f"{spec['name']!r} has nothing to fit; fitted descriptors: {FITTED}.")
        if spec["name"] == "infonce24":
            data = voxcor_pairs(cfg, ds, cases)
        else:
            data = [
                (ds.load(case, m)["volume"], m)
                for _, f, mv in cases
                for case, m in zip((f, mv), sides(cfg["family"]))
            ]
        fit_descriptor(spec, data, str(path), seed=cfg.get("seed", 0))
        return

    # Imported here: UAE-24 fits run in UAE's own environment.
    import voxcor
    encoder = build_encoder(cfg["encoder"], cfg["axcodes"], cfg.get("device"))
    model = voxcor.VoxCor(
        encoder,
        cfg.get("scale") or 0,
        dim=cfg["dim"],
        shrink=cfg["shrink"],
        mask=cfg["mask"],
        device=cfg.get("device"),
    )
    # SAM 3 brings its own.
    model.triplanar = encoder_triplanar(encoder, cfg.get("scale"), cfg.get("device"))
    pairs = voxcor_pairs(cfg, ds, cases, encoder)

    if cfg.get("moments"):
        from src.model.family import fit_with_moments, save_moments
        save_moments(fit_with_moments(model, pairs), str(out / "moments.pt"))
    else:
        model.fit(pairs)
    model.save_pt(str(path))


def run_from_yaml(yaml_path: str) -> None:
    """Fit every experiment of a YAML config."""
    config = load_yaml_config(yaml_path)
    for name, cfg, out_root in parse_experiments(config):
        print(f"[fit] {name}", flush=True)
        try:
            run_experiment(name, cfg, out_root)
        except Exception:
            # One failed experiment does not stop the others.
            err = Path(out_root) / name
            err.mkdir(parents=True, exist_ok=True)
            (err / "fit_error.txt").write_text(traceback.format_exc())
            print(traceback.format_exc(), flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python scripts/fitting/fit.py <config.yaml>")
    run_from_yaml(sys.argv[1])
