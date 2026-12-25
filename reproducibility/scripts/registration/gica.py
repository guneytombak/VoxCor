r"""GICA and ConvexAdam alone: parameter search, selection and test (Section 3.5, Appendix B).

    python scripts/registration/gica.py config/registration/abdomenmrct.yaml --stage test \
        [--only curia_rcca24]

The stages run per experiment (descriptor) and kind. The kinds are "gica" (BandSlice, then
ConvexAdam) and "ca" (ConvexAdam alone).

  search   every drawn configuration on every search pair, with the foreground Dice of all
           candidates: the BandSlice result alone, the discrete result, and the Adam result per
           iterations and smoothing passes
           -> <__output_dir__>/<experiment>/search_<kind>.csv
  select   per fold, the candidate with the highest mean Dice over the fold's search pairs
           -> <__output_dir__>/<experiment>/selected.yaml (the layout of `selected` in the
           configuration)
  test     the selected setting and the default configuration on the test pairs. The selected
           setting comes from selected.yaml if the select stage ran, otherwise from the
           configuration.
           -> test.csv (per pair: Dice, HD95 in mm, SDlogJ, failed) and summary.csv (mean Dice
           with its 95 % interval)

``--only`` runs a subset of the experiments, for example UAE-24 in UAE's own environment. The paired
differences of ``__paired__: gica`` are written after the test stage to
<__output_dir__>/gica_paired_<a>_minus_<b>.csv. They give experiment a minus b for the listed kinds,
settings and metrics, with a t interval over the blocks, and read the results of both sides.

A test pair fails when its registration runs out of memory, produces a non-finite field or does not
return the selected result. Any other error stops the run.
"""
from __future__ import annotations

from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
import sys
for path in (ROOT, ROOT / "reproducibility"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import argparse
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import yaml

from scripts.utils import load_yaml_config, parse_experiments
from src.data import get_dataset
from src.model import get_descriptor
from src.registration.elastic.gica import (
    DEFAULT,
    DEFAULT_RESULT,
    GICA,
    RESULT_KEYS,
    candidate_of,
    result_of,
    select,
)
from src.registration.evaluation import present_structures, search_dice, test_metrics
from src.registration.pairs import registration_pairs
from src.registration.summary import marginal, paired_table
from src.segmentation.evaluation import to_classes

KINDS = ("gica", "ca")


# ── Volumes and registration ────────────────────────────────


class Volumes:
    """Volumes, labels, descriptors and features of a cohort, kept for the pairs in use."""

    def __init__(self, settings: Dict):
        self.settings, self.dataset = settings, get_dataset(settings["cohort"])
        values = None
        if settings.get("labels"):
            table = load_yaml_config(
                ROOT / "reproducibility" / "config/segmentation/classes.yaml"
            )["brain"]
            values = [c[settings["labels"]] for c in table]
        self.values, self.items, self.descriptors, self.cache = values, {}, {}, {}

    def item(self, case: str, modality: str) -> Dict:
        """The volume and labels of one case, keeping the last four."""
        if (case, modality) not in self.items:
            if len(self.items) >= 4:
                self.items.pop(next(iter(self.items)))
            item = self.dataset.load(case, modality)
            labels = (
                item["labels"]
                if self.values is None
                else to_classes(item["labels"], self.values)
            )
            self.items[(case, modality)] = {**item, "labels": np.asarray(labels).astype(np.int64)}
        return self.items[(case, modality)]

    def features(self, spec: Dict, case: str, modality: str) -> torch.Tensor:
        """The (X, Y, Z, C) descriptors of one volume, keeping the last eight."""
        key = (yaml.safe_dump(spec, sort_keys=True), case, modality)
        if key not in self.cache:
            if key[0] not in self.descriptors:
                self.descriptors[key[0]] = get_descriptor(dict(spec))
            if len(self.cache) >= 8:
                self.cache.pop(next(iter(self.cache)))
            feats = self.descriptors[key[0]](self.item(case, modality)["volume"], modality)
            self.cache[key] = torch.from_numpy(np.ascontiguousarray(np.moveaxis(feats, 0, -1)))
        return self.cache[key]


def descriptor_specs(settings: Dict, configuration: Dict) -> tuple:
    """The descriptor settings of the discrete step and, for searched MIND-SSC, of the Adam step."""
    spec = dict(settings["descriptor"])
    if "convex_mind_r" not in configuration:
        return spec, None
    return (
        {
            **spec,
            "radius": configuration["convex_mind_r"],
            "dilation": configuration["convex_mind_d"],
        },
        {
            **spec,
            "radius": configuration["adam_mind_r"],
            "dilation": configuration["adam_mind_d"],
        },
    )


def register(
    settings: Dict,
    vols: Volumes,
    kind: str,
    configuration: Dict,
    pair,
) -> Dict[str, torch.Tensor]:
    """All candidates of one pair and configuration."""
    fixed, moving = settings["fixed"], settings["moving"]
    convex, adam = descriptor_specs(settings, configuration)
    f, m = (
        vols.features(convex, pair.fixed_case, fixed),
        vols.features(convex, pair.moving_case, moving),
    )
    fa = ma = None
    if adam is not None:
        fa, ma = (
            vols.features(adam, pair.fixed_case, fixed),
            vols.features(adam, pair.moving_case, moving),
        )
    g = GICA(
        kind,
        configuration,
        l2=settings["unit_length"],
        axis_order=vols.dataset.axis_order,
        same_person=settings["same_person"],
        device=settings["device"],
    )
    return g(f, m, fixed_adam=fa, moving_adam=ma)


# ── Stages ──────────────────────────────────────────────────


def run_search(
    settings: Dict,
    vols: Volumes,
    pairs: pd.DataFrame,
    configurations: List[Dict],
    out: Path,
) -> None:
    """The search stage: every configuration on every search pair, appended to search_<kind>.csv."""
    for kind in KINDS:
        path = out / f"search_{kind}.csv"
        done = (
            pd.read_csv(path)
            if path.exists()
            else pd.DataFrame(columns=["pair", "configuration"])
        )
        for pair in pairs[pairs.role == "search"].drop_duplicates("pair").itertuples():
            fix_lab = vols.item(pair.fixed_case, settings["fixed"])["labels"]
            mov_lab = vols.item(pair.moving_case, settings["moving"])["labels"]
            present = present_structures(fix_lab, mov_lab)
            fl, ml = (
                torch.from_numpy(fix_lab).to(settings["device"]),
                torch.from_numpy(mov_lab).to(settings["device"]),
            )
            for c, configuration in enumerate(configurations):
                if ((done["pair"] == pair.pair) & (done["configuration"] == c)).any():
                    continue
                rows = []
                try:
                    for cand, field in register(settings, vols, kind, configuration, pair).items():
                        try:
                            rows.append(dict(
                                **result_of(cand),
                                dice=search_dice(fl, ml, field, present),
                                failed=False,
                            ))

                        # A non-finite field.
                        except ValueError:
                            rows.append(dict(**result_of(cand), dice=np.nan, failed=True))
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    rows.append(dict(result="out of memory", dice=np.nan, failed=True))
                frame = pd.DataFrame(rows).assign(pair=pair.pair, configuration=c)
                frame.to_csv(path, mode="a", header=not path.exists(), index=False)


def run_select(
    settings: Dict,
    pairs: pd.DataFrame,
    configurations: List[Dict],
    out: Path,
) -> None:
    """The select stage: the selected setting per kind and fold, written to selected.yaml."""
    selected = {}
    for kind in KINDS:
        rows = pd.read_csv(out / f"search_{kind}.csv")

        # A configuration that ran out of memory on a pair has no selectable candidate.
        oom = rows[rows.result == "out of memory"][["pair", "configuration"]]
        rows = rows[rows.result != "out of memory"].copy()
        rows["candidate"] = [candidate_of(r) for r in rows[list(RESULT_KEYS)].to_dict("records")]
        rows.loc[
            rows.set_index(["pair", "configuration"]).index.isin(
                oom.set_index(["pair", "configuration"]).index
            ),
            "failed",
        ] = True

        selected[kind] = {}
        for fold, test in pairs[pairs.role == "test"].groupby("fold"):
            search = sorted(pairs[(pairs.role == "search") & (pairs.fold == fold)].pair)
            best = select(rows[rows.pair.isin(search)].to_dict("records"), search, configurations)
            c = best["configuration"]
            selected[kind][fold or "test"] = {
                "configuration": c,
                **configurations[c],
                **result_of(best["candidate"]),
            }
    (out / "selected.yaml").write_text(yaml.safe_dump(selected, sort_keys=False))


def run_test(
    settings: Dict,
    vols: Volumes,
    pairs: pd.DataFrame,
    configurations: List[Dict],
    out: Path,
) -> None:
    """The test stage: the selected and the default setting on the test pairs."""
    sel_path = out / "selected.yaml"
    selected = yaml.safe_load(sel_path.read_text()) if sel_path.exists() else settings["selected"]
    default = {
        **DEFAULT,
        **(
            {"convex_mind_r": 2, "convex_mind_d": 2, "adam_mind_r": 2, "adam_mind_d": 2}
            if settings["descriptor"]["name"] == "mindssc"
            else {}
        ),
    }

    rows = []
    for kind in KINDS:
        for setting in ("searched", "default"):
            for pair in pairs[pairs.role == "test"].itertuples():
                if setting == "searched":
                    choice = selected[kind][pair.fold or "test"]
                    configuration = {
                        k: v
                        for k, v in choice.items()
                        if k not in ("configuration",) + RESULT_KEYS
                    }
                    candidate = candidate_of(choice)
                else:
                    configuration, candidate = default, candidate_of(DEFAULT_RESULT)
                fix_lab = vols.item(pair.fixed_case, settings["fixed"])["labels"]
                mov_lab = vols.item(pair.moving_case, settings["moving"])["labels"]
                row = dict(
                    kind=kind,
                    setting=setting,
                    pair=pair.pair,
                    unit=pair.unit,
                    block=pair.block,
                    **result_of(candidate),
                    failed=False,
                )
                try:
                    field = (
                        register(settings, vols, kind, configuration, pair)[candidate]
                        .cpu()
                        .numpy()
                    )
                    row.update(test_metrics(fix_lab, mov_lab, field, settings["spacing_mm"]))
                except (torch.cuda.OutOfMemoryError, ValueError, KeyError):
                    row["failed"] = True
                rows.append(row)
    test = pd.DataFrame(rows)
    test.to_csv(out / "test.csv", index=False)

    summary = []
    for (kind, setting), g in test.groupby(["kind", "setting"], sort=False):
        ok = g[~g.failed]
        summary.append({
            "kind": kind,
            "setting": setting,
            "n_pairs": len(g),
            "n_failed": int(g.failed.sum()),
            **{f"dice_{k}": v for k, v in marginal(ok, "dice").items() if k != "n"},
            "hd95_mm_mean": ok.hd95_mm.mean(),
            "n_infinite_hd95": int(np.isinf(ok.hd95_mm).sum()),
            "sdlogj_mean": ok.sdlogj.mean(),
        })
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)


def write_paired(config: Dict, method: str, name: str, by: List[str]) -> None:
    """``<method>_paired_<a>_minus_<b>.csv`` for every entry of ``__paired__[method]``.

    Each entry names the experiments ``a`` and ``b``, the groups (values of ``by``) and the metrics
    to compare. An entry is skipped unless the result files of both experiments exist.
    """
    out_dir = ROOT / "reproducibility" / config["__output_dir__"]
    for entry in (config.get("__paired__") or {}).get(method, []):
        a, b = entry["a"], entry["b"]
        if not ((out_dir / a / name).exists() and (out_dir / b / name).exists()):
            print(
                f"{method} paired {a} minus {b}: skipped, the results of both are needed",
                flush=True,
            )
            continue
        ra, rb = pd.read_csv(out_dir / a / name), pd.read_csv(out_dir / b / name)

        # A failed GICA test pair has no scores.
        ra, rb = ra[ra["dice"].notna()], rb[rb["dice"].notna()]
        table = paired_table(ra, rb, by, entry["groups"], entry["metrics"])
        table.to_csv(out_dir / f"{method}_paired_{a}_minus_{b}.csv", index=False)


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config")
    ap.add_argument("--stage", choices=("search", "select", "test"), required=True)
    ap.add_argument(
        "--only",
        nargs="+",
        metavar="EXPERIMENT",
        help="run only these experiments; paired differences read the others' stored results",
    )
    a = ap.parse_args(argv)
    config = load_yaml_config(a.config)

    for name, settings, out_dir in parse_experiments(config):
        if a.only and name not in a.only:
            continue
        out = ROOT / "reproducibility" / out_dir / name
        out.mkdir(parents=True, exist_ok=True)
        drawn = load_yaml_config(ROOT / "reproducibility" / settings["configurations"])
        configurations = drawn[
            "mindssc" if settings["descriptor"]["name"] == "mindssc" else "descriptors"
        ]
        pairs = registration_pairs(
            settings["cohort"],
            ROOT / "reproducibility" / "splits",
            settings["fixed"],
            settings["moving"],
        )
        vols = Volumes(settings)
        if a.stage == "search":
            run_search(settings, vols, pairs, configurations, out)
        elif a.stage == "select":
            run_select(settings, pairs, configurations, out)
        else:
            run_test(settings, vols, pairs, configurations, out)

    if a.stage == "test":
        write_paired(config, "gica", "test.csv", ["kind", "setting"])


if __name__ == "__main__":
    main()
