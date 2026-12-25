"""
benchmark.py

The compute measurements of Table 1 and Table C.5: fitting, transform and correspondence-generation
time and memory of rCCA-24, with the definitions of the reported values. Timings depend on the GPU,
the CPU, the file system and other load on the node. Run from reproducibility/, on one GPU:

    # Measure, then summarize.
    python scripts/compute/benchmark.py config/compute/benchmark.yaml
    # Summarize existing run tables.
    python scripts/compute/benchmark.py --summarize <output_dir>

Every stage runs in its own fresh process. Times are wall-clock seconds (time.perf_counter) between
CUDA synchronizations. Memory is in GiB (2^30 bytes).

  - Fitting (``fits``): one experiment of a fitting config, ``repeats`` times, in interleaved
    rounds, with odd rounds in reverse order.
    ``build_s``: the experiment's resolved settings, encoder weights and the model, from a clean
    start of the process's peak counters. The YAML file itself is read before the timer.
    ``wall_s``: build plus the fit (reading and normalizing the volumes, the correspondence fields,
    encoding, pairing, both moment passes, the solve, writing projection.pt).
    ``fit_after_build_s`` = wall_s - build_s.
    ``gpu_alloc_peak_gib`` and ``gpu_reserved_peak_gib``: torch.cuda.max_memory_allocated and
    max_memory_reserved of the process.
    ``host_vmhwm_gib``: the process's peak resident memory (VmHWM, reset before the build).
    ``gpu_device_peak_mib_1s``: the device's used memory, by nvidia-smi every
    ``sampler_interval_s`` seconds over the whole process.
    ``n_correspondences``: the number of paired cells.
    With ``reference`` (a projection.pt), ``reference_bitwise`` compares the written projection
    with it, untimed, after the fit.
  - Profiled fit (``profile: true``): one more fit per configuration, never added to the timed
    ones. Exclusive time, synchronized at every boundary, of the encoder calls
    (``encoder_total_s``), the cell pairing (``token_pairing_s``), the two moment passes
    (``accumulation_total_s``) and the solve (``solve_s``).
  - Transform (``transforms``): one process per configuration.
    ``load_s``: the encoder and the fitted projection. Then one untimed warm-up per volume shape,
    then ``repeats`` passes over the volumes in rotated order. Per volume: ``read_s`` the file read,
    ``wall_s`` the read plus the descriptor (float32, in host memory), ``compute_s`` =
    wall_s - read_s, and the torch peaks of that volume. After the timer each descriptor is hashed
    (sha256). ``repeats_identical`` says whether every volume gave the same bytes in every pass.
    With ``reference`` (a folder of descriptors ``<case_id>.npy``, as written by
    ``save_descriptors`` from the first pass), ``reference_bitwise`` compares them, untimed, after
    all passes.
  - Correspondence generation (``correspondences``): the registration script and its config,
    ``repeats`` times, each into its own empty folder.
    ``stage_wall_s``: the process's wall time. With ``reference`` (a folder of fields), it includes
    the bitwise comparison of every field with the reference one (``reference_equal`` of
    ``reference_fields``), as in the reported stage wall time.
    ``pairs_compute_sum_s``: the sum of the per-pair registration times the script writes
    (timing.csv: each pair from the masked MIND-SSC to the field in host memory, synchronized,
    reads and writes excluded).
    ``gpu_peak_gib``: the largest per-pair torch peak.

Summary (``summary.csv``): wall, build and transform times as the median over repetitions with
[min, max]. For the transform, the median over repetitions per volume, then the median and
[min, max] over the volumes. Memory as the maximum over repetitions (device memory in
GiB = MiB / 1024).
"""
from __future__ import annotations

from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
import sys
for path in (ROOT, ROOT / "reproducibility"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import csv
import json
import os
import statistics
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional

REPRO = ROOT / "reproducibility"

GIB = float(2 ** 30)


# ── Measurement helpers ───────────────────────────────────────


def host_peak_reset() -> None:
    """Reset the process's peak resident memory (VmHWM) to its current value (Linux)."""
    try:
        Path("/proc/self/clear_refs").write_text("5")
    except OSError:
        pass


def host_vmhwm_gib() -> Optional[float]:
    """The process's peak resident memory in GiB, or None."""
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) * 1024 / GIB
    return None


class DeviceSampler:
    """The peak used memory (MiB) of one GPU, by nvidia-smi, while a stage runs.

    Args:
        interval: seconds between two polls.
    """

    def __init__(self, interval: float):
        self.interval, self.peak, self._stop = interval, 0.0, threading.Event()
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip() or "0"
        self.query = [
            "nvidia-smi",
            "-i",
            visible,
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
        ]

    def poll(self) -> None:
        try:
            out = subprocess.run(
                self.query,
                capture_output=True,
                text=True,
                timeout=10,
            ).stdout.strip()
            self.peak = max(self.peak, float(out.splitlines()[0]))
        except (OSError, ValueError, IndexError, subprocess.SubprocessError):
            pass

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            self.poll()

    def __enter__(self):
        self.poll()
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()
        self.poll()


def _sync():
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _reset_torch_peaks():
    import torch
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def _torch_peaks() -> Dict[str, float]:
    import torch
    if not torch.cuda.is_available():
        return {"gpu_alloc_peak_gib": 0.0, "gpu_reserved_peak_gib": 0.0}
    return {
        "gpu_alloc_peak_gib": torch.cuda.max_memory_allocated() / GIB,
        "gpu_reserved_peak_gib": torch.cuda.max_memory_reserved() / GIB,
    }


def _fit_script():
    import importlib.util
    spec = importlib.util.spec_from_file_location("fit_script", REPRO / "scripts/fitting/fit.py")
    fit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fit)
    return fit


def _resolve(fit, conf: Dict[str, Any], experiment: str):
    """The resolved settings of one experiment of a parsed fitting config."""
    for name, cfg, out_root in fit.parse_experiments(conf):
        if name == experiment:
            return cfg, out_root
    raise KeyError(f"no experiment {experiment!r}")


def _experiment(config: str, experiment: str):
    fit = _fit_script()
    return (fit, *_resolve(fit, fit.load_yaml_config(str(REPRO / config)), experiment))


def _same(a, b) -> bool:
    """Bitwise equality of two saved states: nested dicts or lists of tensors, arrays and values."""
    import numpy as np
    import torch
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return (
            isinstance(b, (list, tuple))
            and len(a) == len(b)
            and all(_same(x, y) for x, y in zip(a, b))
        )
    if isinstance(a, torch.Tensor):
        return (
            isinstance(b, torch.Tensor)
            and a.dtype == b.dtype
            and a.shape == b.shape
            and torch.equal(a.cpu(), b.cpu())
        )
    if isinstance(a, np.ndarray):
        return (
            isinstance(b, np.ndarray)
            and a.dtype == b.dtype
            and a.shape == b.shape
            and a.tobytes() == b.tobytes()
        )
    return a == b


def _sha256(x) -> str:
    """sha256 of an array's dtype, shape and bytes."""
    import hashlib
    import numpy as np
    a = np.ascontiguousarray(x)
    h = hashlib.sha256(f"{a.dtype.str}{a.shape}".encode())
    h.update(memoryview(a).cast("B"))
    return h.hexdigest()


# ── Stages, each in its own process ───────────────────────────


class _Clock:
    """Exclusive time per phase, synchronized at every boundary."""

    def __init__(self):
        self.seconds: Dict[str, float] = {}

    def wrap(self, name: str, fn):
        def run(*a, **kw):
            _sync()
            t0 = time.perf_counter()
            try:
                return fn(*a, **kw)
            finally:
                _sync()
                self.seconds[name] = self.seconds.get(name, 0.0) + time.perf_counter() - t0
        return run


class _TimedEncoder:
    """An encoder whose calls are timed. Every other attribute is the encoder's."""

    def __init__(self, encoder, clock: _Clock):
        self._encoder, self._call = encoder, clock.wrap("encoder", encoder.__call__)

    def __call__(self, *a, **kw):
        return self._call(*a, **kw)

    def __getattr__(self, name):
        return getattr(self._encoder, name)


def stage_fit(args: Dict[str, Any]) -> Dict[str, Any]:
    """One timed fit.

    Args:
        args: ``config``, ``experiment``, ``out``, and optional ``profile`` and ``reference``.

    Returns:
        The fit's record (see the module docstring).
    """
    import voxcor
    from src.model.family import fit_with_moments
    fit = _fit_script()
    # The file read. Resolving it is part of the build.
    conf = fit.load_yaml_config(str(REPRO / args["config"]))
    out = Path(args["out"])
    out.mkdir(parents=True, exist_ok=True)

    _sync()
    _reset_torch_peaks()
    host_peak_reset()
    t0 = time.perf_counter()
    cfg, _ = _resolve(fit, conf, args["experiment"])
    encoder = fit.build_encoder(cfg["encoder"], cfg["axcodes"], cfg.get("device"))
    model = voxcor.VoxCor(
        encoder,
        cfg.get("scale") or 0,
        dim=cfg["dim"],
        shrink=cfg["shrink"],
        mask=cfg["mask"],
        device=cfg.get("device"),
    )
    model.triplanar = fit.encoder_triplanar(encoder, cfg.get("scale"), cfg.get("device"))
    _sync()
    build = time.perf_counter() - t0

    clock = None
    if args.get("profile"):
        clock = _Clock()
        model.triplanar.encoder = _TimedEncoder(model.triplanar.encoder, clock)
        import src.model.family as family
        family.pair_cells = clock.wrap("token_pairing", family.pair_cells)
        family.RCCA.add_first = clock.wrap("accumulation", family.RCCA.add_first)
        family.RCCA.add_second = clock.wrap("accumulation", family.RCCA.add_second)
        family.RCCA.solve = clock.wrap("solve", family.RCCA.solve)

    ds = fit.open_dataset(cfg["dataset"])
    pairs = fit.voxcor_pairs(cfg, ds, fit.paired_cases(cfg, ds), encoder)
    moments = fit_with_moments(model, pairs)
    model.save_pt(str(out / "projection.pt"))
    _sync()
    wall = time.perf_counter() - t0

    rec = {
        "wall_s": wall,
        "build_s": build,
        "fit_after_build_s": wall - build,
        **_torch_peaks(),
        "host_vmhwm_gib": host_vmhwm_gib(),
        "n_correspondences": moments["n"],
    }
    if args.get("reference"):
        # Untimed, after the fit: the reference projection, bitwise.
        import torch
        load = lambda p: torch.load(str(p), map_location="cpu", weights_only=False)
        rec["reference_bitwise"] = _same(
            load(out / "projection.pt"),
            load(REPRO / args["reference"]),
        )
    if clock is not None:
        s = clock.seconds
        rec.update(
            {
                "profile_wall_s": wall,
                "encoder_total_s": s.get("encoder", 0.0),
                "token_pairing_s": s.get("token_pairing", 0.0),
                "accumulation_total_s": s.get("accumulation", 0.0),
                "solve_s": s.get("solve", 0.0),
            }
        )
    return rec


def stage_transform(args: Dict[str, Any]) -> Dict[str, Any]:
    """The timed transforms of one configuration.

    Args:
        args: ``dataset``, ``volumes``, ``projection``, ``encoder``, ``family``, ``repeats``, and
            optional ``axcodes``, ``save_descriptors`` and ``reference``.

    Returns:
        The stage's record, with one row per volume and pass in ``runs``.
    """
    import numpy as np
    from src.model import get_descriptor
    fit = _fit_script()
    ds = fit.open_dataset(args["dataset"])
    volumes = select_volumes(ds, args["volumes"])

    _sync()
    t0 = time.perf_counter()
    desc = get_descriptor(
        {
            "name": "voxcor",
            "projection": args["projection"],
            "encoder": args["encoder"],
            "family": args["family"],
            **({"axcodes": args["axcodes"]} if "axcodes" in args else {}),
        }
    )
    _sync()
    load = time.perf_counter() - t0

    # One untimed warm-up per volume shape.
    seen = set()
    for case, mod in volumes:
        item = ds.load(case, mod)
        if item["volume"].shape not in seen:
            desc(item["volume"], mod)
            seen.add(item["volume"].shape)

    host_peak_reset()
    runs = []
    n = len(volumes)
    for r in range(int(args["repeats"])):
        for k in range(n):
            # Rotated order.
            case, mod = volumes[(k + r) % n]
            _sync()
            _reset_torch_peaks()
            t0 = time.perf_counter()
            item = ds.load(case, mod)
            read = time.perf_counter() - t0
            z = np.asarray(desc(item["volume"], mod), dtype=np.float32)
            _sync()
            wall = time.perf_counter() - t0
            # Hashed after the timer.
            runs.append(
                {
                    "vid": case,
                    "modality": mod,
                    "run": r,
                    "wall_s": wall,
                    "read_s": read,
                    "compute_s": wall - read,
                    **_torch_peaks(),
                    "sha256": _sha256(z),
                }
            )
            if r == 0 and args.get("save_descriptors"):
                Path(REPRO / args["save_descriptors"]).mkdir(parents=True, exist_ok=True)
                np.save(REPRO / args["save_descriptors"] / f"{case}.npy", z)
            del z

    rec = {"load_s": load, "host_vmhwm_gib": host_vmhwm_gib(), "runs": runs}
    digests = {}
    for x in runs:
        digests.setdefault(x["vid"], set()).add(x["sha256"])
    rec["repeats_identical"] = all(len(d) == 1 for d in digests.values())
    if args.get("reference"):
        # Untimed, after all passes: the reference descriptors, bitwise.
        rec["reference_bitwise"] = all(
            d == {_sha256(np.load(REPRO / args["reference"] / f"{v}.npy"))}
            for v, d in digests.items()
        )
    return rec


def select_volumes(ds, spec) -> List[tuple]:
    """The transform volumes.

    Args:
        ds: the dataset.
        spec: a list of {case_id, modality}, or {role, count}: every modality of the first count
            subjects of a split role (for cohorts whose subject ids are not distributed).

    Returns:
        (case_id, modality) per volume.
    """
    if isinstance(spec, dict):
        subjects: Dict[str, List[tuple]] = {}
        for c in ds.cases(spec["role"]):
            subjects.setdefault(str(c["subject"]), []).extend(
                (c["case_id"], m) for m in c["modalities"]
            )
        return [v for s in list(subjects)[:int(spec["count"])] for v in subjects[s]]
    return [(v["case_id"], v["modality"]) for v in spec]


STAGES = {"fit": stage_fit, "transform": stage_transform}


def child(kind: str, args_file: str, out_file: str) -> None:
    args = json.loads(Path(args_file).read_text())
    Path(out_file).write_text(json.dumps(STAGES[kind](args)))


def run_stage(
    kind: str,
    args: Dict[str, Any],
    work: Path,
    tag: str,
    interval: float,
) -> Dict[str, Any]:
    """One stage in a fresh process, with the device memory sampled over its lifetime."""
    a = work / f"{tag}.args.json"
    o = work / f"{tag}.out.json"
    a.write_text(json.dumps(args))
    t0 = time.perf_counter()
    with DeviceSampler(interval) as gpu:
        subprocess.run(
            [sys.executable, "-B", str(Path(__file__).resolve()), "--child", kind, str(a), str(o)],
            check=True,
            cwd=str(REPRO),
        )
    rec = json.loads(o.read_text())
    rec.update(
        {
            "gpu_device_peak_mib_1s": gpu.peak,
            "stage_process_wall_s": time.perf_counter() - t0,
        }
    )
    return rec


def correspondences_child(script: str, config: str, reference: str = "") -> None:
    """The timed correspondence process.

    It runs the registration script. With a reference folder of fields, it then compares every
    written field with the reference one, bitwise, and writes the result to reference_check.json.
    """
    import runpy
    import numpy as np
    from scripts.utils import load_yaml_config
    sys.argv = [script, config]
    runpy.run_path(str(REPRO / script), run_name="__main__")
    if reference:
        out = REPRO / load_yaml_config(config)["__output_dir__"]
        fields = sorted(out.glob("*.npy"))
        same = {
            f.name: _sha256(np.load(f)) == _sha256(np.load(REPRO / reference / f.name))
            for f in fields
        }
        (out / "reference_check.json").write_text(json.dumps(same))


def run_correspondences(
    script: str,
    config: str,
    out: Path,
    interval: float,
    reference: str = "",
) -> Dict[str, Any]:
    """One generation of the fitting correspondences in a fresh process.

    The fields go to their own folder ``out``, by a copy of ``config`` with only ``__output_dir__``
    changed. The script skips pairs whose field exists, so every repetition starts empty. The
    script's per-pair table ``timing.csv`` is read there. With ``reference`` (a folder of fields),
    the process also compares every field with the reference one, bitwise, inside the timed wall.

    Args:
        script: the registration script, relative to reproducibility/.
        config: its config, relative to reproducibility/.
        out: the output folder; it must not exist.
        interval: seconds between two device-memory polls.
        reference: a folder of reference fields, or "".

    Returns:
        The repetition's record (see the module docstring).
    """
    import yaml
    settings = yaml.safe_load(open(REPRO / config))
    settings["__output_dir__"] = str(out.resolve())
    out.mkdir(parents=True, exist_ok=False)
    cfg = out.parent / f"{out.name}.yaml"
    cfg.write_text(yaml.safe_dump(settings, sort_keys=False))

    t0 = time.perf_counter()
    with DeviceSampler(interval) as gpu:
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(Path(__file__).resolve()),
                "--correspondences",
                script,
                str(cfg),
                reference,
            ],
            check=True,
            cwd=str(REPRO),
        )
    rec = {"stage_wall_s": time.perf_counter() - t0, "gpu_device_peak_mib_1s": gpu.peak}

    if reference:
        same = json.loads((out / "reference_check.json").read_text())
        rec.update({"reference_fields": len(same), "reference_equal": sum(same.values())})
    rows = read_csv(out / "timing.csv")
    if rows:
        peaks = [
            float(r["gpu_peak_gib"])
            for r in rows
            if r.get("gpu_peak_gib") not in (None, "", "nan", "NaN")
        ]
        rec.update(
            {
                "pairs": len(rows),
                "pairs_compute_sum_s": sum(float(r["seconds"]) for r in rows),
                "gpu_peak_gib": max(peaks) if peaks else "",
            }
        )
    return rec


# ── Tables and summary ────────────────────────────────────────


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def read_csv(path: Path) -> List[Dict[str, str]]:
    return list(csv.DictReader(open(path))) if path.exists() else []


def med_range(xs: List[float]) -> Dict[str, float]:
    return {"median": statistics.median(xs), "min": min(xs), "max": max(xs)}


def summarize(out: Path) -> List[Dict[str, Any]]:
    """The reported values from the run tables.

    The run tables are fitting_runs.csv, fitting_profile.csv, transform_runs.csv,
    transform_stage.csv and correspondence_runs.csv.

    Args:
        out: the folder of the run tables; summary.csv is written there.

    Returns:
        One row per reported value.
    """
    rows: List[Dict[str, Any]] = []

    def add(metric, unit, conf, v):
        rows.append(
            {
                "metric": metric,
                "unit": unit,
                "configuration": conf,
                **(v if isinstance(v, dict) else {"value": v}),
            }
        )

    fr = read_csv(out / "fitting_runs.csv")
    for c in dict.fromkeys(r["configuration"] for r in fr):
        rs = [r for r in fr if r["configuration"] == c]
        f = lambda k: [float(r[k]) for r in rs]
        add("fitting wall time", "s", c, med_range(f("wall_s")))
        add("fitting build time", "s", c, statistics.median(f("build_s")))
        add("fitting GPU peak allocated", "GiB", c, max(f("gpu_alloc_peak_gib")))
        add("fitting GPU peak reserved", "GiB", c, max(f("gpu_reserved_peak_gib")))
        add("fitting GPU device peak", "GiB", c, max(f("gpu_device_peak_mib_1s")) / 1024)
        add("fitting host peak", "GiB", c, max(f("host_vmhwm_gib")))
        add("fitting correspondences", "cells", c, int(float(rs[0]["n_correspondences"])))

    for r in read_csv(out / "fitting_profile.csv"):
        for k, name in (
            ("encoder_total_s", "profiled encoder time"),
            ("token_pairing_s", "profiled pairing time"),
            ("accumulation_total_s", "profiled moment passes"),
            ("solve_s", "profiled solve"),
        ):
            # No pairing phase on an aligned (brain) grid.
            if r.get(k) not in (None, ""):
                add(name, "s", r["configuration"], float(r[k]))

    tr = read_csv(out / "transform_runs.csv")
    ts = {r["configuration"]: r for r in read_csv(out / "transform_stage.csv")}
    for c in dict.fromkeys(r["configuration"] for r in tr):
        rs = [r for r in tr if r["configuration"] == c]
        vols = list(dict.fromkeys(r["vid"] + "/" + r["modality"] for r in rs))
        per = lambda k: [
            statistics.median(float(r[k]) for r in rs if r["vid"] + "/" + r["modality"] == v)
            for v in vols
        ]
        add("transform wall time per volume", "s", c, med_range(per("wall_s")))
        add("transform compute time per volume", "s", c, statistics.median(per("compute_s")))
        add(
            "transform GPU peak allocated",
            "GiB",
            c,
            max(float(r["gpu_alloc_peak_gib"]) for r in rs),
        )
        add(
            "transform GPU peak reserved",
            "GiB",
            c,
            max(float(r["gpu_reserved_peak_gib"]) for r in rs),
        )
        if c in ts:
            add("transform load time", "s", c, float(ts[c]["load_s"]))
            add(
                "transform GPU device peak",
                "GiB",
                c,
                float(ts[c]["gpu_device_peak_mib_1s"]) / 1024,
            )
            add("transform host peak", "GiB", c, float(ts[c]["host_vmhwm_gib"]))

    cr = read_csv(out / "correspondence_runs.csv")
    if cr:
        add(
            "correspondence wall time",
            "s",
            "correspondences",
            med_range([float(r["stage_wall_s"]) for r in cr]),
        )
        add(
            "correspondence GPU device peak",
            "GiB",
            "correspondences",
            max(float(r["gpu_device_peak_mib_1s"]) for r in cr) / 1024,
        )
        if all(r.get("pairs_compute_sum_s") not in (None, "") for r in cr):
            add(
                "correspondence pair time sum",
                "s",
                "correspondences",
                med_range([float(r["pairs_compute_sum_s"]) for r in cr]),
            )
            peaks = [
                float(r["gpu_peak_gib"])
                for r in cr
                if r.get("gpu_peak_gib") not in (None, "")
            ]
            if peaks:
                add("correspondence GPU peak allocated", "GiB", "correspondences", max(peaks))

    write_csv(out / "summary.csv", rows)
    return rows


# ── Driver ────────────────────────────────────────────────────


def main(config_path: str) -> None:
    """Run every stage of a benchmark config, then summarize."""
    from scripts.utils import load_yaml_config
    cfg = load_yaml_config(config_path)
    out = Path(cfg["__output_dir__"])
    work = out / "stages"
    work.mkdir(parents=True, exist_ok=True)
    reps = int(cfg.get("repeats", 3))
    interval = float(cfg.get("sampler_interval_s", 1.0))

    if cfg.get("cache_warmup", True):
        # Read every input once, untimed: warm-cache times.
        fit = _fit_script()
        for conf in cfg.get("fits", {}).values():
            f, c, _ = _experiment(conf["config"], conf["experiment"])
            ds = f.open_dataset(c["dataset"])
            f.voxcor_pairs(c, ds, f.paired_cases(c, ds))
        for t in cfg.get("transforms", {}).values():
            ds = fit.open_dataset(t["dataset"])
            for case, mod in select_volumes(ds, t["volumes"]):
                ds.load(case, mod)

    corr = cfg.get("correspondences")
    if corr:
        rows = []
        for r in range(reps):
            rows.append(
                {
                    "repeat": r,
                    **run_correspondences(
                        corr["script"],
                        corr["config"],
                        work / f"correspondences{r}",
                        interval,
                        corr.get("reference") or "",
                    ),
                }
            )
            write_csv(out / "correspondence_runs.csv", rows)

    fits = cfg.get("fits", {})
    rows = []
    for r in range(reps):
        order = list(fits) if r % 2 == 0 else list(fits)[::-1]
        for c in order:
            rec = run_stage(
                "fit",
                {**fits[c], "out": str(work / f"{c}_fit{r}")},
                work,
                f"{c}_fit{r}",
                interval,
            )
            rows.append({"configuration": c, "repeat": r, **rec})
            write_csv(out / "fitting_runs.csv", rows)
    if cfg.get("profile", True):
        prof = []
        for c in fits:
            rec = run_stage(
                "fit",
                {**fits[c], "out": str(work / f"{c}_profile"), "profile": True},
                work,
                f"{c}_profile",
                interval,
            )
            prof.append({"configuration": c, **rec})
            write_csv(out / "fitting_profile.csv", prof)

    runs = []
    stage = []
    for c, t in cfg.get("transforms", {}).items():
        rec = run_stage("transform", {**t, "repeats": reps}, work, f"{c}_transform", interval)
        runs += [{"configuration": c, **x} for x in rec.pop("runs")]
        stage.append({"configuration": c, **rec})
        write_csv(out / "transform_runs.csv", runs)
        write_csv(out / "transform_stage.csv", stage)
    for row in summarize(out):
        print(row, flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--child":
        child(*sys.argv[2:])
    elif len(sys.argv) == 5 and sys.argv[1] == "--correspondences":
        correspondences_child(*sys.argv[2:])
    elif len(sys.argv) == 3 and sys.argv[1] == "--summarize":
        summarize(Path(sys.argv[2]))
    elif len(sys.argv) == 2:
        main(sys.argv[1])
    else:
        sys.exit(
            "usage: python scripts/compute/benchmark.py <config.yaml> | --summarize <output_dir>"
        )
