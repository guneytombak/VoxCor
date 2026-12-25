"""YAML configuration files of the scripts.

A configuration is one mapping. Two reserved keys configure the run as a whole:

  - ``__output_dir__``: the directory under which every experiment writes its outputs.
  - ``__otherwise__``: the default values inherited by every experiment.

Every other key is an experiment that overrides the defaults. The string ``"__none__"`` is
converted to ``None``.
"""
from __future__ import annotations

from typing import Any, Dict, Iterator, Tuple

import yaml


def _deep_none(obj: Any) -> Any:
    """Recursively replace the string "__none__" with None."""
    if isinstance(obj, dict):
        return {k: _deep_none(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_deep_none(v) for v in obj]
    return None if isinstance(obj, str) and obj == "__none__" else obj


def load_yaml_config(path: str) -> Dict[str, Any]:
    """Read a YAML configuration file.

    Args:
        path: the file to read.

    Returns:
        The mapping of the file, with every "__none__" replaced by None.
    """
    with open(path) as f:
        return _deep_none(yaml.safe_load(f))


def parse_experiments(
    config: Dict[str, Any],
) -> Iterator[Tuple[str, Dict[str, Any], str]]:
    """Go through the experiments of a configuration.

    Args:
        config: a configuration read by :func:`load_yaml_config`.

    Yields:
        The name of the experiment, its settings merged over the defaults, and the output
        directory.
    """
    for name, settings in config.items():
        if not (name.startswith("__") and name.endswith("__")):
            yield (
                name,
                {**config.get("__otherwise__", {}), **(settings or {})},
                config["__output_dir__"],
            )
