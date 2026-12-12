"""Pre-fitted built-in TemperatureScaler calibration bundles shipped with laya-as-judge.

Provides ready-to-load JSON calibrator bundles for local hardware profiles and
standalone decision encoders (e.g. ``rtx-16gb``, ``rtx-16gb-glide``, ``edge-6gb``,
``workstation-24gb-clef``, ``vllm-systemone``, ``laya-421m``, ``vega-u``).

Every bundle conforms 100% to :meth:`laya_as_judge.calibration.TemperatureScaler.load`
and carries explicit ``provenance``, ``source_dataset``, and ``calibrated_ece``
metadata alongside the fitted temperature parameters.
"""

from __future__ import annotations

from importlib import resources
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping

from ..calibration import TemperatureScaler

_CALIBRATORS_DIR = Path(__file__).resolve().parent


def _normalize_calibrator_name(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Calibrator name must be a non-empty string.")
    key = name.strip().lower()
    if key.endswith(".json"):
        key = key[:-5]
    if "/" in key or "\\" in key or ".." in key or not key:
        raise ValueError(f"Invalid built-in calibrator name: {name!r}")
    return key


def list_builtin_calibrators() -> List[str]:
    """Return sorted names of all shipped built-in TemperatureScaler bundles."""
    names: set[str] = set()
    try:
        pkg_files = resources.files(__package__)
        for entry in pkg_files.iterdir():
            if entry.name.endswith(".json"):
                names.add(entry.name[:-5])
    except Exception:
        pass

    if not names and _CALIBRATORS_DIR.is_dir():
        for p in _CALIBRATORS_DIR.glob("*.json"):
            if p.is_file():
                names.add(p.stem)

    return sorted(names)


def get_builtin_calibrator_path(name: str) -> Path:
    """Return the concrete filesystem Path for a shipped built-in calibrator JSON bundle.

    Args:
        name: Built-in calibrator name (with or without ``.json`` suffix, case-insensitive).

    Raises:
        ValueError: If ``name`` is invalid or does not match a shipped calibrator.
    """
    key = _normalize_calibrator_name(name)
    available = list_builtin_calibrators()
    if key not in available:
        valid = ", ".join(available)
        raise ValueError(f"Unknown built-in calibrator '{name}'; expected one of: {valid}")
    path = _CALIBRATORS_DIR / f"{key}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Built-in calibrator file not found on disk: {path}")
    return path


def get_builtin_calibrator_metadata(name: str) -> Dict[str, Any]:
    """Return the raw JSON dictionary (parameters + provenance metadata) for a built-in calibrator."""
    key = _normalize_calibrator_name(name)
    available = list_builtin_calibrators()
    if key not in available:
        valid = ", ".join(available)
        raise ValueError(f"Unknown built-in calibrator '{name}'; expected one of: {valid}")

    try:
        raw_text = resources.files(__package__).joinpath(f"{key}.json").read_text(encoding="utf-8")
    except Exception:
        raw_text = get_builtin_calibrator_path(key).read_text(encoding="utf-8")

    data = json.loads(raw_text)
    if not isinstance(data, Mapping):
        raise ValueError(f"Expected JSON object in built-in calibrator '{key}.json'")
    return dict(data)


def load_builtin_calibrator(name: str) -> TemperatureScaler:
    """Load a shipped built-in calibrator as a :class:`~laya_as_judge.calibration.TemperatureScaler`.

    Uses :meth:`TemperatureScaler.load` when the package is installed unpacked on disk,
    with an :mod:`importlib.resources` + :meth:`TemperatureScaler.from_dict` fallback for
    zipped distributions.
    """
    key = _normalize_calibrator_name(name)
    available = list_builtin_calibrators()
    if key not in available:
        valid = ", ".join(available)
        raise ValueError(f"Unknown built-in calibrator '{name}'; expected one of: {valid}")

    disk_path = _CALIBRATORS_DIR / f"{key}.json"
    if disk_path.is_file():
        return TemperatureScaler.load(disk_path)

    data = get_builtin_calibrator_metadata(key)
    return TemperatureScaler.from_dict(data)


__all__ = [
    "list_builtin_calibrators",
    "get_builtin_calibrator_path",
    "get_builtin_calibrator_metadata",
    "load_builtin_calibrator",
]
