"""Tiny YAML config loader with a fallback message if PyYAML is missing."""
from __future__ import annotations

import importlib.util
from pathlib import Path


def load_yaml(path: str | Path) -> dict:
    """Load a YAML file into a plain dict."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    try:
        import yaml  # type: ignore
    except ImportError as exc:  # pragma: no cover - only when deps are missing
        raise SystemExit(
            "PyYAML is required: pip install -r requirements.txt"
        ) from exc
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a mapping at the top level")
    return data
