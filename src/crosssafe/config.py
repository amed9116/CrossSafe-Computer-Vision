"""YAML configuration loading utilities for CrossSafe."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file and return a dictionary."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Config file not found: {file_path}")
    with file_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in config {file_path}, got {type(data).__name__}")
    return data


def resolve_camera_config_path(source: str | Path, configs_dir: Path) -> Path:
    """Resolve a dedicated camera YAML path per video source, with fallback to camera_01.yaml."""
    src_str = str(source).strip()
    if src_str.isdigit() or src_str.lower().startswith(("rtsp://", "http://", "https://")):
        return configs_dir / "camera_01.yaml"

    stem = Path(src_str).stem
    safe_stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", stem).strip("_") or "camera_01"
    return configs_dir / "cameras" / f"{safe_stem}.yaml"
