"""Geometric calibration utilities for CrossSafe (Phase 3)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml

CalibrationConfidence = Literal["none", "estimated", "measured"]


@dataclass(frozen=True)
class CalibrationInfo:
    """Pixel-to-meter calibration metadata with explicit confidence level."""

    confidence: CalibrationConfidence = "none"
    pixels_per_meter: float | None = None
    notes: str = "TTC disabled when pixels_per_meter is null."

    @classmethod
    def from_yaml(cls, path: str | Path) -> "CalibrationInfo":
        """Load calibration settings from camera YAML configuration."""
        cfg_path = Path(path)
        if not cfg_path.exists():
            raise FileNotFoundError(f"Camera config not found: {cfg_path}")
        with cfg_path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        cal = data.get("calibration", {})
        raw_ppm = cal.get("pixels_per_meter")
        ppm = float(raw_ppm) if raw_ppm is not None else None
        conf = str(cal.get("confidence", "none")).lower()
        if conf not in ("none", "estimated", "measured"):
            conf = "none"
        return cls(
            confidence=conf,  # type: ignore[arg-type]
            pixels_per_meter=ppm,
            notes=str(cal.get("notes", "")),
        )

    def save_yaml(self, path: str | Path) -> None:
        """Persist calibration settings into camera YAML while preserving ROI geometry."""
        cfg_path = Path(path)
        existing: dict = {}
        if cfg_path.exists():
            with cfg_path.open("r", encoding="utf-8") as f:
                existing = yaml.safe_load(f) or {}

        existing["calibration"] = {
            "confidence": self.confidence,
            "pixels_per_meter": self.pixels_per_meter,
            "notes": self.notes,
        }
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        with cfg_path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(existing, f, sort_keys=False, allow_unicode=True)


def estimate_pixels_per_meter(
    pixel_span: float, real_span_meters: float = 1.8
) -> CalibrationInfo:
    """Estimate pixel-to-meter scale from a known reference object width."""
    if pixel_span <= 0 or real_span_meters <= 0:
        raise ValueError("pixel_span and real_span_meters must be positive.")
    ppm = float(pixel_span) / float(real_span_meters)
    return CalibrationInfo(
        confidence="estimated",
        pixels_per_meter=round(ppm, 3),
        notes=f"Estimated from {pixel_span:.1f}px / {real_span_meters:.2f}m.",
    )


def pixels_to_meters(
    distance_px: float, calibration: CalibrationInfo
) -> float | None:
    """Convert pixels to meters only when valid calibration is available."""
    if calibration.pixels_per_meter is None or calibration.pixels_per_meter <= 0:
        return None
    return float(distance_px) / calibration.pixels_per_meter


def is_ttc_enabled(calibration: CalibrationInfo) -> bool:
    """Return True only if calibration allows conditional TTC calculation."""
    return (
        calibration.confidence in ("estimated", "measured")
        and calibration.pixels_per_meter is not None
        and calibration.pixels_per_meter > 0
    )
