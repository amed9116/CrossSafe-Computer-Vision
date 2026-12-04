"""ROI polygon, approach zone, and stop-line geometry utilities (Phase 3)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import yaml

Point2D = tuple[float, float]


@dataclass
class CrosswalkGeometry:
    """Normalized camera geometry for a fixed-camera crosswalk scene."""

    camera_id: str = "camera_01"
    crosswalk_roi: list[Point2D] = field(default_factory=list)
    approach_zone: list[Point2D] = field(default_factory=list)
    stop_line: list[Point2D] = field(default_factory=list)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "CrosswalkGeometry":
        """Load normalized geometry from a camera YAML configuration."""
        cfg_path = Path(path)
        if not cfg_path.exists():
            raise FileNotFoundError(f"Camera config not found: {cfg_path}")
        with cfg_path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        cam = data.get("camera", {})
        return cls(
            camera_id=str(cam.get("id", "camera_01")),
            crosswalk_roi=[(float(p[0]), float(p[1])) for p in cam.get("crosswalk_roi", [])],
            approach_zone=[(float(p[0]), float(p[1])) for p in cam.get("approach_zone", [])],
            stop_line=[(float(p[0]), float(p[1])) for p in cam.get("stop_line", [])],
        )

    def save_yaml(self, path: str | Path) -> None:
        """Persist normalized geometry into camera YAML while preserving calibration."""
        cfg_path = Path(path)
        existing: dict = {}
        if cfg_path.exists():
            with cfg_path.open("r", encoding="utf-8") as f:
                existing = yaml.safe_load(f) or {}

        cam = existing.setdefault("camera", {})
        cam["id"] = self.camera_id
        cam["crosswalk_roi"] = [[round(x, 4), round(y, 4)] for x, y in self.crosswalk_roi]
        cam["approach_zone"] = [[round(x, 4), round(y, 4)] for x, y in self.approach_zone]
        cam["stop_line"] = [[round(x, 4), round(y, 4)] for x, y in self.stop_line]

        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        with cfg_path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(existing, f, sort_keys=False, allow_unicode=True)

    def crosswalk_px(self, width: int, height: int) -> list[tuple[int, int]]:
        """Return crosswalk ROI polygon scaled to pixel coordinates."""
        return to_pixels(self.crosswalk_roi, width, height)

    def approach_px(self, width: int, height: int) -> list[tuple[int, int]]:
        """Return vehicle approach zone polygon scaled to pixel coordinates."""
        return to_pixels(self.approach_zone, width, height)

    def stop_line_px(self, width: int, height: int) -> list[tuple[int, int]]:
        """Return stop line endpoints scaled to pixel coordinates."""
        return to_pixels(self.stop_line, width, height)


def to_pixels(
    norm_points: Sequence[Point2D], width: int, height: int
) -> list[tuple[int, int]]:
    """Convert normalized [0, 1] coordinates to integer pixel coordinates."""
    return [(int(round(x * width)), int(round(y * height))) for x, y in norm_points]


def to_normalized(
    px_points: Sequence[tuple[int | float, int | float]], width: int, height: int
) -> list[Point2D]:
    """Convert pixel coordinates to normalized [0, 1] coordinates."""
    if width <= 0 or height <= 0:
        raise ValueError("Image width and height must be positive.")
    return [
        (max(0.0, min(1.0, float(x) / width)), max(0.0, min(1.0, float(y) / height)))
        for x, y in px_points
    ]


def point_in_polygon(
    point: tuple[float, float], polygon: Sequence[tuple[float | int, float | int]]
) -> bool:
    """Return True if point lies inside or on the boundary of polygon."""
    if len(polygon) < 3:
        return False
    poly_arr = np.array(polygon, dtype=np.float32).reshape((-1, 1, 2))
    dist = cv2.pointPolygonTest(poly_arr, (float(point[0]), float(point[1])), False)
    return dist >= 0.0


def _ccw(a: Point2D, b: Point2D, c: Point2D) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _on_segment(a: Point2D, b: Point2D, p: Point2D) -> bool:
    return (
        min(a[0], b[0]) - 1e-9 <= p[0] <= max(a[0], b[0]) + 1e-9
        and min(a[1], b[1]) - 1e-9 <= p[1] <= max(a[1], b[1]) + 1e-9
    )


def segments_intersect(p1: Point2D, p2: Point2D, q1: Point2D, q2: Point2D) -> bool:
    """Return True if closed line segments p1-p2 and q1-q2 intersect."""
    d1 = _ccw(q1, q2, p1)
    d2 = _ccw(q1, q2, p2)
    d3 = _ccw(p1, p2, q1)
    d4 = _ccw(p1, p2, q2)

    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and (
        (d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)
    ):
        return True

    if abs(d1) <= 1e-9 and _on_segment(q1, q2, p1):
        return True
    if abs(d2) <= 1e-9 and _on_segment(q1, q2, p2):
        return True
    if abs(d3) <= 1e-9 and _on_segment(p1, p2, q1):
        return True
    if abs(d4) <= 1e-9 and _on_segment(p1, p2, q2):
        return True
    return False


def segment_intersects_polygon(
    p1: Point2D, p2: Point2D, polygon: Sequence[Point2D]
) -> bool:
    """Return True if segment p1-p2 lies inside or crosses any edge of polygon."""
    if len(polygon) < 3:
        return False
    if point_in_polygon(p1, polygon) or point_in_polygon(p2, polygon):
        return True
    n = len(polygon)
    for i in range(n):
        q1 = (float(polygon[i][0]), float(polygon[i][1]))
        q2 = (float(polygon[(i + 1) % n][0]), float(polygon[(i + 1) % n][1]))
        if segments_intersect(p1, p2, q1, q2):
            return True
    return False


def draw_geometry(frame: np.ndarray, geometry: CrosswalkGeometry) -> np.ndarray:
    """Overlay crosswalk ROI, approach zone, and stop line onto a BGR frame."""
    out = frame.copy()
    h, w = out.shape[:2]

    approach = geometry.approach_px(w, h)
    if len(approach) >= 3:
        pts = np.array(approach, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(out, [pts], True, (0, 200, 255), 2)
        cv2.putText(
            out,
            "APPROACH",
            approach[0],
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 200, 255),
            2,
            cv2.LINE_AA,
        )

    crosswalk = geometry.crosswalk_px(w, h)
    if len(crosswalk) >= 3:
        pts = np.array(crosswalk, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(out, [pts], True, (0, 0, 255), 2)
        cv2.putText(
            out,
            "CROSSWALK ROI",
            crosswalk[0],
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

    stop = geometry.stop_line_px(w, h)
    if len(stop) >= 2:
        cv2.line(out, stop[0], stop[1], (255, 0, 255), 3)
        cv2.putText(
            out,
            "STOP LINE",
            stop[0],
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 0, 255),
            2,
            cv2.LINE_AA,
        )
    return out
