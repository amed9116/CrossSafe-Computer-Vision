"""Unit tests for Phase 3 ROI geometry and calibration."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from crosssafe.geometry.calibration import (
    CalibrationInfo,
    estimate_pixels_per_meter,
    is_ttc_enabled,
    pixels_to_meters,
)
from crosssafe.geometry.roi import (
    CrosswalkGeometry,
    draw_geometry,
    point_in_polygon,
    segment_intersects_polygon,
    segments_intersect,
    to_normalized,
    to_pixels,
)


def test_point_in_polygon_inside_outside_edge() -> None:
    square = [(100, 100), (200, 100), (200, 200), (100, 200)]
    assert point_in_polygon((150, 150), square) is True
    assert point_in_polygon((100, 150), square) is True
    assert point_in_polygon((50, 150), square) is False
    assert point_in_polygon((250, 250), square) is False


def test_segments_intersect_crossing_and_parallel() -> None:
    # Crossing stop line
    assert segments_intersect((0, 50), (100, 50), (50, 0), (50, 100)) is True
    # Parallel non-intersecting
    assert segments_intersect((0, 50), (100, 50), (0, 80), (100, 80)) is False
    # Disjoint collinear
    assert segments_intersect((0, 0), (10, 0), (20, 0), (30, 0)) is False


def test_segment_intersects_polygon() -> None:
    poly = [(100.0, 100.0), (200.0, 100.0), (200.0, 200.0), (100.0, 200.0)]
    # Passes straight through
    assert segment_intersects_polygon((50.0, 150.0), (250.0, 150.0), poly) is True
    # Completely outside
    assert segment_intersects_polygon((10.0, 10.0), (50.0, 50.0), poly) is False


def test_normalized_scaling_across_resolutions_and_yaml(tmp_path: Path) -> None:
    geom = CrosswalkGeometry(
        camera_id="cam_test",
        crosswalk_roi=[(0.25, 0.5), (0.75, 0.5), (0.75, 0.75), (0.25, 0.75)],
        approach_zone=[(0.25, 0.2), (0.75, 0.2), (0.75, 0.5), (0.25, 0.5)],
        stop_line=[(0.25, 0.5), (0.75, 0.5)],
    )
    yaml_path = tmp_path / "camera_test.yaml"
    geom.save_yaml(yaml_path)
    loaded = CrosswalkGeometry.from_yaml(yaml_path)

    assert loaded.crosswalk_px(1920, 1080)[0] == (480, 540)
    assert loaded.crosswalk_px(640, 480)[0] == (160, 240)

    px = to_pixels([(0.5, 0.5)], 1000, 1000)
    assert px == [(500, 500)]
    assert to_normalized(px, 1000, 1000) == [(0.5, 0.5)]


def test_draw_geometry_preserves_shape() -> None:
    geom = CrosswalkGeometry(
        crosswalk_roi=[(0.2, 0.5), (0.8, 0.5), (0.8, 0.8), (0.2, 0.8)],
        stop_line=[(0.2, 0.5), (0.8, 0.5)],
    )
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    out = draw_geometry(frame, geom)
    assert out.shape == frame.shape


def test_calibration_none_disables_ttc_and_meters() -> None:
    uncal = CalibrationInfo(confidence="none", pixels_per_meter=None)
    assert pixels_to_meters(100.0, uncal) is None
    assert is_ttc_enabled(uncal) is False

    est = estimate_pixels_per_meter(pixel_span=90.0, real_span_meters=1.8)
    assert est.confidence == "estimated"
    assert est.pixels_per_meter == pytest.approx(50.0)
    assert pixels_to_meters(100.0, est) == pytest.approx(2.0)
    assert is_ttc_enabled(est) is True
