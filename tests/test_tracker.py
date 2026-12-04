"""Unit tests for Phase 2 TrackStateManager and track drawing."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from crosssafe.tracking.tracker import (
    TrackStateManager,
    TrackStatus,
    TrackedObject,
    draw_tracks,
)


def _make_obj(track_id: int, cx: float, cy: float, cls_name: str = "person") -> TrackedObject:
    return TrackedObject(
        track_id=track_id,
        bbox=(cx - 10.0, cy - 20.0, cx + 10.0, cy + 20.0),
        center=(cx, cy),
        class_id=0,
        class_name=cls_name,
        confidence=0.9,
        status=TrackStatus.ACTIVE,
    )


def test_track_occlusion_buffering_and_reacquisition() -> None:
    """Track missing <= track_buffer frames stays buffered and can reacquire."""
    mgr = TrackStateManager(track_buffer=3)

    mgr.update(0, [_make_obj(1, 100, 100)])
    mgr.update(1, [_make_obj(1, 105, 100)])
    # Missing for 2 frames (<= 3)
    mgr.update(2, [])
    assert mgr.active_tracks[1].status == TrackStatus.BUFFERING
    mgr.update(3, [])
    assert mgr.active_tracks[1].status == TrackStatus.BUFFERING

    # Reappears on frame 4
    mgr.update(4, [_make_obj(1, 120, 100)])
    assert mgr.active_tracks[1].status == TrackStatus.ACTIVE
    assert mgr.active_tracks[1].reacquired_count == 1
    assert len(mgr.active_tracks[1].positions) == 3


def test_track_expires_after_track_buffer() -> None:
    """Track missing > track_buffer frames is retired to lost_tracks."""
    mgr = TrackStateManager(track_buffer=2)

    mgr.update(0, [_make_obj(7, 50, 50, "car")])
    mgr.update(1, [])
    mgr.update(2, [])
    assert 7 in mgr.active_tracks
    # 3rd missing frame exceeds track_buffer=2
    mgr.update(3, [])
    assert 7 not in mgr.active_tracks
    assert 7 in mgr.lost_tracks
    assert mgr.lost_tracks[7].status == TrackStatus.LOST

    metrics = mgr.get_metrics()
    assert metrics.total_unique_tracks == 1
    assert metrics.active_tracks == 0
    assert metrics.lost_tracks == 1


def test_draw_tracks_preserves_shape() -> None:
    """draw_tracks renders IDs and trails without changing frame dimensions."""
    mgr = TrackStateManager(track_buffer=5)
    obj1 = _make_obj(3, 40, 60)
    mgr.update(0, [obj1])
    obj2 = _make_obj(3, 55, 65)
    mgr.update(1, [obj2])

    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    out = draw_tracks(frame, [obj2], histories=mgr.active_tracks, fps=24.0, device="cuda")
    assert out.shape == frame.shape
    assert out is not frame
