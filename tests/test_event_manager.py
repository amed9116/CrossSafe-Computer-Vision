"""Unit tests for Phase 6 EventManager, evidence saving, and SQLite repository."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from crosssafe.behavior.risk_engine import RiskAssessment, RiskLevel
from crosssafe.events.event_manager import EventManager
from crosssafe.storage.repository import EventRepository


def test_continuous_high_event_creates_single_entry_with_evidence(tmp_path: Path) -> None:
    db_path = tmp_path / "crosssafe.db"
    events_dir = tmp_path / "events"
    repo = EventRepository(db_path)
    mgr = EventManager(
        repository=repo,
        events_dir=events_dir,
        video_source="test_cam.mp4",
        min_category=RiskLevel.HIGH,
        close_grace_frames=2,
        max_evidence_per_event=3,
    )

    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    scores = [0.70, 0.85, 0.78, 0.90, 0.72]
    event_ids = []
    for idx, sc in enumerate(scores):
        assessment = RiskAssessment(
            score=sc,
            category=RiskLevel.HIGH,
            contributing_factors=["co_presence_in_zones", "stop_line_crossed_no_deceleration"],
            track_ids=(1, 10),
        )
        eid = mgr.process(idx, assessment, annotated_frame=frame)
        event_ids.append(eid)

    # Same continuous event ID across all 5 frames (no duplicates)
    assert len(set(event_ids)) == 1

    events = repo.list_events()
    assert len(events) == 1
    ev = events[0]
    assert ev.risk_category == "HIGH"
    assert ev.risk_score_max == 0.90
    assert ev.track_ids == [1, 10]
    assert ev.video_source == "test_cam.mp4"
    assert ev.resolved is False
    assert len(ev.evidence_paths) == 3  # capped at max_evidence_per_event=3
    assert all(Path(p).exists() for p in ev.evidence_paths)


def test_event_closes_after_grace_frames_and_mark_resolved(tmp_path: Path) -> None:
    repo = EventRepository(tmp_path / "crosssafe.db")
    mgr = EventManager(
        repository=repo,
        events_dir=tmp_path / "events",
        video_source="cam_01",
        min_category=RiskLevel.HIGH,
        close_grace_frames=2,
    )

    high = RiskAssessment(
        score=0.80,
        category=RiskLevel.HIGH,
        contributing_factors=["fast_vehicle"],
        track_ids=(2, 20),
    )
    low = RiskAssessment(score=0.10, category=RiskLevel.LOW, contributing_factors=[], track_ids=())

    first_id = mgr.process(0, high)
    # 3 LOW frames exceed close_grace_frames=2
    mgr.process(1, low)
    mgr.process(2, low)
    mgr.process(3, low)

    # New HIGH interaction creates a second event
    second_id = mgr.process(4, high)
    assert first_id is not None and second_id is not None
    assert second_id != first_id

    repo.mark_resolved(first_id, resolved=True)
    unresolved = repo.list_events(resolved=False)
    resolved = repo.list_events(resolved=True)
    assert len(unresolved) == 1 and unresolved[0].id == second_id
    assert len(resolved) == 1 and resolved[0].id == first_id
