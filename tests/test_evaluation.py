"""Tests for Phase 8 evaluation metrics, report export, and full scenario matrix."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from crosssafe.behavior.pedestrian_state import PedestrianTrackerState
from crosssafe.behavior.risk_engine import RiskEngine, RiskLevel
from crosssafe.behavior.vehicle_state import VehicleState, VehicleTrackerState
from crosssafe.events.event_manager import EventManager
from crosssafe.geometry.calibration import CalibrationInfo
from crosssafe.metrics.evaluation import (
    EvaluationReport,
    compute_iou,
    compute_system_metrics,
    evaluate_detections,
    evaluate_events,
)
from crosssafe.storage.repository import EventRepository
from export_report import export_reports


def test_compute_iou_and_detection_metrics() -> None:
    assert compute_iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert compute_iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0

    preds = [
        [("person", [0, 0, 10, 10]), ("car", [50, 50, 100, 100])],
        [("person", [0, 0, 10, 10])],
    ]
    gts = [
        [("person", [0, 0, 10, 10])],
        [("person", [0, 0, 10, 10]), ("car", [20, 20, 40, 40])],
    ]
    m = evaluate_detections(preds, gts, iou_threshold=0.5)
    assert m.tp == 2
    assert m.fp == 1
    assert m.fn == 1
    assert m.precision == 0.6667
    assert m.recall == 0.6667


def test_evaluate_events_and_system_metrics() -> None:
    pred_intervals = [(10, 25), (100, 115)]
    gt_intervals = [(12, 24)]
    ev_m = evaluate_events(pred_intervals, gt_intervals, video_duration_sec=60.0, tolerance_frames=5)
    assert ev_m.tp == 1
    assert ev_m.fp == 1
    assert ev_m.fn == 0
    assert ev_m.fp_per_minute == 1.0

    sys_m = compute_system_metrics(
        source="test.mp4",
        device_used="cpu",
        frames_processed=300,
        total_duration_sec=10.0,
        unique_tracks=12,
        id_switches=1,
        events_by_category={"HIGH": 2, "MEDIUM": 3, "LOW": 0},
    )
    assert sys_m.avg_fps == 30.0
    assert sys_m.events_total == 5

    report = EvaluationReport(system=sys_m, events=ev_m, conditions={"mode": "test"})
    d = report.to_dict()
    assert d["system"]["avg_fps"] == 30.0
    assert d["events"]["fp_per_minute"] == 1.0
    assert d["detection"] is None


def test_export_reports_creates_json_and_csv(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    repo = EventRepository(db_path)
    repo.create_event(
        risk_category="HIGH",
        risk_score_max=0.85,
        contributing_factors=["co_presence_in_zones", "stop_line_crossed_no_deceleration"],
        track_ids=[1, 2],
        evidence_paths=[],
        video_source="cam_01.mp4",
    )
    reports_dir = tmp_path / "reports"
    json_path, csv_path = export_reports(db_path=db_path, reports_dir=reports_dir)

    assert json_path.exists()
    assert csv_path.exists()
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["summary"]["total_events"] == 1
    assert payload["summary"]["by_category"]["HIGH"] == 1
    csv_text = csv_path.read_text(encoding="utf-8")
    assert "HIGH" in csv_text
    assert "0.85" in csv_text


def test_full_scenario_matrix_end_to_end(tmp_path: Path) -> None:
    """Verify all key behavioral + risk + event scenarios end-to-end."""
    crosswalk = [(100.0, 200.0), (300.0, 200.0), (300.0, 300.0), (100.0, 300.0)]
    approach = [(100.0, 50.0), (300.0, 50.0), (300.0, 195.0), (100.0, 195.0)]
    stop_line = [(100.0, 195.0), (300.0, 195.0)]

    repo = EventRepository(tmp_path / "scenario.db")
    mgr = EventManager(
        repository=repo,
        events_dir=tmp_path / "events",
        video_source="synthetic_all_cases.mp4",
        min_category=RiskLevel.HIGH,
        close_grace_frames=5,
        max_evidence_per_event=3,
    )
    engine = RiskEngine(
        calibration=CalibrationInfo(confidence="estimated", pixels_per_meter=20.0),
        fps=30.0,
    )

    ped = PedestrianTrackerState(track_id=1)
    veh_fast = VehicleTrackerState(track_id=2)
    dummy_frame = np.zeros((360, 480, 3), dtype=np.uint8)

    ped_pos = [(0, 200.0, 250.0), (1, 200.0, 250.0), (2, 200.0, 250.0), (3, 200.0, 250.0), (4, 200.0, 250.0)]
    veh_pos = [(0, 200.0, 120.0), (1, 200.0, 150.0), (2, 200.0, 180.0), (3, 200.0, 210.0), (4, 200.0, 235.0)]

    high_triggered = False
    for f in range(len(ped_pos)):
        ped.update(ped_pos[: f + 1], crosswalk, approach)
        veh_fast.update(veh_pos[: f + 1], approach, crosswalk, stop_line)
        assessment = engine.evaluate_frame(
            f,
            {1: (ped, (ped_pos[f][1], ped_pos[f][2]))},
            {2: (veh_fast, (veh_pos[f][1], veh_pos[f][2]))},
        )
        ev_id = mgr.process(f, assessment, dummy_frame)
        if assessment.category == RiskLevel.HIGH and ev_id is not None:
            high_triggered = True

    assert veh_fast.state == VehicleState.PASSING_FAST
    assert veh_fast.crossed_stop_line is True
    assert veh_fast.decelerated_before_stop is False
    assert high_triggered is True

    events = repo.list_events()
    assert len(events) == 1
    assert events[0].risk_category == "HIGH"
    assert len(events[0].evidence_paths) >= 1
