"""Unit tests for Phase 5 RiskEngine scenarios and lost-ID handling."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from crosssafe.behavior.pedestrian_state import PedestrianState, PedestrianTrackerState
from crosssafe.behavior.risk_engine import RiskConfig, RiskEngine, RiskLevel
from crosssafe.behavior.vehicle_state import VehicleState, VehicleTrackerState
from crosssafe.geometry.calibration import CalibrationInfo


def _ped(tid: int, state: PedestrianState, inside: bool) -> PedestrianTrackerState:
    return PedestrianTrackerState(
        track_id=tid,
        state=state,
        speed_px_per_frame=2.0 if state == PedestrianState.CROSSING else 0.2,
        inside_crosswalk=inside,
    )


def _veh(
    tid: int,
    state: VehicleState,
    speed: float,
    in_approach: bool = True,
    crossed: bool = False,
    decel_before: bool = False,
) -> VehicleTrackerState:
    return VehicleTrackerState(
        track_id=tid,
        state=state,
        speed_px_per_frame=speed,
        in_approach_zone=in_approach,
        crossed_stop_line=crossed,
        decelerated_before_stop=decel_before,
    )


def test_pedestrian_alone_is_low() -> None:
    engine = RiskEngine()
    peds = {1: (_ped(1, PedestrianState.CROSSING, True), (300.0, 250.0))}
    res = engine.evaluate_frame(0, peds, {})
    assert res.category == RiskLevel.LOW
    assert res.score == 0.0


def test_vehicle_alone_is_low() -> None:
    engine = RiskEngine()
    vehs = {10: (_veh(10, VehicleState.APPROACHING, 10.0), (300.0, 120.0))}
    res = engine.evaluate_frame(0, {}, vehs)
    assert res.category == RiskLevel.LOW
    assert res.score == 0.0


def test_distant_decelerating_vehicle_is_low_or_medium() -> None:
    engine = RiskEngine()
    peds = {1: (_ped(1, PedestrianState.ON_CROSSWALK, True), (300.0, 300.0))}
    vehs = {10: (_veh(10, VehicleState.DECELERATING, 2.5), (300.0, 80.0))}
    res = engine.evaluate_frame(0, peds, vehs)
    assert res.category in (RiskLevel.LOW, RiskLevel.MEDIUM)
    assert res.category != RiskLevel.HIGH
    assert res.ttc_seconds is None


def test_fast_vehicle_crossing_stop_line_is_high() -> None:
    engine = RiskEngine()
    peds = {1: (_ped(1, PedestrianState.CROSSING, True), (300.0, 250.0))}

    # Simulate 4 frames of converging fast approach + stop-line crossing
    ys = [120.0, 150.0, 180.0, 210.0]
    res = None
    for f, y in enumerate(ys):
        vehs = {
            10: (
                _veh(
                    10,
                    VehicleState.PASSING_FAST,
                    speed=15.0,
                    in_approach=(y < 200.0),
                    crossed=(y >= 200.0),
                    decel_before=False,
                ),
                (300.0, y),
            )
        }
        res = engine.evaluate_frame(f, peds, vehs)

    assert res is not None
    assert res.category == RiskLevel.HIGH
    assert res.score >= 0.65
    assert "stop_line_crossed_no_deceleration" in res.contributing_factors
    assert "objects_converging" in res.contributing_factors
    assert res.ttc_seconds is None  # Uncalibrated -> TTC disabled


def test_conditional_ttc_enabled_only_with_calibration() -> None:
    cal = CalibrationInfo(confidence="measured", pixels_per_meter=20.0)
    engine = RiskEngine(calibration=cal, fps=20.0)
    peds = {1: (_ped(1, PedestrianState.CROSSING, True), (300.0, 250.0))}

    res = None
    for f, y in enumerate([100.0, 120.0, 140.0, 160.0, 180.0]):
        vehs = {10: (_veh(10, VehicleState.APPROACHING, 10.0), (300.0, y))}
        res = engine.evaluate_frame(f, peds, vehs)

    assert res is not None
    assert res.ttc_seconds is not None
    assert res.ttc_seconds > 0.0


def test_lost_id_freezes_score_then_closes_cleanly() -> None:
    cfg = RiskConfig(track_buffer=2)
    engine = RiskEngine(config=cfg)
    peds = {1: (_ped(1, PedestrianState.CROSSING, True), (300.0, 250.0))}
    vehs = {10: (_veh(10, VehicleState.PASSING_FAST, 12.0, crossed=True), (300.0, 210.0))}

    initial = engine.evaluate_frame(0, peds, vehs)
    assert initial.score > 0.0

    # ID 10 disappears on frames 1 and 2 (<= track_buffer=2): score frozen
    frozen1 = engine.evaluate_frame(1, peds, {})
    assert frozen1.frozen_due_to_lost_id is True
    assert frozen1.score == initial.score

    frozen2 = engine.evaluate_frame(2, peds, {})
    assert frozen2.frozen_due_to_lost_id is True

    # Frame 3 (> track_buffer=2): interaction closed with last known score
    after = engine.evaluate_frame(3, peds, {})
    assert after.score == 0.0
    assert len(engine.closed_interactions) == 1
    assert engine.closed_interactions[0].closed_reason == "LOST_ID_TIMEOUT"
    assert engine.closed_interactions[0].score == initial.score
