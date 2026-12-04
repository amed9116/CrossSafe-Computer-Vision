"""Unit tests for Phase 4 behavioral states using synthetic trajectories."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from crosssafe.behavior.pedestrian_state import (
    PedestrianState,
    PedestrianTrackerState,
    estimate_speed_px_per_frame,
)
from crosssafe.behavior.vehicle_state import VehicleState, VehicleTrackerState

CROSSWALK_POLY = [(200.0, 200.0), (400.0, 200.0), (400.0, 350.0), (200.0, 350.0)]
APPROACH_POLY = [(200.0, 50.0), (400.0, 50.0), (400.0, 200.0), (200.0, 200.0)]
STOP_LINE = [(200.0, 200.0), (400.0, 200.0)]


def test_speed_estimation_matches_synthetic_displacement() -> None:
    positions = [(i, 100.0 + i * 10.0, 250.0) for i in range(6)]
    assert estimate_speed_px_per_frame(positions, window=5) == pytest.approx(10.0)


def test_pedestrian_crossing_lifecycle() -> None:
    ped = PedestrianTrackerState(track_id=1)
    # 1. Outside far away
    traj: list[tuple[int, float, float]] = [(0, 50.0, 275.0)]
    assert ped.update(traj, CROSSWALK_POLY) == PedestrianState.OUTSIDE

    # 2. Approaching crosswalk (within 80px margin)
    for f, x in [(1, 140.0), (2, 160.0), (3, 180.0)]:
        traj.append((f, x, 275.0))
        ped.update(traj, CROSSWALK_POLY)
    assert ped.state == PedestrianState.APPROACHING_CROSSWALK

    # 3. Crossing inside crosswalk (speed > 1.2 px/frame)
    for f, x in [(4, 220.0), (5, 250.0), (6, 300.0), (7, 360.0)]:
        traj.append((f, x, 275.0))
        ped.update(traj, CROSSWALK_POLY)
    assert ped.state == PedestrianState.CROSSING

    # 4. Leaving then outside
    traj.append((8, 430.0, 275.0))
    assert ped.update(traj, CROSSWALK_POLY) == PedestrianState.LEAVING
    traj.append((9, 520.0, 275.0))
    assert ped.update(traj, CROSSWALK_POLY) == PedestrianState.OUTSIDE

    assert ped.state_history == [
        PedestrianState.OUTSIDE,
        PedestrianState.APPROACHING_CROSSWALK,
        PedestrianState.CROSSING,
        PedestrianState.LEAVING,
        PedestrianState.OUTSIDE,
    ]


def test_vehicle_decelerating_and_stopping_before_stop_line() -> None:
    veh = VehicleTrackerState(track_id=10)
    # Approaching in approach zone, then decelerating, then stopped
    ys = [20.0, 70.0, 95.0, 120.0, 145.0, 160.0, 170.0, 174.0, 175.0, 175.0, 175.0]
    traj: list[tuple[int, float, float]] = []
    for f, y in enumerate(ys):
        traj.append((f, 300.0, y))
        veh.update(traj, APPROACH_POLY, CROSSWALK_POLY, STOP_LINE)

    assert VehicleState.APPROACHING in veh.state_history
    assert VehicleState.DECELERATING in veh.state_history
    assert veh.state == VehicleState.STOPPED
    assert veh.crossed_stop_line is False


def test_vehicle_fast_crossing_without_deceleration() -> None:
    veh = VehicleTrackerState(track_id=11)
    # Fast vehicle moving 15 px/frame straight across stop line
    ys = [60.0, 75.0, 90.0, 120.0, 150.0, 180.0, 210.0, 240.0]
    traj: list[tuple[int, float, float]] = []
    for f, y in enumerate(ys):
        traj.append((f, 300.0, y))
        veh.update(traj, APPROACH_POLY, CROSSWALK_POLY, STOP_LINE, fast_speed_thresh=8.0)

    assert veh.crossed_stop_line is True
    assert veh.decelerated_before_stop is False
    assert veh.state == VehicleState.PASSING_FAST
