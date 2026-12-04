"""Vehicle behavioral state estimation over a sliding window (Phase 4)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Sequence

from crosssafe.behavior.pedestrian_state import estimate_speed_px_per_frame
from crosssafe.geometry.roi import Point2D, point_in_polygon, segments_intersect


class VehicleState(str, Enum):
    """Lifecycle states of a tracked vehicle approaching/crossing a crosswalk."""

    OUTSIDE = "OUTSIDE"
    APPROACHING = "APPROACHING"
    DECELERATING = "DECELERATING"
    STOPPED = "STOPPED"
    PASSING_SLOW = "PASSING_SLOW"
    PASSING_FAST = "PASSING_FAST"


_VALID_VEHICLE_TRANSITIONS: dict[VehicleState, set[VehicleState]] = {
    VehicleState.OUTSIDE: {
        VehicleState.OUTSIDE,
        VehicleState.APPROACHING,
    },
    VehicleState.APPROACHING: {
        VehicleState.APPROACHING,
        VehicleState.DECELERATING,
        VehicleState.STOPPED,
        VehicleState.PASSING_SLOW,
        VehicleState.PASSING_FAST,
        VehicleState.OUTSIDE,
    },
    VehicleState.DECELERATING: {
        VehicleState.DECELERATING,
        VehicleState.STOPPED,
        VehicleState.PASSING_SLOW,
        VehicleState.PASSING_FAST,
        VehicleState.OUTSIDE,
    },
    VehicleState.STOPPED: {
        VehicleState.STOPPED,
        VehicleState.PASSING_SLOW,
        VehicleState.PASSING_FAST,
        VehicleState.OUTSIDE,
    },
    VehicleState.PASSING_SLOW: {
        VehicleState.PASSING_SLOW,
        VehicleState.PASSING_FAST,
        VehicleState.STOPPED,
        VehicleState.OUTSIDE,
    },
    VehicleState.PASSING_FAST: {
        VehicleState.PASSING_FAST,
        VehicleState.PASSING_SLOW,
        VehicleState.DECELERATING,
        VehicleState.OUTSIDE,
    },
}


def _is_decelerating(
    positions: Sequence[tuple[int, float, float]],
    min_drop_ratio: float = 0.2,
) -> bool:
    """Compare recent half-window speed against earlier half-window speed."""
    if len(positions) < 4:
        return False
    mid = len(positions) // 2
    earlier_speed = estimate_speed_px_per_frame(positions[: mid + 1], window=mid + 1)
    recent_speed = estimate_speed_px_per_frame(positions[mid:], window=len(positions) - mid)
    if earlier_speed <= 0.5:
        return False
    return recent_speed <= earlier_speed * (1.0 - min_drop_ratio)


@dataclass
class VehicleTrackerState:
    """Tracks a single vehicle's behavioral state, speed, and stop-line crossing."""

    track_id: int
    state: VehicleState = VehicleState.OUTSIDE
    speed_px_per_frame: float = 0.0
    in_approach_zone: bool = False
    crossed_stop_line: bool = False
    decelerated_before_stop: bool = False
    state_history: list[VehicleState] = field(
        default_factory=lambda: [VehicleState.OUTSIDE]
    )

    def update(
        self,
        positions: Sequence[tuple[int, float, float]],
        approach_polygon_px: Sequence[Point2D],
        crosswalk_polygon_px: Sequence[Point2D],
        stop_line_px: Sequence[Point2D],
        stop_speed_thresh: float = 0.6,
        fast_speed_thresh: float = 8.0,
    ) -> VehicleState:
        """Update vehicle state from recent trajectory, zones, and stop line."""
        if not positions:
            return self.state

        _, cx, cy = positions[-1]
        speed = estimate_speed_px_per_frame(positions, window=5)
        instant_speed = estimate_speed_px_per_frame(positions, window=3)
        self.speed_px_per_frame = speed

        in_approach = point_in_polygon((cx, cy), approach_polygon_px)
        in_crosswalk = point_in_polygon((cx, cy), crosswalk_polygon_px)
        self.in_approach_zone = in_approach

        if len(positions) >= 2 and len(stop_line_px) >= 2:
            prev_pt = (positions[-2][1], positions[-2][2])
            curr_pt = (cx, cy)
            if segments_intersect(prev_pt, curr_pt, stop_line_px[0], stop_line_px[1]):
                if self.state in (VehicleState.DECELERATING, VehicleState.STOPPED):
                    self.decelerated_before_stop = True
                self.crossed_stop_line = True

        decel = _is_decelerating(list(positions)[-8:])

        if not in_approach and not in_crosswalk and not self.crossed_stop_line:
            candidate = VehicleState.OUTSIDE
        elif self.crossed_stop_line or in_crosswalk:
            if instant_speed <= stop_speed_thresh:
                candidate = VehicleState.STOPPED
            elif speed >= fast_speed_thresh:
                candidate = VehicleState.PASSING_FAST
            else:
                candidate = VehicleState.PASSING_SLOW
        else:
            # Inside approach zone before crossing stop line
            if instant_speed <= stop_speed_thresh:
                candidate = VehicleState.STOPPED
            elif decel:
                candidate = VehicleState.DECELERATING
            else:
                candidate = VehicleState.APPROACHING

        if candidate in _VALID_VEHICLE_TRANSITIONS[self.state]:
            if candidate != self.state:
                self.state_history.append(candidate)
            self.state = candidate
        return self.state
