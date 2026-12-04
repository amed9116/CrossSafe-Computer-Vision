"""Pedestrian behavioral state estimation over a sliding window (Phase 4)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Sequence

from crosssafe.geometry.roi import Point2D, point_in_polygon


class PedestrianState(str, Enum):
    """Lifecycle states of a tracked pedestrian relative to the crosswalk."""

    OUTSIDE = "OUTSIDE"
    APPROACHING_CROSSWALK = "APPROACHING_CROSSWALK"
    ON_CROSSWALK = "ON_CROSSWALK"
    CROSSING = "CROSSING"
    LEAVING = "LEAVING"


_VALID_PEDESTRIAN_TRANSITIONS: dict[PedestrianState, set[PedestrianState]] = {
    PedestrianState.OUTSIDE: {
        PedestrianState.OUTSIDE,
        PedestrianState.APPROACHING_CROSSWALK,
        PedestrianState.ON_CROSSWALK,
        PedestrianState.CROSSING,
    },
    PedestrianState.APPROACHING_CROSSWALK: {
        PedestrianState.APPROACHING_CROSSWALK,
        PedestrianState.ON_CROSSWALK,
        PedestrianState.CROSSING,
        PedestrianState.OUTSIDE,
    },
    PedestrianState.ON_CROSSWALK: {
        PedestrianState.ON_CROSSWALK,
        PedestrianState.CROSSING,
        PedestrianState.LEAVING,
    },
    PedestrianState.CROSSING: {
        PedestrianState.CROSSING,
        PedestrianState.ON_CROSSWALK,
        PedestrianState.LEAVING,
    },
    PedestrianState.LEAVING: {
        PedestrianState.LEAVING,
        PedestrianState.OUTSIDE,
        PedestrianState.ON_CROSSWALK,
    },
}


def estimate_speed_px_per_frame(
    positions: Sequence[tuple[int, float, float]],
    window: int = 5,
) -> float:
    """Estimate average scalar speed in pixels/frame over the last `window` samples."""
    if len(positions) < 2:
        return 0.0
    recent = list(positions)[-max(2, window) :]
    total_dist = 0.0
    for i in range(1, len(recent)):
        dx = recent[i][1] - recent[i - 1][1]
        dy = recent[i][2] - recent[i - 1][2]
        total_dist += math.hypot(dx, dy)
    frame_span = max(1, recent[-1][0] - recent[0][0])
    return total_dist / frame_span


def _min_distance_to_polygon(point: Point2D, polygon: Sequence[Point2D]) -> float:
    """Approximate distance from point to polygon vertices/edges."""
    if not polygon:
        return float("inf")
    return min(math.hypot(point[0] - p[0], point[1] - p[1]) for p in polygon)


@dataclass
class PedestrianTrackerState:
    """Tracks a single pedestrian's behavioral state and speed."""

    track_id: int
    state: PedestrianState = PedestrianState.OUTSIDE
    speed_px_per_frame: float = 0.0
    inside_crosswalk: bool = False
    state_history: list[PedestrianState] = field(
        default_factory=lambda: [PedestrianState.OUTSIDE]
    )

    def update(
        self,
        positions: Sequence[tuple[int, float, float]],
        crosswalk_polygon_px: Sequence[Point2D],
        approach_margin_px: float = 80.0,
        crossing_speed_thresh: float = 1.2,
    ) -> PedestrianState:
        """Update pedestrian state from recent trajectory and crosswalk polygon."""
        if not positions:
            return self.state

        _, cx, cy = positions[-1]
        speed = estimate_speed_px_per_frame(positions, window=5)
        self.speed_px_per_frame = speed

        inside = point_in_polygon((cx, cy), crosswalk_polygon_px)
        self.inside_crosswalk = inside

        if inside:
            candidate = (
                PedestrianState.CROSSING
                if speed >= crossing_speed_thresh
                else PedestrianState.ON_CROSSWALK
            )
        elif self.state in (PedestrianState.ON_CROSSWALK, PedestrianState.CROSSING):
            candidate = PedestrianState.LEAVING
        elif self.state == PedestrianState.LEAVING:
            dist = _min_distance_to_polygon((cx, cy), crosswalk_polygon_px)
            candidate = (
                PedestrianState.OUTSIDE
                if dist > approach_margin_px
                else PedestrianState.LEAVING
            )
        else:
            dist = _min_distance_to_polygon((cx, cy), crosswalk_polygon_px)
            candidate = (
                PedestrianState.APPROACHING_CROSSWALK
                if dist <= approach_margin_px
                else PedestrianState.OUTSIDE
            )

        if candidate in _VALID_PEDESTRIAN_TRANSITIONS[self.state]:
            if candidate != self.state:
                self.state_history.append(candidate)
            self.state = candidate
        return self.state
