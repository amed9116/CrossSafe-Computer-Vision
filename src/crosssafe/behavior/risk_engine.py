"""Temporal multi-factor risk engine for CrossSafe (Phase 5)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Sequence

from crosssafe.behavior.pedestrian_state import PedestrianState, PedestrianTrackerState
from crosssafe.behavior.vehicle_state import VehicleState, VehicleTrackerState
from crosssafe.geometry.calibration import CalibrationInfo, is_ttc_enabled, pixels_to_meters


class RiskLevel(str, Enum):
    """Explainable risk categories (never a legal infraction verdict)."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


@dataclass(frozen=True)
class RiskConfig:
    """Configurable thresholds and factor weights for RiskEngine."""

    window_frames: int = 15
    high_distance_px: float = 80.0
    medium_distance_px: float = 160.0
    fast_vehicle_speed_px: float = 8.0
    track_buffer: int = 30
    high_score_thresh: float = 0.65
    medium_score_thresh: float = 0.35
    weights: dict[str, float] = field(
        default_factory=lambda: {
            "co_presence": 0.15,
            "distance": 0.25,
            "approaching": 0.20,
            "vehicle_speed": 0.15,
            "stop_line_violation": 0.15,
            "interaction_duration": 0.10,
        }
    )


@dataclass(frozen=True)
class RiskAssessment:
    """Explainable risk output for a frame or an interaction pair."""

    score: float
    category: RiskLevel
    contributing_factors: list[str]
    track_ids: tuple[int, ...]
    ttc_seconds: float | None = None
    frozen_due_to_lost_id: bool = False
    closed_reason: str | None = None


@dataclass
class _PairInteraction:
    ped_id: int
    veh_id: int
    distances: deque[float] = field(default_factory=lambda: deque(maxlen=30))
    frames_in_proximity: int = 0
    last_seen_frame: int = 0
    last_score: float = 0.0
    last_assessment: RiskAssessment | None = None
    frames_missing: int = 0
    closed: bool = False


def _categorize_score(score: float, cfg: RiskConfig) -> RiskLevel:
    if score >= cfg.high_score_thresh:
        return RiskLevel.HIGH
    if score >= cfg.medium_score_thresh:
        return RiskLevel.MEDIUM
    return RiskLevel.LOW


def _compute_conditional_ttc(
    distances_px: Sequence[float],
    calibration: CalibrationInfo,
    fps: float,
) -> float | None:
    """Compute TTC in seconds only if calibrated, stable, and converging."""
    if not is_ttc_enabled(calibration) or len(distances_px) < 4 or fps <= 0:
        return None
    recent = list(distances_px)[-5:]
    deltas = [recent[i] - recent[i - 1] for i in range(1, len(recent))]
    avg_delta = sum(deltas) / len(deltas)
    # Must be converging (negative distance delta) and reasonably consistent
    if avg_delta >= -0.5:
        return None
    if any(d > 1.0 for d in deltas):
        return None
    dist_m = pixels_to_meters(recent[-1], calibration)
    closing_m_per_frame = pixels_to_meters(abs(avg_delta), calibration)
    if dist_m is None or closing_m_per_frame is None or closing_m_per_frame <= 1e-6:
        return None
    closing_m_per_sec = closing_m_per_frame * fps
    return round(dist_m / closing_m_per_sec, 2)


class RiskEngine:
    """Sliding-window risk engine evaluating pedestrian-vehicle interactions."""

    def __init__(
        self,
        config: RiskConfig | None = None,
        calibration: CalibrationInfo | None = None,
        fps: float = 30.0,
    ) -> None:
        self.config = config or RiskConfig()
        self.calibration = calibration or CalibrationInfo()
        self.fps = float(fps) if fps > 0 else 30.0
        self.interactions: dict[tuple[int, int], _PairInteraction] = {}
        self.closed_interactions: list[RiskAssessment] = []

    def evaluate_frame(
        self,
        frame_idx: int,
        pedestrians: dict[int, tuple[PedestrianTrackerState, tuple[float, float]]],
        vehicles: dict[int, tuple[VehicleTrackerState, tuple[float, float]]],
    ) -> RiskAssessment:
        """Evaluate all pedestrian-vehicle pairs and handle lost-ID buffering."""
        active_pairs: set[tuple[int, int]] = set()
        assessments: list[RiskAssessment] = []

        for ped_id, (ped_state, ped_pos) in pedestrians.items():
            ped_relevant = ped_state.state in (
                PedestrianState.APPROACHING_CROSSWALK,
                PedestrianState.ON_CROSSWALK,
                PedestrianState.CROSSING,
            )
            if not ped_relevant:
                continue

            for veh_id, (veh_state, veh_pos) in vehicles.items():
                veh_relevant = veh_state.state != VehicleState.OUTSIDE
                if not veh_relevant:
                    continue

                pair_key = (ped_id, veh_id)
                active_pairs.add(pair_key)
                inter = self.interactions.get(pair_key)
                if inter is None:
                    inter = _PairInteraction(
                        ped_id=ped_id,
                        veh_id=veh_id,
                        distances=deque(maxlen=self.config.window_frames),
                    )
                    self.interactions[pair_key] = inter

                inter.frames_missing = 0
                inter.last_seen_frame = frame_idx
                dist_px = math.hypot(ped_pos[0] - veh_pos[0], ped_pos[1] - veh_pos[1])
                inter.distances.append(dist_px)
                if dist_px <= self.config.medium_distance_px:
                    inter.frames_in_proximity += 1

                assessment = self._score_pair(inter, ped_state, veh_state, dist_px)
                inter.last_score = assessment.score
                inter.last_assessment = assessment
                assessments.append(assessment)

        # Handle lost IDs for previously active interactions
        to_close: list[tuple[int, int]] = []
        for pair_key, inter in self.interactions.items():
            if pair_key in active_pairs or inter.closed:
                continue
            inter.frames_missing += 1
            if inter.frames_missing <= self.config.track_buffer:
                if inter.last_assessment is not None:
                    frozen = RiskAssessment(
                        score=inter.last_assessment.score,
                        category=inter.last_assessment.category,
                        contributing_factors=list(
                            inter.last_assessment.contributing_factors
                        )
                        + ["id_lost_score_frozen"],
                        track_ids=inter.last_assessment.track_ids,
                        ttc_seconds=inter.last_assessment.ttc_seconds,
                        frozen_due_to_lost_id=True,
                    )
                    assessments.append(frozen)
            else:
                inter.closed = True
                if inter.last_assessment is not None:
                    closed_res = RiskAssessment(
                        score=inter.last_assessment.score,
                        category=inter.last_assessment.category,
                        contributing_factors=list(
                            inter.last_assessment.contributing_factors
                        )
                        + ["interaction_closed_lost_id"],
                        track_ids=inter.last_assessment.track_ids,
                        ttc_seconds=inter.last_assessment.ttc_seconds,
                        frozen_due_to_lost_id=True,
                        closed_reason="LOST_ID_TIMEOUT",
                    )
                    self.closed_interactions.append(closed_res)
                to_close.append(pair_key)

        for key in to_close:
            self.interactions.pop(key, None)

        if not assessments:
            return RiskAssessment(
                score=0.0,
                category=RiskLevel.LOW,
                contributing_factors=[],
                track_ids=(),
                ttc_seconds=None,
            )

        return max(assessments, key=lambda a: a.score)

    def _score_pair(
        self,
        inter: _PairInteraction,
        ped_state: PedestrianTrackerState,
        veh_state: VehicleTrackerState,
        dist_px: float,
    ) -> RiskAssessment:
        cfg = self.config
        w = cfg.weights
        score = 0.0
        factors: list[str] = []

        # 1. Co-presence (never enough for HIGH on its own)
        if ped_state.inside_crosswalk and (
            veh_state.in_approach_zone or veh_state.crossed_stop_line
        ):
            score += w.get("co_presence", 0.15)
            factors.append("co_presence_in_zones")

        # 2. Distance factor
        if dist_px <= cfg.high_distance_px:
            score += w.get("distance", 0.25)
            factors.append(f"close_distance_{dist_px:.0f}px")
        elif dist_px <= cfg.medium_distance_px:
            score += w.get("distance", 0.25) * 0.5
            factors.append(f"medium_distance_{dist_px:.0f}px")

        # 3. Approaching (distance derivative)
        converging = False
        if len(inter.distances) >= 3:
            delta = inter.distances[-1] - inter.distances[0]
            if delta < -5.0:
                converging = True
                score += w.get("approaching", 0.20)
                factors.append("objects_converging")

        # 4. Vehicle speed & state transitions
        if veh_state.state == VehicleState.PASSING_FAST or (
            veh_state.speed_px_per_frame >= cfg.fast_vehicle_speed_px
        ):
            score += w.get("vehicle_speed", 0.15)
            factors.append(f"fast_vehicle_{veh_state.speed_px_per_frame:.1f}px_f")
        elif veh_state.state == VehicleState.DECELERATING:
            score += w.get("vehicle_speed", 0.15) * 0.25
            factors.append("vehicle_decelerating")
        elif veh_state.state == VehicleState.STOPPED:
            # Stopped vehicle lowers effective hazard
            score *= 0.4
            factors.append("vehicle_stopped")

        # 5. Stop line crossed without prior deceleration
        if veh_state.crossed_stop_line and not veh_state.decelerated_before_stop:
            score += w.get("stop_line_violation", 0.15)
            factors.append("stop_line_crossed_no_deceleration")

        # 6. Interaction duration over sliding window
        if inter.frames_in_proximity >= 3 and converging:
            dur_ratio = min(1.0, inter.frames_in_proximity / max(1, cfg.window_frames))
            score += w.get("interaction_duration", 0.10) * dur_ratio
            factors.append(f"sustained_proximity_{inter.frames_in_proximity}f")

        # 7. Conditional TTC (only when calibrated, stable, and converging)
        ttc = _compute_conditional_ttc(inter.distances, self.calibration, self.fps)
        if ttc is not None:
            factors.append(f"ttc_{ttc:.2f}s")
            if ttc < 1.5 and veh_state.state != VehicleState.STOPPED:
                score = min(1.0, score + 0.15)

        clamped = round(max(0.0, min(1.0, score)), 3)
        return RiskAssessment(
            score=clamped,
            category=_categorize_score(clamped, cfg),
            contributing_factors=factors,
            track_ids=(inter.ped_id, inter.veh_id),
            ttc_seconds=ttc,
        )
