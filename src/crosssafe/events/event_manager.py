"""Anti-duplicate event lifecycle manager for CrossSafe (Phase 6)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from crosssafe.behavior.risk_engine import RiskAssessment, RiskLevel
from crosssafe.events.evidence import save_evidence_frame
from crosssafe.storage.repository import EventRepository

_SEVERITY_ORDER = {
    RiskLevel.LOW: 0,
    RiskLevel.MEDIUM: 1,
    RiskLevel.HIGH: 2,
}


@dataclass
class _ActiveEvent:
    event_id: int
    track_ids: tuple[int, ...]
    max_score: float
    max_category: RiskLevel
    factors: set[str] = field(default_factory=set)
    evidence_paths: list[str] = field(default_factory=list)
    frames_since_last_trigger: int = 0


class EventManager:
    """Opens, updates, and closes risk events without creating per-frame duplicates."""

    def __init__(
        self,
        repository: EventRepository,
        events_dir: str | Path = "outputs/events",
        video_source: str = "unknown",
        min_category: RiskLevel = RiskLevel.HIGH,
        close_grace_frames: int = 10,
        max_evidence_per_event: int = 5,
    ) -> None:
        self.repository = repository
        self.events_dir = Path(events_dir)
        self.video_source = str(video_source)
        self.min_category = min_category
        self.close_grace_frames = max(1, int(close_grace_frames))
        self.max_evidence_per_event = max(1, int(max_evidence_per_event))
        self._active: dict[tuple[int, ...], _ActiveEvent] = {}

    def process(
        self,
        frame_idx: int,
        assessment: RiskAssessment,
        annotated_frame: np.ndarray | None = None,
    ) -> int | None:
        """Process a frame's risk assessment and return active event_id if triggered."""
        triggered = (
            _SEVERITY_ORDER[assessment.category] >= _SEVERITY_ORDER[self.min_category]
            and len(assessment.track_ids) > 0
        )

        # Age existing active events not matching this trigger
        to_close: list[tuple[int, ...]] = []
        for key, active in self._active.items():
            if triggered and key == assessment.track_ids:
                continue
            active.frames_since_last_trigger += 1
            if active.frames_since_last_trigger > self.close_grace_frames:
                to_close.append(key)

        for key in to_close:
            self._active.pop(key, None)

        if not triggered:
            return None

        key = assessment.track_ids
        if key not in self._active:
            event_id = self.repository.create_event(
                risk_category=assessment.category.value,
                risk_score_max=assessment.score,
                contributing_factors=list(assessment.contributing_factors),
                track_ids=list(key),
                evidence_paths=[],
                video_source=self.video_source,
            )
            active = _ActiveEvent(
                event_id=event_id,
                track_ids=key,
                max_score=assessment.score,
                max_category=assessment.category,
                factors=set(assessment.contributing_factors),
            )
            self._active[key] = active
        else:
            active = self._active[key]
            active.frames_since_last_trigger = 0
            active.max_score = max(active.max_score, assessment.score)
            if _SEVERITY_ORDER[assessment.category] > _SEVERITY_ORDER[active.max_category]:
                active.max_category = assessment.category
            active.factors.update(assessment.contributing_factors)

        if (
            annotated_frame is not None
            and len(active.evidence_paths) < self.max_evidence_per_event
        ):
            saved = save_evidence_frame(
                annotated_frame,
                self.events_dir,
                active.event_id,
                frame_idx,
            )
            active.evidence_paths.append(str(saved))

        self.repository.update_event(
            event_id=active.event_id,
            risk_category=active.max_category.value,
            risk_score_max=active.max_score,
            contributing_factors=sorted(active.factors),
            track_ids=list(active.track_ids),
            evidence_paths=active.evidence_paths,
        )
        return active.event_id

    def close_all(self) -> None:
        """Close all remaining active events cleanly at end of stream."""
        self._active.clear()
