"""Multi-object tracking module using ByteTrack via Ultralytics (Phase 2)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
import tempfile
from typing import Iterable

import cv2
import numpy as np
import yaml

from crosssafe.detection.detector import CLASS_COLORS, DEFAULT_TARGET_CLASSES, resolve_device


class TrackStatus(str, Enum):
    """Lifecycle status of a tracked object."""

    ACTIVE = "ACTIVE"
    BUFFERING = "BUFFERING"
    LOST = "LOST"


@dataclass(frozen=True)
class TrackedObject:
    """Single tracked object at a given frame."""

    track_id: int
    bbox: tuple[float, float, float, float]
    center: tuple[float, float]
    class_id: int
    class_name: str
    confidence: float
    status: TrackStatus = TrackStatus.ACTIVE


@dataclass
class TrackHistory:
    """Trajectory history and lifecycle state for a single track ID."""

    track_id: int
    class_name: str
    first_frame: int
    last_frame: int
    status: TrackStatus = TrackStatus.ACTIVE
    frames_missing: int = 0
    reacquired_count: int = 0
    positions: deque[tuple[int, float, float]] = field(
        default_factory=lambda: deque(maxlen=120)
    )
    last_bbox: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)

    @property
    def lifetime_frames(self) -> int:
        """Number of frames elapsed between first and last observation."""
        return max(1, self.last_frame - self.first_frame + 1)


@dataclass(frozen=True)
class TrackingMetrics:
    """Summary tracking metrics observed over a video sequence."""

    total_unique_tracks: int
    active_tracks: int
    lost_tracks: int
    reacquired_tracks: int
    avg_track_lifetime_frames: float
    id_switches: int


class TrackStateManager:
    """Manages track histories, occlusion buffering, and tracking metrics."""

    def __init__(self, track_buffer: int = 30, history_maxlen: int = 120) -> None:
        self.track_buffer = max(1, int(track_buffer))
        self.history_maxlen = max(10, int(history_maxlen))
        self.active_tracks: dict[int, TrackHistory] = {}
        self.lost_tracks: dict[int, TrackHistory] = {}

    def update(
        self, frame_idx: int, detections: list[TrackedObject]
    ) -> dict[int, TrackHistory]:
        """Update track states for the current frame and retire expired tracks."""
        seen_ids: set[int] = set()

        for obj in detections:
            seen_ids.add(obj.track_id)
            cx, cy = obj.center
            if obj.track_id in self.active_tracks:
                hist = self.active_tracks[obj.track_id]
                if hist.status == TrackStatus.BUFFERING:
                    hist.reacquired_count += 1
                hist.status = TrackStatus.ACTIVE
                hist.frames_missing = 0
                hist.last_frame = frame_idx
                hist.last_bbox = obj.bbox
                hist.positions.append((frame_idx, cx, cy))
            else:
                hist = TrackHistory(
                    track_id=obj.track_id,
                    class_name=obj.class_name,
                    first_frame=frame_idx,
                    last_frame=frame_idx,
                    status=TrackStatus.ACTIVE,
                    frames_missing=0,
                    positions=deque(maxlen=self.history_maxlen),
                    last_bbox=obj.bbox,
                )
                hist.positions.append((frame_idx, cx, cy))
                self.active_tracks[obj.track_id] = hist

        expired_ids: list[int] = []
        for tid, hist in self.active_tracks.items():
            if tid in seen_ids:
                continue
            hist.frames_missing += 1
            if hist.frames_missing > self.track_buffer:
                hist.status = TrackStatus.LOST
                expired_ids.append(tid)
            else:
                hist.status = TrackStatus.BUFFERING

        for tid in expired_ids:
            self.lost_tracks[tid] = self.active_tracks.pop(tid)

        return self.active_tracks

    def get_metrics(self, id_switches: int = 0) -> TrackingMetrics:
        """Compute summary tracking metrics across active and retired tracks."""
        all_tracks = list(self.active_tracks.values()) + list(self.lost_tracks.values())
        total = len(all_tracks)
        avg_life = (
            sum(t.lifetime_frames for t in all_tracks) / total if total > 0 else 0.0
        )
        reacquired = sum(1 for t in all_tracks if t.reacquired_count > 0)
        return TrackingMetrics(
            total_unique_tracks=total,
            active_tracks=len(self.active_tracks),
            lost_tracks=len(self.lost_tracks),
            reacquired_tracks=reacquired,
            avg_track_lifetime_frames=round(avg_life, 2),
            id_switches=id_switches,
        )


def _bbox_center(bbox: tuple[float, float, float, float]) -> tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def _build_bytetrack_config(
    track_thresh: float,
    match_thresh: float,
    track_buffer: int,
) -> Path:
    """Write a temporary ByteTrack YAML config aligned with detection.yaml."""
    cfg = {
        "tracker_type": "bytetrack",
        "track_high_thresh": float(track_thresh),
        "track_low_thresh": max(0.05, float(track_thresh) * 0.3),
        "new_track_thresh": min(0.95, float(track_thresh) + 0.1),
        "track_buffer": int(track_buffer),
        "match_thresh": float(match_thresh),
        "fuse_score": True,
    }
    tmp = tempfile.NamedTemporaryFile(
        mode="w",
        suffix="_bytetrack.yaml",
        delete=False,
        encoding="utf-8",
    )
    yaml.safe_dump(cfg, tmp, sort_keys=False)
    tmp.close()
    return Path(tmp.name)


class CrossSafeTracker:
    """YOLOv8 + ByteTrack wrapper with trajectory history and lost-ID buffering."""

    def __init__(
        self,
        model_path: str | Path = "yolov8n.pt",
        classes: Iterable[str] = DEFAULT_TARGET_CLASSES,
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        imgsz: int = 640,
        device: str = "auto",
        track_thresh: float = 0.35,
        match_thresh: float = 0.80,
        track_buffer: int = 30,
    ) -> None:
        from ultralytics import YOLO

        self.model_path = str(model_path)
        self.target_classes = {c.strip().lower() for c in classes}
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.imgsz = int(imgsz)
        self.device = resolve_device(device)
        self.model = YOLO(self.model_path)
        self._tracker_cfg_path = _build_bytetrack_config(
            track_thresh=track_thresh,
            match_thresh=match_thresh,
            track_buffer=track_buffer,
        )
        self.state_manager = TrackStateManager(track_buffer=track_buffer)

    def update(self, frame_idx: int, frame: np.ndarray) -> list[TrackedObject]:
        """Run detection + ByteTrack on a single BGR frame."""
        results = self.model.track(
            source=frame,
            persist=True,
            tracker=str(self._tracker_cfg_path),
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )
        tracked: list[TrackedObject] = []
        if results:
            result = results[0]
            names = result.names or {}
            boxes = result.boxes
            if boxes is not None and len(boxes) > 0 and boxes.id is not None:
                xyxy_list = boxes.xyxy.cpu().tolist()
                cls_list = boxes.cls.cpu().tolist()
                conf_list = boxes.conf.cpu().tolist()
                id_list = boxes.id.int().cpu().tolist()

                for xyxy, cls_val, conf_val, tid in zip(
                    xyxy_list, cls_list, conf_list, id_list
                ):
                    cls_id = int(cls_val)
                    cls_name = str(names.get(cls_id, cls_id)).lower()
                    if cls_name not in self.target_classes:
                        continue
                    bbox = (
                        float(xyxy[0]),
                        float(xyxy[1]),
                        float(xyxy[2]),
                        float(xyxy[3]),
                    )
                    tracked.append(
                        TrackedObject(
                            track_id=int(tid),
                            bbox=bbox,
                            center=_bbox_center(bbox),
                            class_id=cls_id,
                            class_name=cls_name,
                            confidence=float(conf_val),
                            status=TrackStatus.ACTIVE,
                        )
                    )

        self.state_manager.update(frame_idx, tracked)
        return tracked

    def get_metrics(self) -> TrackingMetrics:
        """Return tracking summary metrics observed so far."""
        return self.state_manager.get_metrics()


def draw_tracks(
    frame: np.ndarray,
    tracked_objects: list[TrackedObject],
    histories: dict[int, TrackHistory] | None = None,
    fps: float | None = None,
    device: str | None = None,
    trail_length: int = 15,
) -> np.ndarray:
    """Draw bounding boxes, track IDs, short trajectory trails, and HUD overlay."""
    annotated = frame.copy()
    for obj in tracked_objects:
        x1, y1, x2, y2 = (int(v) for v in obj.bbox)
        color = CLASS_COLORS.get(obj.class_name, (0, 255, 0))
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        label = f"ID #{obj.track_id} {obj.class_name} {obj.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        top = max(0, y1 - th - 6)
        cv2.rectangle(annotated, (x1, top), (x1 + tw + 6, y1), color, -1)
        cv2.putText(
            annotated,
            label,
            (x1 + 3, max(th + 2, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

        if histories and obj.track_id in histories:
            pts = list(histories[obj.track_id].positions)[-trail_length:]
            for i in range(1, len(pts)):
                p1 = (int(pts[i - 1][1]), int(pts[i - 1][2]))
                p2 = (int(pts[i][1]), int(pts[i][2]))
                cv2.line(annotated, p1, p2, color, 2)

    hud_parts: list[str] = [f"Tracks: {len(tracked_objects)}"]
    if fps is not None:
        hud_parts.append(f"FPS: {fps:.1f}")
    if device is not None:
        hud_parts.append(f"Device: {device}")
    cv2.putText(
        annotated,
        " | ".join(hud_parts),
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return annotated
