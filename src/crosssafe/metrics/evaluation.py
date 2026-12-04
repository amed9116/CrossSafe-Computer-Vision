"""Quantitative evaluation metrics for CrossSafe (Phase 8).

Strictly separates:
  - System metrics (FPS, latency, ID switches): always computable.
  - Detection metrics (Precision, Recall, F1): only with ground-truth boxes.
  - Event metrics (FP/min, FN, Precision, Recall): only with annotated reference events.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Sequence


@dataclass(frozen=True)
class SystemMetrics:
    """Measured runtime and system-level performance metrics."""

    source: str
    device_used: str
    frames_processed: int
    total_duration_sec: float
    avg_fps: float
    avg_latency_ms: float
    unique_tracks: int
    id_switches: int = 0
    events_total: int = 0
    events_high: int = 0
    events_medium: int = 0
    events_low: int = 0


@dataclass(frozen=True)
class DetectionMetrics:
    """Object detection metrics computed against ground-truth bounding boxes."""

    iou_threshold: float
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1_score: float


@dataclass(frozen=True)
class EventMetrics:
    """Risk event metrics computed against annotated reference event intervals."""

    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1_score: float
    fp_per_minute: float


@dataclass
class EvaluationReport:
    """Structured Phase 8 evaluation report with explicit measurement conditions."""

    system: SystemMetrics
    detection: DetectionMetrics | None = None
    events: EventMetrics | None = None
    conditions: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize report into a JSON-compatible dictionary."""
        return {
            "system": asdict(self.system),
            "detection": asdict(self.detection) if self.detection is not None else None,
            "events": asdict(self.events) if self.events is not None else None,
            "conditions": dict(self.conditions),
        }


def compute_iou(
    box_a: Sequence[float],
    box_b: Sequence[float],
) -> float:
    """Compute Intersection-over-Union (IoU) between two [x1, y1, x2, y2] boxes."""
    ax1, ay1, ax2, ay2 = float(box_a[0]), float(box_a[1]), float(box_a[2]), float(box_a[3])
    bx1, by1, bx2, by2 = float(box_b[0]), float(box_b[1]), float(box_b[2]), float(box_b[3])

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0.0 else 0.0


def _safe_prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0.0
        else 0.0
    )
    return round(precision, 4), round(recall, 4), round(f1, 4)


def evaluate_detections(
    predictions_per_frame: Sequence[Sequence[tuple[str, Sequence[float]]]],
    ground_truth_per_frame: Sequence[Sequence[tuple[str, Sequence[float]]]],
    iou_threshold: float = 0.5,
) -> DetectionMetrics:
    """Evaluate predicted (class_name, [x1, y1, x2, y2]) boxes against ground truth."""
    if len(predictions_per_frame) != len(ground_truth_per_frame):
        raise ValueError("Predictions and ground truth must have the same frame count.")

    tp = 0
    fp = 0
    fn = 0

    for preds, gts in zip(predictions_per_frame, ground_truth_per_frame):
        matched_gt: set[int] = set()
        for pred_cls, pred_box in preds:
            best_iou = 0.0
            best_idx = -1
            for idx, (gt_cls, gt_box) in enumerate(gts):
                if idx in matched_gt or gt_cls != pred_cls:
                    continue
                iou = compute_iou(pred_box, gt_box)
                if iou >= iou_threshold and iou > best_iou:
                    best_iou = iou
                    best_idx = idx
            if best_idx >= 0:
                matched_gt.add(best_idx)
                tp += 1
            else:
                fp += 1
        fn += len(gts) - len(matched_gt)

    precision, recall, f1 = _safe_prf(tp, fp, fn)
    return DetectionMetrics(
        iou_threshold=iou_threshold,
        tp=tp,
        fp=fp,
        fn=fn,
        precision=precision,
        recall=recall,
        f1_score=f1,
    )


def evaluate_events(
    predicted_intervals: Sequence[tuple[int, int]],
    ground_truth_intervals: Sequence[tuple[int, int]],
    video_duration_sec: float,
    tolerance_frames: int = 10,
) -> EventMetrics:
    """Evaluate predicted event frame intervals against annotated reference intervals."""
    matched_gt: set[int] = set()
    tp = 0
    fp = 0

    for p_start, p_end in predicted_intervals:
        best_idx = -1
        for idx, (g_start, g_end) in enumerate(ground_truth_intervals):
            if idx in matched_gt:
                continue
            # Intervals match if they overlap within tolerance_frames
            if p_end >= (g_start - tolerance_frames) and p_start <= (g_end + tolerance_frames):
                best_idx = idx
                break
        if best_idx >= 0:
            matched_gt.add(best_idx)
            tp += 1
        else:
            fp += 1

    fn = len(ground_truth_intervals) - len(matched_gt)
    precision, recall, f1 = _safe_prf(tp, fp, fn)
    minutes = video_duration_sec / 60.0 if video_duration_sec > 0 else 0.0
    fp_per_minute = round(fp / minutes, 4) if minutes > 0 else 0.0

    return EventMetrics(
        tp=tp,
        fp=fp,
        fn=fn,
        precision=precision,
        recall=recall,
        f1_score=f1,
        fp_per_minute=fp_per_minute,
    )


def compute_system_metrics(
    source: str,
    device_used: str,
    frames_processed: int,
    total_duration_sec: float,
    unique_tracks: int,
    id_switches: int = 0,
    events_by_category: dict[str, int] | None = None,
) -> SystemMetrics:
    """Build SystemMetrics from observed pipeline run statistics."""
    dur = max(0.0, float(total_duration_sec))
    avg_fps = round(frames_processed / dur, 2) if dur > 0 and frames_processed > 0 else 0.0
    avg_latency_ms = round((dur * 1000.0) / frames_processed, 2) if frames_processed > 0 else 0.0
    counts = events_by_category or {}
    h = int(counts.get("HIGH", 0))
    m = int(counts.get("MEDIUM", 0))
    lo = int(counts.get("LOW", 0))
    return SystemMetrics(
        source=source,
        device_used=device_used,
        frames_processed=int(frames_processed),
        total_duration_sec=round(dur, 3),
        avg_fps=avg_fps,
        avg_latency_ms=avg_latency_ms,
        unique_tracks=int(unique_tracks),
        id_switches=int(id_switches),
        events_total=h + m + lo,
        events_high=h,
        events_medium=m,
        events_low=lo,
    )
