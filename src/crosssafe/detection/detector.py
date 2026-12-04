"""YOLOv8 object detection module for CrossSafe (Phase 1)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import torch


DEFAULT_TARGET_CLASSES = ("person", "car", "truck", "bus", "motorcycle")

CLASS_COLORS: dict[str, tuple[int, int, int]] = {
    "person": (0, 200, 255),
    "car": (255, 160, 0),
    "truck": (255, 80, 80),
    "bus": (180, 0, 255),
    "motorcycle": (0, 255, 120),
}


@dataclass(frozen=True)
class Detection:
    """Single filtered object detection in xyxy pixel coordinates."""

    bbox: tuple[float, float, float, float]
    class_id: int
    class_name: str
    confidence: float


def resolve_device(requested: str = "auto") -> str:
    """Resolve runtime device ('cuda' or 'cpu'), never assuming CUDA is available."""
    req = requested.strip().lower()
    if req == "cpu":
        return "cpu"
    if req == "cuda":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


class CrossSafeDetector:
    """Wrapper around Ultralytics YOLO with class filtering and explicit CPU fallback."""

    def __init__(
        self,
        model_path: str | Path = "yolov8n.pt",
        classes: Iterable[str] = DEFAULT_TARGET_CLASSES,
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        imgsz: int = 640,
        device: str = "auto",
    ) -> None:
        from ultralytics import YOLO

        self.model_path = str(model_path)
        self.target_classes = {c.strip().lower() for c in classes}
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.imgsz = int(imgsz)
        self.device = resolve_device(device)
        self.model = YOLO(self.model_path)

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Run inference on a single BGR frame and return filtered detections."""
        results = self.model.predict(
            source=frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )
        if not results:
            return []

        result = results[0]
        names = result.names or {}
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []

        detections: list[Detection] = []
        xyxy_list = boxes.xyxy.cpu().tolist()
        cls_list = boxes.cls.cpu().tolist()
        conf_list = boxes.conf.cpu().tolist()

        for xyxy, cls_val, conf_val in zip(xyxy_list, cls_list, conf_list):
            cls_id = int(cls_val)
            cls_name = str(names.get(cls_id, cls_id)).lower()
            if cls_name not in self.target_classes:
                continue
            detections.append(
                Detection(
                    bbox=(
                        float(xyxy[0]),
                        float(xyxy[1]),
                        float(xyxy[2]),
                        float(xyxy[3]),
                    ),
                    class_id=cls_id,
                    class_name=cls_name,
                    confidence=float(conf_val),
                )
            )
        return detections


def draw_detections(
    frame: np.ndarray,
    detections: list[Detection],
    fps: float | None = None,
    device: str | None = None,
) -> np.ndarray:
    """Draw bounding boxes, class labels, and optional FPS/device overlay."""
    annotated = frame.copy()
    for det in detections:
        x1, y1, x2, y2 = (int(v) for v in det.bbox)
        color = CLASS_COLORS.get(det.class_name, (0, 255, 0))
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        label = f"{det.class_name} {det.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        top = max(0, y1 - th - 6)
        cv2.rectangle(annotated, (x1, top), (x1 + tw + 6, y1), color, -1)
        cv2.putText(
            annotated,
            label,
            (x1 + 3, max(th + 2, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

    hud_parts: list[str] = [f"Detections: {len(detections)}"]
    if fps is not None:
        hud_parts.append(f"FPS: {fps:.1f}")
    if device is not None:
        hud_parts.append(f"Device: {device}")
    hud = " | ".join(hud_parts)
    cv2.putText(
        annotated,
        hud,
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return annotated
