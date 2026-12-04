"""Video reading utilities for CrossSafe (Phase 1)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


@dataclass(frozen=True)
class VideoMetadata:
    """Metadata describing an opened video source."""

    source: str
    width: int
    height: int
    fps: float
    frame_count: int
    is_webcam: bool


class VideoReader:
    """Context-managed wrapper around OpenCV VideoCapture."""

    def __init__(self, source: str | int) -> None:
        self.raw_source = source
        self.is_webcam = isinstance(source, int) or (
            isinstance(source, str) and source.isdigit()
        )
        self._capture_source: str | int = (
            int(source) if isinstance(source, str) and source.isdigit() else source
        )
        self._cap: cv2.VideoCapture | None = None

    def open(self) -> VideoMetadata:
        """Open the video source and return its metadata."""
        if not self.is_webcam:
            path = Path(str(self._capture_source))
            if not path.exists():
                raise FileNotFoundError(f"Video source not found: {path}")

        cap = cv2.VideoCapture(self._capture_source)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video source: {self.raw_source}")

        self._cap = cap
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0.0:
            fps = 30.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or -1)

        return VideoMetadata(
            source=str(self.raw_source),
            width=width,
            height=height,
            fps=fps,
            frame_count=frame_count,
            is_webcam=self.is_webcam,
        )

    def frames(self, max_frames: int | None = None) -> Iterator[tuple[int, np.ndarray]]:
        """Yield (frame_index, frame_bgr) until EOF or max_frames is reached."""
        if self._cap is None:
            self.open()
        assert self._cap is not None

        idx = 0
        while True:
            if max_frames is not None and idx >= max_frames:
                break
            ok, frame = self._cap.read()
            if not ok or frame is None:
                break
            yield idx, frame
            idx += 1

    def close(self) -> None:
        """Release the underlying VideoCapture resource."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "VideoReader":
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
