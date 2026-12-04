"""Unit tests for Phase 1 video I/O and detection helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from crosssafe.detection.detector import Detection, draw_detections, resolve_device
from crosssafe.video.reader import VideoReader
from crosssafe.video.writer import VideoWriter


def test_video_writer_and_reader_roundtrip(tmp_path: Path) -> None:
    """Verify VideoWriter writes frames and VideoReader reads metadata & frames cleanly."""
    video_path = tmp_path / "synthetic_io.mp4"
    width, height, fps, num_frames = 320, 240, 20.0, 5

    with VideoWriter(video_path, width=width, height=height, fps=fps) as writer:
        for i in range(num_frames):
            frame = np.full((height, width, 3), fill_value=i * 30, dtype=np.uint8)
            writer.write(frame)

    assert video_path.exists()

    with VideoReader(video_path) as reader:
        meta = reader.open()
        assert meta.width == width
        assert meta.height == height
        assert meta.is_webcam is False
        frames = list(reader.frames())
        assert len(frames) == num_frames
        assert frames[0][1].shape == (height, width, 3)


def test_video_reader_missing_file_raises(tmp_path: Path) -> None:
    """Verify VideoReader raises FileNotFoundError for missing video files."""
    reader = VideoReader(tmp_path / "does_not_exist.mp4")
    with pytest.raises(FileNotFoundError):
        reader.open()


def test_resolve_device_cpu_explicit() -> None:
    """Verify explicit CPU mode always resolves to 'cpu'."""
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("CPU") == "cpu"


def test_draw_detections_preserves_shape() -> None:
    """Verify draw_detections returns an annotated frame of matching dimensions."""
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    detections = [
        Detection(bbox=(10.0, 20.0, 80.0, 120.0), class_id=0, class_name="person", confidence=0.88),
        Detection(bbox=(120.0, 50.0, 260.0, 160.0), class_id=2, class_name="car", confidence=0.92),
    ]
    out = draw_detections(frame, detections, fps=25.0, device="cpu")
    assert out.shape == frame.shape
    assert out is not frame
