"""Evidence frame capture utilities for CrossSafe (Phase 6)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def save_evidence_frame(
    frame: np.ndarray,
    events_dir: str | Path,
    event_id: int,
    frame_idx: int,
    jpeg_quality: int = 90,
) -> Path:
    """Save an annotated evidence frame under outputs/events/event_<id>/."""
    target_dir = Path(events_dir) / f"event_{event_id}"
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / f"frame_{frame_idx:06d}.jpg"
    ok = cv2.imwrite(
        str(out_path),
        frame,
        [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)],
    )
    if not ok:
        raise RuntimeError(f"Failed to write evidence frame: {out_path}")
    return out_path
