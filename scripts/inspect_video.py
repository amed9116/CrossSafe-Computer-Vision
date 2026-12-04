"""Inspect video metadata without running inference."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from crosssafe.video.reader import VideoReader


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect a video source metadata.")
    parser.add_argument("--source", required=True, help="Path to video file or webcam index.")
    args = parser.parse_args()

    source: str | int = int(args.source) if args.source.isdigit() else args.source
    with VideoReader(source) as reader:
        meta = reader.open()
        duration = meta.frame_count / meta.fps if meta.frame_count > 0 and meta.fps > 0 else 0.0
        print(f"Source      : {meta.source}")
        print(f"Webcam      : {meta.is_webcam}")
        print(f"Resolution  : {meta.width}x{meta.height}")
        print(f"FPS         : {meta.fps:.2f}")
        print(f"Frame Count : {meta.frame_count}")
        print(f"Duration    : {duration:.2f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
