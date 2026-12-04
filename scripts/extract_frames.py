"""Extract evenly spaced frames from a video for manual YOLO annotation."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from crosssafe.video.reader import VideoReader


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract frames for YOLO dataset labeling.")
    parser.add_argument("--source", required=True, help="Path to source video.")
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "data" / "annotations" / "raw_frames"),
        help="Output folder for extracted JPG frames.",
    )
    parser.add_argument("--step", type=int, default=15, help="Save 1 frame every N frames.")
    parser.add_argument("--max-images", type=int, default=100, help="Maximum images to extract.")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.source).stem
    saved = 0

    with VideoReader(args.source) as reader:
        for frame_idx, frame in reader.frames():
            if frame_idx % max(1, args.step) != 0:
                continue
            out_file = out_dir / f"{stem}_f{frame_idx:06d}.jpg"
            cv2.imwrite(str(out_file), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            saved += 1
            if saved >= args.max_images:
                break

    print(f"Extracted {saved} frames into: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
