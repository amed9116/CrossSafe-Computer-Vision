"""Interactive OpenCV tool to draw CrossSafe ROI polygons and stop line."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from crosssafe.geometry.roi import CrosswalkGeometry, draw_geometry, to_normalized
from crosssafe.video.reader import VideoReader


def _load_first_frame(source: str) -> cv2.typing.MatLike:
    path = Path(source)
    if path.exists() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
        img = cv2.imread(str(path))
        if img is None:
            raise RuntimeError(f"Failed to read image: {path}")
        return img

    src: str | int = int(source) if source.isdigit() else source
    with VideoReader(src) as reader:
        for _, frame in reader.frames(max_frames=1):
            return frame
    raise RuntimeError(f"Could not extract frame from source: {source}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Define crosswalk ROI, approach zone, and stop line.")
    parser.add_argument("--source", required=True, help="Image, video path, or webcam index.")
    parser.add_argument(
        "--config",
        default=str(PROJECT_ROOT / "configs" / "camera_01.yaml"),
        help="Camera YAML path to update.",
    )
    args = parser.parse_args()

    frame = _load_first_frame(args.source)
    h, w = frame.shape[:2]
    config_path = Path(args.config)
    geometry = (
        CrosswalkGeometry.from_yaml(config_path)
        if config_path.exists()
        else CrosswalkGeometry()
    )

    stages = ["crosswalk_roi", "approach_zone", "stop_line"]
    stage_idx = 0
    current_px: list[tuple[int, int]] = []

    def on_mouse(event: int, x: int, y: int, flags: int, param: object) -> None:
        nonlocal current_px
        if event == cv2.EVENT_LBUTTONDOWN:
            if stages[stage_idx] == "stop_line" and len(current_px) >= 2:
                current_px = []
            current_px.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN and current_px:
            current_px.pop()

    win_name = "CrossSafe ROI Tool (LClick=Add, RClick=Undo, N=Next, S=Save, Q=Quit)"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win_name, on_mouse)

    while True:
        canvas = draw_geometry(frame, geometry)
        for pt in current_px:
            cv2.circle(canvas, pt, 5, (0, 255, 0), -1)
        if len(current_px) >= 2:
            for i in range(len(current_px) - 1):
                cv2.line(canvas, current_px[i], current_px[i + 1], (0, 255, 0), 2)

        cv2.putText(
            canvas,
            f"Stage: {stages[stage_idx]} | Points: {len(current_px)} | [N]ext [S]ave [Q]uit",
            (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )
        cv2.imshow(win_name, canvas)
        key = cv2.waitKey(30) & 0xFF

        if key in (ord("q"), 27):
            break
        if key == ord("n"):
            norm = to_normalized(current_px, w, h)
            setattr(geometry, stages[stage_idx], norm)
            current_px = []
            stage_idx = (stage_idx + 1) % len(stages)
        elif key == ord("s"):
            if current_px:
                norm = to_normalized(current_px, w, h)
                setattr(geometry, stages[stage_idx], norm)
            geometry.save_yaml(config_path)
            print(f"Saved normalized ROI geometry to: {config_path}")
            break

    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
