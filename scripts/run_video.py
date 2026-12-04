"""CrossSafe — Video pipeline supporting detect (P1), track (P2), and full (P1-P6) modes."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from crosssafe.behavior.pedestrian_state import PedestrianTrackerState
from crosssafe.behavior.risk_engine import RiskAssessment, RiskConfig, RiskEngine, RiskLevel
from crosssafe.behavior.vehicle_state import VehicleTrackerState
from crosssafe.config import load_yaml, resolve_camera_config_path
from crosssafe.detection.detector import CrossSafeDetector, draw_detections
from crosssafe.events.event_manager import EventManager
from crosssafe.geometry.calibration import CalibrationInfo
from crosssafe.geometry.roi import CrosswalkGeometry, draw_geometry
from crosssafe.storage.repository import EventRepository
from crosssafe.tracking.tracker import CrossSafeTracker, draw_tracks
from crosssafe.video.reader import VideoReader
from crosssafe.video.writer import VideoWriter

VEHICLE_CLASSES = {"car", "truck", "bus", "motorcycle"}

_RISK_COLORS = {
    RiskLevel.LOW: (60, 200, 60),
    RiskLevel.MEDIUM: (0, 180, 255),
    RiskLevel.HIGH: (0, 0, 255),
}


def resolve_model_path(model_name: str, models_dir: Path) -> str:
    """Use local models/ weight if present, otherwise pass model_name to Ultralytics."""
    candidate = models_dir / model_name
    if candidate.exists():
        return str(candidate)
    return model_name


def _draw_risk_overlay(
    frame: np.ndarray,
    assessment: RiskAssessment,
    fps: float,
    device: str,
) -> np.ndarray:
    out = frame.copy()
    color = _RISK_COLORS.get(assessment.category, (255, 255, 255))
    ttc_txt = f"{assessment.ttc_seconds:.2f}s" if assessment.ttc_seconds is not None else "N/A"
    banner = (
        f"Risk: {assessment.category.value} ({assessment.score:.2f}) | "
        f"TTC: {ttc_txt} | FPS: {fps:.1f} | {device}"
    )
    cv2.rectangle(out, (8, 8), (min(out.shape[1] - 8, 720), 64), (20, 20, 20), -1)
    cv2.putText(out, banner, (14, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 2, cv2.LINE_AA)
    if assessment.contributing_factors:
        factors_txt = "Factors: " + ", ".join(assessment.contributing_factors[:3])
        cv2.putText(
            out,
            factors_txt,
            (14, 54),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )
    return out


def _write_live_snapshot(
    outputs_dir: Path,
    frame: np.ndarray,
    assessment: RiskAssessment,
    fps: float,
    frame_idx: int,
    source: str,
) -> None:
    """Persist latest frame and risk state for Streamlit Live View."""
    live_img = outputs_dir / "live_frame.jpg"
    cv2.imwrite(str(live_img), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    live_state = {
        "frame_idx": frame_idx,
        "source": source,
        "fps": round(fps, 2),
        "risk_score": assessment.score,
        "risk_category": assessment.category.value,
        "contributing_factors": assessment.contributing_factors,
        "ttc_seconds": assessment.ttc_seconds,
        "track_ids": list(assessment.track_ids),
        "updated_at": time.time(),
    }
    (outputs_dir / "live_state.json").write_text(
        json.dumps(live_state, ensure_ascii=False), encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run CrossSafe pipeline on a video.")
    parser.add_argument("--source", required=True, help="Path to video file or webcam index.")
    parser.add_argument("--output", default=None, help="Optional output annotated video path.")
    parser.add_argument(
        "--mode",
        default="full",
        choices=["detect", "track", "full"],
        help="Pipeline mode: 'detect' (P1), 'track' (P2), or 'full' (P1-P6, default).",
    )
    parser.add_argument(
        "--device",
        default=None,
        choices=["auto", "cuda", "cpu"],
        help="Override runtime device (auto, cuda, cpu).",
    )
    parser.add_argument(
        "--camera-config",
        default=None,
        help="Path to camera ROI & calibration YAML (auto-resolved per video if omitted).",
    )
    parser.add_argument("--max-frames", type=int, default=None, help="Limit number of frames.")
    parser.add_argument("--no-save", action="store_true", help="Do not write output video.")
    args = parser.parse_args()

    app_cfg = load_yaml(PROJECT_ROOT / "configs" / "app.yaml")
    det_cfg = load_yaml(PROJECT_ROOT / "configs" / "detection.yaml")

    det_section = det_cfg.get("detection", {})
    trk_section = det_cfg.get("tracking", {})
    risk_section = det_cfg.get("risk_engine", {})
    runtime_section = app_cfg.get("runtime", {})
    paths_section = app_cfg.get("paths", {})

    requested_device = args.device or runtime_section.get("device", "auto")
    models_dir = PROJECT_ROOT / paths_section.get("models_dir", "models")
    outputs_dir = PROJECT_ROOT / paths_section.get("outputs_dir", "outputs")
    events_dir = PROJECT_ROOT / paths_section.get("events_dir", "outputs/events")
    db_path = PROJECT_ROOT / paths_section.get("database_path", "outputs/crosssafe.db")

    model_path = resolve_model_path(det_section.get("model", "yolov8n.pt"), models_dir)
    classes = det_section.get("classes", ["person", "car", "truck", "bus", "motorcycle"])

    if args.mode in ("track", "full"):
        runner: CrossSafeTracker | CrossSafeDetector = CrossSafeTracker(
            model_path=model_path,
            classes=classes,
            conf_threshold=det_section.get("conf_threshold", 0.35),
            iou_threshold=det_section.get("iou_threshold", 0.45),
            imgsz=det_section.get("imgsz", 640),
            device=requested_device,
            track_thresh=trk_section.get("track_thresh", 0.35),
            match_thresh=trk_section.get("match_thresh", 0.80),
            track_buffer=trk_section.get("track_buffer", 30),
        )
    else:
        runner = CrossSafeDetector(
            model_path=model_path,
            classes=classes,
            conf_threshold=det_section.get("conf_threshold", 0.35),
            iou_threshold=det_section.get("iou_threshold", 0.45),
            imgsz=det_section.get("imgsz", 640),
            device=requested_device,
        )

    source: str | int = int(args.source) if args.source.isdigit() else args.source
    writer: VideoWriter | None = None
    class_counts: Counter[str] = Counter()
    frames_processed = 0
    triggered_events: set[int] = set()
    t_start = time.perf_counter()

    with VideoReader(source) as reader:
        meta = reader.open()
        if not args.no_save:
            if args.output:
                out_path = Path(args.output)
            else:
                stem = "webcam" if meta.is_webcam else Path(meta.source).stem
                out_dir = PROJECT_ROOT / paths_section.get("annotated_dir", "outputs/annotated")
                out_path = out_dir / f"{stem}_{args.mode}.mp4"
            writer = VideoWriter(out_path, meta.width, meta.height, meta.fps)
            writer.open()

        cam_cfg_path = (
            Path(args.camera_config)
            if args.camera_config
            else resolve_camera_config_path(args.source, PROJECT_ROOT / "configs")
        )
        if not cam_cfg_path.exists():
            cam_cfg_path = PROJECT_ROOT / "configs" / "camera_01.yaml"

        geometry = CrosswalkGeometry.from_yaml(cam_cfg_path)
        calibration = CalibrationInfo.from_yaml(cam_cfg_path)
        crosswalk_px = geometry.crosswalk_px(meta.width, meta.height)
        approach_px = geometry.approach_px(meta.width, meta.height)
        stop_line_px = geometry.stop_line_px(meta.width, meta.height)

        dist_cfg = risk_section.get("distance_thresholds_px", {})
        risk_cfg = RiskConfig(
            window_frames=int(risk_section.get("window_frames", 15)),
            high_distance_px=float(dist_cfg.get("high", 80.0)),
            medium_distance_px=float(dist_cfg.get("medium", 160.0)),
            fast_vehicle_speed_px=float(
                risk_section.get("fast_vehicle_speed_px_per_frame", 8.0)
            ),
            track_buffer=int(trk_section.get("track_buffer", 30)),
            weights=dict(risk_section.get("weights", RiskConfig().weights)),
        )
        risk_engine = RiskEngine(config=risk_cfg, calibration=calibration, fps=meta.fps)
        repo = EventRepository(db_path)
        event_manager = EventManager(
            repository=repo,
            events_dir=events_dir,
            video_source=str(args.source),
            min_category=RiskLevel.MEDIUM,
        )
        ped_states: dict[int, PedestrianTrackerState] = {}
        veh_states: dict[int, VehicleTrackerState] = {}

        try:
            for frame_idx, frame in reader.frames(max_frames=args.max_frames):
                frames_processed += 1
                elapsed = max(time.perf_counter() - t_start, 1e-6)
                avg_fps = frames_processed / elapsed

                if args.mode == "detect":
                    assert isinstance(runner, CrossSafeDetector)
                    detections = runner.detect(frame)
                    for det in detections:
                        class_counts[det.class_name] += 1
                    if writer is not None:
                        writer.write(
                            draw_detections(frame, detections, fps=avg_fps, device=runner.device)
                        )
                    continue

                assert isinstance(runner, CrossSafeTracker)
                tracked = runner.update(frame_idx, frame)
                for obj in tracked:
                    class_counts[obj.class_name] += 1

                if args.mode == "track":
                    if writer is not None:
                        writer.write(
                            draw_tracks(
                                frame,
                                tracked,
                                histories=runner.state_manager.active_tracks,
                                fps=avg_fps,
                                device=runner.device,
                            )
                        )
                    continue

                # Full mode (Phases 1-6)
                ped_inputs: dict[int, tuple[PedestrianTrackerState, tuple[float, float]]] = {}
                veh_inputs: dict[int, tuple[VehicleTrackerState, tuple[float, float]]] = {}

                for obj in tracked:
                    hist = runner.state_manager.active_tracks.get(obj.track_id)
                    if hist is None:
                        continue
                    if obj.class_name == "person":
                        st = ped_states.setdefault(
                            obj.track_id, PedestrianTrackerState(track_id=obj.track_id)
                        )
                        st.update(hist.positions, crosswalk_px)
                        ped_inputs[obj.track_id] = (st, obj.center)
                    elif obj.class_name in VEHICLE_CLASSES:
                        st_v = veh_states.setdefault(
                            obj.track_id, VehicleTrackerState(track_id=obj.track_id)
                        )
                        st_v.update(
                            hist.positions,
                            approach_px,
                            crosswalk_px,
                            stop_line_px,
                            fast_speed_thresh=risk_cfg.fast_vehicle_speed_px,
                        )
                        veh_inputs[obj.track_id] = (st_v, obj.center)

                assessment = risk_engine.evaluate_frame(frame_idx, ped_inputs, veh_inputs)
                annotated = draw_geometry(frame, geometry)
                annotated = draw_tracks(
                    annotated,
                    tracked,
                    histories=runner.state_manager.active_tracks,
                )
                annotated = _draw_risk_overlay(annotated, assessment, avg_fps, runner.device)

                eid = event_manager.process(frame_idx, assessment, annotated_frame=annotated)
                if eid is not None:
                    triggered_events.add(eid)

                if frame_idx % 3 == 0 or eid is not None:
                    _write_live_snapshot(
                        outputs_dir, annotated, assessment, avg_fps, frame_idx, str(args.source)
                    )

                if writer is not None:
                    writer.write(annotated)
        finally:
            event_manager.close_all()
            if writer is not None:
                writer.close()

    total_elapsed = max(time.perf_counter() - t_start, 1e-6)
    avg_fps = frames_processed / total_elapsed

    print("=" * 60)
    print(f"CrossSafe ({args.mode.upper()}) — Run Summary")
    print("=" * 60)
    print(f"Source           : {args.source}")
    print(f"Device Used      : {runner.device}")
    print(f"Frames Processed : {frames_processed}")
    print(f"Observed Avg FPS : {avg_fps:.2f}")
    print(f"Detections Total : {sum(class_counts.values())}")
    print(f"By Class         : {dict(class_counts)}")
    if isinstance(runner, CrossSafeTracker):
        m = runner.get_metrics()
        print(f"Unique Tracks    : {m.total_unique_tracks} | Lost: {m.lost_tracks}")
    if args.mode == "full":
        print(f"Events Recorded  : {len(triggered_events)}")
    if writer is not None:
        print(f"Output Video     : {writer.output_path}")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
