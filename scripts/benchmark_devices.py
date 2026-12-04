"""Benchmark CrossSafe detection + tracking speed on CUDA vs CPU."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from crosssafe.config import load_yaml
from crosssafe.metrics.evaluation import compute_system_metrics
from crosssafe.tracking.tracker import CrossSafeTracker
from crosssafe.video.reader import VideoReader


def _resolve_model_path(model_name: str, models_dir: Path) -> str:
    candidate = models_dir / model_name
    return str(candidate) if candidate.exists() else model_name


def run_benchmark_for_device(
    source: str,
    device: str,
    max_frames: int,
) -> dict:
    app_cfg = load_yaml(PROJECT_ROOT / "configs" / "app.yaml")
    det_cfg = load_yaml(PROJECT_ROOT / "configs" / "detection.yaml")
    det_sec = det_cfg.get("detection", {})
    trk_sec = det_cfg.get("tracking", {})
    paths_sec = app_cfg.get("paths", {})

    models_dir = PROJECT_ROOT / paths_sec.get("models_dir", "models")
    model_path = _resolve_model_path(det_sec.get("model", "yolov8n.pt"), models_dir)

    tracker = CrossSafeTracker(
        model_path=model_path,
        classes=det_sec.get("classes", ["person", "car", "truck", "bus", "motorcycle"]),
        conf_threshold=det_sec.get("conf_threshold", 0.35),
        iou_threshold=det_sec.get("iou_threshold", 0.45),
        imgsz=det_sec.get("imgsz", 640),
        device=device,
        track_thresh=trk_sec.get("track_thresh", 0.35),
        match_thresh=trk_sec.get("match_thresh", 0.80),
        track_buffer=trk_sec.get("track_buffer", 30),
    )

    frames_processed = 0
    t0 = time.perf_counter()
    with VideoReader(source) as reader:
        for frame_idx, frame in reader.frames(max_frames=max_frames):
            tracker.update(frame_idx, frame)
            frames_processed += 1
    elapsed = max(1e-6, time.perf_counter() - t0)

    unique_tracks = len(tracker.state_manager.active_tracks) + len(
        tracker.state_manager.lost_tracks
    )
    metrics = compute_system_metrics(
        source=str(source),
        device_used=tracker.device,
        frames_processed=frames_processed,
        total_duration_sec=elapsed,
        unique_tracks=unique_tracks,
    )
    return {
        "requested_device": device,
        "device_used": metrics.device_used,
        "frames_processed": metrics.frames_processed,
        "total_duration_sec": metrics.total_duration_sec,
        "avg_fps": metrics.avg_fps,
        "avg_latency_ms": metrics.avg_latency_ms,
        "unique_tracks": metrics.unique_tracks,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark CrossSafe on CUDA vs CPU.")
    parser.add_argument(
        "--source",
        default=str(PROJECT_ROOT / "data" / "videos" / "Design sans titre (1).mp4"),
        help="Video path to benchmark.",
    )
    parser.add_argument("--max-frames", type=int, default=60, help="Frames per device run.")
    args = parser.parse_args()

    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.insert(0, "cuda")

    results = [run_benchmark_for_device(args.source, dev, args.max_frames) for dev in devices]

    out_path = PROJECT_ROOT / "outputs" / "reports" / "benchmark_cuda_vs_cpu.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source": args.source,
        "max_frames": args.max_frames,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "results": results,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("=" * 60)
    print("CrossSafe Benchmark — CUDA vs CPU")
    print("=" * 60)
    for r in results:
        print(
            f"Device: {r['device_used']:4s} | Frames: {r['frames_processed']} | "
            f"FPS: {r['avg_fps']:6.2f} | Latency: {r['avg_latency_ms']:6.2f} ms"
        )
    print(f"Saved report: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
