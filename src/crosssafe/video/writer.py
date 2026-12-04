"""Video writing utilities for CrossSafe (Phase 1)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


class VideoWriter:
    """Context-managed wrapper around OpenCV VideoWriter.
    
    Writes with mp4v codec, then converts to H.264 on close for browser compatibility.
    """

    def __init__(
        self,
        output_path: str | Path,
        width: int,
        height: int,
        fps: float = 30.0,
        codec: str = "mp4v",
    ) -> None:
        self.output_path = Path(output_path)
        self.width = width
        self.height = height
        self.fps = fps if fps > 0 else 30.0
        self.codec = codec
        self._writer: cv2.VideoWriter | None = None
        self._temp_path: Path | None = None

    def open(self) -> None:
        """Create parent directories and initialize the OpenCV VideoWriter."""
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Write to a temp file first, convert on close
        self._temp_path = self.output_path.with_suffix(".tmp.mp4")
        
        fourcc = cv2.VideoWriter_fourcc(*self.codec)
        writer = cv2.VideoWriter(
            str(self._temp_path),
            fourcc,
            self.fps,
            (self.width, self.height),
        )
        if not writer.isOpened():
            raise RuntimeError(f"Failed to open VideoWriter for: {self.output_path}")
        self._writer = writer

    def write(self, frame: np.ndarray) -> None:
        """Write a single BGR frame, resizing if dimensions differ."""
        if self._writer is None:
            self.open()
        assert self._writer is not None

        if frame.shape[1] != self.width or frame.shape[0] != self.height:
            frame = cv2.resize(frame, (self.width, self.height))
        self._writer.write(frame)

    def close(self) -> None:
        """Release the VideoWriter and convert to H.264 for browser playback."""
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        
        if self._temp_path is not None and self._temp_path.exists():
            converted = self._convert_to_h264(self._temp_path, self.output_path)
            if converted:
                self._temp_path.unlink(missing_ok=True)
            else:
                # Fallback: just rename the mp4v file
                if self.output_path.exists():
                    self.output_path.unlink()
                self._temp_path.rename(self.output_path)
            self._temp_path = None

    @staticmethod
    def _convert_to_h264(src: Path, dst: Path) -> bool:
        """Convert video to H.264 using imageio-ffmpeg for browser compatibility."""
        try:
            import imageio_ffmpeg
            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
            
            import subprocess
            cmd = [
                ffmpeg_exe,
                "-y",              # overwrite
                "-i", str(src),    # input
                "-c:v", "libx264", # H.264 codec
                "-preset", "fast",
                "-crf", "23",      # quality (lower = better)
                "-pix_fmt", "yuv420p",  # browser compatibility
                "-movflags", "+faststart",  # streaming friendly
                str(dst),
            ]
            result = subprocess.run(
                cmd, capture_output=True, timeout=600,
            )
            return result.returncode == 0 and dst.exists()
        except Exception:
            return False

    def __enter__(self) -> "VideoWriter":
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
