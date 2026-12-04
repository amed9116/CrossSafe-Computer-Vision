"""CrossSafe Phase 0 — Environment & Hardware Audit Script."""

from __future__ import annotations

import importlib
import platform
import shutil
import subprocess
import sys
from pathlib import Path


def check_package(module_name: str, display_name: str | None = None) -> tuple[bool, str]:
    """Check whether a Python package can be imported and return its version."""
    label = display_name or module_name
    try:
        mod = importlib.import_module(module_name)
        version = getattr(mod, "__version__", "OK (no __version__)")
        return True, f"{label}: {version}"
    except Exception as exc:
        return False, f"{label}: MISSING ({exc})"


def check_nvidia_smi() -> str:
    """Query nvidia-smi for driver and GPU info without crashing if unavailable."""
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
        return f"Unavailable (exit {result.returncode})"
    except FileNotFoundError:
        return "nvidia-smi not found"
    except Exception as exc:
        return f"Error querying nvidia-smi: {exc}"


def main() -> int:
    """Run full Phase 0 environment audit and print a readable summary."""
    project_root = Path(__file__).resolve().parent.parent
    print("=" * 60)
    print("CrossSafe — Phase 0 Environment Audit")
    print("=" * 60)
    print(f"OS           : {platform.system()} {platform.release()} ({platform.version()})")
    print(f"Python       : {sys.version.split()[0]} ({sys.executable})")
    print(f"Project Root : {project_root}")

    disk = shutil.disk_usage(project_root)
    free_gb = disk.free / (1024**3)
    total_gb = disk.total / (1024**3)
    print(f"Disk Space   : {free_gb:.2f} GB free / {total_gb:.2f} GB total")
    print(f"nvidia-smi   : {check_nvidia_smi()}")
    print("-" * 60)

    packages = [
        ("torch", "PyTorch"),
        ("torchvision", "torchvision"),
        ("cv2", "OpenCV"),
        ("ultralytics", "Ultralytics"),
        ("streamlit", "Streamlit"),
        ("plotly", "Plotly"),
        ("pandas", "Pandas"),
        ("yaml", "PyYAML"),
        ("dotenv", "python-dotenv"),
        ("sqlite3", "SQLite3"),
        ("pytest", "pytest"),
    ]

    missing_count = 0
    for mod_name, label in packages:
        ok, msg = check_package(mod_name, label)
        status = "[OK]" if ok else "[MISSING]"
        print(f"{status:10s} {msg}")
        if not ok:
            missing_count += 1

    print("-" * 60)
    try:
        import torch

        cuda_available = torch.cuda.is_available()
        print(f"CUDA Available : {cuda_available}")
        if cuda_available:
            gpu_name = torch.cuda.get_device_name(0)
            vram_bytes = torch.cuda.get_device_properties(0).total_memory
            vram_gb = vram_bytes / (1024**3)
            print(f"CUDA Version   : {torch.version.cuda}")
            print(f"GPU Device 0   : {gpu_name}")
            print(f"VRAM           : {vram_gb:.2f} GB ({vram_bytes // (1024**2)} MiB)")
            if vram_gb < 4.0:
                print("Recommendation : VRAM < 4 GB -> use yolov8n only (batch_size=1).")
            elif vram_gb <= 4.5:
                print("Recommendation : ~4 GB VRAM -> yolov8n recommended (batch_size=1), yolov8s with caution.")
            else:
                print("Recommendation : yolov8n or yolov8s supported.")
        else:
            print("WARNING        : CUDA unavailable. CPU fallback mode will be used.")
    except Exception as exc:
        print(f"PyTorch CUDA check skipped: {exc}")

    print("=" * 60)
    if missing_count == 0:
        print("SUMMARY: Environment is READY for Phase 1.")
        return 0
    print(f"SUMMARY: {missing_count} package(s) missing.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
