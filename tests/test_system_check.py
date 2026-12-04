"""Smoke test for Phase 0 environment audit script."""

from pathlib import Path
import importlib.util


def test_system_check_script_exists() -> None:
    """Verify scripts/system_check.py exists and defines main()."""
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "system_check.py"
    assert script_path.exists()

    spec = importlib.util.spec_from_file_location("system_check", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert hasattr(module, "main")
