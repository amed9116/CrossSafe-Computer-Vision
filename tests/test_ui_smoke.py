"""Smoke tests for Phase 7 Streamlit UI data helpers."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from crosssafe.storage.repository import EventRepository
from crosssafe.ui.streamlit_app import events_to_dataframe, load_live_state


def test_events_to_dataframe_empty_and_populated(tmp_path: Path) -> None:
    repo = EventRepository(tmp_path / "ui_test.db")
    df_empty = events_to_dataframe(repo.list_events())
    assert df_empty.empty
    assert "risk_category" in df_empty.columns

    repo.create_event(
        risk_category="HIGH",
        risk_score_max=0.88,
        contributing_factors=["stop_line_crossed_no_deceleration"],
        track_ids=[1, 4],
        evidence_paths=[],
        video_source="cam_01.mp4",
    )
    df_pop = events_to_dataframe(repo.list_events())
    assert len(df_pop) == 1
    assert df_pop.iloc[0]["risk_category"] == "HIGH"
    assert df_pop.iloc[0]["risk_score_max"] == 0.88


def test_load_live_state_missing_returns_none(tmp_path: Path) -> None:
    assert load_live_state(tmp_path) is None
