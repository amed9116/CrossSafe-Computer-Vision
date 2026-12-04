"""Export structured CrossSafe evaluation & events reports (CSV and JSON)."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from crosssafe.config import load_yaml
from crosssafe.storage.repository import EventRepository


def export_reports(
    db_path: Path,
    reports_dir: Path,
    live_state_path: Path | None = None,
    video_source: str | None = None,
) -> tuple[Path, Path]:
    """Export events CSV and summary JSON report, returning (json_path, csv_path)."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    repo = EventRepository(db_path)
    events = repo.list_events(video_source=video_source)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = reports_dir / f"crosssafe_events_{stamp}.csv"
    json_path = reports_dir / f"crosssafe_report_{stamp}.json"

    # 1. CSV export of events
    fieldnames = [
        "id",
        "timestamp_start",
        "timestamp_end",
        "risk_category",
        "risk_score_max",
        "contributing_factors",
        "track_ids",
        "video_source",
        "resolved",
        "evidence_count",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for ev in events:
            writer.writerow(
                {
                    "id": ev.id,
                    "timestamp_start": ev.timestamp_start,
                    "timestamp_end": ev.timestamp_end,
                    "risk_category": ev.risk_category,
                    "risk_score_max": ev.risk_score_max,
                    "contributing_factors": "; ".join(ev.contributing_factors),
                    "track_ids": ", ".join(str(t) for t in ev.track_ids),
                    "video_source": ev.video_source,
                    "resolved": ev.resolved,
                    "evidence_count": len(ev.evidence_paths),
                }
            )

    # 2. JSON summary report
    cat_counts = Counter(e.risk_category for e in events)
    factor_counts = Counter()
    for ev in events:
        factor_counts.update(ev.contributing_factors)

    live_state: dict[str, Any] | None = None
    if live_state_path is not None and live_state_path.exists():
        try:
            live_state = json.loads(live_state_path.read_text(encoding="utf-8"))
        except Exception:
            live_state = None

    avg_score = (
        round(sum(e.risk_score_max for e in events) / len(events), 4) if events else 0.0
    )
    max_score = max((e.risk_score_max for e in events), default=0.0)
    resolved_count = sum(1 for e in events if e.resolved)

    report_payload: dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "filter_video_source": video_source,
        "summary": {
            "total_events": len(events),
            "by_category": {
                "HIGH": cat_counts.get("HIGH", 0),
                "MEDIUM": cat_counts.get("MEDIUM", 0),
                "LOW": cat_counts.get("LOW", 0),
            },
            "resolved_events": resolved_count,
            "pending_events": len(events) - resolved_count,
            "avg_risk_score_max": avg_score,
            "peak_risk_score": max_score,
            "top_contributing_factors": factor_counts.most_common(10),
        },
        "last_live_snapshot": live_state,
        "conditions": {
            "detection_ground_truth": "not_provided (precision/recall omitted)",
            "event_ground_truth": "not_provided (FP/min omitted)",
            "disclaimer": "CrossSafe is an assistive monitoring tool, never legal proof.",
        },
    }

    json_path.write_text(
        json.dumps(report_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return json_path, csv_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Export CrossSafe CSV & JSON reports.")
    parser.add_argument("--source", default=None, help="Optional filter by video_source.")
    parser.add_argument("--output-dir", default=None, help="Custom reports output directory.")
    args = parser.parse_args()

    app_cfg = load_yaml(PROJECT_ROOT / "configs" / "app.yaml")
    paths_cfg = app_cfg.get("paths", {})
    db_path = PROJECT_ROOT / paths_cfg.get("database_path", "outputs/crosssafe.db")
    outputs_dir = PROJECT_ROOT / paths_cfg.get("outputs_dir", "outputs")
    reports_dir = (
        Path(args.output_dir)
        if args.output_dir
        else PROJECT_ROOT / paths_cfg.get("reports_dir", "outputs/reports")
    )

    json_path, csv_path = export_reports(
        db_path=db_path,
        reports_dir=reports_dir,
        live_state_path=outputs_dir / "live_state.json",
        video_source=args.source,
    )
    print(f"JSON Report : {json_path}")
    print(f"CSV Events  : {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
