"""SQLite persistence layer for CrossSafe events (Phase 6)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import sqlite3
from typing import Any


@dataclass(frozen=True)
class EventRecord:
    """Typed representation of a row in the SQLite events table."""

    id: int
    timestamp_start: str
    timestamp_end: str
    risk_category: str
    risk_score_max: float
    contributing_factors: list[str]
    track_ids: list[int]
    evidence_paths: list[str]
    video_source: str
    resolved: bool


class EventRepository:
    """SQLite repository for storing and querying CrossSafe risk events."""

    def __init__(self, db_path: str | Path = "outputs/crosssafe.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_start DATETIME NOT NULL,
                    timestamp_end DATETIME NOT NULL,
                    risk_category TEXT NOT NULL,
                    risk_score_max REAL NOT NULL,
                    contributing_factors TEXT NOT NULL,
                    track_ids TEXT NOT NULL,
                    evidence_paths TEXT NOT NULL,
                    video_source TEXT NOT NULL,
                    resolved INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            conn.commit()

    def create_event(
        self,
        risk_category: str,
        risk_score_max: float,
        contributing_factors: list[str],
        track_ids: list[int],
        evidence_paths: list[str],
        video_source: str,
        timestamp_start: str | None = None,
    ) -> int:
        """Insert a new event row and return its generated ID."""
        now = timestamp_start or datetime.now().isoformat(timespec="seconds")
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO events (
                    timestamp_start,
                    timestamp_end,
                    risk_category,
                    risk_score_max,
                    contributing_factors,
                    track_ids,
                    evidence_paths,
                    video_source,
                    resolved
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0)
                """,
                (
                    now,
                    now,
                    risk_category,
                    float(risk_score_max),
                    json.dumps(contributing_factors),
                    json.dumps(track_ids),
                    json.dumps(evidence_paths),
                    video_source,
                ),
            )
            conn.commit()
            assert cur.lastrowid is not None
            return int(cur.lastrowid)

    def update_event(
        self,
        event_id: int,
        risk_category: str,
        risk_score_max: float,
        contributing_factors: list[str],
        track_ids: list[int],
        evidence_paths: list[str],
        timestamp_end: str | None = None,
    ) -> None:
        """Update an active event with new peak score, factors, and evidence."""
        end_ts = timestamp_end or datetime.now().isoformat(timespec="seconds")
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE events
                SET timestamp_end = ?,
                    risk_category = ?,
                    risk_score_max = ?,
                    contributing_factors = ?,
                    track_ids = ?,
                    evidence_paths = ?
                WHERE id = ?
                """,
                (
                    end_ts,
                    risk_category,
                    float(risk_score_max),
                    json.dumps(contributing_factors),
                    json.dumps(track_ids),
                    json.dumps(evidence_paths),
                    int(event_id),
                ),
            )
            conn.commit()

    def mark_resolved(self, event_id: int, resolved: bool = True) -> None:
        """Mark an event as reviewed (1) or unreviewed (0)."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE events SET resolved = ? WHERE id = ?",
                (1 if resolved else 0, int(event_id)),
            )
            conn.commit()

    def list_events(
        self,
        category: str | None = None,
        video_source: str | None = None,
        resolved: bool | None = None,
    ) -> list[EventRecord]:
        """Query stored events with optional filters."""
        clauses: list[str] = []
        params: list[Any] = []
        if category:
            clauses.append("risk_category = ?")
            params.append(category)
        if video_source:
            clauses.append("video_source = ?")
            params.append(video_source)
        if resolved is not None:
            clauses.append("resolved = ?")
            params.append(1 if resolved else 0)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        query = f"SELECT * FROM events {where_sql} ORDER BY id DESC"

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()

        return [
            EventRecord(
                id=int(row["id"]),
                timestamp_start=str(row["timestamp_start"]),
                timestamp_end=str(row["timestamp_end"]),
                risk_category=str(row["risk_category"]),
                risk_score_max=float(row["risk_score_max"]),
                contributing_factors=list(json.loads(row["contributing_factors"])),
                track_ids=[int(x) for x in json.loads(row["track_ids"])],
                evidence_paths=list(json.loads(row["evidence_paths"])),
                video_source=str(row["video_source"]),
                resolved=bool(row["resolved"]),
            )
            for row in rows
        ]
