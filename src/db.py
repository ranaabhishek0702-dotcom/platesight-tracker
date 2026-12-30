"""SQLite storage for jobs and plate events."""

from __future__ import annotations

import os
import sqlite3
import threading
from typing import Any, Dict, List, Optional

_LOCK = threading.Lock()

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    status TEXT NOT NULL,
    progress REAL NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    finished_at TEXT,
    frames INTEGER,
    fps REAL,
    duration_s REAL,
    event_count INTEGER DEFAULT 0,
    error TEXT,
    media_name TEXT,
    media_type TEXT,
    unread_tracks INTEGER DEFAULT 0,
    stride INTEGER DEFAULT 2,
    source_path TEXT,
    note TEXT,
    reads_json TEXT,
    est_seconds REAL,
    seq INTEGER
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL REFERENCES jobs(id),
    video_name TEXT NOT NULL,
    plate_text TEXT NOT NULL,
    raw_text TEXT,
    is_valid INTEGER NOT NULL DEFAULT 0,
    first_seen_s REAL NOT NULL,
    last_seen_s REAL NOT NULL,
    frame_count INTEGER NOT NULL,
    det_conf REAL NOT NULL,
    ocr_conf REAL NOT NULL,
    thumbnail TEXT,
    source TEXT NOT NULL DEFAULT 'upload',
    state TEXT NOT NULL DEFAULT 'review',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_plate ON events(plate_text);
CREATE INDEX IF NOT EXISTS idx_events_job ON events(job_id);
"""


class Store:
    def __init__(self, db_path: str):
        self.path = db_path
        os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
        with self._connect() as conn:
            conn.executescript(SCHEMA)
            # Older databases predate the source column.
            columns = [row[1] for row in conn.execute("PRAGMA table_info(events)")]
            if "source" not in columns:
                conn.execute("ALTER TABLE events ADD COLUMN source TEXT NOT NULL DEFAULT 'upload'")
            if "state" not in columns:
                conn.execute("ALTER TABLE events ADD COLUMN state TEXT NOT NULL DEFAULT 'review'")
            job_columns = [row[1] for row in conn.execute("PRAGMA table_info(jobs)")]
            for column, ddl in (("unread_tracks", "INTEGER DEFAULT 0"),
                                ("stride", "INTEGER DEFAULT 2"),
                                ("source_path", "TEXT"),
                                ("note", "TEXT"),
                                ("reads_json", "TEXT"),
                                ("seq", "INTEGER"),
                                ("est_seconds", "REAL")):
                if column not in job_columns:
                    conn.execute(f"ALTER TABLE jobs ADD COLUMN {column} {ddl}")

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        return conn

    # -- jobs ---------------------------------------------------------------
    JOB_COLUMNS = ("id", "filename", "status", "created_at", "media_name", "media_type",
                   "stride", "source_path", "note", "frames", "fps", "duration_s",
                   "est_seconds", "event_count", "unread_tracks", "seq")

    def create_job(self, job: Dict[str, Any]) -> None:
        data = {key: job.get(key) for key in self.JOB_COLUMNS if key in job}
        with _LOCK, self._connect() as conn:
            # seq is the arrival order: it decides both the queue order and the
            # position shown on the job page, so the two can never disagree.
            if "seq" not in data:
                row = conn.execute("SELECT COALESCE(MAX(seq), 0) FROM jobs").fetchone()
                data["seq"] = int(row[0]) + 1
            columns = ", ".join(data)
            marks = ", ".join(f":{name}" for name in data)
            conn.execute(f"INSERT INTO jobs ({columns}) VALUES ({marks})", data)

    def queue_position(self, job_id: str) -> int:
        """1 means this job is next; 0 means it is not waiting in the queue."""
        job = self.get_job(job_id)
        if not job or job["status"] != "queued":
            return 0
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) FROM jobs WHERE status = 'queued' AND seq < ?",
                (job.get("seq") or 0,)).fetchone()
        return int(row[0]) + 1

    def next_queued_job(self) -> Optional[Dict[str, Any]]:
        """The one job the single worker should run next: first in, first out."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM jobs WHERE status = 'queued' ORDER BY seq ASC LIMIT 1").fetchone()
        return dict(row) if row else None

    def queued_count(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM jobs WHERE status = 'queued'").fetchone()[0])

    def update_job(self, job_id: str, **fields: Any) -> None:
        if not fields:
            return
        cols = ", ".join(f"{k} = ?" for k in fields)
        with _LOCK, self._connect() as conn:
            conn.execute(f"UPDATE jobs SET {cols} WHERE id = ?", (*fields.values(), job_id))

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return dict(row) if row else None

    def recent_jobs(self, limit: int = 10) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM jobs ORDER BY seq DESC, created_at DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    # -- events -------------------------------------------------------------
    def add_event(self, event: Dict[str, Any]) -> int:
        with _LOCK, self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO events (job_id, video_name, plate_text, raw_text, is_valid,"
                " first_seen_s, last_seen_s, frame_count, det_conf, ocr_conf, thumbnail,"
                " source, state, created_at)"
                " VALUES (:job_id, :video_name, :plate_text, :raw_text, :is_valid,"
                " :first_seen_s, :last_seen_s, :frame_count, :det_conf, :ocr_conf, :thumbnail,"
                " :source, :state, :created_at)",
                {**{"source": "upload", "state": "review"}, **event})
            return int(cur.lastrowid)

    def merge_event(self, event_id: int, last_seen_s: float, frame_count: int,
                    det_conf: float, ocr_conf: float) -> None:
        with _LOCK, self._connect() as conn:
            conn.execute(
                "UPDATE events SET last_seen_s = ?, frame_count = frame_count + ?,"
                " det_conf = MAX(det_conf, ?), ocr_conf = MAX(ocr_conf, ?) WHERE id = ?",
                (last_seen_s, frame_count, det_conf, ocr_conf, event_id))

    def find_event(self, job_id: str, plate_text: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM events WHERE job_id = ? AND plate_text = ?"
                " ORDER BY last_seen_s DESC LIMIT 1", (job_id, plate_text)).fetchone()
        return dict(row) if row else None

    def list_events(self, query: str = "", job_id: str = "", state: str = "",
                    limit: int = 200) -> List[Dict[str, Any]]:
        sql = "SELECT * FROM events"
        clauses, params = [], []
        if job_id:
            clauses.append("job_id = ?")
            params.append(job_id)
        if state:
            clauses.append("state = ?")
            params.append(state)
        if query:
            clauses.append("(plate_text LIKE ? OR raw_text LIKE ? OR video_name LIKE ?)")
            like = f"%{query.upper()}%"
            params.extend([like, like, f"%{query}%"])
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def count_events(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM events").fetchone()[0])

    def stats(self) -> Dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS events,"
                " COUNT(DISTINCT NULLIF(plate_text, '')) AS plates,"
                " SUM(state = 'accepted') AS accepted,"
                " SUM(state = 'review') AS review,"
                " SUM(state = 'missed') AS missed,"
                " SUM(is_valid) AS valid,"
                " COUNT(DISTINCT job_id) AS videos FROM events").fetchone()
        data = dict(row)
        for key in ("accepted", "review", "missed", "valid"):
            data[key] = int(data[key] or 0)
        data["plates"] = int(data["plates"] or 0)
        return data
