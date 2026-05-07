"""
SQLite persistence for saved engagements.

DB path is controlled by the DB_PATH environment variable:
  - Railway: set DB_PATH=/data/engagements.db  (mount a Railway volume at /data)
  - Local:   defaults to data/engagements.db
"""

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path


def _db_path() -> Path:
    path = Path(os.getenv("DB_PATH", "data/engagements.db"))
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def init_db() -> None:
    with sqlite3.connect(_db_path()) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS engagements (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                agency_name TEXT    NOT NULL,
                thread_id   TEXT    NOT NULL UNIQUE,
                raw_idea    TEXT,
                state_json  TEXT    NOT NULL,
                created_at  TEXT    NOT NULL
            )
        """)
        conn.commit()


def save_engagement(
    agency_name: str,
    thread_id: str,
    raw_idea: str,
    state: dict,
) -> int:
    """Insert or replace an engagement. Returns the row id."""
    # Strip LangChain message objects — not needed for display and not JSON-serializable
    clean_state = {k: v for k, v in state.items() if k != "messages"}
    state_json = json.dumps(clean_state, default=str)
    now = datetime.now(timezone.utc).isoformat()

    with sqlite3.connect(_db_path()) as conn:
        cursor = conn.execute(
            """
            INSERT INTO engagements (agency_name, thread_id, raw_idea, state_json, created_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(thread_id) DO UPDATE SET
                agency_name = excluded.agency_name,
                raw_idea    = excluded.raw_idea,
                state_json  = excluded.state_json,
                created_at  = excluded.created_at
            """,
            (agency_name, thread_id, raw_idea, state_json, now),
        )
        conn.commit()
        return cursor.lastrowid


def list_engagements() -> list[dict]:
    """Return all engagements, newest first."""
    with sqlite3.connect(_db_path()) as conn:
        rows = conn.execute(
            "SELECT id, agency_name, thread_id, created_at FROM engagements ORDER BY created_at DESC"
        ).fetchall()
    return [
        {"id": r[0], "agency_name": r[1], "thread_id": r[2], "created_at": r[3]}
        for r in rows
    ]


def load_engagement(engagement_id: int) -> dict | None:
    """Return state + raw_idea + thread_id for the given id, or None."""
    with sqlite3.connect(_db_path()) as conn:
        row = conn.execute(
            "SELECT state_json, raw_idea, thread_id FROM engagements WHERE id = ?",
            (engagement_id,),
        ).fetchone()
    if not row:
        return None
    return {
        "state": json.loads(row[0]),
        "raw_idea": row[1] or "",
        "thread_id": row[2],
    }


def delete_engagement(engagement_id: int) -> None:
    with sqlite3.connect(_db_path()) as conn:
        conn.execute("DELETE FROM engagements WHERE id = ?", (engagement_id,))
        conn.commit()
