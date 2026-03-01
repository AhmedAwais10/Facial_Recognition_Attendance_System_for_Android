import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, date

from config import DB_PATH


def _ensure_db_initialized() -> None:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.cursor()

        # Persons table: basic identity info
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS persons (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                created_at TEXT NOT NULL
            )
            """
        )

        # Attendance table: one row per check-in
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS attendance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                person_id INTEGER NOT NULL,
                ts TEXT NOT NULL,
                FOREIGN KEY (person_id) REFERENCES persons(id)
            )
            """
        )

        # View: each person with their most recently marked attendance (for DB Browser)
        cur.execute(
            """
            CREATE VIEW IF NOT EXISTS persons_with_latest_attendance AS
            SELECT
                p.id AS person_id,
                p.name,
                p.created_at,
                (SELECT a.id FROM attendance a WHERE a.person_id = p.id ORDER BY a.ts DESC LIMIT 1) AS last_attendance_id,
                (SELECT a.ts FROM attendance a WHERE a.person_id = p.id ORDER BY a.ts DESC LIMIT 1) AS last_attendance_ts
            FROM persons p
            """
        )

        conn.commit()


@contextmanager
def get_connection():
    _ensure_db_initialized()
    conn = sqlite3.connect(DB_PATH)
    try:
        yield conn
    finally:
        conn.close()


def add_person(name: str) -> int:
    """Insert a new person and return their ID. If the person exists, return the existing ID."""
    # Use local system time
    now = datetime.now().isoformat()
    with get_connection() as conn:
        cur = conn.cursor()
        cur.execute("SELECT id FROM persons WHERE name = ?", (name,))
        row = cur.fetchone()
        if row:
            return row[0]

        cur.execute(
            "INSERT INTO persons (name, created_at) VALUES (?, ?)",
            (name, now),
        )
        conn.commit()
        return cur.lastrowid


def get_person(person_id: int):
    with get_connection() as conn:
        cur = conn.cursor()
        cur.execute("SELECT id, name, created_at FROM persons WHERE id = ?", (person_id,))
        return cur.fetchone()


def get_person_by_id_list(ids):
    """Return dict mapping person_id -> (id, name, created_at) for given IDs."""
    if not ids:
        return {}
    placeholders = ",".join("?" for _ in ids)
    query = f"SELECT id, name, created_at FROM persons WHERE id IN ({placeholders})"
    with get_connection() as conn:
        cur = conn.cursor()
        cur.execute(query, ids)
        rows = cur.fetchall()
    return {row[0]: row for row in rows}


def log_attendance(person_id: int) -> None:
    # Use local system time
    now = datetime.now().isoformat()
    with get_connection() as conn:
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO attendance (person_id, ts) VALUES (?, ?)",
            (person_id, now),
        )
        conn.commit()


def get_last_attendance_for_person(person_id: int):
    with get_connection() as conn:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT id, person_id, ts
            FROM attendance
            WHERE person_id = ?
            ORDER BY ts DESC
            LIMIT 1
            """,
            (person_id,),
        )
        return cur.fetchone()


def has_attendance_today(person_id: int) -> bool:
    """Return True if there's at least one attendance record for this person today (local date)."""
    today_str = date.today().isoformat()
    with get_connection() as conn:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT 1
            FROM attendance
            WHERE person_id = ?
              AND substr(ts, 1, 10) = ?
            LIMIT 1
            """,
            (person_id, today_str),
        )
        return cur.fetchone() is not None

