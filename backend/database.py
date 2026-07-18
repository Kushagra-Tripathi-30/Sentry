"""
database.py
------------
Thin SQLite wrapper for the Smart Attendance System.

Two tables:
  students   -> one row per enrolled person, stores the 128-d face embedding
               (as a serialized numpy array) so we don't recompute it every time.
  attendance -> one row per attendance event (student marked present).

SQLite is enough for an intermediate/college-level project. Swapping to
PostgreSQL later only means changing the connection string in a real app;
here we keep it file-based for zero-setup portability.
"""

import sqlite3
import numpy as np
import io
import os
from datetime import datetime, date
from contextlib import contextmanager

DB_PATH = os.path.join(os.path.dirname(__file__), "data", "attendance.db")


def _adapt_array(arr: np.ndarray) -> bytes:
    """Serialize a numpy array to bytes for BLOB storage."""
    out = io.BytesIO()
    np.save(out, arr)
    return out.getvalue()


def _convert_array(blob: bytes) -> np.ndarray:
    """Deserialize bytes back into a numpy array."""
    return np.load(io.BytesIO(blob))


@contextmanager
def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    with get_conn() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS students (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                roll_no TEXT UNIQUE NOT NULL,
                name TEXT NOT NULL,
                embedding BLOB NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS attendance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER NOT NULL,
                event_date TEXT NOT NULL,
                event_time TEXT NOT NULL,
                confidence REAL NOT NULL,
                liveness_passed INTEGER NOT NULL,
                FOREIGN KEY (student_id) REFERENCES students(id)
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_attendance_date
            ON attendance(event_date)
        """)


# ---------- students ----------

def add_student(roll_no: str, name: str, embedding: np.ndarray):
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO students (roll_no, name, embedding, created_at) VALUES (?, ?, ?, ?)",
            (roll_no, name, _adapt_array(embedding), datetime.utcnow().isoformat()),
        )


def get_all_students():
    with get_conn() as conn:
        rows = conn.execute("SELECT id, roll_no, name, created_at FROM students").fetchall()
        return [dict(r) for r in rows]


def get_all_embeddings():
    """Returns (student_ids, names, roll_nos, embeddings) for matching against a live frame."""
    with get_conn() as conn:
        rows = conn.execute("SELECT id, roll_no, name, embedding FROM students").fetchall()
    ids, names, rolls, embeddings = [], [], [], []
    for r in rows:
        ids.append(r["id"])
        names.append(r["name"])
        rolls.append(r["roll_no"])
        embeddings.append(_convert_array(r["embedding"]))
    return ids, names, rolls, embeddings


def delete_student(student_id: int):
    with get_conn() as conn:
        conn.execute("DELETE FROM students WHERE id = ?", (student_id,))
        conn.execute("DELETE FROM attendance WHERE student_id = ?", (student_id,))


# ---------- attendance ----------

def has_marked_today(student_id: int) -> bool:
    today = date.today().isoformat()
    with get_conn() as conn:
        row = conn.execute(
            "SELECT 1 FROM attendance WHERE student_id = ? AND event_date = ?",
            (student_id, today),
        ).fetchone()
        return row is not None


def mark_attendance(student_id: int, confidence: float, liveness_passed: bool):
    now = datetime.now()
    with get_conn() as conn:
        conn.execute(
            """INSERT INTO attendance (student_id, event_date, event_time, confidence, liveness_passed)
               VALUES (?, ?, ?, ?, ?)""",
            (student_id, now.date().isoformat(), now.strftime("%H:%M:%S"),
             confidence, int(liveness_passed)),
        )


def get_attendance(event_date: str = None):
    with get_conn() as conn:
        if event_date:
            rows = conn.execute("""
                SELECT a.id, s.roll_no, s.name, a.event_date, a.event_time, a.confidence, a.liveness_passed
                FROM attendance a JOIN students s ON a.student_id = s.id
                WHERE a.event_date = ?
                ORDER BY a.event_time DESC
            """, (event_date,)).fetchall()
        else:
            rows = conn.execute("""
                SELECT a.id, s.roll_no, s.name, a.event_date, a.event_time, a.confidence, a.liveness_passed
                FROM attendance a JOIN students s ON a.student_id = s.id
                ORDER BY a.event_date DESC, a.event_time DESC
            """).fetchall()
        return [dict(r) for r in rows]
