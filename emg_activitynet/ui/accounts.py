"""Local user accounts and per-user prediction history on SQLite."""

from __future__ import annotations

import hashlib
import hmac
import os
import sqlite3
from datetime import datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY,
    username TEXT NOT NULL UNIQUE,
    salt BLOB NOT NULL,
    password_hash BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id),
    recorded_at TEXT NOT NULL,
    recording TEXT NOT NULL,
    model TEXT NOT NULL,
    activity TEXT NOT NULL,
    confidence REAL NOT NULL,
    accepted INTEGER NOT NULL
);
"""


def _hash(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1)


class UserStore:
    """Two tables, users and their predictions; passwords stored as salted scrypt hashes."""

    def __init__(self, path: str | Path):
        self.connection = sqlite3.connect(str(path))
        self.connection.row_factory = sqlite3.Row
        self.connection.executescript(SCHEMA)

    def register(self, username: str, password: str) -> int:
        username = username.strip()
        if not username or not password:
            raise ValueError("Username and password are both required")
        salt = os.urandom(16)
        try:
            cursor = self.connection.execute(
                "INSERT INTO users (username, salt, password_hash) VALUES (?, ?, ?)",
                (username, salt, _hash(password, salt)),
            )
        except sqlite3.IntegrityError as error:
            raise ValueError(f"User {username!r} already exists") from error
        self.connection.commit()
        return int(cursor.lastrowid)

    def authenticate(self, username: str, password: str) -> int | None:
        row = self.connection.execute(
            "SELECT id, salt, password_hash FROM users WHERE username = ?",
            (username.strip(),),
        ).fetchone()
        if row is None:
            return None
        candidate = _hash(password, row["salt"])
        return int(row["id"]) if hmac.compare_digest(candidate, row["password_hash"]) else None

    def add_prediction(self, user_id: int, summary: dict, model_path: str | Path) -> None:
        self.connection.execute(
            "INSERT INTO predictions (user_id, recorded_at, recording, model, activity, confidence, accepted)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                user_id,
                datetime.now().isoformat(timespec="seconds"),
                str(summary["input_csv"]),
                str(model_path),
                summary["trial_prediction"],
                float(summary["trial_confidence"]),
                int(bool(summary["trial_accepted"])),
            ),
        )
        self.connection.commit()

    def history(self, user_id: int) -> list[dict]:
        rows = self.connection.execute(
            "SELECT recorded_at, recording, model, activity, confidence, accepted"
            " FROM predictions WHERE user_id = ? ORDER BY id DESC",
            (user_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def close(self) -> None:
        self.connection.close()
