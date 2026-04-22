"""Session persistence.

We only persist the *public* turns (user + final assistant). Tool chatter,
loaded schemas, and the system prompt are derivable each run — cheaper to
rebuild than to store.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .model import Message


class SessionStore(Protocol):
    def load(self, session_id: str) -> list[Message]: ...
    def save(self, session_id: str, history: list[Message]) -> None: ...
    def get_kv(self, session_id: str, key: str) -> str | None: ...
    def set_kv(self, session_id: str, key: str, value: str | None) -> None: ...


class InMemoryStore:
    def __init__(self) -> None:
        self._data: dict[str, list[Message]] = {}
        self._kv: dict[tuple[str, str], str] = {}

    def load(self, session_id: str) -> list[Message]:
        return list(self._data.get(session_id, []))

    def save(self, session_id: str, history: list[Message]) -> None:
        self._data[session_id] = list(history)

    def get_kv(self, session_id: str, key: str) -> str | None:
        return self._kv.get((session_id, key))

    def set_kv(self, session_id: str, key: str, value: str | None) -> None:
        if value is None:
            self._kv.pop((session_id, key), None)
        else:
            self._kv[(session_id, key)] = value


_SCHEMA = """
CREATE TABLE IF NOT EXISTS turns (
    session_id TEXT    NOT NULL,
    idx        INTEGER NOT NULL,
    role       TEXT    NOT NULL,
    content    TEXT    NOT NULL,
    PRIMARY KEY (session_id, idx)
);
CREATE TABLE IF NOT EXISTS session_kv (
    session_id TEXT NOT NULL,
    key        TEXT NOT NULL,
    value      TEXT,
    PRIMARY KEY (session_id, key)
);
"""


@dataclass
class SqliteStore:
    path: str

    def __post_init__(self) -> None:
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._conn() as c:
            c.executescript(_SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, isolation_level=None)
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def load(self, session_id: str) -> list[Message]:
        with self._lock, self._conn() as c:
            rows = c.execute(
                "SELECT role, content FROM turns WHERE session_id=? ORDER BY idx",
                (session_id,),
            ).fetchall()
        return [Message(role=r, content=content) for r, content in rows]

    def save(self, session_id: str, history: list[Message]) -> None:
        # Public turns only; skip tool/system noise.
        public = [m for m in history if m.role in ("user", "assistant")]
        with self._lock, self._conn() as c:
            c.execute("BEGIN")
            c.execute("DELETE FROM turns WHERE session_id=?", (session_id,))
            c.executemany(
                "INSERT INTO turns(session_id, idx, role, content) VALUES (?,?,?,?)",
                [(session_id, i, m.role, m.content) for i, m in enumerate(public)],
            )
            c.execute("COMMIT")

    def get_kv(self, session_id: str, key: str) -> str | None:
        with self._lock, self._conn() as c:
            row = c.execute(
                "SELECT value FROM session_kv WHERE session_id=? AND key=?",
                (session_id, key),
            ).fetchone()
        return row[0] if row else None

    def set_kv(self, session_id: str, key: str, value: str | None) -> None:
        with self._lock, self._conn() as c:
            if value is None:
                c.execute(
                    "DELETE FROM session_kv WHERE session_id=? AND key=?",
                    (session_id, key),
                )
            else:
                c.execute(
                    "INSERT INTO session_kv(session_id, key, value) VALUES(?,?,?) "
                    "ON CONFLICT(session_id, key) DO UPDATE SET value=excluded.value",
                    (session_id, key, value),
                )
