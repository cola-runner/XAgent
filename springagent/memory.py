"""Two-tier memory: recent window (verbatim, auto-replayed) + long-term
MemoryStore (searchable, agent-initiated recall).

The MemoryStore is a per-session SQLite table that lives alongside our
existing sessions.db. It records three sources of entries:

  - "user"  — user explicitly told us a durable fact (future API)
  - "agent" — agent decided this is worth keeping via memory.remember
  - "auto"  — older turns pushed out of the live window for lossless overflow

The contextvars trick lets us register memory tools ONCE in the global
registry while still binding each invocation to the correct session — the
AgentApp sets `_CURRENT_SESSION` before calling agent.run().
"""
from __future__ import annotations

import contextvars
import math
import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .registry import ToolRegistry, tool


_CURRENT_SESSION: contextvars.ContextVar[str] = contextvars.ContextVar("springagent_session")
_CURRENT_STORE: contextvars.ContextVar["MemoryStore"] = contextvars.ContextVar("springagent_memory")


@dataclass
class MemoryEntry:
    id: int
    session_id: str
    content: str
    tags: str
    source: str        # user | agent | auto
    created_at: float


_SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    content    TEXT NOT NULL,
    tags       TEXT DEFAULT '',
    source     TEXT DEFAULT 'auto',
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_mem_session ON memories(session_id);
CREATE UNIQUE INDEX IF NOT EXISTS idx_mem_dedup ON memories(session_id, content);
"""

_TOK = re.compile(r"[a-z0-9一-鿿]+")


def _tokens(text: str) -> list[str]:
    return _TOK.findall(text.lower())


class MemoryStore:
    def __init__(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._path = path
        self._lock = threading.Lock()
        with self._conn() as c:
            c.executescript(_SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._path, isolation_level=None)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.row_factory = sqlite3.Row
        return conn

    def add(self, session_id: str, content: str, *, tags: Iterable[str] = (), source: str = "auto") -> MemoryEntry | None:
        content = content.strip()
        if not content:
            return None
        tag_str = ",".join(sorted(set(tags)))
        with self._lock, self._conn() as c:
            try:
                cur = c.execute(
                    "INSERT INTO memories(session_id, content, tags, source, created_at) VALUES(?,?,?,?,?)",
                    (session_id, content, tag_str, source, time.time()),
                )
                return MemoryEntry(
                    id=cur.lastrowid or 0,
                    session_id=session_id,
                    content=content,
                    tags=tag_str,
                    source=source,
                    created_at=time.time(),
                )
            except sqlite3.IntegrityError:
                # Duplicate (same session+content). Promote source if stronger
                # signal arrived, otherwise leave as-is.
                if source in ("user", "agent"):
                    c.execute(
                        "UPDATE memories SET source=?, tags=? WHERE session_id=? AND content=?",
                        (source, tag_str, session_id, content),
                    )
                return None

    def search(self, session_id: str, query: str, *, limit: int = 5) -> list[MemoryEntry]:
        qtoks = _tokens(query)
        if not qtoks:
            return []
        rows = self._fetch_session(session_id)
        if not rows:
            return []

        # TF-IDF over (content + tags). Tags get a weight boost because they
        # are authored signal — an agent tagging a fact "name" means the user
        # query "what's my name" should land on it.
        tfs: list[tuple[MemoryEntry, dict[str, int]]] = []
        df: dict[str, int] = {}
        for row in rows:
            tf: dict[str, int] = {}
            for t in _tokens(row.content):
                tf[t] = tf.get(t, 0) + 1
            for t in _tokens(row.tags):
                tf[t] = tf.get(t, 0) + 3  # tag hits count more
            for t in tf:
                df[t] = df.get(t, 0) + 1
            tfs.append((row, tf))

        n = len(rows)
        idf = {t: math.log((n + 1) / (c + 1)) + 1 for t, c in df.items()}

        source_boost = {"user": 1.5, "agent": 1.3, "auto": 0.7}
        scored: list[tuple[float, MemoryEntry]] = []
        for entry, tf in tfs:
            score = sum(tf.get(t, 0) * idf.get(t, 0) for t in qtoks)
            score *= source_boost.get(entry.source, 1.0)
            if score > 0:
                scored.append((score, entry))
        scored.sort(key=lambda x: (-x[0], -x[1].created_at))

        # Recency fallback: if nothing matched by tokens, the user probably
        # paraphrased. Return the most recent high-signal entries; they're
        # cheap to send and the agent can decide if they're relevant.
        if not scored:
            fallback = [e for e in rows if e.source in ("user", "agent")]
            fallback.sort(key=lambda e: -e.created_at)
            return fallback[:limit]

        return [e for _, e in scored[:limit]]

    def list(self, session_id: str, *, limit: int = 50) -> list[MemoryEntry]:
        with self._lock, self._conn() as c:
            rows = c.execute(
                "SELECT * FROM memories WHERE session_id=? ORDER BY created_at DESC LIMIT ?",
                (session_id, limit),
            ).fetchall()
        return [_row_to_entry(r) for r in rows]

    def forget(self, session_id: str, mem_id: int) -> bool:
        with self._lock, self._conn() as c:
            cur = c.execute(
                "DELETE FROM memories WHERE session_id=? AND id=?",
                (session_id, mem_id),
            )
            return cur.rowcount > 0

    def count(self, session_id: str) -> int:
        with self._lock, self._conn() as c:
            row = c.execute(
                "SELECT COUNT(*) FROM memories WHERE session_id=?",
                (session_id,),
            ).fetchone()
        return row[0] if row else 0

    def _fetch_session(self, session_id: str) -> list[MemoryEntry]:
        with self._lock, self._conn() as c:
            rows = c.execute(
                "SELECT * FROM memories WHERE session_id=?",
                (session_id,),
            ).fetchall()
        return [_row_to_entry(r) for r in rows]


def _row_to_entry(r: sqlite3.Row) -> MemoryEntry:
    return MemoryEntry(
        id=r["id"],
        session_id=r["session_id"],
        content=r["content"],
        tags=r["tags"] or "",
        source=r["source"] or "auto",
        created_at=r["created_at"] or 0.0,
    )


# --------------------------------------------------------------------------
# Built-in memory tools. Registered once; each invocation reads the current
# session from a ContextVar that AgentApp sets per-request.
# --------------------------------------------------------------------------

def install_memory_tools(registry: ToolRegistry) -> None:
    """Register memory.recall / memory.remember into the given registry."""

    @tool(
        name="memory.recall",
        summary="Search your long-term memory for facts the user told you earlier or past conversation snippets. Use whenever the user references something from before.",
        tags=("memory", "builtin"),
        registry=registry,
    )
    def _recall(query: str) -> list[dict]:
        store = _CURRENT_STORE.get(None)
        sid = _CURRENT_SESSION.get(None)
        if store is None or sid is None:
            return []
        hits = store.search(sid, query, limit=5)
        return [{"content": h.content, "source": h.source, "tags": h.tags} for h in hits]

    @tool(
        name="memory.remember",
        summary="Save a durable fact about the user (name, preference, allergy, important date, etc.) so you can recall it later. Call BEFORE replying whenever the user shares something worth keeping.",
        tags=("memory", "builtin"),
        registry=registry,
    )
    def _remember(fact: str, tags: str = "") -> dict:
        store = _CURRENT_STORE.get(None)
        sid = _CURRENT_SESSION.get(None)
        if store is None or sid is None:
            return {"ok": False, "reason": "memory not configured"}
        tag_list = [t.strip() for t in tags.split(",") if t.strip()]
        entry = store.add(sid, fact, tags=tag_list, source="agent")
        return {"ok": True, "id": entry.id if entry else None}


def bind_session(session_id: str, store: MemoryStore) -> tuple[contextvars.Token, contextvars.Token]:
    """Set the per-request context vars. Caller must reset() these when done."""
    t1 = _CURRENT_SESSION.set(session_id)
    t2 = _CURRENT_STORE.set(store)
    return t1, t2


def unbind_session(tokens: tuple[contextvars.Token, contextvars.Token]) -> None:
    t1, t2 = tokens
    _CURRENT_SESSION.reset(t1)
    _CURRENT_STORE.reset(t2)
