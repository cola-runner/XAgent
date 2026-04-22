"""Verify Codex thread reuse actually compounds prompt-cache hits.

Two back-to-back user turns on the same session_id:
  Turn 1 — fresh thread, cold-ish cache (still ~25% from codex boilerplate)
  Turn 2 — resumes thread; the whole turn-1 prefix should now be cache-hot

Expected: cache_hit ratio on turn 2 is materially higher than turn 1.
"""
from __future__ import annotations

import os
import tempfile
import time

from springagent.chatapp import AgentApp
from springagent.chatapp.adapters import GenericAdapter
from springagent.backends import CodexBackend
from springagent.persistence import SqliteStore
from springagent.registry import default_registry

import examples.tools  # noqa: F401


def main() -> None:
    db_path = tempfile.NamedTemporaryFile(suffix=".db", delete=False).name
    store = SqliteStore(db_path)

    def factory(session_id: str, store=store) -> CodexBackend:
        tid = store.get_kv(session_id, "codex_thread_id")
        return CodexBackend(thread_id=tid)

    app = AgentApp(default_registry(), factory, store=store, max_turns=6)
    adapter = GenericAdapter()

    for i, prompt in enumerate([
        "What's the weather in Shanghai?",
        "Now also translate that answer to Chinese.",
    ], start=1):
        t0 = time.perf_counter()
        out = app.handle(adapter.parse({
            "session_id": "cache-test",
            "text": prompt,
        }))
        wall = time.perf_counter() - t0
        tid = store.get_kv("cache-test", "codex_thread_id")
        print(f"\n=== turn {i}: {prompt} ===")
        print(f"answer       : {out.text}")
        print(f"tokens       : {out.tokens}")
        print(f"cached       : {out.cached_tokens}  ({out.cache_hit_ratio * 100:.1f}%)")
        print(f"tools_used   : {out.tools_used}")
        print(f"thread_id    : {tid}")
        print(f"wall         : {wall:.1f}s")

    os.unlink(db_path)


if __name__ == "__main__":
    main()
