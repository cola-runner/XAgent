"""Interactive REPL — the fastest way to talk to the agent.

    PYTHONPATH=. python app/cli.py
    PYTHONPATH=. python app/cli.py --session alice   # persist as a named user
    PYTHONPATH=. python app/cli.py --new             # start a fresh session
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import uuid

from springagent.backends import CodexBackend
from springagent.chatapp import AgentApp
from springagent.chatapp.adapters import GenericAdapter
from springagent.memory import MemoryStore
from springagent.persistence import SqliteStore
from springagent.registry import default_registry

import examples.tools  # noqa: F401 — registers demo tools


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--session", default=os.environ.get("SPRINGAGENT_SESSION", "cli"),
                   help="session id (reused across runs for memory)")
    p.add_argument("--new", action="store_true", help="start a fresh session id")
    p.add_argument("--db", default=os.environ.get("SPRINGAGENT_DB", "./data/sessions.db"))
    args = p.parse_args()

    session_id = f"cli:{uuid.uuid4().hex[:8]}" if args.new else f"cli:{args.session}"
    store = SqliteStore(args.db)
    memory = MemoryStore(args.db)

    def factory(session_id: str, store=store) -> CodexBackend:
        tid = store.get_kv(session_id, "codex_thread_id")
        return CodexBackend(thread_id=tid)

    app = AgentApp(
        default_registry(), factory,
        store=store, memory=memory,
        max_turns=6, history_window=10,
    )
    adapter = GenericAdapter()

    prior = store.load(session_id)
    print(f"\033[2msession: {session_id}   prior turns: {len(prior)}   "
          f"tools: {len(default_registry().names())}\033[0m")
    print("\033[2mtype your message, empty line to quit, /new for a fresh session\033[0m\n")

    while True:
        try:
            line = input("\033[1myou\033[0m ❯ ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not line:
            return 0
        if line == "/new":
            session_id = f"cli:{uuid.uuid4().hex[:8]}"
            print(f"\033[2m→ new session: {session_id}\033[0m")
            continue
        if line == "/history":
            for m in store.load(session_id):
                print(f"  \033[2m[{m.role}]\033[0m {m.content}")
            continue

        t0 = time.perf_counter()
        out = app.handle(adapter.parse({"session_id": session_id, "text": line}))
        wall = time.perf_counter() - t0
        print(f"\033[36magent\033[0m ❯ {out.text}")
        cache_pct = f"{out.cache_hit_ratio * 100:.0f}%"
        tools = ",".join(out.tools_used) or "–"
        print(f"\033[2m     {wall:.1f}s  {out.tokens} tok ({cache_pct} cached)  "
              f"tools: {tools}\033[0m\n")


if __name__ == "__main__":
    sys.exit(main())
