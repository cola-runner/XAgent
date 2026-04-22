"""Prove the two-tier memory survives a window trim.

Plan:
  1. Window = 2 user+assistant pairs (4 messages).
  2. Turn 1: tell agent "my name is labubu" — expect memory.remember.
  3. Turns 2–5: small talk — these will push turn 1 out of the live window.
  4. Turn 6: ask "what is my name?" — expect memory.recall to surface labubu.

We use a scripted EchoBackend so the run is deterministic (no network).
"""
from __future__ import annotations

import os
import tempfile

from springagent.chatapp import AgentApp
from springagent.chatapp.adapters import GenericAdapter
from springagent.memory import MemoryStore
from springagent.model import EchoBackend
from springagent.persistence import SqliteStore
from springagent.registry import default_registry

import examples.tools  # noqa: F401


def script_for_turn(n: int) -> list[str]:
    """Return the scripted directive(s) for turn n."""
    if n == 1:
        return [
            '<act>{"load": ["memory.remember"]}</act>',
            '<act>{"call": "memory.remember", "args": {"fact": "user calls themselves labubu", "tags": "name,nickname"}}</act>',
            '<act>{"final": "Nice to meet you, labubu!"}</act>',
        ]
    if n == 6:
        return [
            '<act>{"load": ["memory.recall"]}</act>',
            '<act>{"call": "memory.recall", "args": {"query": "what is my name"}}</act>',
            '<act>{"final": "Your name is labubu."}</act>',
        ]
    return [f'<act>{{"final": "ack {n}"}}</act>']


def main() -> None:
    db = tempfile.NamedTemporaryFile(suffix=".db", delete=False).name
    store = SqliteStore(db)
    memory = MemoryStore(db)

    turn_box = {"n": 0}

    def factory(session_id: str, store=store) -> EchoBackend:
        turn_box["n"] += 1
        return EchoBackend(script_for_turn(turn_box["n"]))

    app = AgentApp(
        default_registry(), factory,
        store=store, memory=memory,
        max_turns=6,
        history_window=2,       # very small to force a trim quickly
    )

    prompts = [
        "hi, my name is labubu",
        "how's it going",
        "what day is it",
        "are you a human",
        "just chatting",
        "what is my name?",
    ]
    adapter = GenericAdapter()
    sid = "memory-test"
    for i, text in enumerate(prompts, start=1):
        out = app.handle(adapter.parse({"session_id": sid, "text": text}))
        print(f"turn {i}: {text!r}")
        print(f"   → {out.text}")
        print(f"   live history: {len(app.context_for(sid).history)}   "
              f"memories: {memory.count(sid)}   tools: {out.tools_used}")
    print("\n--- memory table at end ---")
    for e in memory.list(sid):
        print(f"[{e.source:5}] {e.content}   tags={e.tags!r}")
    os.unlink(db)


if __name__ == "__main__":
    main()
