"""End-to-end demo: post a chat message, get a reply, observe cost.

Runs without any external services — uses EchoBackend and direct function
calls, so you can see the pipeline shape before wiring Telegram/Feishu/etc.

    PYTHONPATH=. python examples/demo_chatapp.py
"""
from __future__ import annotations

import json

from springagent.chatapp import AgentApp
from springagent.chatapp.adapters import GenericAdapter, TelegramAdapter
from springagent.model import EchoBackend
from springagent.registry import default_registry

import examples.tools  # registers tools


def model_factory(session_id: str):
    return EchoBackend([
        '<act>{"discover": "weather"}</act>',
        '<act>{"load": ["weather"]}</act>',
        '<act>{"call": "weather", "args": {"city": "Beijing"}}</act>',
        '<act>{"final": "Beijing: 22°C sunny."}</act>',
    ])


def main() -> None:
    app = AgentApp(default_registry(), model_factory)

    gen = GenericAdapter()
    in1 = gen.parse({"session_id": "u-42", "text": "weather in Beijing?", "user": "alice"})
    out1 = app.handle(in1)
    print("generic →", json.dumps(gen.format(out1), ensure_ascii=False, indent=2))

    tg = TelegramAdapter()
    tg_payload = {"message": {"chat": {"id": 987}, "from": {"username": "bob"}, "text": "weather in Beijing?"}}
    in2 = tg.parse(tg_payload)
    # Rewind the scripted model for a clean second run.
    app._factory = model_factory  # type: ignore[attr-defined]
    out2 = app.handle(in2)
    print("telegram →", json.dumps(tg.format(out2), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
