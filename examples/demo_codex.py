"""Real end-to-end test with the Codex OAuth backend.

    codex login       # once
    PYTHONPATH=. python examples/demo_codex.py
"""
from __future__ import annotations

import logging
import time

from springagent import Agent, AgentContext
from springagent.backends import CodexBackend
from springagent.observability import CostTracker
from springagent.registry import default_registry

import examples.tools  # noqa: F401 — registers tools


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    ctx = AgentContext(registry=default_registry())
    tracker = CostTracker()
    tracker.attach(ctx)

    def trace(name, args, _):
        print(f"  → invoke {name}({args})")
    ctx.intercept_before(trace)

    model = CodexBackend()  # uses ~/.codex/config.toml's default model
    agent = Agent(ctx, model, tracker=tracker, max_turns=6)

    t0 = time.perf_counter()
    answer, stats = agent.run("What's the weather in Shanghai?")
    wall = time.perf_counter() - t0

    print("\n--- result ---")
    print("answer         :", answer)
    print("turns          :", stats.turns)
    print("schemas loaded :", stats.loaded_schemas)
    print("wall           :", f"{wall:.1f}s")
    print("\n--- cost report ---")
    print(tracker.report.to_json())


if __name__ == "__main__":
    main()
