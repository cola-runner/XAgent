"""Demo: lazy tool loading vs eager loading — showing token savings.

Run from project root:
    PYTHONPATH=. python examples/demo.py
"""
from __future__ import annotations

import json

from springagent import Agent, AgentContext
from springagent.registry import default_registry
from springagent.model import EchoBackend

import examples.tools  # noqa: F401 — registers tools as a side effect


def main() -> None:
    reg = default_registry()
    ctx = AgentContext(registry=reg)

    # cost + call logger (Spring AOP analog)
    def log_before(name, args, _):
        print(f"  → invoke {name}({args})")
    ctx.intercept_before(log_before)

    # Scripted model plan: ask weather + translate, using discover → load → call.
    script = [
        '<act>{"discover": "weather city"}</act>',
        '<act>{"load": ["weather"]}</act>',
        '<act>{"call": "weather", "args": {"city": "Shanghai"}}</act>',
        '<act>{"load": ["translate"]}</act>',
        '<act>{"call": "translate", "args": {"text": "sunny in Shanghai", "target": "zh"}}</act>',
        '<act>{"final": "Shanghai is 22°C sunny (zh: [zh] sunny in Shanghai)"}</act>',
    ]
    model = EchoBackend(script)

    agent = Agent(ctx, model)
    answer, stats = agent.run("What's the weather in Shanghai, in Chinese?")

    print("\n--- result ---")
    print("answer          :", answer)
    print("turns           :", stats.turns)
    print("schemas loaded  :", stats.loaded_schemas, f"(of {len(reg.names())} registered)")
    print("approx tokens   :", stats.total_tokens)

    print("\n--- eager baseline (hypothetical) ---")
    eager_schema_bytes = sum(len(json.dumps(reg.get(n).schema())) for n in reg.names())
    lazy_schema_bytes = sum(len(json.dumps(reg.get(n).schema())) for n in stats.loaded_schemas)
    print("eager schema B  :", eager_schema_bytes)
    print("lazy  schema B  :", lazy_schema_bytes)
    print("savings         :", f"{(1 - lazy_schema_bytes / eager_schema_bytes) * 100:.1f}%")


if __name__ == "__main__":
    main()
