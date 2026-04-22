"""Cost + token observability.

Designed as AOP-style interceptors so it snaps into AgentContext without the
agent loop knowing anything about it.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any


# Approx USD per 1M tokens — tweak as pricing moves.
PRICES = {
    "claude-opus-4-7":     (15.0, 75.0),
    "claude-sonnet-4-6":   (3.0, 15.0),
    "claude-haiku-4-5":    (1.0, 5.0),
    "gpt-4o":              (2.5, 10.0),
    "gpt-4o-mini":         (0.15, 0.6),
    "deepseek-chat":       (0.27, 1.1),
    "ollama":              (0.0, 0.0),
    "echo":                (0.0, 0.0),
}


def _price(model: str) -> tuple[float, float]:
    if model.startswith("codex:"):
        return (0.0, 0.0)  # covered by the user's ChatGPT subscription
    return PRICES.get(model, (0.0, 0.0))


@dataclass
class CostReport:
    model: str = ""
    prompt_tokens: int = 0
    cached_prompt_tokens: int = 0
    completion_tokens: int = 0
    tool_invocations: list[dict] = field(default_factory=list)  # {name, ms, ok}
    wall_ms: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def cache_hit_ratio(self) -> float:
        return (self.cached_prompt_tokens / self.prompt_tokens) if self.prompt_tokens else 0.0

    @property
    def usd(self) -> float:
        p_in, p_out = _price(self.model)
        return (self.prompt_tokens * p_in + self.completion_tokens * p_out) / 1_000_000

    def to_json(self) -> str:
        return json.dumps({
            "model": self.model,
            "prompt_tokens": self.prompt_tokens,
            "cached_prompt_tokens": self.cached_prompt_tokens,
            "cache_hit": f"{self.cache_hit_ratio * 100:.1f}%",
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "usd": round(self.usd, 6),
            "wall_ms": round(self.wall_ms, 2),
            "invocations": self.tool_invocations,
        }, ensure_ascii=False, indent=2)


class CostTracker:
    """Attach to an AgentContext to collect tool timing and errors."""
    def __init__(self) -> None:
        self.report = CostReport()
        self._t0: dict[str, float] = {}

    def attach(self, ctx) -> None:
        ctx.intercept_before(self._before)
        ctx.intercept_after(self._after)

    def record_model(self, model_name: str, prompt_tokens: int, completion_tokens: int, cached_prompt_tokens: int = 0) -> None:
        self.report.model = model_name
        self.report.prompt_tokens += prompt_tokens
        self.report.completion_tokens += completion_tokens
        self.report.cached_prompt_tokens += cached_prompt_tokens

    def _before(self, name: str, args: dict, _: Any) -> None:
        self._t0[name] = time.perf_counter()

    def _after(self, name: str, args: dict, result: Any) -> None:
        t0 = self._t0.pop(name, time.perf_counter())
        self.report.tool_invocations.append({
            "name": name,
            "ms": round((time.perf_counter() - t0) * 1000, 2),
            "ok": True,
        })
