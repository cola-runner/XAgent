"""Pluggable model backend. Model is a dependency, not a commitment."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class Message:
    role: str                   # system | user | assistant | tool
    content: str
    tool_calls: list[dict] = field(default_factory=list)
    tool_result_for: str | None = None


@dataclass
class ModelResponse:
    content: str
    tool_calls: list[dict] = field(default_factory=list)  # [{name, args}, ...]
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_prompt_tokens: int = 0  # subset of prompt_tokens served from cache


class ModelBackend(Protocol):
    name: str
    def generate(self, messages: list[Message], *, tool_schemas: list[dict] | None = None) -> ModelResponse: ...


class EchoBackend:
    """Deterministic stub for tests and offline demos.

    Protocol: the agent writes its decision as JSON fenced with <act>...</act>.
    This stub replays a scripted sequence so you can exercise the loop without
    an API key, then swap in a real backend by implementing ModelBackend.
    """
    name = "echo"

    def __init__(self, script: list[str]) -> None:
        self._script = list(script)
        self._i = 0
        self.calls = 0

    def generate(self, messages, *, tool_schemas=None) -> ModelResponse:
        self.calls += 1
        if self._i >= len(self._script):
            return ModelResponse(content="<act>{\"final\": \"done\"}</act>")
        raw = self._script[self._i]
        self._i += 1
        calls = _parse_tool_calls(raw)
        return ModelResponse(
            content=raw,
            tool_calls=calls,
            prompt_tokens=sum(len(m.content) for m in messages) // 4,
            completion_tokens=len(raw) // 4,
        )


class Router:
    """Cost-tier router: cheap → medium → expensive. Spring-style composition."""
    def __init__(self, cheap: ModelBackend, strong: ModelBackend, *, escalate_on: str = "ESCALATE") -> None:
        self.cheap = cheap
        self.strong = strong
        self._escalate_on = escalate_on
        self.name = f"router({cheap.name}→{strong.name})"

    def generate(self, messages, *, tool_schemas=None) -> ModelResponse:
        out = self.cheap.generate(messages, tool_schemas=tool_schemas)
        if self._escalate_on in out.content:
            return self.strong.generate(messages, tool_schemas=tool_schemas)
        return out


_ACT_RE = re.compile(r"<act>(.*?)<\\?/act>", re.DOTALL)


def _parse_tool_calls(text: str) -> list[dict]:
    m = _ACT_RE.search(text)
    if not m:
        return []
    try:
        obj = json.loads(m.group(1))
    except json.JSONDecodeError:
        return []
    if "call" in obj:
        return [{"name": obj["call"], "args": obj.get("args", {})}]
    if "calls" in obj:
        return obj["calls"]
    return []
