"""Spring-style runtime container.

Parallels:
    ApplicationContext  →  AgentContext
    BeanPostProcessor   →  Interceptor (before / after tool invoke)
    @Scope              →  singleton / prototype via ToolSpec.scope
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from .model import Message
from .registry import ToolRegistry, ToolSpec


Interceptor = Callable[[str, dict, Any], Any]  # (name, args, result_or_None) -> result


@dataclass
class AgentContext:
    registry: ToolRegistry
    session_id: str = "default"
    history: list[Message] = field(default_factory=list)  # persisted across turns
    _singletons: dict[str, Any] = field(default_factory=dict)
    _before: list[Interceptor] = field(default_factory=list)
    _after: list[Interceptor] = field(default_factory=list)
    trace: list[dict] = field(default_factory=list)

    def intercept_before(self, fn: Interceptor) -> None:
        self._before.append(fn)

    def intercept_after(self, fn: Interceptor) -> None:
        self._after.append(fn)

    def resolve(self, name: str) -> ToolSpec:
        """Lazy schema materialization."""
        spec = self.registry.get(name)
        _ = spec.schema()  # warm it
        return spec

    def invoke(self, name: str, args: dict | None = None) -> Any:
        args = args or {}
        spec = self.registry.get(name)

        for hook in self._before:
            hook(name, args, None)

        if spec.scope == "singleton" and name in self._singletons:
            result = self._singletons[name]
        else:
            result = spec.fn(**args)
            if spec.scope == "singleton":
                self._singletons[name] = result

        for hook in self._after:
            hook(name, args, result)

        self.trace.append({"tool": name, "args": args, "result": result})
        return result
