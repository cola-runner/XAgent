"""Spring-style tool registry.

Parallels:
    @Component / @Service  →  @tool
    BeanDefinition         →  ToolSpec
    BeanFactory            →  ToolRegistry
    Lazy @Autowired        →  resolve() only materializes schema on demand
"""
from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable


@dataclass
class ToolSpec:
    name: str
    summary: str                       # one-line hook shown in the index
    tags: tuple[str, ...]              # for retrieval / grouping
    fn: Callable[..., Any]
    _schema: dict | None = field(default=None, repr=False)
    scope: str = "singleton"           # singleton | prototype
    cost_hint: str = "cheap"           # cheap | medium | expensive — router signal

    def schema(self) -> dict:
        if self._schema is None:
            self._schema = _build_schema(self.fn, self.name, self.summary)
        return self._schema

    def index_entry(self) -> dict:
        return {"name": self.name, "summary": self.summary, "tags": list(self.tags)}


class ToolRegistry:
    def __init__(self) -> None:
        self._specs: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._specs:
            raise ValueError(f"duplicate tool: {spec.name}")
        self._specs[spec.name] = spec

    def get(self, name: str) -> ToolSpec:
        if name not in self._specs:
            raise KeyError(f"no such tool: {name}")
        return self._specs[name]

    def names(self) -> list[str]:
        return list(self._specs)

    def index(self, tags: Iterable[str] | None = None) -> list[dict]:
        """Cheap overview. This is what the agent sees every turn."""
        if tags is None:
            return [s.index_entry() for s in self._specs.values()]
        wanted = set(tags)
        return [s.index_entry() for s in self._specs.values() if wanted & set(s.tags)]

    def search(self, query: str, limit: int = 5) -> list[dict]:
        """Naive keyword match; swap for embeddings later."""
        q = query.lower()
        scored = []
        for s in self._specs.values():
            hay = f"{s.name} {s.summary} {' '.join(s.tags)}".lower()
            score = sum(1 for tok in q.split() if tok in hay)
            if score:
                scored.append((score, s))
        scored.sort(key=lambda x: -x[0])
        return [s.index_entry() for _, s in scored[:limit]]


_REGISTRY = ToolRegistry()


def tool(
    name: str | None = None,
    *,
    summary: str = "",
    tags: tuple[str, ...] = (),
    scope: str = "singleton",
    cost_hint: str = "cheap",
    registry: ToolRegistry | None = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    def wrap(fn: Callable[..., Any]) -> Callable[..., Any]:
        doc_first = ((fn.__doc__ or "").strip().splitlines() or [""])[0]
        resolved_summary = summary or doc_first or fn.__name__
        spec = ToolSpec(
            name=name or fn.__name__,
            summary=resolved_summary,
            tags=tags,
            fn=fn,
            scope=scope,
            cost_hint=cost_hint,
        )
        (registry or _REGISTRY).register(spec)
        fn.__tool_spec__ = spec  # type: ignore[attr-defined]
        return fn
    return wrap


def default_registry() -> ToolRegistry:
    return _REGISTRY


_TYPE_MAP = {
    str: "string", int: "integer", float: "number",
    bool: "boolean", list: "array", dict: "object",
}


def _build_schema(fn: Callable[..., Any], name: str, summary: str) -> dict:
    sig = inspect.signature(fn)
    props: dict[str, dict] = {}
    required: list[str] = []
    for pname, p in sig.parameters.items():
        ann = p.annotation if p.annotation is not inspect.Parameter.empty else str
        props[pname] = {"type": _TYPE_MAP.get(ann, "string")}
        if p.default is inspect.Parameter.empty:
            required.append(pname)
    return {
        "name": name,
        "description": summary,
        "parameters": {
            "type": "object",
            "properties": props,
            "required": required,
        },
    }
