"""The IoC agent loop.

Key idea: the model only sees a *tool index* (name + one-line summary) every
turn. Full schemas are injected on demand via `discover` / `load_tools`.
This is the "lazy @Autowired" of the agent world.

Protocol (model output):
    <act>{"call": "tool_name", "args": {...}}</act>         # invoke one tool
    <act>{"discover": "query string"}</act>                  # search for tools
    <act>{"load": ["tool_a", "tool_b"]}</act>                # pull full schemas
    <act>{"final": "answer to user"}</act>                   # done
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from .context import AgentContext
from .discovery import KeywordRetriever, Retriever
from .model import Message, ModelBackend, ModelResponse, _parse_tool_calls
from .observability import CostTracker


SYSTEM = """You are a helpful assistant. Your host application exposes tools
and a long-term memory; you can see a tool INDEX (name + summary only).

Rules:
  1. Scan the INDEX before every answer. If any tool plausibly covers the
     user's request, USE it — do not answer from training knowledge, do not
     fabricate data, do not invent URLs, do not access the internet.
     Training data is considered stale; only host tools are authoritative.
  2. Memory is also a tool:
       - Call memory.recall BEFORE replying whenever the user mentions
         something from before ("do you remember…", "the thing I told you…")
         or when answering would benefit from prior facts.
       - Call memory.remember when the user shares a durable personal fact
         (name, nickname, preference, allergy, important date, ongoing
         situation). Do it FIRST, then answer naturally. Short facts only.
  3. Never read the <act> envelope or the word "IoC" aloud to the user.

Protocol — emit EXACTLY ONE directive per turn:
    <act>{"discover": "keywords"}</act>            — search the index
    <act>{"load": ["tool_name"]}</act>              — fetch a tool schema
    <act>{"call": "tool_name", "args": {...}}</act> — invoke a tool
    <act>{"final": "answer"}</act>                  — finish (text shown to user)

Close as </act> (no backslash). The "final" text must be conversational —
no JSON, no tags. A typical turn: (maybe remember) → (maybe recall/call) →
<act>{"final":"..."}</act>."""


@dataclass
class RunStats:
    turns: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    loaded_schemas: list[str] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class Agent:
    def __init__(
        self,
        ctx: AgentContext,
        model: ModelBackend,
        *,
        max_turns: int = 8,
        index_tags: tuple[str, ...] | None = None,
        tracker: CostTracker | None = None,
        retriever: Retriever | None = None,
        history_window: int = 10,
    ) -> None:
        self.ctx = ctx
        self.model = model
        self.max_turns = max_turns
        self.index_tags = index_tags
        self._loaded: dict[str, dict] = {}
        self.tracker = tracker
        self.retriever = retriever or KeywordRetriever(ctx.registry)
        self.history_window = history_window

    def run(self, user_input: str) -> tuple[str, RunStats]:
        stats = RunStats()
        index = self.ctx.registry.index(self.index_tags)
        recent = self.ctx.history[-self.history_window:] if self.history_window > 0 else list(self.ctx.history)
        messages: list[Message] = [
            Message("system", SYSTEM + "\n\nTOOL INDEX:\n" + json.dumps(index, ensure_ascii=False)),
            *recent,
            Message("user", user_input),
        ]
        self.ctx.history.append(Message("user", user_input))

        for _ in range(self.max_turns):
            stats.turns += 1
            resp = self.model.generate(messages, tool_schemas=list(self._loaded.values()))
            stats.prompt_tokens += resp.prompt_tokens
            stats.completion_tokens += resp.completion_tokens
            if self.tracker is not None:
                self.tracker.record_model(
                    getattr(self.model, "name", "unknown"),
                    resp.prompt_tokens,
                    resp.completion_tokens,
                    resp.cached_prompt_tokens,
                )
            messages.append(Message("assistant", resp.content))

            directive = _first_directive(resp.content)
            if directive is None:
                cleaned = _strip_act(resp.content)
                self.ctx.history.append(Message("assistant", cleaned))
                return cleaned, stats

            if "final" in directive:
                self.ctx.history.append(Message("assistant", directive["final"]))
                return directive["final"], stats

            if "discover" in directive:
                names = self.retriever.search(directive["discover"])
                hits = [self.ctx.registry.get(n).index_entry() for n in names]
                messages.append(Message("tool", json.dumps(hits, ensure_ascii=False)))
                continue

            if "load" in directive:
                loaded = []
                for name in directive["load"]:
                    spec = self.ctx.resolve(name)
                    self._loaded[name] = spec.schema()
                    stats.loaded_schemas.append(name)
                    loaded.append(spec.schema())
                messages.append(Message("tool", json.dumps(loaded, ensure_ascii=False)))
                continue

            if "call" in directive:
                name = directive["call"]
                if name not in self._loaded:
                    spec = self.ctx.resolve(name)
                    self._loaded[name] = spec.schema()
                    stats.loaded_schemas.append(name)
                try:
                    result = self.ctx.invoke(name, directive.get("args", {}))
                    messages.append(Message("tool", json.dumps({"ok": True, "result": result}, default=str, ensure_ascii=False), tool_result_for=name))
                except Exception as e:
                    messages.append(Message("tool", json.dumps({"ok": False, "error": str(e)}), tool_result_for=name))
                continue

        return "max_turns exhausted", stats


_ACT_RE_TOLERANT = __import__("re").compile(r"<act>(.*?)<\\?/act>", __import__("re").DOTALL)


def _first_directive(text: str) -> dict | None:
    m = _ACT_RE_TOLERANT.search(text)
    if not m:
        return None
    inner = m.group(1).strip()
    try:
        return json.loads(inner)
    except json.JSONDecodeError:
        return None


def _strip_act(text: str) -> str:
    """If a directive leaks through to the user (shouldn't, but models drift),
    strip the envelope so they at least see readable content."""
    m = _ACT_RE_TOLERANT.search(text)
    if not m:
        return text
    try:
        obj = json.loads(m.group(1).strip())
    except json.JSONDecodeError:
        return text
    return obj.get("final") or obj.get("text") or text
