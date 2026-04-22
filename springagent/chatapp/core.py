"""Transport-agnostic core for chat integrations.

AgentApp owns:
  - the tool registry (shared across sessions)
  - a map session_id → AgentContext (per-user, per-chat state)
  - a model-backend factory (so each session can run on its own budget)

Adapters (Telegram, Feishu, WeCom, WebSocket, CLI …) only need to
    1. parse platform webhook → IncomingMessage
    2. call AgentApp.handle(msg) → OutgoingMessage
    3. format OutgoingMessage → platform reply payload
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Protocol

from ..agent import Agent
from ..context import AgentContext
from ..memory import MemoryStore, bind_session, install_memory_tools, unbind_session
from ..model import ModelBackend
from ..observability import CostTracker
from ..persistence import InMemoryStore, SessionStore
from ..registry import ToolRegistry


def _call_factory(factory: "ModelFactory", session_id: str, store: SessionStore) -> ModelBackend:
    """Factories may accept (session_id) or (session_id, store) — support both."""
    import inspect
    try:
        sig = inspect.signature(factory)
        if len(sig.parameters) >= 2:
            return factory(session_id, store)
    except (TypeError, ValueError):
        pass
    return factory(session_id)


@dataclass
class IncomingMessage:
    session_id: str          # stable per-chat/per-user id
    text: str
    user: str = ""
    platform: str = ""
    meta: dict = field(default_factory=dict)


@dataclass
class OutgoingMessage:
    text: str
    cost_usd: float = 0.0
    tokens: int = 0
    cached_tokens: int = 0
    tools_used: list[str] = field(default_factory=list)

    @property
    def cache_hit_ratio(self) -> float:
        return (self.cached_tokens / self.tokens) if self.tokens else 0.0


class ChatAdapter(Protocol):
    platform: str
    def parse(self, payload: dict) -> IncomingMessage: ...
    def format(self, out: OutgoingMessage) -> dict: ...


# (session_id, store) -> backend. Factory can read store kv (e.g. codex thread_id)
# to construct a backend that resumes server-side state.
ModelFactory = Callable[..., ModelBackend]


class AgentApp:
    def __init__(
        self,
        registry: ToolRegistry,
        model_factory: ModelFactory,
        *,
        max_turns: int = 8,
        index_tags: tuple[str, ...] | None = None,
        store: SessionStore | None = None,
        memory: MemoryStore | None = None,
        history_window: int = 10,
    ) -> None:
        self._reg = registry
        self._factory = model_factory
        self._max_turns = max_turns
        self._index_tags = index_tags
        self._store: SessionStore = store or InMemoryStore()
        self._memory = memory
        self._history_window = history_window
        self.history_overflow_threshold = history_window * 2  # overflow point
        self._sessions: dict[str, AgentContext] = {}
        if memory is not None:
            # One-time registration; safe to call multiple times via the
            # ToolRegistry — it'll raise on duplicates, catch that.
            try:
                install_memory_tools(registry)
            except ValueError:
                pass  # already registered in this process

    def context_for(self, session_id: str) -> AgentContext:
        if session_id not in self._sessions:
            ctx = AgentContext(registry=self._reg, session_id=session_id)
            ctx.history = self._store.load(session_id)
            self._sessions[session_id] = ctx
        return self._sessions[session_id]

    def handle(self, msg: IncomingMessage) -> OutgoingMessage:
        ctx = self.context_for(msg.session_id)
        tracker = CostTracker()
        tracker.attach(ctx)
        model = _call_factory(self._factory, msg.session_id, self._store)

        tokens = bind_session(msg.session_id, self._memory) if self._memory else None
        try:
            agent = Agent(
                ctx, model,
                max_turns=self._max_turns,
                index_tags=self._index_tags,
                tracker=tracker,
                history_window=self._history_window,
            )
            answer, _stats = agent.run(msg.text)
        finally:
            if tokens is not None:
                unbind_session(tokens)

        # Overflow older turns into long-term memory, then trim live history.
        # We keep a generous safety margin (2x window) so the live replay has
        # recent context while older material stays searchable.
        if self._memory is not None and self.history_overflow_threshold > 0:
            overflow = len(ctx.history) - self.history_overflow_threshold
            if overflow > 0:
                for m in ctx.history[:overflow]:
                    if m.role in ("user", "assistant"):
                        self._memory.add(
                            msg.session_id,
                            f"[{m.role}] {m.content}",
                            source="auto",
                        )
                ctx.history = ctx.history[overflow:]

        self._store.save(msg.session_id, ctx.history)
        # Persist any backend-side resume handle (e.g. codex thread_id).
        thread_id = getattr(model, "thread_id", None)
        if thread_id:
            self._store.set_kv(msg.session_id, "codex_thread_id", thread_id)
        return OutgoingMessage(
            text=answer,
            cost_usd=tracker.report.usd,
            tokens=tracker.report.total_tokens,
            cached_tokens=tracker.report.cached_prompt_tokens,
            tools_used=[inv["name"] for inv in tracker.report.tool_invocations],
        )
