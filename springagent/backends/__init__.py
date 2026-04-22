"""Real model backends. Each is optional — import errors are caught so the
core package works without any SDKs installed."""
from __future__ import annotations

try:
    from .anthropic_backend import AnthropicBackend  # noqa: F401
except ImportError:
    AnthropicBackend = None  # type: ignore

try:
    from .openai_backend import OpenAIBackend, OllamaBackend  # noqa: F401
except ImportError:
    OpenAIBackend = None  # type: ignore
    OllamaBackend = None  # type: ignore

from .codex_backend import CodexBackend  # noqa: F401 — pure subprocess, no deps
