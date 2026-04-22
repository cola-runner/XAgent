"""Claude backend using the Anthropic SDK.

    pip install anthropic
    export ANTHROPIC_API_KEY=...
"""
from __future__ import annotations

import os

from anthropic import Anthropic

from ..model import Message, ModelResponse


class AnthropicBackend:
    def __init__(
        self,
        model: str = "claude-sonnet-4-6",
        *,
        api_key: str | None = None,
        max_tokens: int = 1024,
        system_override: str | None = None,
        prompt_cache: bool = True,
    ) -> None:
        self.name = model
        self._client = Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))
        self._max_tokens = max_tokens
        self._system_override = system_override
        self._prompt_cache = prompt_cache

    def generate(self, messages: list[Message], *, tool_schemas: list[dict] | None = None) -> ModelResponse:
        system_parts: list[str] = []
        convo: list[dict] = []
        for m in messages:
            if m.role == "system":
                system_parts.append(m.content)
            elif m.role in ("user", "tool"):
                convo.append({"role": "user", "content": m.content})
            elif m.role == "assistant":
                convo.append({"role": "assistant", "content": m.content})

        system = self._system_override or "\n\n".join(system_parts)
        system_block: list[dict] | str
        if self._prompt_cache and system:
            # Cache the static system prompt — the tool index changes rarely.
            system_block = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
        else:
            system_block = system

        resp = self._client.messages.create(
            model=self.name,
            max_tokens=self._max_tokens,
            system=system_block,
            messages=convo,
        )
        text = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")
        return ModelResponse(
            content=text,
            prompt_tokens=resp.usage.input_tokens,
            completion_tokens=resp.usage.output_tokens,
        )
