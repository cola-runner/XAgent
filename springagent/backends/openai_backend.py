"""OpenAI-compatible backends. Works with OpenAI, DeepSeek, Moonshot, Ollama
(any server that speaks the /v1/chat/completions shape).

    pip install openai
"""
from __future__ import annotations

import os

from openai import OpenAI

from ..model import Message, ModelResponse


class OpenAIBackend:
    def __init__(
        self,
        model: str = "gpt-4o-mini",
        *,
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> None:
        self.name = model
        self._client = OpenAI(
            api_key=api_key or os.environ.get("OPENAI_API_KEY", "sk-noop"),
            base_url=base_url,
        )

    def generate(self, messages: list[Message], *, tool_schemas: list[dict] | None = None) -> ModelResponse:
        role_map = {"system": "system", "user": "user", "assistant": "assistant", "tool": "user"}
        payload = [{"role": role_map[m.role], "content": m.content} for m in messages]
        resp = self._client.chat.completions.create(model=self.name, messages=payload)
        choice = resp.choices[0].message
        return ModelResponse(
            content=choice.content or "",
            prompt_tokens=getattr(resp.usage, "prompt_tokens", 0),
            completion_tokens=getattr(resp.usage, "completion_tokens", 0),
        )


class OllamaBackend(OpenAIBackend):
    """Ollama's OpenAI-compatible endpoint. No API key needed."""
    def __init__(self, model: str = "llama3.1", *, host: str = "http://localhost:11434") -> None:
        super().__init__(model=model, api_key="ollama", base_url=f"{host}/v1")
        self.name = "ollama"  # used for cost-lookup — ollama is free
