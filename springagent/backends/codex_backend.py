"""Codex CLI backend — piggybacks on `codex login` OAuth.

Thread-aware implementation:
  - first generate() call runs `codex exec` with the full serialised history
    and captures the thread_id emitted by the `thread.started` event
  - subsequent calls run `codex exec resume <thread_id>` with ONLY the new
    messages appended since the last call
  - OpenAI's automatic prompt cache kicks in on the big Codex boilerplate
    prefix (observed 3.4k/13.7k tokens cached on a cold call); resuming the
    same thread lets that prefix stay stable across our IoC loop's
    internal round-trips

Set `thread_id` at construction time to resume an existing codex session
(e.g. one we persisted in SQLite from a previous chat turn).
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile

from ..model import Message, ModelResponse


class CodexBackend:
    def __init__(
        self,
        model: str | None = None,
        *,
        codex_bin: str = "codex",
        timeout_s: int = 180,
        extra_args: list[str] | None = None,
        thread_id: str | None = None,
    ) -> None:
        self.name = f"codex:{model or 'default'}"
        self._bin = codex_bin
        self._model = model
        self._timeout = timeout_s
        self._extra = extra_args or []
        self._thread_id: str | None = thread_id
        self._sent_count: int = 0  # messages already delivered to this thread

    @property
    def thread_id(self) -> str | None:
        return self._thread_id

    def generate(self, messages: list[Message], *, tool_schemas: list[dict] | None = None) -> ModelResponse:
        # Decide what to send.
        #   - no thread yet → cold exec with the full prompt
        #   - thread known, mid-session → resume with delta since last send
        #   - thread inherited via constructor, but this instance hasn't talked
        #     yet → resume sending only the latest user turn (codex still holds
        #     everything before it in its session file)
        if self._thread_id is None:
            prompt = _render_full(messages)
            cmd = self._exec_cmd()
        else:
            if self._sent_count == 0:
                delta = messages[-1:]  # codex remembers everything up to here
            else:
                delta = messages[self._sent_count:]
            prompt = _render_delta(delta)
            cmd = self._resume_cmd()

        fd, out_path = tempfile.mkstemp(prefix="springagent-codex-", suffix=".txt")
        os.close(fd)
        try:
            proc = subprocess.run(
                cmd + ["-o", out_path, "-"],
                input=prompt,
                capture_output=True,
                text=True,
                timeout=self._timeout,
            )
            if proc.returncode != 0:
                tail = (proc.stderr or proc.stdout)[-800:]
                raise RuntimeError(f"codex exec failed ({proc.returncode}): {tail}")
            meta = _parse_events(proc.stdout)
            if meta.get("thread_id"):
                self._thread_id = meta["thread_id"]
            with open(out_path, "r", encoding="utf-8") as f:
                content = f.read().strip()
        finally:
            try:
                os.unlink(out_path)
            except OSError:
                pass

        # After a successful call, we've delivered every message in `messages`.
        self._sent_count = len(messages)

        return ModelResponse(
            content=content,
            prompt_tokens=meta.get("input_tokens", len(prompt) // 4),
            completion_tokens=meta.get("output_tokens", len(content) // 4),
            cached_prompt_tokens=meta.get("cached_input_tokens", 0),
        )

    # --- command builders ---------------------------------------------------

    def _common_flags(self) -> list[str]:
        # `codex exec resume` does NOT accept -s (sandbox inherited from the
        # original session); keep sandbox only on the fresh exec path.
        return [
            "--skip-git-repo-check",
            "--json",
            *(["-m", self._model] if self._model else []),
            *self._extra,
        ]

    def _exec_cmd(self) -> list[str]:
        return [self._bin, "exec", "-s", "read-only", *self._common_flags()]

    def _resume_cmd(self) -> list[str]:
        assert self._thread_id, "resume requires a thread id"
        return [self._bin, "exec", "resume", self._thread_id, *self._common_flags()]


# --- helpers ---------------------------------------------------------------


def _render_full(messages: list[Message]) -> str:
    header = (
        "You are a pure text completer. Do NOT execute shell commands. "
        "Do NOT edit files. Do NOT call codex's own tools. "
        "Reply with exactly one <act>{...}</act> JSON directive following "
        "the protocol described in the system block. Nothing else.\n\n"
    )
    parts: list[str] = [header]
    for m in messages:
        parts.append(f"[{m.role}]\n{m.content}")
    parts.append("[assistant]")
    return "\n\n".join(parts)


def _render_delta(delta: list[Message]) -> str:
    """Only the new slice since last call. Codex remembers the rest server-side."""
    parts: list[str] = [
        "Continue following the <act>{...}</act> protocol. Nothing else."
    ]
    for m in delta:
        parts.append(f"[{m.role}]\n{m.content}")
    parts.append("[assistant]")
    return "\n\n".join(parts)


def _parse_events(stdout: str) -> dict:
    """Pull thread_id and usage out of codex's JSONL event stream."""
    meta: dict = {}
    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        t = ev.get("type")
        if t == "thread.started" and ev.get("thread_id"):
            meta["thread_id"] = ev["thread_id"]
        elif t == "turn.completed":
            u = ev.get("usage", {}) or {}
            meta["input_tokens"] = u.get("input_tokens", 0)
            meta["output_tokens"] = u.get("output_tokens", 0)
            meta["cached_input_tokens"] = u.get("cached_input_tokens", 0)
    return meta
