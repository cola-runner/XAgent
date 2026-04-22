"""Single-machine entry point: Codex (OAuth) + SQLite + Telegram.

Prerequisites:
    codex login                             # once, gives OAuth creds
    export TG_BOT_TOKEN=123:abc              # from @BotFather
    export TG_ALLOWED=<your-tg-user-id>      # optional allowlist (comma sep)

Run:
    PYTHONPATH=. python app/main.py
"""
from __future__ import annotations

import logging
import os
import sys

from springagent.backends import CodexBackend
from springagent.chatapp import AgentApp
from springagent.chatapp.telegram_runner import TelegramRunner
from springagent.persistence import SqliteStore
from springagent.registry import default_registry

import examples.tools  # noqa: F401 — registers demo tools


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s  %(message)s",
    )
    log = logging.getLogger("app.main")

    token = os.environ.get("TG_BOT_TOKEN")
    if not token:
        log.error("TG_BOT_TOKEN not set — get one from @BotFather")
        return 2

    allowed_env = os.environ.get("TG_ALLOWED", "").strip()
    allowed = {int(x) for x in allowed_env.split(",") if x.strip()} or None
    if allowed:
        log.info("allowlisting telegram user ids: %s", allowed)

    codex_model = os.environ.get("CODEX_MODEL") or None  # None = use ~/.codex/config.toml default
    store = SqliteStore(os.environ.get("SPRINGAGENT_DB", "./data/sessions.db"))

    def model_factory(session_id: str, store=store) -> CodexBackend:
        # Resume the codex thread we used for this session last time, if any.
        # Reusing a thread keeps OpenAI's automatic prompt cache warm across
        # user turns (observed ~25% cached on cold, climbs with reuse).
        thread_id = store.get_kv(session_id, "codex_thread_id")
        return CodexBackend(model=codex_model, thread_id=thread_id)

    app = AgentApp(
        registry=default_registry(),
        model_factory=model_factory,
        store=store,
        max_turns=int(os.environ.get("SPRINGAGENT_MAX_TURNS", "8")),
    )
    log.info("tools registered: %s", default_registry().names())

    runner = TelegramRunner(token, app, allowed_user_ids=allowed)
    runner.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
