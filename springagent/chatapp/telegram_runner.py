"""Telegram long-poll runner. No public URL needed — one process on your
single machine keeps a blocking `getUpdates` call open; Telegram sends new
messages down the same HTTP connection.

    import os
    from springagent.chatapp import AgentApp
    from springagent.chatapp.telegram_runner import TelegramRunner

    TelegramRunner(os.environ["TG_TOKEN"], agent_app).run()
"""
from __future__ import annotations

import logging
import time
import urllib.parse
import urllib.request
import json

from .adapters import TelegramAdapter
from .core import AgentApp


log = logging.getLogger("springagent.telegram")


class TelegramRunner:
    def __init__(
        self,
        bot_token: str,
        agent_app: AgentApp,
        *,
        poll_timeout_s: int = 25,
        allowed_user_ids: set[int] | None = None,
    ) -> None:
        self._base = f"https://api.telegram.org/bot{bot_token}"
        self._app = agent_app
        self._adapter = TelegramAdapter()
        self._timeout = poll_timeout_s
        self._allowed = allowed_user_ids
        self._offset = 0

    def run(self) -> None:
        log.info("telegram runner started (long poll)")
        while True:
            try:
                for upd in self._get_updates():
                    self._handle(upd)
            except Exception as e:
                log.warning("poll loop error: %s; backing off 5s", e)
                time.sleep(5)

    def _get_updates(self) -> list[dict]:
        url = f"{self._base}/getUpdates?" + urllib.parse.urlencode({
            "timeout": self._timeout,
            "offset": self._offset,
        })
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=self._timeout + 10) as resp:
            body = json.loads(resp.read())
        if not body.get("ok"):
            log.warning("getUpdates not ok: %s", body)
            return []
        return body.get("result", [])

    def _handle(self, update: dict) -> None:
        self._offset = max(self._offset, update["update_id"] + 1)
        msg = update.get("message") or update.get("edited_message")
        if not msg or not msg.get("text"):
            return
        user_id = (msg.get("from") or {}).get("id")
        if self._allowed is not None and user_id not in self._allowed:
            log.info("ignoring user %s (not in allowlist)", user_id)
            return

        incoming = self._adapter.parse(update)
        log.info("← [%s] %s", incoming.session_id, incoming.text)
        outgoing = self._app.handle(incoming)
        log.info("→ [%s] %s  (%d tok)", incoming.session_id, outgoing.text[:80], outgoing.tokens)
        self._send(msg["chat"]["id"], outgoing.text, reply_to=msg["message_id"])

    def _send(self, chat_id: int, text: str, *, reply_to: int | None = None) -> None:
        payload = {"chat_id": chat_id, "text": text}
        if reply_to is not None:
            payload["reply_to_message_id"] = reply_to
        data = urllib.parse.urlencode(payload).encode()
        req = urllib.request.Request(f"{self._base}/sendMessage", data=data, method="POST")
        try:
            urllib.request.urlopen(req, timeout=15).read()
        except Exception as e:
            log.warning("sendMessage failed: %s", e)
