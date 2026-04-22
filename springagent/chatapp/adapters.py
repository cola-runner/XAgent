"""Concrete chat adapters. Start with a plain-JSON adapter (good for your
own frontend or curl) and Telegram. Feishu/WeCom/Slack follow the same shape
— just parse/format different field names."""
from __future__ import annotations

from .core import ChatAdapter, IncomingMessage, OutgoingMessage


class GenericAdapter:
    """Shape:  POST /webhook/generic
        { "session_id": "...", "text": "...", "user": "..." }
    Reply:
        { "text": "...", "cost_usd": 0.00, "tokens": 123, "tools_used": [...] }
    """
    platform = "generic"

    def parse(self, payload: dict) -> IncomingMessage:
        return IncomingMessage(
            session_id=str(payload.get("session_id", "anon")),
            text=str(payload.get("text", "")),
            user=str(payload.get("user", "")),
            platform=self.platform,
            meta=payload,
        )

    def format(self, out: OutgoingMessage) -> dict:
        return {
            "text": out.text,
            "cost_usd": round(out.cost_usd, 6),
            "tokens": out.tokens,
            "tools_used": out.tools_used,
        }


class TelegramAdapter:
    """Parses Telegram Bot API update payloads. Emits a sendMessage-shaped dict
    your bot worker can post back to the Telegram API."""
    platform = "telegram"

    def parse(self, payload: dict) -> IncomingMessage:
        msg = payload.get("message") or payload.get("edited_message") or {}
        chat = msg.get("chat") or {}
        frm = msg.get("from") or {}
        return IncomingMessage(
            session_id=f"tg:{chat.get('id', 'unknown')}",
            text=str(msg.get("text", "")),
            user=frm.get("username") or str(frm.get("id", "")),
            platform=self.platform,
            meta=payload,
        )

    def format(self, out: OutgoingMessage) -> dict:
        return {"method": "sendMessage", "text": out.text}
