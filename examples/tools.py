"""A grab-bag of tools. In a real app each would live beside the feature it
belongs to, and be auto-discovered by the registry."""
from __future__ import annotations

from springagent import tool


@tool(summary="Add two numbers.", tags=("math",))
def add(a: int, b: int) -> int:
    return a + b


@tool(summary="Multiply two numbers.", tags=("math",))
def mul(a: int, b: int) -> int:
    return a * b


@tool(summary="Current weather for a city (fake).", tags=("weather", "lifestyle"))
def weather(city: str) -> dict:
    return {"city": city, "temp_c": 22, "cond": "sunny"}


@tool(summary="Send SMS (simulated).", tags=("messaging",), cost_hint="medium")
def send_sms(to: str, body: str) -> dict:
    return {"ok": True, "to": to, "chars": len(body)}


@tool(summary="Translate text between languages (simulated).", tags=("language",))
def translate(text: str, target: str) -> str:
    return f"[{target}] {text}"


@tool(summary="Lookup stock price (simulated).", tags=("finance",))
def stock(ticker: str) -> dict:
    return {"ticker": ticker.upper(), "price": 123.45}


@tool(summary="Convert currency (simulated).", tags=("finance",))
def fx(amount: float, src: str, dst: str) -> dict:
    return {"amount": amount * 7.1, "ccy": dst}
