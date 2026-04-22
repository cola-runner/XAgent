"""FastAPI front for any ChatAdapter.

    pip install fastapi uvicorn

    from springagent.chatapp import AgentApp, make_server
    from springagent.chatapp.adapters import GenericAdapter
    app = make_server(agent_app, [GenericAdapter()])
    # uvicorn module:app --reload
"""
from __future__ import annotations

from fastapi import FastAPI, Request

from .core import AgentApp, ChatAdapter


def make_server(agent_app: AgentApp, adapters: list[ChatAdapter]) -> FastAPI:
    app = FastAPI(title="spring-agent chatapp gateway")

    @app.get("/health")
    def _health() -> dict:
        return {"ok": True, "adapters": [a.platform for a in adapters]}

    for adapter in adapters:
        _mount(app, adapter, agent_app)

    return app


def _mount(app: FastAPI, adapter: ChatAdapter, agent_app: AgentApp) -> None:
    path = f"/webhook/{adapter.platform}"

    @app.post(path, name=f"webhook_{adapter.platform}")
    async def _handle(req: Request) -> dict:
        payload = await req.json()
        incoming = adapter.parse(payload)
        outgoing = agent_app.handle(incoming)
        return adapter.format(outgoing)
