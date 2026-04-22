"""Single-file Web UI — zero extra deps.

    PYTHONPATH=. python app/web.py
    open http://127.0.0.1:8787

Uses Python's stdlib HTTP server so nothing has to be pip-installed. One
ThreadingHTTPServer with two routes:
    GET  /          → chat page (HTML/CSS/JS inline)
    POST /api/chat  → {session_id, text} → {text, tokens, cached, tools, ms}
"""
from __future__ import annotations

import argparse
import json
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from springagent.backends import CodexBackend
from springagent.chatapp import AgentApp
from springagent.chatapp.adapters import GenericAdapter
from springagent.memory import MemoryStore
from springagent.persistence import SqliteStore
from springagent.registry import default_registry

import examples.tools  # noqa: F401


INDEX_HTML = """<!doctype html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>spring-agent</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
  :root { color-scheme: light dark; }
  body { font-family: -apple-system, system-ui, sans-serif; max-width: 720px;
         margin: 0 auto; padding: 1rem; line-height: 1.5; }
  h1 { font-size: 1.1rem; margin: 0 0 .5rem; font-weight: 600; }
  .muted { opacity: .6; font-size: .8rem; }
  #log { border: 1px solid #8884; border-radius: 8px; padding: .8rem;
         min-height: 55vh; max-height: 70vh; overflow-y: auto; }
  .msg { margin: .4rem 0; padding: .5rem .7rem; border-radius: 6px; }
  .you { background: #4af3; align-self: flex-end; }
  .bot { background: #0a02; }
  .stats { font-size: .75rem; opacity: .55; margin-top: .15rem; }
  form { display: flex; gap: .4rem; margin-top: .6rem; }
  input[type=text] { flex: 1; padding: .5rem .7rem; border-radius: 6px;
                     border: 1px solid #8886; font: inherit; background: transparent; color: inherit; }
  button { padding: .5rem 1rem; border-radius: 6px; border: none;
           background: #4a7; color: white; font: inherit; cursor: pointer; }
  button:disabled { opacity: .5; cursor: wait; }
  pre { white-space: pre-wrap; margin: 0; font: inherit; }
</style>
</head>
<body>
<h1>spring-agent</h1>
<div class="muted">
  session <code id="sid"></code>
  · <span id="mem">0 turns</span>
  · <span id="memcount">0 memories</span>
  · <a href="#" id="newsid">new session</a>
  · <a href="#" id="showmem">show memory</a>
  · <a href="#" id="clear">clear</a>
</div>
<div id="log"></div>
<form id="f">
  <input type="text" id="q" placeholder="说点什么…" autofocus autocomplete="off">
  <button id="send" type="submit">发送</button>
</form>
<script>
let sid = localStorage.getItem("sid") || ("web-" + Math.random().toString(36).slice(2, 10));
localStorage.setItem("sid", sid);

const log = document.getElementById("log");
const q = document.getElementById("q");
const send = document.getElementById("send");
const f = document.getElementById("f");
const sidEl = document.getElementById("sid");
const memEl = document.getElementById("mem");
const memCountEl = document.getElementById("memcount");

let memCount = 0;
let memItems = 0;
function renderSession() {
  sidEl.textContent = sid;
  memEl.textContent = memCount + " turns";
  memCountEl.textContent = memItems + " memories";
}
renderSession();

function hydrate() {
  fetch("/api/session?session_id=" + encodeURIComponent(sid))
    .then(r => r.json())
    .then(j => { memCount = j.turns || 0; memItems = j.memories || 0; renderSession(); })
    .catch(() => {});
}
hydrate();

document.getElementById("showmem").addEventListener("click", async (e) => {
  e.preventDefault();
  const r = await fetch("/api/memory?session_id=" + encodeURIComponent(sid));
  const j = await r.json();
  if (!j.items.length) {
    add("bot", "(no memories saved yet for this session)");
    return;
  }
  const text = j.items.map(it => `· [${it.source}] ${it.content}`).join("\n");
  add("bot", text);
});

document.getElementById("newsid").addEventListener("click", (e) => {
  e.preventDefault();
  sid = "web-" + Math.random().toString(36).slice(2, 10);
  localStorage.setItem("sid", sid);
  memCount = 0;
  log.innerHTML = "";
  renderSession();
  q.focus();
});

document.getElementById("clear").addEventListener("click", (e) => {
  e.preventDefault();
  log.innerHTML = "";
});

function add(cls, text, stats) {
  const d = document.createElement("div");
  d.className = "msg " + cls;
  const p = document.createElement("pre");
  p.textContent = text;
  d.appendChild(p);
  if (stats) {
    const s = document.createElement("div");
    s.className = "stats";
    s.textContent = stats;
    d.appendChild(s);
  }
  log.appendChild(d);
  log.scrollTop = log.scrollHeight;
}

f.addEventListener("submit", async (e) => {
  e.preventDefault();
  const text = q.value.trim();
  if (!text) return;
  add("you", text);
  q.value = "";
  send.disabled = true;
  const t0 = performance.now();
  try {
    const r = await fetch("/api/chat", {
      method: "POST",
      headers: {"content-type": "application/json"},
      body: JSON.stringify({session_id: sid, text}),
    });
    const j = await r.json();
    const ms = Math.round(performance.now() - t0);
    const cache = j.tokens ? Math.round(100 * j.cached_tokens / j.tokens) : 0;
    add("bot", j.text, `${ms}ms · ${j.tokens} tok (${cache}% cached) · tools: ${(j.tools_used||[]).join(",") || "–"}`);
    memCount += 2;  // user + assistant
    hydrate();        // refresh memory count after each turn
  } catch (err) {
    add("bot", "error: " + err.message);
  } finally {
    send.disabled = false;
    q.focus();
  }
});
</script>
</body>
</html>
"""


def build_app(db_path: str) -> AgentApp:
    store = SqliteStore(db_path)
    memory = MemoryStore(db_path)  # shares the same DB file; different tables

    def factory(session_id: str, store=store) -> CodexBackend:
        tid = store.get_kv(session_id, "codex_thread_id")
        return CodexBackend(thread_id=tid)

    return AgentApp(
        default_registry(), factory,
        store=store,
        memory=memory,
        max_turns=6,
        history_window=10,
    )


def make_handler(agent_app: AgentApp):
    adapter = GenericAdapter()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            # One-line, quieter logging.
            print(f"  {self.address_string()}  {fmt % args}")

        def _json(self, code: int, body: dict) -> None:
            payload = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("content-type", "application/json; charset=utf-8")
            self.send_header("content-length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                body = INDEX_HTML.encode()
                self.send_response(200)
                self.send_header("content-type", "text/html; charset=utf-8")
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path.startswith("/api/session"):
                from urllib.parse import urlparse, parse_qs
                qs = parse_qs(urlparse(self.path).query)
                sid = (qs.get("session_id") or ["anon"])[0]
                hist = agent_app._store.load(sid)
                mem_count = agent_app._memory.count(sid) if agent_app._memory else 0
                self._json(200, {
                    "session_id": sid,
                    "turns": len(hist),
                    "memories": mem_count,
                    "has_thread": bool(agent_app._store.get_kv(sid, "codex_thread_id")),
                })
                return
            if self.path.startswith("/api/memory"):
                from urllib.parse import urlparse, parse_qs
                qs = parse_qs(urlparse(self.path).query)
                sid = (qs.get("session_id") or ["anon"])[0]
                entries = agent_app._memory.list(sid) if agent_app._memory else []
                self._json(200, {
                    "session_id": sid,
                    "items": [{
                        "id": e.id, "content": e.content, "source": e.source,
                        "tags": e.tags, "at": e.created_at,
                    } for e in entries],
                })
                return
            self._json(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/api/chat":
                self._json(404, {"error": "not found"})
                return
            n = int(self.headers.get("content-length") or 0)
            try:
                payload = json.loads(self.rfile.read(n) or b"{}")
            except json.JSONDecodeError:
                self._json(400, {"error": "bad json"})
                return
            t0 = time.perf_counter()
            incoming = adapter.parse(payload)
            out = agent_app.handle(incoming)
            wall_ms = round((time.perf_counter() - t0) * 1000, 1)
            self._json(200, {
                "text": out.text,
                "tokens": out.tokens,
                "cached_tokens": out.cached_tokens,
                "tools_used": out.tools_used,
                "wall_ms": wall_ms,
            })

    return Handler


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8787)
    p.add_argument("--db", default=os.environ.get("SPRINGAGENT_DB", "./data/sessions.db"))
    args = p.parse_args()

    agent_app = build_app(args.db)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(agent_app))
    print(f"spring-agent web UI  →  http://{args.host}:{args.port}")
    print(f"tools: {default_registry().names()}")
    print(f"db:    {args.db}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
