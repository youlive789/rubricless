"""A page on this computer only, one question per screen. Shared by `compare` and `label`. Stdlib only."""
from __future__ import annotations

import json
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Callable, Optional

STYLE = """
:root{color-scheme:light dark;--bg:#f6f7f8;--fg:#1c1e21;--box:#fff;--line:#d0d5da;--main:#1f5fbf;--err:#b3261e}
@media(prefers-color-scheme:dark){:root{--bg:#17191c;--fg:#e6e8ea;--box:#212429;--line:#3d434a;--main:#7fb0f5;--err:#ff9a92}}
body{font:16px/1.65 system-ui,"Malgun Gothic",sans-serif;max-width:1150px;margin:0 auto;padding:20px;color:var(--fg);background:var(--bg)}
header{display:flex;justify-content:space-between;gap:16px}h2{font-size:15px;margin:0 0 6px}
.box{background:var(--box);border:1px solid var(--line);border-radius:8px;padding:14px 18px}.text{white-space:pre-wrap;overflow-wrap:anywhere}
.two{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin:14px 0}.row{display:flex;flex-wrap:wrap;gap:8px;margin:10px 0}
button{font:inherit;padding:8px 18px;border-radius:6px;border:1px solid var(--line);background:var(--box);color:var(--fg);cursor:pointer}
button.main{border-color:var(--main);color:var(--main);font-weight:600}button.saved{outline:3px solid var(--main)}button:disabled{opacity:.4;cursor:default}
button:focus-visible{outline:3px solid var(--main);outline-offset:2px}#err{color:var(--err)}
@media(max-width:700px){.two{grid-template-columns:1fr}}"""

SCRIPT = """
const ko=navigator.language.startsWith('ko');document.documentElement.lang=ko?'ko':'en';
const $=i=>document.getElementById(i),main=document.querySelector('main');let s=null,started,busy=false;
const el=(t,x,c)=>{const e=document.createElement(t);if(x!=null)e.textContent=x;if(c)e.className=c;return e};
const btn=(x,f,c)=>{const b=el('button',x,c);b.onclick=f;return b};
const get=async u=>{const r=await fetch(u);if(!r.ok)throw 0;return r.json()};
const guard=f=>async(...a)=>{if(busy)return;busy=true;$('err').textContent='';try{await f(...a)}catch{$('err').textContent=T.err}finally{busy=false}};
"""


def page(title: str, script: str) -> str:
    """`script` defines the texts T (with T.err) and draws into `main`; see compare.py."""
    return (f'<!doctype html><html><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
            f"<title>rubricless {title}</title><style>{STYLE}</style>"
            '<header><span id="state"></span><span id="pos"></span></header><main></main><p id="err" role="alert"></p>'
            f"<script>{SCRIPT}{script}</script></html>")


def local_server(html: str, item: Callable[[Optional[int]], dict], result: Callable[[], dict],
                 save: Callable[[dict], None], port: int = 0) -> HTTPServer:
    """GET /pair[?n=], GET /result, POST /save. `save` raises ValueError, KeyError or TypeError on a bad row."""
    class Handler(BaseHTTPRequestHandler):
        def reply(self, body, code: int = 200, kind: str = "application/json") -> None:
            data = (body if isinstance(body, str) else json.dumps(body)).encode()
            self.send_response(code)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def ours(self) -> bool:
            # another site must not read the texts by pointing its own name at this machine
            return self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"

        def do_GET(self) -> None:
            path, _, query = self.path.partition("?")
            if not self.ours():
                return self.reply({}, 403)
            if path == "/":
                return self.reply(html, kind="text/html")
            if path == "/result":
                return self.reply(result())
            asked = query.removeprefix("n=")
            if path != "/pair" or (query and not asked.isdecimal()):
                return self.reply({}, 404)
            self.reply(item(int(asked) if asked else None))

        def do_POST(self) -> None:
            # requiring JSON makes browsers refuse posts from other sites
            if not self.ours() or self.path != "/save" or self.headers.get("Content-Type") != "application/json":
                return self.reply({}, 403)
            try:
                save(json.loads(self.rfile.read(min(int(self.headers["Content-Length"]), 10_000))))
            except (ValueError, KeyError, TypeError):
                return self.reply({}, 400)
            self.reply({})

        def log_message(self, *_) -> None:
            pass  # nothing about the texts or choices goes to the terminal

    return HTTPServer(("127.0.0.1", port), Handler)


def serve(server: HTTPServer, what: str, file: Path) -> None:
    url = f"http://127.0.0.1:{server.server_port}"
    print(f"{what} at {url}\nSaved as you go to {file}. Ctrl+C to stop.", flush=True)
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
