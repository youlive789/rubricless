"""Blind comparison: a person picks the better of two candidates' answers, one question per screen.

Needs no logs, rubric or judge, so it works before launch and on tasks without a right answer.
Input: two JSONL files with `id`, `input` and `output`, matched on `id`.
The answers file keeps record ids and choices only, never the texts.
"""
from __future__ import annotations

import json
import random
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from math import lgamma, log
from pathlib import Path
from typing import Optional

from . import __version__
from .utils import stable_hash

# choice -> winner on screen. An answer that is no answer loses; it is not dropped, or a candidate
# that often breaks would look better for it.
CHOICES = {"left": "left", "right": "right", "same": None,
           "left_broken": "right", "right_broken": "left", "both_broken": None}
ALPHA = 0.05


def interval(k: int, n: int) -> tuple[float, float]:
    """95% interval for a win share that stays valid however often you look and whenever you stop.

    A fixed-sample interval does not: stopping as soon as it excludes 50% finds false winners.
    Keeps every share p whose likelihood is within 1/ALPHA of the uniform mixture (Ville's inequality).
    """
    if n == 0:
        return 0.0, 1.0
    mixture = lgamma(k + 1) + lgamma(n - k + 1) - lgamma(n + 2) + log(ALPHA)

    def inside(p: float) -> bool:
        return (k * log(p) if k else 0.0) + ((n - k) * log(1 - p) if n > k else 0.0) > mixture

    def edge(outer: float) -> float:
        inner = k / n
        for _ in range(50):
            mid = (inner + outer) / 2
            inner, outer = (mid, outer) if inside(mid) else (inner, mid)
        return inner

    return (0.0 if k == 0 else edge(0.0)), (1.0 if k == n else edge(1.0))


def settled(k: int, n: int) -> bool:
    lo, hi = interval(k, n)
    return lo > 0.5 or hi < 0.5


def read_answers(path: Path) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    for i, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            key, text, out = str(row["id"]), row["input"], row["output"]
        except (ValueError, KeyError, TypeError) as e:
            raise ValueError(f"{path}, line {i}: needs a JSON object with id, input and output ({e!r})") from None
        if not isinstance(text, str) or not isinstance(out, str):
            raise ValueError(f"{path}, line {i}: input and output must be strings")
        if key in rows:
            raise ValueError(f"{path}, line {i}: id {key!r} appears twice")
        rows[key] = {"input": text, "output": out}
    return rows


class Comparison:
    def __init__(self, path_a: str | Path, path_b: str | Path, out_dir: str | Path = "runs"):
        path_a, path_b = Path(path_a), Path(path_b)
        a, b = read_answers(path_a), read_answers(path_b)
        shared = [i for i in a if i in b]
        if not shared:
            raise ValueError("the two files have no id in common")
        moved = [i for i in shared if a[i]["input"] != b[i]["input"]]
        if moved:
            raise ValueError(f"{len(moved)} ids have different inputs in the two files, e.g. {moved[0]!r}")
        self.names = (path_a.stem, path_b.stem) if path_a.stem != path_b.stem else (str(path_a), str(path_b))
        self.unmatched = len(a) + len(b) - 2 * len(shared)
        differ = [i for i in shared if a[i]["output"] != b[i]["output"]]
        self.identical = len(shared) - len(differ)  # nothing to choose, so not shown
        # Everything that decides what is shown is in the id: the same files resume, changed files start over.
        self.id = stable_hash([[i, a[i]["input"], a[i]["output"], b[i]["output"]] for i in sorted(shared)])
        rng = random.Random(self.id)
        differ.sort()
        rng.shuffle(differ)  # so that stopping early still leaves a random sample
        self.pairs = [{"id": i, "input": a[i]["input"], "outputs": (a[i]["output"], b[i]["output"]),
                       "left": rng.randrange(2)} for i in differ]
        self.file = Path(out_dir) / f"compare-{self.id}.jsonl"
        self.choices: dict[str, str] = {}
        if self.file.exists():
            for line in self.file.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                if "choice" in row:
                    self.choices[row["id"]] = row["choice"]  # the last answer for a pair counts

    def save(self, n: int, choice: str, seconds: float = 0) -> None:
        if choice not in CHOICES or not 0 <= n < len(self.pairs):
            raise ValueError(f"unknown choice {choice!r} or pair {n}")
        pair = self.pairs[n]
        rows = [{"id": pair["id"], "left": "ab"[pair["left"]], "choice": choice, "seconds": seconds}]
        if not self.file.exists():
            self.file.parent.mkdir(parents=True, exist_ok=True)
            rows.insert(0, {"compare": self.id, "a": self.names[0], "b": self.names[1], "version": __version__})
        with self.file.open("a", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        self.choices[pair["id"]] = choice

    def result(self) -> dict:
        wins, broken, same, done = [0, 0], [0, 0], 0, 0
        for pair in self.pairs:
            choice = self.choices.get(pair["id"])
            if choice is None:
                continue
            done += 1
            sides = {"left": pair["left"], "right": 1 - pair["left"]}
            if CHOICES[choice]:
                wins[sides[CHOICES[choice]]] += 1
            else:
                same += 1
            for side, who in sides.items():
                broken[who] += choice in (f"{side}_broken", "both_broken")
        n = sum(wins)
        lo, hi = interval(wins[0], n)
        winner = 0 if lo > 0.5 else 1 if hi < 0.5 else None
        return {"id": self.id, "names": list(self.names), "wins": wins, "same": same, "broken": broken,
                "share": wins[0] / n if n else None, "ci95": [lo, hi],
                "winner": self.names[winner] if winner is not None else None,
                "more": self._more(wins, done) if winner is None else 0,
                "done": done, "left": len(self.pairs) - done, "identical": self.identical, "unmatched": self.unmatched}

    @staticmethod
    def _more(wins: list[int], done: int) -> Optional[int]:
        """Rough number of further pairs if the shares stay as they are; None if over 1,000 or too early to say."""
        n = sum(wins)
        if n < 10:
            return None
        k = max(wins)
        for m in range(n + 1, 1001):
            if settled(round(m * k / n), m):
                more = -(-(m - n) * done // n)  # some pairs will be judged the same
                return more if more <= 1000 else None
        return None


def format_result(r: dict) -> str:
    a, b = r["names"]
    lines = [f"compare {r['id']}: {r['done']} pairs judged, {r['left']} left",
             f"  {a}: {r['wins'][0]} wins" + (f" ({r['broken'][0]} not an answer)" if r["broken"][0] else ""),
             f"  {b}: {r['wins'][1]} wins" + (f" ({r['broken'][1]} not an answer)" if r["broken"][1] else ""),
             f"  about the same: {r['same']}"]
    if r["share"] is not None:
        lines.append(f"  {a} wins {100 * r['share']:.0f}% of decided pairs "
                     f"[{100 * r['ci95'][0]:.0f}, {100 * r['ci95'][1]:.0f}]")
    if r["winner"]:
        lines.append(f"  -> {r['winner']} is better")
    elif r["more"]:
        lines.append(f"  -> not known yet; roughly {r['more']} more pairs if the shares stay like this"
                     + (f" (add at least {r['more'] - r['left']} to the files)" if r["more"] > r["left"] else ""))
    elif sum(r["wins"]) < 10:
        lines.append("  -> not known yet; too few decided pairs to say how many more are needed")
    else:
        lines.append("  -> not known yet; the two are too close to settle within 1,000 pairs")
    if r["identical"]:
        lines.append(f"  {r['identical']} pairs had identical outputs and were not shown")
    if r["unmatched"]:
        lines.append(f"  {r['unmatched']} records were in only one file and were ignored")
    return "\n".join(lines)


PAGE = """<!doctype html><html><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>rubricless compare</title><style>
:root{color-scheme:light dark;--bg:#f6f7f8;--fg:#1c1e21;--box:#fff;--line:#d0d5da;--main:#1f5fbf;--err:#b3261e}
@media(prefers-color-scheme:dark){:root{--bg:#17191c;--fg:#e6e8ea;--box:#212429;--line:#3d434a;--main:#7fb0f5;--err:#ff9a92}}
body{font:16px/1.65 system-ui,"Malgun Gothic",sans-serif;max-width:1150px;margin:0 auto;padding:20px;color:var(--fg);background:var(--bg)}
header{display:flex;justify-content:space-between;gap:16px}h2{font-size:15px;margin:0 0 6px}
.box{background:var(--box);border:1px solid var(--line);border-radius:8px;padding:14px 18px}.text{white-space:pre-wrap;overflow-wrap:anywhere}
.two{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin:14px 0}.row{display:flex;flex-wrap:wrap;gap:8px;margin:10px 0}
button{font:inherit;padding:8px 18px;border-radius:6px;border:1px solid var(--line);background:var(--box);color:var(--fg);cursor:pointer}
button.main{border-color:var(--main);color:var(--main);font-weight:600}button.saved{outline:3px solid var(--main)}button:disabled{opacity:.4;cursor:default}
button:focus-visible{outline:3px solid var(--main);outline-offset:2px}#err{color:var(--err)}
@media(max-width:700px){.two{grid-template-columns:1fr}}</style>
<header><span id="state"></span><span id="pos"></span></header><main></main><p id="err" role="alert"></p><script>
const ko=navigator.language.startsWith('ko');document.documentElement.lang=ko?'ko':'en';
const T=ko?{input:'입력',left:'왼쪽 답',right:'오른쪽 답',q:'어느 답이 더 나은가요?',b:{left:'왼쪽 (1)',right:'오른쪽 (2)',same:'비슷함 (3)',left_broken:'왼쪽은 답이 아님',right_broken:'오른쪽은 답이 아님',both_broken:'둘 다 답이 아님'},
 back:'이전',stop:'그만하고 결과 보기',on:'계속 고르기',settled:'결론이 났습니다. 여기서 멈춰도 됩니다.',err:'저장하지 못했습니다. 프로그램이 켜져 있는지 확인하고 다시 눌러 주세요.',done:'모두 골랐습니다.'}
:{input:'Input',left:'Left answer',right:'Right answer',q:'Which answer is better?',b:{left:'Left (1)',right:'Right (2)',same:'About the same (3)',left_broken:'Left is not an answer',right_broken:'Right is not an answer',both_broken:'Neither is an answer'},
 back:'Back',stop:'Stop and see the result',on:'Keep choosing',settled:'The result is settled. You can stop here.',err:'Not saved. Check that the program is still running and try again.',done:'All pairs judged.'};
const $=i=>document.getElementById(i),main=document.querySelector('main');let s=null,started,busy=false;
const el=(t,x,c)=>{const e=document.createElement(t);if(x!=null)e.textContent=x;if(c)e.className=c;return e};
const btn=(x,f,c)=>{const b=el('button',x,c);b.onclick=f;return b};
const get=async u=>{const r=await fetch(u);if(!r.ok)throw 0;return r.json()};
const guard=f=>async(...a)=>{if(busy)return;busy=true;$('err').textContent='';try{await f(...a)}catch{$('err').textContent=T.err}finally{busy=false}};
async function load(n){s=await get('/pair'+(n==null?'':'?n='+n));if(s.done)return result();draw()}
const go=guard(load);
const choose=guard(async c=>{const r=await fetch('/save',{method:'POST',headers:{'Content-Type':'application/json'},
 body:JSON.stringify({n:s.n,choice:c,seconds:Math.round((Date.now()-started)/1000)})});if(!r.ok)throw 0;await load()});
function draw(){main.replaceChildren();scrollTo(0,0);started=Date.now();$('pos').textContent=`${s.n+1} / ${s.total}`;$('state').textContent=s.settled?T.settled:'';
 const card=(h,t)=>{const b=el('section',null,'box');b.append(el('h2',h),el('div',t,'text'));return b};
 const two=el('div',null,'two');two.append(card(T.left,s.left),card(T.right,s.right));
 const rows=[['left','right','same'],['left_broken','right_broken','both_broken']].map((g,i)=>{const r=el('div',null,'row');
  g.forEach(c=>r.append(btn(T.b[c],()=>choose(c),(i?'':'main')+(s.saved===c?' saved':''))));return r});
 const nav=el('div',null,'row'),back=btn(T.back,()=>go(s.n-1));back.disabled=!s.n;nav.append(back,btn(T.stop,guard(result)));
 main.append(card(T.input,s.input),two,el('h2',T.q),...rows,nav)}
async function result(){const r=await get('/result'),done=s&&s.done;s=null;main.replaceChildren();$('pos').textContent='';$('state').textContent=done?T.done:'';
 const p=x=>Math.round(100*x)+'%',[a,b]=r.names,box=el('section',null,'box'),n=r.wins[0]+r.wins[1];
 box.append(el('h2',ko?(r.winner?`${r.winner} 쪽이 더 낫습니다`:'아직 어느 쪽이 나은지 알 수 없습니다'):(r.winner?`${r.winner} is better`:'Not known yet')));
 const line=x=>box.append(el('div',x));
 [0,1].forEach(i=>line(ko?`${r.names[i]}: ${r.wins[i]}승, 답이 아닌 응답 ${r.broken[i]}개`:`${r.names[i]}: ${r.wins[i]} wins, ${r.broken[i]} not an answer`));
 line(ko?`비슷함: ${r.same}`:`About the same: ${r.same}`);
 if(n)line(ko?`${a}의 승률 ${p(r.share)} (95% 구간 ${p(r.ci95[0])}~${p(r.ci95[1])})`:`${a} wins ${p(r.share)} of decided pairs (95% interval ${p(r.ci95[0])}-${p(r.ci95[1])})`);
 if(!r.winner)line(r.more?(ko?`지금 비율이 이어진다면 약 ${r.more}쌍이 더 필요합니다. 남은 쌍은 ${r.left}개입니다.`:`Roughly ${r.more} more pairs if the shares stay like this. ${r.left} are left.`)
  :n<10?(ko?'몇 쌍이 더 필요한지 말하기에는 아직 적습니다.':'Too few decided pairs to say how many more are needed.')
  :(ko?'두 후보가 비슷해서 1,000쌍 안에는 결론이 나기 어렵습니다.':'The two are too close to settle within 1,000 pairs.'));
 main.append(box);if(r.left){const d=el('div',null,'row');d.append(btn(T.on,()=>go()));main.append(d)}}
onkeydown=e=>{const c={1:'left',2:'right',3:'same'}[e.key];if(c&&s&&!s.done&&!e.repeat&&!e.ctrlKey&&!e.altKey&&!e.metaKey)choose(c)};
go()</script></html>"""


def make_server(comparison: Comparison, port: int = 0) -> HTTPServer:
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
            c, (path, _, query) = comparison, self.path.partition("?")
            if not self.ours():
                return self.reply({}, 403)
            if path == "/":
                return self.reply(PAGE, kind="text/html")
            if path == "/result":
                return self.reply(c.result())
            asked = query.removeprefix("n=")
            if path != "/pair" or (query and not asked.isdecimal()):
                return self.reply({}, 404)
            n = int(asked) if asked else next((k for k, p in enumerate(c.pairs) if p["id"] not in c.choices), len(c.pairs))
            if n >= len(c.pairs):
                return self.reply({"done": True})
            pair, r = c.pairs[n], c.result()
            # candidate names and the running score stay on this side
            self.reply({"n": n, "total": len(c.pairs), "input": pair["input"], "left": pair["outputs"][pair["left"]],
                        "right": pair["outputs"][1 - pair["left"]], "saved": c.choices.get(pair["id"]),
                        "settled": r["winner"] is not None})

        def do_POST(self) -> None:
            # requiring JSON makes browsers refuse posts from other sites
            if not self.ours() or self.path != "/save" or self.headers.get("Content-Type") != "application/json":
                return self.reply({}, 403)
            try:
                row = json.loads(self.rfile.read(min(int(self.headers["Content-Length"]), 10_000)))
                comparison.save(int(row["n"]), row["choice"], float(row.get("seconds", 0)))
            except (ValueError, KeyError, TypeError):
                return self.reply({}, 400)
            self.reply({})

        def log_message(self, *_) -> None:
            pass  # nothing about the texts or choices goes to the terminal

    return HTTPServer(("127.0.0.1", port), Handler)


def run(comparison: Comparison) -> None:
    server = make_server(comparison)
    url = f"http://127.0.0.1:{server.server_port}"
    print(f"{len(comparison.pairs)} pairs at {url}\nSaved as you go to {comparison.file}. Ctrl+C to stop.", flush=True)
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
