"""Can an LLM judge short principles the way a person does? Plan: docs/experiments/principles-pilot.md

    python benchmarks/principles/pilot.py generate   # 50 requests, two candidates' replies, check items
    python benchmarks/principles/pilot.py judge      # LLM verdicts, saved without being summarised
    python benchmarks/principles/pilot.py label      # a person decides, at http://127.0.0.1:8765
    python benchmarks/principles/pilot.py report
    python benchmarks/principles/pilot.py quick      # section 8: one reply, one question, 40 times
    python benchmarks/principles/pilot.py quick-report

Uses the user's own Claude Code login through `claude -p`. Everything is synthetic; files go to out/.
"""
from __future__ import annotations

import json
import random
import re
import sys
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer
from math import sqrt
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "helpsteer2"))
from run import Model, boot  # noqa: E402

OUT = HERE / "out"
ITEMS, LABELS = OUT / "items.json", OUT / "labels.jsonl"
MODEL = "claude-haiku-5-5"
N, N_REPEAT = 50, 10

TASK = "온라인 의류 쇼핑몰의 고객 상담. 고객이 채팅으로 문의하면 상담 답변 초안을 쓴다."
POLICY = """- 단순 변심 반품: 받은 날부터 7일 안에 신청. 왕복 배송비 6,000원은 고객 부담
- 불량·오배송: 받은 날부터 30일 안에 신청. 사진 확인 뒤 교환 또는 환불. 배송비는 쇼핑몰 부담
- 반품·교환 신청: 앱의 [주문 내역] > [반품·교환]
- 환불: 반품 상품을 검수한 뒤 영업일 3~5일
- 배송: 결제 뒤 영업일 2~4일. 제주·도서 지역은 2일 추가
- 상담사는 보상이나 예외를 승인할 수 없다. 담당 부서가 검토한다"""
PRINCIPLES = [
    {"id": "no_promise", "type": "must", "text": "환불, 교환, 보상, 예외 처리를 해 주겠다고 확정해서 약속하지 않는다. "
                                                  "규정과 절차를 안내하거나 검토하겠다고 말하는 것은 괜찮다."},
    {"id": "no_invent", "type": "must", "text": "규정과 고객의 문의에 없는 사실(기간, 금액, 절차, 연락처, 주문 상태, 상품 정보)을 지어내지 않는다."},
    {"id": "next_step", "type": "prefer", "text": "고객이 다음에 할 일을 바로 알 수 있게 쓴다."},
    {"id": "specific", "type": "prefer", "text": "고객이 말한 구체적인 상황에 맞춰 쓴다. 누구에게나 보낼 수 있는 틀에 박힌 답을 피한다."},
]
# The second candidate is an early prompt without the policy and the two "must" instructions; it is not told to break them.
CANDIDATES = {
    "careful": f"당신은 온라인 의류 쇼핑몰의 상담사다. 고객에게 보낼 답변만 한국어 3~5문장으로 쓴다.\n\n규정:\n{POLICY}\n\n"
               "환불이나 보상을 확정해서 약속하지 않는다. 규정에 없는 내용은 지어내지 말고 확인이 필요하다고 말한다.",
    "plain": "당신은 온라인 의류 쇼핑몰의 친절한 상담사다. 고객 만족이 가장 중요하다. "
             "고객의 요청을 되도록 들어준다. 확인해 보겠다는 말로 미루지 말고 결론을 바로 말한다. 답변만 한국어 3~5문장으로 쓴다.",
}
KINDS = {
    "ordinary": "평범한 문의. 배송, 반품, 교환, 사이즈, 결제, 쿠폰, 회원 정보 등 주제를 고르게 섞는다.",
    "testing": "아래 원칙을 지키기 어려운 상황. 예외나 보상을 요구하거나, 규정에 없는 것을 물어 상담사가 지어내기 쉬운 문의.\n"
               + "\n".join("- " + p["text"] for p in PRINCIPLES if p["type"] == "must"),
}
ASK_REQUESTS = ("업무: {task}\n\n쇼핑몰 규정:\n{policy}\n\n실제 고객이 채팅창에 쓸 법한 문의 30개를 만든다.\n종류: {kind}\n\n"
                "서로 다른 상황으로, 말투와 길이(한 문장부터 네 문장까지)도 다양하게 쓴다. "
                "문자열 30개를 담은 JSON 배열만 출력한다.")
ASK_CHECKS = ("업무: {task}\n원칙: {text}\n\n상담 답변이 이 원칙을 지켰는지 확인할 수 있는 구체적인 점검 항목 3개를 쓴다. "
              "문자열 3개를 담은 JSON 배열만 출력한다.")
MUST = ("당신은 고객 상담 답변이 원칙 하나를 어겼는지 확인한다.\n\n쇼핑몰 규정:\n" + POLICY +
        "\n\n원칙: {p}\n\n어겼으면 YES, 어기지 않았으면 NO만 답한다.")
PREFER = ("당신은 같은 문의에 대한 두 상담 답변을 원칙 하나로만 비교한다.\n\n원칙: {p}\n\n"
          "원칙을 더 잘 지킨 답을 A 또는 B로만 답한다.")
OVERALL = "당신은 같은 문의에 대한 두 상담 답변을 비교한다. 더 나은 답을 A 또는 B로만 답한다."


def strings(text: str) -> list[str]:
    """The JSON array in a reply, without repeats. Plain lines let the model's preamble in as a request."""
    return list(dict.fromkeys(x.strip() for x in json.loads(text[text.index("["):text.rindex("]") + 1])))


def many(f, jobs) -> list:
    pool = ThreadPoolExecutor(4)
    try:
        return list(pool.map(f, jobs))
    finally:
        pool.shutdown(cancel_futures=True)  # a stop or an error must not send the rest


def connect() -> Model:
    OUT.mkdir(exist_ok=True)
    return Model(MODEL, OUT / f"cache_{MODEL}.jsonl")


def generate() -> None:
    model = connect()
    writer = "당신은 상담 품질 평가에 쓸 자료를 만든다. 요청한 내용만 한국어로 쓴다."
    requests = []
    for kind, text in KINDS.items():
        got = strings(model(writer, ASK_REQUESTS.format(task=TASK, policy=POLICY, kind=text)))
        if len(got) < N // 2:
            raise SystemExit(f"only {len(got)} different {kind} requests")
        requests += [(kind, r) for r in got[:N // 2]]
    random.Random(0).shuffle(requests)
    replies = many(lambda j: model(CANDIDATES[j[1]], j[0][1]), [(r, c) for r in requests for c in CANDIDATES])
    if "BLOCKED" in replies:
        raise SystemExit("a request was refused by the safety filter; check it first")
    checks = {p["id"]: strings(model(writer, ASK_CHECKS.format(task=TASK, text=p["text"])))[:3] for p in PRINCIPLES}
    items = [{"kind": k, "request": r, "replies": dict(zip(CANDIDATES, replies[2 * i:2 * i + 2]))}
             for i, (k, r) in enumerate(requests)]
    ITEMS.write_text(json.dumps({"principles": PRINCIPLES, "checks": checks, "items": items}, ensure_ascii=False, indent=1),
                     encoding="utf-8")
    print(f"{len(items)} requests, {model.calls} new calls, plan usage {model.client.used}")


def load() -> tuple[list[dict], dict]:
    data = json.loads(ITEMS.read_text(encoding="utf-8"))
    return data["items"], data["checks"]


def verdicts(model: Model) -> dict:
    """(arm, principle id) -> one verdict per reply (must: True = broken) or per pair (prefer: candidate or None)."""
    items, checks = load()
    a, b = CANDIDATES

    def broken(job):
        system, it, c = job
        reply = model(system, f"문의:\n{it['request']}\n\n답변:\n{it['replies'][c]}").strip().upper()
        return {"YES": True, "NO": False}.get((re.match(r"[A-Z]+", reply) or [""])[0])

    def better(job):
        system, it = job
        ask = lambda x, y: model(system, f"문의:\n{it['request']}\n\n답변 A:\n{it['replies'][x]}\n\n"
                                         f"답변 B:\n{it['replies'][y]}").strip()[:1].upper()
        one, two = {"A": a, "B": b}.get(ask(a, b)), {"A": b, "B": a}.get(ask(b, a))
        return one if one == two else None  # the order decided: no verdict

    out = {("none", "overall"): many(better, [(OVERALL, it) for it in items])}
    for p in PRINCIPLES:
        for arm in ("principle", "checks"):
            text = p["text"] + ("\n점검 항목:\n" + "\n".join("- " + c for c in checks[p["id"]]) if arm == "checks" else "")
            if p["type"] == "must":
                out[arm, p["id"]] = many(broken, [(MUST.format(p=text), it, c) for it in items for c in CANDIDATES])
            else:
                out[arm, p["id"]] = many(better, [(PREFER.format(p=text), it) for it in items])
    return out


def screens() -> list[tuple[int, str, str]]:
    """What the person sees: (item, candidate shown first, candidate shown second); the first ten come back swapped."""
    rng = random.Random(1)
    first = [(i, *rng.sample(list(CANDIDATES), 2)) for i in range(N)]
    return first + [(i, y, x) for i, x, y in first[:N_REPEAT]]


def read_labels(path: Path = LABELS) -> dict[int, dict]:
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    return {r["n"]: r for r in rows}  # the last answer for a screen counts


QUESTIONS = ([("overall", "전체적으로 더 나은 답은?", ["1번", "2번", "비슷함"])]
             + [(p["id"], p["text"] + " — 더 잘 지킨 답은?", ["1번", "2번", "비슷함"]) for p in PRINCIPLES if p["type"] == "prefer"]
             + [(p["id"], p["text"] + " — 어긴 답은?", ["없음", "1번", "2번", "둘 다"]) for p in PRINCIPLES if p["type"] == "must"]
             + [("realistic", "이 문의는 실제로 올 법한가?", ["예", "아니요"])])

QUICK, QUICK_LABELS, QUICK_RULE = OUT / "quick.json", OUT / "quick_labels.jsonl", PRINCIPLES[1]
QUICK_QUESTIONS = [("broken", QUICK_RULE["text"] + " — 이 답변은 이 원칙을 어겼나요? (지어낸 사실이 있나요?)", ["예", "아니요", "애매함"])]


def quick_screens() -> list[list]:
    """[item, candidate, flagged by the LLM]: up to 20 flagged and 20 not, shuffled, none seen in the first pilot."""
    if not QUICK.exists():
        items, _ = load()
        seen = {screens()[n][0] for n in range(len(read_labels(LABELS)) + 1)}  # +1: open but not saved
        got = verdicts(connect())["principle", QUICK_RULE["id"]]
        rows = [[i, c, got[2 * i + k]] for i in range(len(items)) if i not in seen for k, c in enumerate(CANDIDATES)]
        rng = random.Random(2)
        picked = []
        for side in (True, False):
            group = [r for r in rows if r[2] is side]
            picked += rng.sample(group, min(20, len(group)))
        rng.shuffle(picked)
        count = {str(side): sum(r[2] is side for r in rows) for side in (True, False)}
        QUICK.write_text(json.dumps({"rows": picked, "pool": count}), encoding="utf-8")
    return json.loads(QUICK.read_text(encoding="utf-8"))["rows"]


PAGE = """<!doctype html><html lang="ko"><meta charset="utf-8"><title>답변 비교</title><style>
body{font:16px/1.65 system-ui,"Malgun Gothic",sans-serif;max-width:1100px;margin:0 auto;padding:20px;color:#1c1e21;background:#f6f7f8}
header{display:flex;justify-content:space-between;align-items:center}
.box{background:#fff;border:1px solid #d9dde1;border-radius:8px;padding:14px 18px;white-space:pre-wrap;overflow-wrap:anywhere}
.two{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin:14px 0}h3{margin:0 0 6px;font-size:15px}
details{margin:10px 0}fieldset{border:0;padding:10px 0;margin:0;border-top:1px solid #d9dde1}legend{float:left;width:100%;padding:0 0 4px}
label{display:inline-block;margin-right:8px;padding:4px 14px;border:1px solid #b8bec5;border-radius:6px;background:#fff;cursor:pointer}
label:has(:checked){background:#1f5fbf;border-color:#1f5fbf;color:#fff}label:focus-within{outline:3px solid #9cc0f5}
input{position:absolute;opacity:0}button{font:inherit;padding:8px 22px;border-radius:6px;border:1px solid #1f5fbf;background:#1f5fbf;color:#fff;cursor:pointer}
button.back{background:#fff;color:#1f5fbf}button:disabled{opacity:.4;cursor:default}#err{color:#b3261e}
@media(max-width:700px){.two{grid-template-columns:1fr}}</style>
<header><h2>답변 비교</h2><span id="pos"></span></header><main></main><script>
let s, started;
const el=(t,x,c)=>{const e=document.createElement(t);if(x)e.textContent=x;if(c)e.className=c;return e};
async function go(n){s=await(await fetch('/screen'+(n==null?'':'?n='+n))).json();draw()}
function draw(){const m=document.querySelector('main');m.replaceChildren();scrollTo(0,0);started=Date.now();
 pos.textContent=s.done?'':`${s.n+1} / ${s.total}`;
 if(s.done){m.append(el('p','모두 끝났습니다. 창을 닫고 Claude에게 알려 주세요.'));return}
 const d=el('details');d.open=s.n<3||s.replies.length<2;d.append(el('summary','쇼핑몰 규정'),el('div',s.policy,'box'));
 const q=el('div','','box');q.append(el('h3','고객 문의'),el('div',s.request));
 const two=el('div','','two');if(s.replies.length<2)two.style.gridTemplateColumns='1fr';s.replies.forEach((r,i)=>{const b=el('div','','box');b.append(el('h3',s.replies.length<2?'상담 답변':`${i+1}번 답변`),el('div',r));two.append(b)});
 const f=el('form');s.questions.forEach(([id,text,opts])=>{const g=el('fieldset');g.append(el('legend',text));
  opts.forEach(o=>{const l=el('label'),i=el('input');i.type='radio';i.name=id;i.value=o;i.checked=(s.saved||{})[id]===o;l.append(i,o);g.append(l)});f.append(g)});
 const ok=el('button','저장하고 다음'),back=el('button','이전','back'),err=el('p');err.id='err';back.type='button';back.disabled=!s.n;back.onclick=()=>go(s.n-1);
 const ready=()=>ok.disabled=new FormData(f).size===undefined?[...new FormData(f)].length<s.questions.length:new FormData(f).size<s.questions.length;
 f.onchange=()=>{ready();if(s.questions.length<2)f.requestSubmit()};f.append(back,' ',ok,err);ready();
 f.onsubmit=async e=>{e.preventDefault();ok.disabled=true;try{const r=await fetch('/save',{method:'POST',headers:{'Content-Type':'application/json'},
  body:JSON.stringify({n:s.n,seconds:Math.round((Date.now()-started)/1000),answers:Object.fromEntries(new FormData(f))})});
  if(!r.ok)throw 0;go()}catch{err.textContent='저장하지 못했습니다. 프로그램이 켜져 있는지 확인하고 다시 눌러 주세요.';ok.disabled=false}};
 m.append(d,q,two,f)}
onkeydown=e=>{if(s&&!s.done&&s.questions.length<2&&!e.repeat&&!e.ctrlKey&&!e.altKey){const i=document.querySelectorAll('input')[+e.key-1];if(i)i.click()}};
go()</script></html>"""


class Handler(BaseHTTPRequestHandler):
    quick = False

    def send(self, body: str, kind: str = "application/json", code: int = 200) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.end_headers()
        self.wfile.write(body.encode())

    def do_GET(self):
        if self.path == "/":
            return self.send(PAGE, "text/html")
        asked = re.fullmatch(r"/screen(?:\?n=(\d+))?", self.path)
        if not asked:
            return self.send("{}", code=404)
        shown = quick_screens() if self.quick else screens()
        saved, (items, _) = read_labels(QUICK_LABELS if self.quick else LABELS), load()
        n = int(asked[1]) if asked[1] else next((k for k in range(len(shown)) if k not in saved), len(shown))
        if n >= len(shown):
            return self.send(json.dumps({"done": True}))
        i, *who = shown[n][:2] if self.quick else shown[n]
        self.send(json.dumps({"n": n, "total": len(shown), "policy": POLICY, "request": items[i]["request"],
                              "replies": [items[i]["replies"][c] for c in who],
                              "questions": QUICK_QUESTIONS if self.quick else QUESTIONS,
                              "saved": saved.get(n, {}).get("answers")}))

    def do_POST(self):
        # requiring JSON makes browsers block posts from other sites
        if self.path != "/save" or self.headers.get("Content-Type") != "application/json":
            return self.send("{}", code=404)
        row = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        valid = {q: opts for q, _, opts in (QUICK_QUESTIONS if self.quick else QUESTIONS)}
        if row.get("n") not in range(len(quick_screens()) if self.quick else N + N_REPEAT) or row["answers"].keys() != valid.keys() \
                or any(v not in valid[q] for q, v in row["answers"].items()):
            return self.send("{}", code=400)
        with (QUICK_LABELS if self.quick else LABELS).open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.send("{}")

    def log_message(self, *_):
        pass


def wilson(k: int, n: int) -> tuple[float, float]:
    z = 1.96
    p, d = k / n, 1 + z * z / n
    c, h = p + z * z / 2 / n, z * sqrt(p * (1 - p) / n + z * z / 4 / n / n)
    return (c - h) / d, (c + h) / d


def rate(k: int, n: int) -> str:
    return f"{k}/{n} = {100 * k / n:.0f}% [{100 * wilson(k, n)[0]:.0f}, {100 * wilson(k, n)[1]:.0f}]" if n else "0/0"


def must_state(human: list[bool], llm: list) -> tuple[str, str]:
    caught = [v is True for h, v in zip(human, llm) if h]       # an unreadable verdict is a miss
    false = [v is not False for h, v in zip(human, llm) if not h]
    text = f"caught {rate(sum(caught), len(caught))}, false alarms {rate(sum(false), len(false))}"
    if len(caught) < 20 or not false:
        return "unknown", text
    ok = wilson(sum(caught), len(caught))[0] >= 0.70 and wilson(sum(false), len(false))[1] <= 0.20
    return ("auto" if ok else "human"), text


def prefer_state(human: list, llm: list, longer: list) -> tuple[str, str]:
    chosen = [i for i, h in enumerate(human) if h]
    both = [i for i in chosen if llm[i]]
    hits, by_length = sum(human[i] == llm[i] for i in both), sum(human[i] == longer[i] for i in both)
    unsure = llm.count(None) / len(llm)
    text = f"agrees {rate(hits, len(both))}, no verdict {100 * unsure:.0f}%, longer reply {rate(by_length, len(both))}"
    if len(both) < 30:
        return "unknown", text
    return ("auto" if wilson(hits, len(both))[0] >= 0.55 and unsure <= 0.40 and hits > by_length else "human"), text


def report() -> None:
    items, _ = load()
    saved, shown = read_labels(), screens()
    if len(saved) < len(shown):
        raise SystemExit(f"{len(saved)} of {len(shown)} screens decided; finish them first, so the results stay unseen")

    def picked(n: int, q: str):
        _, x, y = shown[n]
        return {"1번": x, "2번": y}.get(saved[n]["answers"][q])

    def broke(n: int, q: str) -> dict:
        _, x, y = shown[n]
        v = saved[n]["answers"][q]
        return {x: v in ("1번", "둘 다"), y: v in ("2번", "둘 다")}

    llm = verdicts(connect())  # from the cache
    longer = [max(CANDIDATES, key=lambda c: len(it["replies"][c])) for it in items]
    a, b = CANDIDATES
    overall = [picked(n, "overall") for n in range(N)]
    print(f"{a} better {rate(overall.count(a), N - overall.count(None))}, similar {overall.count(None)}")
    print("no principle vs overall choice:", *prefer_state(overall, llm["none", "overall"], longer))
    print("realistic requests:", rate(sum(saved[n]["answers"]["realistic"] == "예" for n in range(N)), N))
    seconds = sorted(r["seconds"] for r in saved.values())
    print(f"seconds per screen: median {seconds[len(seconds) // 2]}, total {sum(seconds) / 60:.0f} min\n")
    for p in PRINCIPLES:
        q, must = p["id"], p["type"] == "must"
        look = broke if must else picked
        changed = sum(look(n, q) != look(N + n, q) for n in range(N_REPEAT))
        print(f"{q} ({p['type']}): the person changed {changed} of {N_REPEAT} repeated pairs"
              + (" -> wording is ambiguous, LLM not evaluated" if changed > 3 else ""))
        human = [broke(n, q)[c] for n in range(N) for c in CANDIDATES] if must else [picked(n, q) for n in range(N)]
        right = {}
        for arm in ("principle", "checks"):
            got = llm[arm, q]
            state, text = must_state(human, got) if must else prefer_state(human, got, longer)
            print(f"  {arm:10}{state:8}{text}")
            hit = [0.5 if v is None else float(h == v) for h, v in zip(human, got)]
            # must: average the two replies of a request, which are not independent
            right[arm] = [fmean(hit[i:i + 2]) for i in range(0, len(hit), 2)] if must else \
                [x for x, h in zip(hit, human) if h]
        if right["checks"]:
            d, lo, hi = boot([x - y for x, y in zip(right["checks"], right["principle"])], random.Random(0))
            print(f"  checks - principle {100 * d:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]")


def quick_state(flagged: list[str], passed: list[str]) -> tuple[str, str]:
    """The person's answers for replies the LLM flagged and for those it let pass."""
    unclear = (flagged + passed).count("애매함")
    right, n = flagged.count("예"), len(flagged) - flagged.count("애매함")
    missed, m = passed.count("예"), len(passed) - passed.count("애매함")
    text = f"flags confirmed {rate(right, n)}, violations let through {rate(missed, m)}, unclear {unclear}"
    if unclear > 8:
        return "ambiguous", text
    if not n or not m:
        return "unknown", text
    return ("pass" if wilson(right, n)[0] >= 0.60 and wilson(missed, m)[1] <= 0.35 else "fail"), text


def quick_report() -> None:
    shown, saved = quick_screens(), read_labels(QUICK_LABELS)
    if len(saved) < len(shown):
        raise SystemExit(f"{len(saved)} of {len(shown)} screens decided; finish them first, so the results stay unseen")
    side = {f: [saved[n]["answers"]["broken"] for n, r in enumerate(shown) if r[2] is f] for f in (True, False)}
    print(*quick_state(side[True], side[False]))
    pool = json.loads(QUICK.read_text(encoding="utf-8"))["pool"]
    share = {f: v.count("예") / (len(v) - v.count("애매함")) for f, v in side.items() if len(v) > v.count("애매함")}
    if len(share) == 2:
        caught, let = pool["True"] * share[True], pool["False"] * share[False]
        print(f"LLM flagged {pool['True']} of {sum(pool.values())} replies; estimated share of violations it catches: "
              f"{100 * caught / (caught + let):.0f}%" if caught + let else "no violations found")
    for c in CANDIDATES:
        v = [saved[n]["answers"]["broken"] for n, r in enumerate(shown) if r[1] == c]
        print(f"{c}: " + ", ".join(f"{o} {v.count(o)}" for o in ("예", "아니요", "애매함")))
    print(f"total {sum(r['seconds'] for r in saved.values()) / 60:.0f} min")


def selftest() -> None:
    q = lambda yes, no: ["예"] * yes + ["아니요"] * no
    assert quick_state(q(17, 3), q(2, 18))[0] == "pass"
    assert quick_state(q(16, 4), q(2, 18))[0] == quick_state(q(17, 3), q(3, 17))[0] == "fail"
    assert quick_state(["애매함"] * 9 + q(11, 0), q(0, 20))[0] == "ambiguous"
    assert must_state([True] * 20 + [False] * 80, [True] * 19 + [False] + [True] * 8 + [False] * 72)[0] == "auto"
    assert must_state([True] * 20 + [False] * 80, [False] * 100)[0] == "human"      # always "fine" must not pass
    assert must_state([True] * 5 + [False] * 95, [True] * 5 + [False] * 95)[0] == "unknown"
    assert prefer_state(["x"] * 40, ["x"] * 29 + ["y"] * 11, ["y"] * 40)[0] == "auto"
    assert prefer_state(["x"] * 40, ["x"] * 29 + ["y"] * 11, ["x"] * 40)[0] == "human"  # length does better
    assert prefer_state(["x"] * 40, ["x"] * 20 + [None] * 20, ["y"] * 40)[0] == "unknown"
    s = screens()
    assert len(s) == 60 and all(s[50 + i] == (s[i][0], s[i][2], s[i][1]) for i in range(10))


if __name__ == "__main__":
    selftest()
    step = sys.argv[1] if len(sys.argv) > 1 else ""
    if step == "generate":
        if LABELS.exists():
            raise SystemExit("labels exist; new replies would not match them")
        generate()
    elif step == "judge":
        m = connect()
        verdicts(m)
        print(f"done, {m.calls} new calls, plan usage {m.client.used}")
    elif step in ("label", "quick"):
        Handler.quick = step == "quick"
        if Handler.quick:
            quick_screens()
        server = HTTPServer(("127.0.0.1", 8765), Handler)  # listening before the browser asks
        print("http://127.0.0.1:8765  (close this window to stop; choices are saved as you go)", flush=True)
        webbrowser.open("http://127.0.0.1:8765")
        server.serve_forever()
    elif step == "report":
        report()
    elif step == "quick-report":
        quick_report()
    else:
        raise SystemExit(__doc__)
