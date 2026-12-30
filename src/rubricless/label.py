"""A person gives the right label for a random draw of real inputs, one per screen.

The result is a golden set, and also the `gold_labels` that `Evaluator.run` needs to correct
estimates from logs, which must be a random draw. The logged output is never shown: people
follow an answer they can see. Files keep record ids and labels only, never the texts.
"""
from __future__ import annotations

import json
import random
import re
from http.server import HTTPServer
from pathlib import Path
from typing import Optional

from . import __version__
from .agent import AgentSpec
from .audit import UNSURE
from .calibration import MIN_LABELS_PER_CLASS
from .sources import input_rows
from .utils import stable_hash, wilson
from .web import local_server, page, serve


def read_answers(file: Path) -> dict[str, str]:
    """{record id: label}; the last answer to a record counts."""
    if not file.exists():
        return {}
    rows = [json.loads(line) for line in file.read_text(encoding="utf-8").split("\n") if line]
    return {r["id"]: r["label"] for r in rows if "label" in r}


class Labeling:
    def __init__(self, spec: AgentSpec, inputs: str | Path, n: int = 100, out_dir: str | Path = "runs", by: str = ""):
        if not spec.labels:
            raise ValueError("this agent writes free text, which has no single right answer; use `rubricless compare`")
        if n < 1:
            raise ValueError("n must be at least 1")
        rows = {i: r for i, r in input_rows(inputs).items() if r.get("signal_status") != "pending"}
        if not rows:
            raise ValueError(f"{inputs}: no settled records. Records still `pending` are left out; "
                             "set signal_status to `none` once you stop waiting for feedback")
        self.spec, self.rows = spec, rows
        # n is not part of the id: a larger n continues the same draw
        self.id = stable_hash([sorted(spec.labels) + ["multiple"] * spec.multiple, [[i, rows[i]["input"]] for i in sorted(rows)]])
        order = sorted(rows)
        random.Random(self.id).shuffle(order)
        self.draw = order[:n]
        if by and not re.fullmatch(r"[\w.]+", by):
            raise ValueError("the name of a labeler may only have letters, digits, _ and .")
        tail = f"-by-{by}" if by else ""  # everyone gets the same draw in the same order
        self.file = Path(out_dir) / f"label-{self.id}{tail}.jsonl"
        self.gold_file = Path(out_dir) / f"gold-{self.id}{tail}.json"
        self.answers = read_answers(self.file)

    def save(self, n: int, label: str, seconds: float = 0) -> None:
        if (label != UNSURE and not self.spec.is_answer(label)) or not 0 <= n < len(self.draw):
            raise ValueError(f"unknown label {label!r} or record {n}")
        rows = [{"id": self.draw[n], "label": label, "seconds": seconds}]
        if not self.file.exists():
            self.file.parent.mkdir(parents=True, exist_ok=True)
            rows.insert(0, {"labeling": self.id, "agent": self.spec.agent, "version": __version__})
        with self.file.open("a", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        self.answers[self.draw[n]] = label

    def gold_labels(self) -> dict[str, str]:
        """{record id: right label}, for `Evaluator.run(gold_labels=...)`."""
        return {i: self.answers[i] for i in self.draw if self.answers.get(i, UNSURE) != UNSURE}

    def write_gold(self) -> None:
        if gold := self.gold_labels():
            self.gold_file.write_text(json.dumps(gold, ensure_ascii=False, indent=1), encoding="utf-8")

    def agreement(self) -> dict:
        """{other labeler: [same, both labeled, ids they see differently]}. Unsure answers are left out."""
        mine, out = self.gold_labels(), {}
        for file in sorted(self.file.parent.glob(f"label-{self.id}*.jsonl")):
            if file.name == self.file.name:
                continue
            other = {i: y for i, y in read_answers(file).items() if y != UNSURE and i in mine}
            differ = sorted(i for i, y in other.items() if y != mine[i])
            if other:
                out[file.stem.partition("-by-")[2] or "first labeler"] = [len(other) - len(differ), len(other), differ]
        return out

    def result(self) -> dict:
        gold = self.gold_labels()
        done = sum(i in self.answers for i in self.draw)
        logged = [self.spec.read(self.rows[i]["output"]) == y for i, y in gold.items() if isinstance(self.rows[i].get("output"), str)]
        return {"id": self.id, "agent": self.spec.agent, "labeled": len(gold), "unsure": done - len(gold),
                "left": len(self.draw) - done, "pool": len(self.rows),
                "logged_right": sum(logged), "logged_wrong": len(logged) - sum(logged), "gold_file": str(self.gold_file),
                "agreement": self.agreement()}


def format_result(r: dict) -> str:
    lines = [f"label {r['id']} ({r['agent']}): {r['labeled']} labeled, {r['unsure']} unsure, {r['left']} left"]
    right, wrong = r["logged_right"], r["logged_wrong"]
    if right + wrong:
        lines.append(f"  the logged output was right in {right} of {right + wrong}")
        if min(right, wrong) < MIN_LABELS_PER_CLASS:
            lines.append(f"  correcting estimates from logs needs {MIN_LABELS_PER_CLASS} right and {MIN_LABELS_PER_CLASS} wrong ones: "
                         "label more with a larger --n")
    if r["unsure"]:
        lines.append("  unsure records are left out, so results describe the clearer inputs only")
    for who, (same, both, differ) in r["agreement"].items():
        lo, hi = wilson(same, both)
        lines.append(f"  agrees with {who} on {same} of {both} = {same / both:.0%} [{lo:.0%}, {hi:.0%}]"
                     + (f"; look at: {', '.join(differ[:10])}" if differ else ""))
    if r["labeled"]:
        lines.append(f"  gold labels: {r['gold_file']}")
    return "\n".join(lines)


PAGE = page("label", """
const T=ko?{input:'입력',q:'알맞은 라벨은?',qs:'알맞은 라벨을 모두 고르세요',next:'다음',wait:'모델이 다음 기록에 답하는 중입니다. 몇 분 걸릴 수 있습니다.',find:'라벨 찾기',unsure:'모르겠음',back:'이전',stop:'그만하기',on:'계속하기',err:'저장하지 못했습니다. 프로그램이 켜져 있는지 확인하고 다시 눌러 주세요.'}
:{input:'Input',q:'Which label is right?',qs:'Choose every label that applies',next:'Next',wait:'The models are answering the next records. This can take a few minutes.',find:'Find a label',unsure:'Not sure',back:'Back',stop:'Stop',on:'Continue',err:'Not saved. Check that the program is still running and try again.'};
async function load(n){const w=setTimeout(()=>{$('state').textContent=T.wait},1500);try{s=await get('/pair'+(n==null?'':'?n='+n))}finally{clearTimeout(w)}if(s.done)return result();draw()}
const go=guard(load);
const choose=guard(async c=>{const r=await fetch('/save',{method:'POST',headers:{'Content-Type':'application/json'},
 body:JSON.stringify({n:s.n,label:c,seconds:Math.round((Date.now()-started)/1000)})});if(!r.ok)throw 0;await load()});
let shown=[],picked;
const toggle=l=>{picked.has(l)?picked.delete(l):picked.add(l);fill()},use=l=>s.multiple?toggle(l):choose(l);
const next=()=>{if(picked.size)choose(Object.keys(s.labels).filter(l=>picked.has(l)).join(', '))};let fill;
function draw(){main.replaceChildren();scrollTo(0,0);started=Date.now();$('pos').textContent=s.total?`${s.n+1} / ${s.total}`:s.n+1;$('state').textContent=s.agent;
 const card=el('section',null,'box');card.append(el('h2',T.input),el('div',s.input,'text'));
 const all=Object.entries(s.labels),many=all.length>9,list=el('div',null,'row'),find=el('input'),done=btn(T.next,next,'main');
 picked=new Set(s.multiple&&s.saved&&s.saved!=='__unsure__'?s.saved.split(', '):[]);
 fill=()=>{done.disabled=!picked.size;const q=find.value.trim().toLowerCase().split(/[\\s_]+/);shown=all.filter(([l,d])=>q.every(w=>(l+' '+d).toLowerCase().includes(w))).map(x=>x[0]);
  list.replaceChildren(...shown.map((l,i)=>{const b=btn(l+(many?'':` (${i+1})`),()=>use(l),'main'+((s.multiple?picked.has(l):s.saved===l)?' saved':''));
   if(s.multiple)b.setAttribute('aria-pressed',picked.has(l));
   if(s.labels[l]){const d=el('div',s.labels[l]);d.style.cssText='font-weight:400;font-size:14px;color:var(--fg)';b.append(d)}return b}))};
 find.placeholder=T.find;find.setAttribute('aria-label',T.find);find.style.cssText='font:inherit;padding:8px 12px;width:100%;box-sizing:border-box;margin:10px 0';
 find.oninput=fill;find.onkeydown=e=>{if(e.key==='Enter'&&!e.isComposing&&shown.length===1){e.stopPropagation();use(shown[0])}};fill();
 const nav=el('div',null,'row'),back=btn(T.back,()=>go(s.n-1));back.disabled=!s.n;
 if(s.multiple)nav.append(done);nav.append(btn(T.unsure,()=>choose('__unsure__'),s.saved==='__unsure__'?'saved':''),back,btn(T.stop,guard(result)));
 const q=el('h2',s.multiple?T.qs:T.q);q.style.marginTop='16px';main.append(card,q);if(many)main.append(find);main.append(list,nav);if(many)find.focus()}
async function result(){const r=await get('/result');s=null;main.replaceChildren();$('pos').textContent=$('state').textContent='';
 const box=el('section',null,'box'),line=x=>box.append(el('div',x));
 box.append(el('h2',ko?`${r.labeled}건에 정답을 달았습니다`:`${r.labeled} records labeled`));
 line(r.decisions?(ko?`모르겠음 ${r.unsure}건`:`${r.unsure} unsure`):(ko?`모르겠음 ${r.unsure}건, 남은 것 ${r.left}건`:`${r.unsure} unsure, ${r.left} left`));
 for(const [name,d] of Object.entries(r.decisions||{}))line(name+': '+(ko?{pass:'바꿔도 됩니다',fail:'운영 모델보다 나쁩니다',undecided:'아직 모릅니다'}:{pass:'safe to switch',fail:'worse than production',undecided:'not known yet'})[d]);
 if(r.logged_right+r.logged_wrong)line(ko?`로그에 있던 답은 ${r.logged_right+r.logged_wrong}건 중 ${r.logged_right}건이 맞았습니다.`:`The logged output was right in ${r.logged_right} of ${r.logged_right+r.logged_wrong}.`);
 if(r.gold_file&&r.labeled)line((ko?'정답 파일: ':'Gold labels: ')+r.gold_file);
 main.append(box);if(r.left){const d=el('div',null,'row');d.append(btn(T.on,()=>go()));main.append(d)}}
onkeydown=e=>{if(!s||s.done||e.repeat||e.ctrlKey||e.altKey||e.metaKey||Object.keys(s.labels).length>9)return;const l=shown[+e.key-1];if(l)use(l);else if(e.key==='Enter'&&s.multiple&&e.target===document.body)next()};
go()""")


def make_server(labeling: Labeling, port: int = 0) -> HTTPServer:
    def item(n: Optional[int]) -> dict:
        x = labeling
        if n is None:
            n = next((k for k, i in enumerate(x.draw) if i not in x.answers), len(x.draw))
        if n >= len(x.draw):
            return {"done": True}
        i = x.draw[n]  # the logged output stays on this side
        return {"n": n, "total": len(x.draw), "agent": x.spec.agent, "input": x.rows[i]["input"],
                "labels": x.spec.labels, "multiple": x.spec.multiple, "saved": x.answers.get(i)}

    def result() -> dict:
        labeling.write_gold()
        return labeling.result()

    return local_server(PAGE, item, result,
                        lambda row: labeling.save(int(row["n"]), row["label"], float(row.get("seconds", 0))), port)


def run(labeling: Labeling) -> None:
    serve(make_server(labeling), f"{len(labeling.draw)} of {len(labeling.rows)} records", labeling.file)
