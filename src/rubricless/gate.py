"""`rubricless audit`: may a candidate replace production? A person labels only where the answers differ.

Candidates run on a random draw of the logs. Records are read in that order, and each candidate stops
at its first verdict (see audit.py), so a person is asked only while someone is undecided. Corrections
in the logs are used first. The page shows neither answer. Files keep ids and labels only, no texts.
"""
from __future__ import annotations

import json
import random
import time
from http.server import HTTPServer
from pathlib import Path
from typing import Optional, Sequence

from . import __version__
from .agent import AgentSpec
from .audit import UNSURE, DisagreementAudit, cost_matrix, label_from_signals
from .candidate import Candidate, parse_label
from .label import PAGE
from .registry import RunRegistry, make_run_id
from .schema import SCHEMA_VERSION
from .score import answers_folder, collect
from .sources import LogSource, open_source
from .utils import stable_hash
from .web import local_server, serve

DECISION = {"safe": "pass", "regression": "fail", None: "undecided"}


class Audit:
    def __init__(self, spec: AgentSpec, logs: str | Path | LogSource, candidates: Sequence[Candidate], n: int = 500,
                 gold: Optional[str | Path] = None, runs_dir: str | Path = "runs"):
        if not spec.labels:
            raise ValueError("this agent writes free text, which has no single right answer; use `rubricless compare`")
        if n < 1:
            raise ValueError("n must be at least 1")
        if not candidates or len({c.name for c in candidates}) < len(candidates):
            raise ValueError("needs one or more candidates with different names")
        self.source = open_source(logs)
        self.logs = {r.id: r for r in self.source.read() if r.signal_status != "pending"}
        if not self.logs:
            raise ValueError("no settled logs")
        self.spec, self.candidates, self.runs_dir = spec, list(candidates), Path(runs_dir)
        # candidates and n are not part of the id: a label says what is right, whoever is audited
        self.id = stable_hash([sorted(spec.labels), [[i, self.logs[i].input] for i in sorted(self.logs)]])
        order = sorted(self.logs)
        random.Random("audit" + self.id).shuffle(order)
        draw = order[:n]
        folder = answers_folder(runs_dir, logs if isinstance(logs, (str, Path)) else self.source.name)
        labels, rows = list(spec.labels), {i: r.input for i, r in self.logs.items()}
        self.logged = {i: parse_label(self.logs[i].output, labels) for i in draw}
        self.outputs: dict[str, dict[str, str]] = {}
        for c in self.candidates:
            replies = collect(c, rows, draw, folder / c.file_name, labels)
            self.outputs[c.name] = {i: parse_label(x, labels) for i, x in replies.items()}
        self.draw = [i for i in draw if all(i in o for o in self.outputs.values())]
        self.no_reply = len(draw) - len(self.draw)
        self.known: dict[str, tuple[str, str]] = {}  # id -> (label, where from)
        for i in self.draw:
            free = label_from_signals(self.logs[i])
            if free and free[0] in spec.labels:
                self.known[i] = free
        if gold:
            given = json.loads(Path(gold).read_text(encoding="utf-8"))
            if bad := sorted({str(y) for y in given.values() if y not in spec.labels}):
                raise ValueError(f"{gold}: labels that the agent file does not have: {', '.join(bad[:5])}")
            self.known.update({i: (y, "gold") for i, y in given.items() if i in self.logs})
        self.asks = [i for i in self.draw if i not in self.known
                     and any(o[i] != self.logged[i] for o in self.outputs.values())]
        self.file = self.runs_dir / f"audit-{self.id}.jsonl"
        self.answers: dict[str, str] = {}
        if self.file.exists():
            for line in self.file.read_text(encoding="utf-8").split("\n"):
                row = json.loads(line) if line else {}
                if "label" in row:
                    self.answers[row["id"]] = row["label"]  # the last answer counts

    def save(self, n: int, label: str, seconds: float = 0) -> None:
        if (label != UNSURE and label not in self.spec.labels) or not 0 <= n < len(self.asks):
            raise ValueError(f"unknown label {label!r} or record {n}")
        rows = [{"id": self.asks[n], "label": label, "seconds": seconds}]
        if not self.file.exists():
            self.file.parent.mkdir(parents=True, exist_ok=True)
            rows.insert(0, {"audit": self.id, "agent": self.spec.agent, "version": __version__})
        with self.file.open("a", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        self.answers[self.asks[n]] = label

    def _audit(self, name: str) -> tuple[DisagreementAudit, Optional[str]]:
        """Replay the draw until a verdict, a missing label (returned) or the end."""
        g = self.spec.gate
        costs = {(out, right): c for right, row in g.costs.items() for out, c in row.items()}
        # several candidates share the error rate, or the more you try the sooner one passes by luck
        audit = DisagreementAudit(g.max_worse, g.alpha / len(self.candidates), cost_matrix(costs), max([1.0, *costs.values()]))
        for i in self.draw:
            new, old = self.outputs[name][i], self.logged[i]
            label, source = self.known.get(i) or (self.answers.get(i), "human")
            if new != old and label is None:
                return audit, i
            audit.observe(new, old, label=label, source=source)
            if audit.verdict:
                break
        return audit, None

    def next(self) -> Optional[int]:
        """Position in `asks` of the next record a person has to label, or None."""
        waiting = [i for c in self.candidates if (i := self._audit(c.name)[1])]
        return min(map(self.asks.index, waiting)) if waiting else None

    def manifest(self) -> dict:
        audits = {c.name: self._audit(c.name) for c in self.candidates}
        used = {i: self.answers[i] for i in self.asks if i in self.answers}
        m = {
            "run_id": None, "kind": "audit", "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "rubricless_version": __version__, "schema_version": SCHEMA_VERSION, "agent": self.spec.agent,
            "log_window": {"n_eligible": len(self.logs), "source": self.source.describe(),
                           "hash": stable_hash([self.logs[i].model_dump(mode="json") for i in sorted(self.logs)])},
            "gate": self.spec.gate.model_dump(), "labels": list(self.spec.labels),
            "candidates": {c.name: c.version for c in self.candidates}, "draw": stable_hash(self.draw), "n_sample": len(self.draw),
            "gold_labels": {"n": len(used), "hash": stable_hash([used, sorted(self.known.items())])},
            "results": {n: {"decision": DECISION[a.verdict], "waiting_for_label": missing is not None, **a.report()}
                        for n, (a, missing) in audits.items()},
        }
        m["run_id"] = make_run_id(m)
        return m

    def result(self) -> dict:
        """For the page: counts and decisions."""
        used = [self.answers[i] for i in self.asks if i in self.answers]
        return {"labeled": sum(x != UNSURE for x in used), "unsure": used.count(UNSURE), "left": int(self.next() is not None),
                "decisions": {n: r["decision"] for n, r in self.manifest()["results"].items()}}


def format_result(m: dict, no_reply: int = 0) -> str:
    limit = m["gate"]["max_worse"]
    unit = "cost" if m["gate"]["costs"] else "points"
    show = (lambda x: f"{x:+.2f}") if m["gate"]["costs"] else (lambda x: f"{100 * x:+.0f}")
    lines = [f"{m['agent']}: may a candidate replace production? At most {show(limit)} {unit} more errors allowed ({m['run_id']})"]
    for name, r in m["results"].items():
        lo, hi = r["delta_cs"]
        text = {"pass": "PASS: safe to switch", "fail": "FAIL: worse than production",
                "undecided": "not known yet: " + ("label more" if r["waiting_for_label"] else "no logs left, use a larger --n")}[r["decision"]]
        lines += [f"  {name}: {text}",
                  f"    error rate {show(lo)} to {show(hi)} {unit} vs production; answers differed in {r['disagreements']} of {r['n']} logs; "
                  "labels: " + (", ".join(f"{k} {v}" for k, v in r["labels"].items()) or "none")]
        if (unsure := r["labels"].get(UNSURE, 0)) > 0.1 * max(1, r["disagreements"]):
            lines.append(f"    {unsure} 'not sure' answers count as no difference; too many of them can hide one")
    if no_reply:
        lines.append(f"{no_reply} logs were left out because a candidate gave no reply. Run again to retry them.")
    return "\n".join(lines)


def make_server(audit: Audit, port: int = 0) -> HTTPServer:
    def item(n: Optional[int]) -> dict:
        if n is None:
            n = audit.next()
        if n is None or n >= len(audit.asks):
            return {"done": True}
        i = audit.asks[n]  # neither answer leaves this side
        return {"n": n, "total": len(audit.asks), "at_most": True, "agent": audit.spec.agent, "input": audit.logs[i].input,
                "labels": audit.spec.labels, "saved": audit.answers.get(i)}

    return local_server(PAGE, item, audit.result,
                        lambda row: audit.save(int(row["n"]), row["label"], float(row.get("seconds", 0))), port)


def run(audit: Audit) -> None:
    if audit.next() is not None:
        serve(make_server(audit), f"at most {len(audit.asks)} records to label", audit.file)


def save(audit: Audit) -> dict:
    m = audit.manifest()
    RunRegistry(audit.runs_dir).save(m)
    return m
