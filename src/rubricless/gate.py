"""`rubricless audit`: may a candidate replace production? A person labels only where the answers differ.

The logs are read in random order. Each candidate stops at its first verdict (see audit.py), so models
are run, BATCH records at a time, and a person is asked only while someone is undecided. Corrections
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
from .candidate import Candidate
from .label import PAGE, read_answers
from .registry import RunRegistry, make_run_id
from .schema import SCHEMA_VERSION
from .score import answers_file, answers_folder, collect
from .sources import LogSource, open_source
from .utils import stable_hash
from .web import local_server, serve

BATCH = 100  # small enough to save calls after a verdict, large enough that a person rarely waits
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
            raise ValueError("no settled logs. Records still `pending` are left out; set signal_status to `none` once you stop waiting for feedback")
        self.spec, self.candidates, self.runs_dir = spec, list(candidates), Path(runs_dir)
        # candidates and n are not part of the id: a label says what is right, whoever is audited
        self.id = stable_hash([sorted(spec.labels) + ["multiple"] * spec.multiple, [[i, self.logs[i].input] for i in sorted(self.logs)]])
        order = sorted(self.logs)
        random.Random("audit" + self.id).shuffle(order)
        self.draw = order[:n]
        self.folder = answers_folder(runs_dir, logs if isinstance(logs, (str, Path)) else self.source.name)
        self.rows = {i: r.input for i, r in self.logs.items()}
        self.logged = {i: spec.read(self.logs[i].output) for i in self.draw}
        self.outputs: dict[str, dict[str, str]] = {c.name: {} for c in self.candidates}
        self.asked = {c.name: 0 for c in self.candidates}  # how much of the draw each model has seen
        self.known: dict[str, tuple[str, str]] = {}  # id -> (label, where from)
        for i in self.draw:
            free = label_from_signals(self.logs[i])
            if free and spec.is_answer(y := spec.read(free[0]) if spec.multiple else free[0]):
                self.known[i] = y, free[1]
        if gold:
            given = json.loads(Path(gold).read_text(encoding="utf-8"))
            if bad := sorted({str(y) for y in given.values() if not spec.is_answer(y)}):
                raise ValueError(f"{gold}: labels that the agent file does not have: {', '.join(bad[:5])}")
            self.known.update({i: (y, "gold") for i, y in given.items() if i in self.logs})
        self.asks: list[str] = []  # records shown to the person, in that order
        self.file = self.runs_dir / f"audit-{self.id}.jsonl"
        self.answers = read_answers(self.file)

    def save(self, n: int, label: str, seconds: float = 0) -> None:
        if (label != UNSURE and not self.spec.is_answer(label)) or not 0 <= n < len(self.asks):
            raise ValueError(f"unknown label {label!r} or record {n}")
        rows = [{"id": self.asks[n], "label": label, "seconds": seconds}]
        if not self.file.exists():
            self.file.parent.mkdir(parents=True, exist_ok=True)
            rows.insert(0, {"audit": self.id, "agent": self.spec.agent, "version": __version__})
        with self.file.open("a", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        self.answers[self.asks[n]] = label

    def _output(self, k: int, c: Candidate) -> Optional[str]:
        """The candidate's answer to record k of the draw. Asks the model for the next BATCH when it has to."""
        out, i = self.outputs[c.name], self.draw[k]
        if k >= self.asked[c.name]:
            batch = self.draw[k:k + BATCH]
            replies = collect(c, self.rows, batch, answers_file(self.folder, c, self.spec), self.spec, say_kept=False)
            out.update({i: self.spec.read(x) for i, x in replies.items()})
            self.asked[c.name] = k + len(batch)
        return out.get(i)

    def _audit(self, c: Candidate) -> tuple[DisagreementAudit, Optional[str], dict[str, str]]:
        """Replay the draw until a verdict, a missing label (returned) or the end; also the human labels it used."""
        g, used = self.spec.gate, {}
        costs = {(out, right): x for right, row in g.costs.items() for out, x in row.items()}
        # several candidates share the error rate, or the more you try the sooner one passes by luck
        audit = DisagreementAudit(g.max_worse, g.alpha / len(self.candidates), cost_matrix(costs), max([1.0, *costs.values()]))
        for k, i in enumerate(self.draw):
            new, old = self._output(k, c), self.logged[i]
            if new is None:  # no reply; a later run tries again
                continue
            label, source = self.known.get(i) or (self.answers.get(i), "human")
            if new != old and label is None:
                return audit, i, used
            if new != old and source == "human":
                used[i] = label
            audit.observe(new, old, label=label, source=source)
            if audit.verdict:
                break
        return audit, None, used

    def by_label(self, c: Candidate, n: int) -> dict[str, list[int]]:
        """right label -> [records only the candidate got wrong, records only production got wrong] among the first n compared."""
        out: dict[str, list[int]] = {}
        for i in [i for i in self.draw if i in self.outputs[c.name]][:n]:
            new, old, y = self.outputs[c.name][i], self.logged[i], (self.known.get(i) or (self.answers.get(i),))[0]
            if new != old and y in (new, old):
                out.setdefault(y, [0, 0])[y == new] += 1
        return dict(sorted(out.items(), key=lambda x: x[1][1] - x[1][0]))

    @property
    def no_reply(self) -> int:
        return len({i for c in self.candidates for i in self.draw[:self.asked[c.name]] if i not in self.outputs[c.name]})

    def next(self) -> Optional[int]:
        """Position in `asks` of the next record a person has to label, or None."""
        waiting = [i for c in self.candidates if (i := self._audit(c)[1])]
        if not waiting:
            return None
        i = min(waiting, key=self.draw.index)
        if i not in self.asks:
            self.asks.append(i)
        return self.asks.index(i)

    def manifest(self) -> dict:
        audits = {c.name: self._audit(c) for c in self.candidates}
        used = {i: y for *_, labels in audits.values() for i, y in labels.items()}
        m = {
            "run_id": None, "kind": "audit", "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "rubricless_version": __version__, "schema_version": SCHEMA_VERSION, "agent": self.spec.agent,
            "log_window": {"n_eligible": len(self.logs), "source": self.source.describe(),
                           "hash": stable_hash([self.logs[i].model_dump(mode="json") for i in sorted(self.logs)])},
            "gate": self.spec.gate.model_dump(), "labels": list(self.spec.labels), "multiple": self.spec.multiple,
            "candidates": {c.name: c.version for c in self.candidates}, "draw": stable_hash(self.draw), "n_sample": len(self.draw),
            "gold_labels": {"n": len(used), "hash": stable_hash([used, sorted(self.known.items())])},
            "results": {c.name: {"decision": DECISION[a.verdict], "waiting_for_label": missing is not None, **a.report(),
                                 "by_label": self.by_label(c, a.report()["n"])}
                        for c in self.candidates for a, missing, _ in [audits[c.name]]},
        }
        m["run_id"] = make_run_id(m)
        return m

    def result(self) -> dict:
        """For the page: counts and decisions."""
        used = list({i: y for c in self.candidates for i, y in self._audit(c)[2].items()}.values())
        return {"labeled": sum(x != UNSURE for x in used), "unsure": used.count(UNSURE), "left": int(self.next() is not None),
                "decisions": {n: r["decision"] for n, r in self.manifest()["results"].items()}}


def format_result(m: dict, no_reply: int = 0) -> str:
    limit = m["gate"]["max_worse"]
    unit = "cost" if m["gate"]["costs"] else "points"
    show = (lambda x: f"{x:+.2f}") if m["gate"]["costs"] else (lambda x: f"{100 * x:+.1f}")
    lines = [f"{m['agent']}: may a candidate replace production? At most {show(limit)} {unit} more errors allowed ({m['run_id']})"]
    for name, r in m["results"].items():
        lo, hi = r["delta_cs"]
        text = {"pass": "PASS: safe to switch", "fail": "FAIL: worse than production (by how much is not settled)",
                "undecided": "not known yet: " + ("label more" if r["waiting_for_label"] else (
                    f"all {m['n_sample']} logs drawn are used, {m['log_window']['n_eligible']} are there: use a larger --n"
                    if m["n_sample"] < m["log_window"]["n_eligible"] else "every log is used, wait for more"))}[r["decision"]]
        lines += [f"  {name}: {text}",
                  f"    error rate {show(lo)} to {show(hi)} {unit} vs production; answers differed in {r['disagreements']} of {r['n']} logs; "
                  "labels: " + (", ".join(f"{k} {v}" for k, v in r["labels"].items()) or "none")]
        worse = {y: x for y, x in r["by_label"].items() if x[0] > x[1] + 1}
        if worse and r["decision"] != "fail":  # an average within the limit can hide one label that got much worse
            lines.append("    but more often wrong than production on: " + ", ".join(f"{y} ({a} against {b})" for y, (a, b) in list(worse.items())[:3])
                         + ("" if m["gate"]["costs"] else ". If one of these matters more, give it a higher cost under gate.costs"))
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
        return {"n": n, "total": None, "agent": audit.spec.agent, "input": audit.logs[i].input,
                "labels": audit.spec.labels, "multiple": audit.spec.multiple, "saved": audit.answers.get(i)}

    return local_server(PAGE, item, audit.result,
                        lambda row: audit.save(int(row["n"]), row["label"], float(row.get("seconds", 0))), port)


def run(audit: Audit) -> None:
    if audit.next() is not None:
        serve(make_server(audit), "records to label", audit.file)


def save(audit: Audit) -> dict:
    m = audit.manifest()
    RunRegistry(audit.runs_dir).save(m)
    return m
