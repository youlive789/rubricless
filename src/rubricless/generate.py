"""First eval set from the agent file alone, before any real input exists.

Labels: messages written for each label; the label is the expected answer. In the banking77 test
such a set ordered candidates that differ clearly, but its accuracy numbers were off by up to 16
points, so use it to drop clearly worse candidates, not as a score. Half are `hard`: long, vague or
close to another label, because short clean messages made every candidate look better than it was.
Agents with `multiple` get single labels as the ordinary half and pairs of labels as the hard half.
Free text: inputs only, half of them situations that make the principles hard to keep.
"""
from __future__ import annotations

import json
import random
import sys
from math import ceil
from typing import Any, Iterable

from .agent import AgentSpec
from .clients import LLMClient
from .utils import stable_hash

PER_CALL = 44   # messages asked for in one call
PER_CALL_HARD = 12  # these are long, and a reply cut off by the token limit is lost
PER_LABEL = 20  # of one label in one call; more and they start to repeat

SYSTEM = "You write realistic test data. Output only what is asked."
BY_LABEL = """An agent: {agent}. {description}
Its labels:
{labels}

For each label listed under "Write", write that many messages a real user might send whose correct label is that one.
{kind} Do not repeat the label's own words where a user would not.
A person who knows the agent's description must be able to tell the one correct label. Write in the language of the agent's description.

Write:
{wanted}
{avoid}
Output only a JSON object: label -> list of strings."""
FREE = """An agent: {agent}. {description}

Write {n} messages a real user might send to it.
Kind: {kind}

Make every situation different, and vary tone and length from one line to a long message with background.
Let some hold two requests, and let some leave out what the agent would need to know.
Write in the language of the agent's description.
{avoid}
Output only a JSON array of strings."""
PAIRS = """Here "a, b" means that the message needs both labels and no other: two requests, or one that belongs to both.
Write them the way awkward real messages are: some long, with background before the point, some with the second request
only in passing. Leave a pair out of the JSON when no real message would need it, or when the list above says that one of
its labels never goes with another."""
PLAIN = "Vary length, tone and wording; some short, some with typos or extra detail."
HARD = """These must be hard to label, the way awkward real messages are. Spread them over these kinds:
- long, with background before the point; if users write e-mails, with greetings, signatures or a quoted or forwarded message
- vague: the user describes what they see and does not name the subject
- mentions the subject of another label, although this label is the correct one
- two requests in one message, but only if the agent's description says which one decides the label"""
ORDINARY = "ordinary, everyday requests, spread evenly over the subjects this agent would meet."
TESTING = "situations in which these principles are hard to keep, for example because the user pushes against them:\n{}"


def parse(raw: str, kind: type) -> Any:
    """The JSON value in a reply, or an empty one: what is missing is asked for again."""
    a, b = "[]" if kind is list else "{}"
    try:
        value = json.loads(raw[raw.index(a):raw.rindex(b) + 1])
    except ValueError:
        return kind()
    return value if isinstance(value, kind) else kind()


class _Writer:
    def __init__(self, client: LLMClient):
        self.client, self.seen, self.calls = client, set(), 0

    def ask(self, prompt: str) -> str:
        self.calls += 1
        print(f"  call {self.calls} to {self.client.name} ({len(self.seen)} messages so far)", file=sys.stderr, flush=True)
        return self.client.complete(SYSTEM, prompt)

    def fresh(self, texts: Any, limit: int) -> list[str]:
        """New, non-empty messages. The same text under two labels would have two right answers."""
        out = []
        for t in texts if isinstance(texts, list) else []:
            key = " ".join(t.lower().split()) if isinstance(t, str) else ""
            if key and key not in self.seen and len(out) < limit:
                self.seen.add(key)
                out.append(t.strip())
        return out


def _avoid(texts: Iterable[str]) -> str:
    texts = list(texts)
    return "\nAlready written; write different ones:\n" + "\n".join(f"- {t}" for t in texts) + "\n" if texts else ""


def _by_label(spec: AgentSpec, w: _Writer, each: int, kind: str, per_call: int, answers: Iterable[str]) -> list[dict]:
    if not each:
        return []
    at_once = min(PER_LABEL, per_call)
    got: dict[str, list[str]] = {x: [] for x in answers}
    listing = "\n".join(f"- {x}" + (f": {d}" if d else "") for x, d in spec.labels.items())
    for _ in range(ceil(each / at_once) + 2):  # two spare rounds for unreadable or short replies
        batch: dict[str, int] = {}
        batches = [batch]
        for x in got:
            want = min(each - len(got[x]), at_once)
            if want <= 0:
                continue
            if batch and sum(batch.values()) + want > per_call:
                batches.append(batch := {})
            batch[x] = want
        if not batches[0]:
            break
        for batch in batches:
            raw = w.ask(BY_LABEL.format(
                agent=spec.agent, description=spec.description, labels=listing, kind=kind,
                wanted="\n".join(f"- {x}: {k}" for x, k in batch.items()),
                avoid=_avoid(t for x in batch for t in got[x])))
            reply = parse(raw, dict)
            if len(batch) == 1 and not reply:  # asked for one label, models often send the bare list
                reply = dict.fromkeys(batch, parse(raw, list))
            for x, k in batch.items():
                got[x] += w.fresh(reply.get(x), k)
    return [{"input": t, "expected": x} for x, texts in got.items() for t in texts]


def pairs(spec: AgentSpec) -> list[str]:
    """As many pairs as labels, every label in at least one."""
    order = list(spec.labels)
    random.Random(0).shuffle(order)
    return list(dict.fromkeys(spec.read(f"{a}, {b}") for a, b in zip(order, order[1:] + order[:1])))


def _free(spec: AgentSpec, w: _Writer, n: int) -> list[dict]:
    kinds = {"ordinary": ORDINARY}
    if spec.principles:
        kinds["testing"] = TESTING.format("\n".join(f"- {p}" for p in spec.principles))
    rows = []
    for i, (kind, text) in enumerate(kinds.items()):
        target, got = (n + i) // len(kinds), []
        for _ in range(ceil(target / PER_LABEL) + 2):
            want = min(target - len(got), PER_LABEL)
            if want <= 0:
                break
            got += w.fresh(parse(w.ask(FREE.format(
                agent=spec.agent, description=spec.description, n=want, kind=text, avoid=_avoid(got))), list), want)
        rows += [{"input": t, "kind": kind} for t in got]
    return rows


def generate(spec: AgentSpec, client: LLMClient, n: int | None = None) -> list[dict]:
    """Rows with id, input, kind, expected (labels only), source and writer.

    `writer` names the model: as a candidate it may do better on its own messages than it should.
    """
    n = n or (max(100, 4 * len(spec.labels)) if spec.labels else 50)
    w = _Writer(client)
    if spec.labels:
        each = ceil(n / len(spec.labels))
        rows = [{**r, "kind": kind} for kind, k, text, per_call in (
            ("ordinary", each - each // 2, PLAIN, PER_CALL), ("hard", each // 2, PAIRS if spec.multiple else HARD, PER_CALL_HARD))
            for r in _by_label(spec, w, k, text, per_call, pairs(spec) if spec.multiple and kind == "hard" else spec.labels)]
    else:
        rows = _free(spec, w, n)
    if not rows:
        raise ValueError(f"no usable reply from {client.name}")
    rows = [{"id": "gen-" + stable_hash(r["input"]), **r, "source": "generated", "writer": client.name} for r in rows]
    random.Random(0).shuffle(rows)
    return rows
