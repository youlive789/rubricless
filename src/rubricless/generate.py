"""First eval set from the agent file alone, before any real input exists.

Labels: messages written for each label; the label is the expected answer. In the banking77 test
such a set ordered candidates that differ clearly, but its accuracy numbers were off by up to 16
points, so use it to drop clearly worse candidates, not as a score.
Free text: inputs only, half of them situations that make the principles hard to keep.
"""
from __future__ import annotations

import json
import random
from math import ceil
from typing import Any, Iterable

from .agent import AgentSpec
from .clients import LLMClient
from .utils import stable_hash

PER_CALL = 44   # messages asked for in one call
PER_LABEL = 20  # of one label in one call; more and they start to repeat

SYSTEM = "You write realistic test data. Output only what is asked."
BY_LABEL = """An agent: {agent}. {description}
Its labels:
{labels}

For each label listed under "Write", write that many messages a real user might send whose correct label is that one.
Vary length, tone and wording; some short, some with typos or extra detail. Do not repeat the label's own words where a user would not.
Each message must fit only one of the agent's labels. Write in the language of the agent's description.

Write:
{wanted}
{avoid}
Output only a JSON object: label -> list of strings."""
FREE = """An agent: {agent}. {description}

Write {n} messages a real user might send to it.
Kind: {kind}

Make every situation different, and vary tone and length from one to four sentences.
Write in the language of the agent's description.
{avoid}
Output only a JSON array of strings."""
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
        self.client, self.seen = client, set()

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


def _by_label(spec: AgentSpec, w: _Writer, n: int) -> list[dict]:
    each = ceil(n / len(spec.labels))
    got: dict[str, list[str]] = {x: [] for x in spec.labels}
    listing = "\n".join(f"- {x}" + (f": {d}" if d else "") for x, d in spec.labels.items())
    for _ in range(ceil(each / PER_LABEL) + 2):  # two spare rounds for unreadable or short replies
        batch: dict[str, int] = {}
        batches = [batch]
        for x in got:
            want = min(each - len(got[x]), PER_LABEL)
            if want <= 0:
                continue
            if batch and sum(batch.values()) + want > PER_CALL:
                batches.append(batch := {})
            batch[x] = want
        if not batches[0]:
            break
        for batch in batches:
            reply = parse(w.client.complete(SYSTEM, BY_LABEL.format(
                agent=spec.agent, description=spec.description, labels=listing,
                wanted="\n".join(f"- {x}: {k}" for x, k in batch.items()),
                avoid=_avoid(t for x in batch for t in got[x]))), dict)
            for x, k in batch.items():
                got[x] += w.fresh(reply.get(x), k)
    return [{"input": t, "expected": x} for x, texts in got.items() for t in texts]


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
            got += w.fresh(parse(w.client.complete(SYSTEM, FREE.format(
                agent=spec.agent, description=spec.description, n=want, kind=text, avoid=_avoid(got))), list), want)
        rows += [{"input": t, "kind": kind} for t in got]
    return rows


def generate(spec: AgentSpec, client: LLMClient, n: int | None = None) -> list[dict]:
    """Rows with id, input, expected (labels) or kind (free text), source and writer.

    `writer` names the model: as a candidate it may do better on its own messages than it should.
    """
    n = n or (max(100, 4 * len(spec.labels)) if spec.labels else 50)
    w = _Writer(client)
    rows = _by_label(spec, w, n) if spec.labels else _free(spec, w, n)
    if not rows:
        raise ValueError(f"no usable reply from {client.name}")
    rows = [{"id": "gen-" + stable_hash(r["input"]), **r, "source": "generated", "writer": client.name} for r in rows]
    random.Random(0).shuffle(rows)
    return rows
