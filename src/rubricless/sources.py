"""Where logs come from. Logs stay where they are; a source only knows how to read them.

A service with its own format writes a small `LogSource` (or passes `adapt` to `JSONLSource`).
`describe()` goes into the manifest, so it must be enough to read the same logs again
and must not contain secrets.
"""
from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path
from typing import Callable, Iterable, Optional, Protocol, Sequence, Union, runtime_checkable

from .schema import LogRecord
from .utils import read_rows


@runtime_checkable
class LogSource(Protocol):
    name: str  # kind and version, e.g. "s3-jsonl-v1"

    def describe(self) -> dict: ...
    def read(self) -> Iterable[LogRecord]: ...
    def fetch(self, ids: Sequence[str]) -> Iterable[LogRecord]: ...


class JSONLSource:
    """One JSON object per line. `adapt` turns a service's own row into the fields of LogRecord."""
    name = "jsonl-v1"

    def __init__(self, path: str | Path, adapt: Optional[Callable[[dict], dict]] = None):
        self.path, self.adapt = Path(path), adapt

    def describe(self) -> dict:
        return {"name": self.name, "path": str(self.path),
                "sha256": hashlib.sha256(self.path.read_bytes()).hexdigest()[:16],
                "adapt": getattr(self.adapt, "__qualname__", None)}

    def read(self) -> Iterable[LogRecord]:
        seen = set()
        for i, line in enumerate(self.path.read_text(encoding="utf-8-sig").split("\n"), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                record = LogRecord.model_validate(self.adapt(row) if self.adapt else row)
            except (ValueError, KeyError, TypeError) as e:
                # pydantic repeats the input in its message; a log text must not end up in an error report
                why = "; ".join(f"{'.'.join(map(str, x['loc'])) or 'record'}: {x['msg']}" for x in e.errors(include_input=False)) \
                    if hasattr(e, "errors") else type(e).__name__
                raise ValueError(f"{self.path}, line {i}: not a log record ({why})") from None
            if record.id in seen:
                raise ValueError(f"{self.path}, line {i}: id {record.id!r} appears twice")
            seen.add(record.id)
            yield record

    def fetch(self, ids: Sequence[str]) -> Iterable[LogRecord]:
        wanted = set(ids)
        return (r for r in self.read() if r.id in wanted)


def open_source(spec: Union[str, Path, LogSource]) -> LogSource:
    """A JSONL file, or `package.module:name` for a source object (or a function that returns one).

    `#name` at the end of either picks one kind of decision out of the traces, e.g. `logs.jsonl#choose_tool`.
    """
    if not isinstance(spec, (str, Path)):
        return spec
    of, _, decision = str(spec).rpartition("#")
    if of and decision and not Path(spec).exists():
        return DecisionSource(of, decision)
    module, _, name = str(spec).rpartition(":")
    if Path(spec).exists() or not module or not module.replace(".", "").isidentifier() or len(module) == 1:
        return JSONLSource(spec)
    found = getattr(importlib.import_module(module), name)
    return found if isinstance(found, LogSource) and not isinstance(found, type) else found()


def input_rows(spec: Union[str, Path]) -> dict[str, dict]:
    """{id: row} with at least `id` and `input`: from a plain JSONL file, or from any log source."""
    if Path(spec).exists():
        return read_rows(spec, "input")
    return {r.id: r.model_dump(mode="json") for r in open_source(spec).read()}


class DecisionSource:
    """The choices an agent made inside its runs, as records of their own.

    A step in `trace` that has `decision` (its name), `input` and `output` becomes a record, so routing, tool
    choice or hand-over can be labeled and audited like any classification. Feedback comes from the step's own
    `signals`; feedback on the whole run says nothing about which step was wrong, so it is not copied.
    """

    def __init__(self, source: Union[str, Path, LogSource], decision: str):
        self.source, self.decision = open_source(source), decision
        self.name = f"decision-v1:{self.source.name}"

    def describe(self) -> dict:
        return {"name": self.name, "decision": self.decision, "of": self.source.describe()}

    def read(self) -> Iterable[LogRecord]:
        names, found = set(), False
        for r in self.source.read():
            for k, step in enumerate(r.trace or []):
                names.add(step.get("decision"))
                if step.get("decision") != self.decision:
                    continue
                if not all(isinstance(step.get(x), str) for x in ("input", "output")):
                    raise ValueError(f"record {r.id!r}, step {k}: a decision needs input and output as text")
                found = True
                signals = step.get("signals") or {}
                yield LogRecord(id=f"{r.id}#{k}", input=step["input"], output=step["output"], policy_version=r.policy_version,
                                signals=signals, timestamp=r.timestamp, actor_id=r.actor_id, propensity=step.get("propensity"),
                                signal_status="final" if signals else "pending" if r.signal_status == "pending" else "none")
        if not found:
            raise ValueError(f"no step with decision {self.decision!r} in any trace; there are: {', '.join(sorted(filter(None, names))) or 'none'}")

    def fetch(self, ids: Sequence[str]) -> Iterable[LogRecord]:
        wanted = set(ids)
        return (r for r in self.read() if r.id in wanted)
