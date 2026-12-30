"""`rubricless drift`: is production still what it was? Compares the logs since a date with those before it.

Watched: the feedback score (as in `ab`: 1 kept, 0 dropped or no feedback), how often people corrected or dropped the
output, and, for labels, how often each is given. The second is not hidden in the first: where most people say nothing,
a jump of corrections from 3% to 13% hardly moves the score.
A change is reported when the logs since the date are 1 / ALPHA times (more with several watched values) likelier under
"the mean moved" than under "it did not". Such a ratio may be checked every day without raising the chance of a
false alarm. An alarm says that something changed, not why: a new prompt, other inputs, or other habits of the people
who give feedback. Checked with benchmarks/drift/simulate.py.
"""
from __future__ import annotations

import time
from datetime import datetime, timedelta
from math import log
from statistics import fmean, pvariance
from typing import Iterable, Optional

from . import __version__
from .ab import outcome
from .agent import AgentSpec
from .candidate import INVALID
from .registry import make_run_id
from .schema import SCHEMA_VERSION, LogRecord
from .sources import LogSource, open_source
from .utils import stable_hash

ALPHA = 0.01  # chance of any false alarm for one --since date, all watched values together
FEEDBACK = ("feedback score", "corrected or dropped")
DAYS = 7      # default: the last week of the logs


TYPICAL = 0.1  # size of a change worth finding; larger and smaller ones are found too, a little later


def moved(before: list[float], after: list[float], alpha: float) -> bool:
    """Bayes factor for the difference of two means, with a flat prior on the common mean."""
    small = min(len(before), len(after))
    # the 1 / small keeps rare labels from alarming on two or three records, where a normal curve is a bad fit
    noise = (pvariance(before + after) + 1 / small) * (1 / len(before) + 1 / len(after))
    both = noise + TYPICAL ** 2
    d = fmean(after) - fmean(before)
    return d * d / 2 * (1 / noise - 1 / both) - log(both / noise) / 2 >= log(1 / alpha)


def watch(spec: AgentSpec, before: list[LogRecord], after: list[LogRecord]) -> dict[str, dict]:
    sides = before, after
    seen = [[outcome(r, bool(spec.labels)) for r in side if r.signal_status != "pending"] for side in sides]
    watched = {"feedback score": [[score for _, score in side] for side in seen],
               "corrected or dropped": [[float(what in ("edited", "dropped")) for what, _ in side] for side in seen]}
    if spec.labels:  # what was answered is known before the feedback is
        answers = [[spec.split(spec.read(r.output)) for r in side] for side in sides]
        for x in [*spec.labels, INVALID]:
            name = "unreadable outputs" if x == INVALID else f"label {x}"
            watched[name] = [[float(x in a) for a in side] for side in answers]
    out = {}
    for name, (old, new) in watched.items():
        a, b = fmean(old), fmean(new)
        # half for the two feedback values, or with many labels a real change in them would take far more logs to show
        share = 1 / (4 if spec.labels else 2) if name in FEEDBACK else 1 / 2 / (len(watched) - len(FEEDBACK))
        changed = moved(old, new, ALPHA * share)
        out[name] = {"before": round(a, 4), "after": round(b, 4), "changed": ("up" if b > a else "down") if changed else None}
    return out


def drift(spec: AgentSpec, logs: Iterable[LogRecord] | LogSource | str, since: Optional[datetime] = None) -> dict:
    source = None
    if isinstance(logs, LogSource) or not isinstance(logs, (list, tuple)):
        source = open_source(logs)
        logs = source.read()
    rows = sorted(logs, key=lambda r: (r.timestamp, r.id))
    if not rows:
        raise ValueError("no logs")
    if since is None:
        since = rows[-1].timestamp - timedelta(days=DAYS)
    elif since.tzinfo is None:
        since = since.replace(tzinfo=rows[0].timestamp.tzinfo)
    sides = [[r for r in rows if r.timestamp < since], [r for r in rows if r.timestamp >= since]]
    settled = [[r for r in side if r.signal_status != "pending"] for side in sides]
    if not all(settled):
        raise ValueError(f"needs settled logs on both sides of {since:%Y-%m-%d %H:%M}")
    m = {
        "run_id": None, "kind": "drift", "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "rubricless_version": __version__,
        "schema_version": SCHEMA_VERSION, "agent": spec.agent, "labels": list(spec.labels), "multiple": spec.multiple,
        "since": since.isoformat(), "alpha": ALPHA,
        "log_window": {"n_eligible": sum(map(len, settled)), "source": source.describe() if source else None,
                       "hash": stable_hash([r.model_dump(mode="json") for r in rows])},
        "n": {"before": len(sides[0]), "after": len(sides[1])},
        "pending": {k: round(1 - len(s) / len(side), 4) for k, s, side in zip(("before", "after"), settled, sides)},
        "new_versions": sorted({r.policy_version for r in sides[1]} - {r.policy_version for r in sides[0]}),
        "results": watch(spec, *sides),
    }
    m["run_id"] = make_run_id(m)
    return m


def format_result(m: dict) -> str:
    n = m["n"]
    lines = [f"{m['agent']}: {n['after']} logs since {m['since'][:16]} against {n['before']} before ({m['run_id']})"]
    changed = {k: r for k, r in m["results"].items() if r["changed"]}
    lines += [f"  CHANGED: {k} went {r['changed']}, {r['before']:.2f} -> {r['after']:.2f}" for k, r in changed.items()]
    if not changed:
        lines.append(f"  no change shown in {len(m['results'])} watched value{'s' * (len(m['results']) > 1)}")
    for k in FEEDBACK:  # shown even when quiet: a person may know a reason that the numbers alone do not prove
        if k not in changed:
            lines.append(f"  {k} {m['results'][k]['before']:.2f} -> {m['results'][k]['after']:.2f}: too close, or too few logs, to call it a change")
    if m["new_versions"]:
        lines.append(f"  new policy_version in this time: {', '.join(m['new_versions'][:5])}")
    if m["pending"]["after"] > m["pending"]["before"] + 0.1:
        lines.append(f"  {m['pending']['after']:.0%} of the new logs are still pending; the score counts only the settled ones, so look again later")
    return "\n".join(lines)
