"""`rubricless ab`: two candidates served side by side; do people keep the new one's output more?

For work without a single right answer. Every record scores 1 when the output was used as it was, 1 minus the
edit distance when it was edited, and 0 when it was thrown away or got no feedback ("none" is not success).
With requests assigned at random and known probabilities, (score - m) * (1[new]/p_new - 1[old]/p_old) has the
difference of the two mean scores as its mean, whatever m was known before the record (m only lowers the
variance). Its confidence sequence stays valid however often you look.
"""
from __future__ import annotations

import time
from collections import defaultdict
from difflib import SequenceMatcher
from statistics import fmean
from typing import Optional, Sequence

from . import __version__
from .agent import AgentSpec
from .audit import ConfidenceSequence
from .registry import make_run_id
from .schema import SCHEMA_VERSION, LogRecord
from .sources import LogSource, open_source
from .utils import stable_hash

OUTCOMES = ("kept", "edited", "dropped", "no feedback")


def outcome(r: LogRecord, labels: bool = False) -> tuple[str, float]:
    """(what the person did, score from 0 to 1)."""
    s = r.signals
    if s.get("discarded") or s.get("regenerated") or s.get("escalated"):
        return "dropped", 0.0
    if s.get("override"):
        if labels:
            return "dropped", 0.0  # a wrong label is wrong, however similar the word
        return "edited", SequenceMatcher(None, r.output, str(s["corrected_output"]), autojunk=False).ratio()
    if isinstance(d := s.get("edit_distance"), (int, float)) and not isinstance(d, bool) and d > 0:
        return "edited", 1 - min(1.0, float(d))
    if s.get("accepted") or s.get("edit_distance") == 0:
        return "kept", 1.0
    return "no feedback", 0.0


def compare_served(spec: AgentSpec, logs: Sequence[LogRecord] | LogSource | str, old: str, new: str, share: float = 0.5) -> dict:
    """`old`, `new`: policy_version values. `share`: how much of the traffic `new` got; a record's own `propensity` wins."""
    if not 0 < share < 1 or old == new:
        raise ValueError("needs two different versions and a share between 0 and 1")
    source = None
    if isinstance(logs, LogSource) or not isinstance(logs, (list, tuple)):
        source = open_source(logs)
        logs = list(source.read())
    rows = sorted((r for r in logs if r.policy_version in (old, new)), key=lambda r: (r.timestamp, r.id))
    pending = {v: sum(r.signal_status == "pending" and r.policy_version == v for r in rows) for v in (old, new)}
    settled = [r for r in rows if r.signal_status != "pending"]
    for v in (old, new):
        if not any(r.policy_version == v for r in settled):
            raise ValueError(f"no settled logs with policy_version {v!r}; there are: {', '.join(sorted({r.policy_version for r in logs})[:10])}")

    seen: dict[str, dict[str, list[tuple[str, float]]]] = {old: defaultdict(list), new: defaultdict(list)}
    arms: dict[str, set[str]] = defaultdict(set)
    count: dict[str, int] = defaultdict(int)
    for r in settled:
        if r.actor_id:
            arms[r.actor_id].add(r.policy_version)
            count[r.actor_id] += 1
    repeat = [a for a, k in count.items() if k > 1]
    # When people, not requests, were assigned, one person's records are not separate observations.
    by_actor = len(repeat) >= 5 and sum(len(arms[a]) == 1 for a in repeat) > 0.9 * len(repeat) \
        and sum(count[a] for a in repeat) > 2.5 * len(repeat)
    units: list[tuple[str, float, float]] = []  # version, score, probability of that version
    groups: dict[str, list[LogRecord]] = {}
    for r in settled:
        what, score = outcome(r, bool(spec.labels))
        seen[r.policy_version][what].append((r.id, score))
        groups.setdefault(r.actor_id if by_actor and r.actor_id else f"record {r.id}", []).append(r)
    for g in groups.values():
        v = g[0].policy_version
        units.append((v, fmean(outcome(r, bool(spec.labels))[1] for r in g if r.policy_version == v),
                      g[0].propensity or (share if v == new else 1 - share)))

    floor = min(p for *_, p in units)
    floor = min(floor, share, 1 - share)
    bound = 1 / floor
    diff, split = ConfidenceSequence(spec.gate.alpha), ConfidenceSequence(0.001)
    total, split_ok = 0.0, True
    for n, (v, score, p) in enumerate(units):
        m = (0.5 + total) / (n + 1)  # known before this record
        z = (score - m) / p * (1 if v == new else -1)
        lo, hi = diff.update((z / bound + 1) / 2)
        total += score
        # does the share of `new` fit what was declared, at every point in time?
        p_new = p if v == new else 1 - p
        a, b = split.update(((v == new) - p_new + 1) / 2)
        split_ok = split_ok and a <= 0.5 <= b
    lo, hi = (2 * bound * x - bound for x in (lo, hi))
    means = {v: fmean(s for u, s, _ in units if u == v) for v in (old, new) if any(u == v for u, *_ in units)}
    g = spec.gate
    decision = None if not split_ok else "better" if lo > 0 else "worse" if hi < 0 else "pass" if lo > -g.max_worse else "undecided"
    none = {v: len(seen[v]["no feedback"]) / sum(map(len, seen[v].values())) for v in (old, new)}
    m = {
        "run_id": None, "kind": "ab", "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "rubricless_version": __version__,
        "schema_version": SCHEMA_VERSION, "agent": spec.agent, "gate": {"max_worse": g.max_worse, "alpha": g.alpha},
        "log_window": {"n_eligible": len(settled), "hash": stable_hash([r.model_dump(mode="json") for r in rows]),
                       "source": source.describe() if source else None},
        "candidates": {"old": old, "new": new}, "share": share, "unit": "actor" if by_actor else "record", "n_units": len(units),
        "results": {
            **{k: {"score": round(means.get(v, 0.0), 4), "pending": pending[v], "no_feedback": round(none[v], 4),
                   **{o: len(seen[v][o]) for o in OUTCOMES}} for k, v in (("old", old), ("new", new))},
            "difference": {"value": round(means.get(new, 0.0) - means.get(old, 0.0), 4), "ci95": [round(lo, 4), round(hi, 4)],
                           "assignment_ok": split_ok, "decision": decision, "more": None if decision != "undecided" else _more(units, means, g)}},
    }
    m["run_id"] = make_run_id(m)
    return m


def _more(units: list, means: dict, gate) -> Optional[int]:
    """Rough number of further records if the difference stays as it is; None beyond ten times the records so far."""
    from math import log, sqrt
    if len(units) < 20 or len(means) < 2:
        return None
    (old, a), (_, b) = means.items()
    var = fmean(((s - (a if v == old else b)) / p) ** 2 for v, s, p in units)
    gap = max(abs(b - a), b - a + gate.max_worse)
    for k in range(5, 101):
        n = len(units) * k // 10 + 10
        # width of the confidence sequence is close to the fixed-time interval times sqrt(log n)
        if n > len(units) and sqrt(2 * var * log(2 / gate.alpha) * log(n) / n) / 1.4 < gap:
            return n - len(units)
    return None


def format_result(m: dict) -> str:
    old, new, d = m["results"]["old"], m["results"]["new"], m["results"]["difference"]
    names = m["candidates"]
    lines = [f"{m['agent']}: {names['new']} (new) against {names['old']} (old), {m['n_units']} "
             + ("people" if m["unit"] == "actor" else "records") + f" ({m['run_id']})"]
    for name, r in ((names["old"], old), (names["new"], new)):
        n = sum(r[o] for o in OUTCOMES)
        lines.append(f"  {name}: score {r['score']:.2f}  " + ", ".join(f"{o} {r[o] / n:.0%}" for o in OUTCOMES)
                     + f"  ({n} records" + (f", {r['pending']} still pending)" if r["pending"] else ")"))
    lo, hi = d["ci95"]
    if not d["assignment_ok"]:
        lines.append("  NO VERDICT: requests were not split at random in the declared shares. Serve both at the same time, choose by chance, "
                     "and pass the real share with --share (or log `propensity`).")
        return "\n".join(lines)
    lines.append(f"  difference in score {d['value']:+.2f}, 95% interval [{lo:+.2f}, {hi:+.2f}], valid however often you look")
    lines.append("  -> " + {"better": f"{names['new']} is better", "worse": f"{names['new']} is worse",
                            "pass": f"{names['new']} is not worse by more than {m['gate']['max_worse']:g}: safe to switch",
                            "undecided": "not known yet" + (f"; roughly {d['more']} more if the difference stays like this" if d["more"] else
                                                            "; far more records are needed, or a larger gate.max_worse")}[d["decision"]])
    if m["unit"] == "actor":
        lines.append("  people were assigned, not requests, so each person counts once")
    if abs(old["no_feedback"] - new["no_feedback"]) > 0.1:
        lines.append("  the two differ in how often there was no feedback, which scores 0; check that both are logged the same way")
    if max(old["pending"], new["pending"]) > 0.1 * sum(old[o] + new[o] for o in OUTCOMES):
        lines.append("  many records are still pending; if feedback comes later for one of the two, the result is off")
    return "\n".join(lines)
