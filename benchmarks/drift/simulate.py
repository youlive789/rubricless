"""`rubricless drift` on simulated logs: false alarms and how fast a change is seen.

Fixed before running: with no change at most 2% of streams raise an alarm, also when a job looks every day for eight
weeks; with 2,000 logs before and 500 after, a score drop of 0.15 and a label share going from 10% to 20% are each
seen in at least 80% of streams. First method (two confidence sequences that must not overlap): no false alarm, but
only 36% and 9% seen, so it failed. The method now in drift.py was then run on new random streams, with two more
no-change cases added beforehand (and once more, on new streams again, after giving the score half of ALPHA): 40 labels of which most are rare, and scores between 0 and 1. "people" and "days" are not covered by the promise (logs are not independent
there); they only show how bad it gets.

    python benchmarks/drift/simulate.py
"""
import random
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta

from rubricless import LogRecord
from rubricless.agent import AgentSpec
from rubricless.drift import watch

LABELS = ["a", "b", "c", "d", "e"]
SHARES = [0.4, 0.25, 0.15, 0.1, 0.1]
MANY = [f"l{i}" for i in range(40)]
RARE = [1 / (i + 1) ** 2 for i in range(40)]
SPEC = AgentSpec(agent="router", description="d", output=LABELS)
SPEC_MANY = AgentSpec(agent="router", description="d", output=MANY)
T0, SINCE = datetime(2026, 1, 1), datetime(2026, 3, 1)


def stream(rng, before, after, drop=0.0, share=0.1, kind="iid"):
    """`quiet`: most people leave no feedback; right answers are accepted 45% of the time, wrong ones corrected 70%."""
    logs = []
    people = [rng.uniform(-0.2, 0.2) for _ in range(30)]
    days = [rng.uniform(-0.05, 0.05) for _ in range(200)]
    for i in range(before + after):
        new = i >= before
        t = SINCE + timedelta(minutes=(i - before) * 56 * 1440 / after) if new else T0 + (SINCE - T0) * (i / before)
        lift = rng.choice(people) if kind == "people" else days[(t - T0).days] if kind == "days" else 0
        weights = SHARES if not new else [0.4 - (share - 0.1), *SHARES[1:4], share]
        ok = rng.random() < 0.8 + lift - drop * new
        if kind == "quiet":
            ok = rng.random() < 0.96 - drop * new
        said = {"accepted": True} if ok else {"override": True, "corrected_output": "x"}
        if kind == "quiet" and rng.random() > (0.45 if ok else 0.7):
            said = {}
        logs.append(LogRecord(id=str(i), input="q", output=rng.choices(*((MANY, RARE) if kind == "rare" else (LABELS, weights)))[0],
                              policy_version="v", signals={"edit_distance": rng.betavariate(0.5, 3)} if kind == "edits" else said, signal_status="final" if said or kind == "edits" else "none", timestamp=t))
    return logs


def run(args):
    kind, before, after, drop, share, daily, seed = args
    logs = stream(random.Random("fourth" + str(args)), before, after, drop, share, kind)
    looks = [SINCE + timedelta(days=d) for d in range(1, 57)] if daily else [None]
    seen = set()
    for end in looks:
        after = [r for r in logs if r.timestamp >= SINCE and (end is None or r.timestamp < end)]
        found = watch(SPEC_MANY if kind == "rare" else SPEC, [r for r in logs if r.timestamp < SINCE], after)
        seen |= {k for k, r in found.items() if r["changed"]}
    return seen


if __name__ == "__main__":
    plan = [("iid", 2000, 500, 0, 0.1, False, 500), ("iid", 500, 560, 0, 0.1, True, 500), ("rare", 2000, 500, 0, 0.1, False, 500),
            ("rare", 500, 560, 0, 0.1, True, 200), ("edits", 2000, 500, 0, 0.1, False, 500), ("edits", 500, 50, 0, 0.1, False, 500),
            *[("iid", 2000, n, d, 0.1, False, 200) for d in (0.05, 0.1, 0.15, 0.3) for n in (100, 500, 2000)],
            ("quiet", 2000, 500, 0, 0.1, False, 500), ("quiet", 500, 560, 0, 0.1, True, 500),
            *[("quiet", 2000, n, d, 0.1, False, 200) for d in (0.05, 0.1, 0.15) for n in (100, 500)],
            *[("iid", 2000, n, 0, s, False, 200) for s in (0.15, 0.2) for n in (100, 500, 2000)],
            ("people", 2000, 500, 0, 0.1, False, 200), ("days", 2000, 500, 0, 0.1, False, 200), ("days", 20000, 5000, 0, 0.1, False, 60)]
    print("logs, before, after, score drop, share of e, daily looks: any alarm / score / corrected / label e / runs")
    with ProcessPoolExecutor(6) as pool:
        for *setting, runs in plan:
            r = list(pool.map(run, [(*setting, s) for s in range(runs)], chunksize=5))
            print(*setting, ":", sum(map(bool, r)), sum("feedback score" in x for x in r), sum("corrected or dropped" in x for x in r), sum("label e" in x for x in r), runs, flush=True)
