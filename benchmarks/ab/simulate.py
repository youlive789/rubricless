"""`rubricless ab` on simulated feedback: wrong verdicts, records needed, and the three classic mistakes.

Fixed before running: with no true difference, at most 5% "better" or "worse" verdicts although the interval is
looked at after every record; a rollout without random assignment gets no verdict in at least 95% of runs.

    python benchmarks/ab/simulate.py
"""
import random
import statistics
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta

from rubricless import LogRecord
from rubricless.ab import compare_served
from rubricless.agent import AgentSpec

T0 = datetime(2026, 1, 1)
OLD = (0.40, 0.35, 0.15)  # kept, edited, dropped; the rest gives no feedback


def record(rng, i, version, rates, actor=None, lift=0.0, propensity=None):
    u, (k, e, d) = rng.random() - lift, rates
    sig = ({"accepted": True} if u < k else {"edit_distance": round(rng.uniform(0.05, 0.9), 2)} if u < k + e
           else {"discarded": True} if u < k + e + d else {})
    return LogRecord(id=str(i), input="q", output="a", policy_version=version, signals=sig, signal_status="final" if sig else "none",
                     timestamp=T0 + timedelta(minutes=i), actor_id=actor, propensity=propensity)


def run(args):
    kind, n, extra, share, seed = args
    rng = random.Random(f"{kind}{n}{extra}{share}{seed}")
    new = (OLD[0] + extra, OLD[1], OLD[2] - extra)
    logs = []
    if kind == "people":  # assigned per person; people differ a lot in how easily they accept
        people = {f"p{j}": (rng.random() < share, rng.uniform(-0.3, 0.3)) for j in range(n // 20)}
        for i in range(n):
            who = rng.choice(list(people))
            is_new, lift = people[who]
            logs.append(record(rng, i, "new" if is_new else "old", new if is_new else OLD, who, lift))
    elif kind == "one after the other":
        logs = [record(rng, i, "new" if i > n * (1 - share) else "old", new if i > n * (1 - share) else OLD) for i in range(n)]
    else:
        for i in range(n):
            p = share if kind == "fixed" else 0.5 if i < n / 4 else 0.2  # "adaptive": the share changes and is logged
            is_new = rng.random() < p
            logs.append(record(rng, i, "new" if is_new else "old", new if is_new else OLD,
                               propensity=None if kind == "fixed" else (p if is_new else 1 - p)))
    m = compare_served(SPEC, logs, "old", "new", share)
    d = m["results"]["difference"]
    return d["decision"], m["unit"], d["ci95"]


SPEC = AgentSpec(agent="replies", description="d", output="text", gate={"max_worse": 0.05})


if __name__ == "__main__":
    runs = 200
    plan = [("fixed", 2000, 0.0, 0.5), ("fixed", 2000, 0.0, 0.1), ("adaptive", 2000, 0.0, 0.5), ("people", 6000, 0.0, 0.5),
            ("one after the other", 2000, 0.0, 0.5), ("one after the other", 2000, 0.1, 0.5),
            *[("fixed", n, x, 0.5) for x in (0.05, 0.10, 0.20) for n in (300, 1000, 3000)], ("fixed", 3000, -0.10, 0.5)]
    with ProcessPoolExecutor(5) as ex:
        for kind, n, extra, share in plan:
            res = list(ex.map(run, [(kind, n, extra, share, s) for s in range(runs)], chunksize=20))
            c = {k: sum(d == k for d, *_ in res) for k in ("better", "pass", "worse", "undecided", None)}
            cover = sum(lo <= extra <= hi for _, _, (lo, hi) in res)
            width = statistics.median(hi - lo for *_, (lo, hi) in res)
            print(f"{kind:<20} n={n:<5} true {extra:+.2f} share {share}  " + "  ".join(f"{k or 'no verdict'} {v}" for k, v in c.items())
                  + f"  covers {cover}/{runs}  width {width:.2f}  unit {res[0][1]}", flush=True)
