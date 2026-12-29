"""Can `accepted` save labels in the audit without wrong verdicts?

A wrongly accepted output only makes the candidate look worse, so SAFE stays valid. Rule tested: a first
pass uses `accepted` as a label and may only end in SAFE; when it cannot, a second pass goes on without it.
Each pass gets half of alpha. Pass condition, fixed before running: no more than 5% wrong verdicts anywhere,
and at least 20% fewer human labels (median over pairs) even when 15% of wrong outputs are accepted unchecked.

    python benchmarks/banking77/audit_accepted.py
"""
import random
import statistics
from concurrent.futures import ProcessPoolExecutor

import audit_replay as ar
from audit_llm import setup

from rubricless.audit import DisagreementAudit, label_from_signals

EPS, STREAMS = 0.05, 100


def one(pool, logs, cand, order, two_pass):
    human, a = set(), ar.ALPHA / (2 if two_pass else 1)
    for accepted in ((True, False) if two_pass else (False,)):
        audit = DisagreementAudit(EPS, a)
        for i in order:
            c, p = cand[i], logs[i].output
            free = label_from_signals(logs[i], use_accepted=accepted) if c != p else None
            if c != p and not free:
                human.add(i)
            audit.observe(c, p, label=free[0] if free else pool[i][1])
            if audit.verdict:
                break
        if audit.verdict == "safe" or (audit.verdict and not accepted):
            return audit.verdict, len(human)
    return None, len(human)


def pair(args):
    prod, cand, rubber = args
    pool, preds = setup()
    logs = ar.make_logs(pool, preds[prod], seed=1, rubber=rubber)
    delta = statistics.fmean((c != y) - (p != y) for c, p, (_, y) in zip(preds[cand], preds[prod], pool))
    ar.EPS = EPS
    out = {}
    for two in (False, True):
        runs = [one(pool, logs, preds[cand], random.Random(s).sample(range(len(pool)), len(pool)), two) for s in range(STREAMS)]
        out[two] = (sum(ar.correct_verdict(v, delta) is False for v, _ in runs), statistics.median(h for _, h in runs),
                    sum(ar.correct_verdict(v, delta) is True for v, _ in runs))
    return prod, cand, delta, out


if __name__ == "__main__":
    names = list(setup()[1])
    with ProcessPoolExecutor(5) as ex:
        for rubber in (0.0, 0.15):
            res = list(ex.map(pair, [(a, b, rubber) for a in names for b in names if a != b]))
            saved = [1 - o[True][1] / o[False][1] for *_, o in res]
            print(f"unchecked accepts {rubber:.0%}: most wrong verdicts {max(o[True][0] for *_, o in res)}/{STREAMS}, "
                  f"labels saved: median {statistics.median(saved):+.0%}, range {min(saved):+.0%} to {max(saved):+.0%}")
            for p, c, d, o in sorted(res, key=lambda r: r[2]):
                print(f"  {p:<16}-> {c:<16}{d:+.3f}  labels {o[False][1]:>5} -> {o[True][1]:>5}   right {o[False][2]:>3} -> {o[True][2]:>3}")
