"""Disagreement audit on real local-LLM answers (all pairs of the Qwen3 candidates).

Plan and pass conditions: docs/experiments/disagreement-audit-replay.md, section 8.
Uses the predictions saved by `run.py --n-sample 1500`; calls no model.

    python benchmarks/banking77/audit_llm.py
"""
from __future__ import annotations

import json
import random
import statistics
from concurrent.futures import ProcessPoolExecutor

import audit_replay as ar
from run import CANDIDATES, HERE, LOGGING_POLICY, load, make_candidate

from rubricless.audit import DisagreementAudit, label_from_signals
from rubricless.candidate import INVALID
from rubricless.utils import stable_hash

STREAMS, SEEDS = 200, 30


def setup():
    pool = random.Random(0).sample(load("train"), 1500)  # same logs as run.py --seed 0
    cache = json.loads((HERE / "out" / "pred_cache.json").read_text(encoding="utf-8"))
    preds = {}
    for spec in (LOGGING_POLICY, *CANDIDATES):
        v = make_candidate(*spec).version
        try:
            preds[spec[0]] = [cache[f"{v}:{stable_hash(x)}"] for x, _ in pool]
        except KeyError:
            raise SystemExit(f"{spec[0]}: predictions missing; run run.py --n-sample 1500")
    return pool, preds


def stream(pool, logs, cand, seed, eps, mode, once):
    rng = random.Random(seed)
    n = len(pool)
    order = rng.sample(range(n), n) if once else (rng.randrange(n) for _ in range(ar.T_MAX))
    audit = DisagreementAudit(epsilon=eps, delta=ar.ALPHA)
    for i in order:
        c, p, label, source = cand[i], logs[i].output, pool[i][1], "human"
        if c != p:
            if mode == "corrections":
                label, source = label_from_signals(logs[i]) or (label, source)
            elif mode == "noisy" and rng.random() < 0.1:
                label = p if label == c else c
        audit.observe(c, p, label=label, source=source)
        if audit.verdict:
            break
    return audit.report()


def pair(args):
    prod, cand = args
    pool, preds = setup()
    err = {m: statistics.fmean(a != y for a, (_, y) in zip(preds[m], pool)) for m in (prod, cand)}
    delta = err[cand] - err[prod]
    logs = ar.make_logs(pool, preds[prod], seed=1, rubber=0.0)
    res = {"prod": prod, "cand": cand, "delta": delta,
           "rho": statistics.fmean(a != b for a, b in zip(preds[prod], preds[cand]))}
    for eps in (0.02, 0.05):
        ar.EPS = eps  # correct_verdict reads it
        for mode, once in (("human", False), ("corrections", False), ("human", True),
                           ("corrections", True), ("noisy", True)):
            reps = [stream(pool, logs, preds[cand], 1000 + s, eps, mode, once) for s in range(STREAMS)]
            res[f"{mode}|{'once' if once else 'iid'}|{eps}"] = ar.summarize_audit(reps, delta)
    return res


def engine(prod):
    ar.EPS = 0.02
    pool, preds = setup()
    logs = ar.make_logs(pool, preds[prod], seed=1, rubber=0.0)
    cands = [c for c in preds if c != prod]
    err = {m: statistics.fmean(a != y for a, (_, y) in zip(preds[m], pool)) for m in preds}
    g = ar.P_ACCEPT + ar.P_OVERRIDE + 2 * ar.P_ESCALATE
    base = ar.baseline(pool, logs, preds, cands, SEEDS, g)
    out = {}
    for c in cands:
        for k, vs in base[c].items():
            ok = [ar.correct_verdict(v, err[c] - err[prod]) for v in vs]
            out[f"{prod}>{c}|{k}"] = {"correct": ok.count(True), "false": ok.count(False),
                                     "none": ok.count(None)}
    return out


def main():
    pool, preds = setup()
    for m, p in preds.items():
        print(f"{m:<16} error={statistics.fmean(a != y for a, (_, y) in zip(p, pool)):.3f} "
              f"unreadable={p.count(INVALID)}")
    pairs = [(a, b) for a in preds for b in preds if a != b]
    with ProcessPoolExecutor(5) as ex:
        eng = [ex.submit(engine, p) for p in ("prod-qwen3-1.7b", "qwen3-8b")]
        res = list(ex.map(pair, pairs))
        eng = {k: v for e in eng for k, v in e.result().items()}
    path = HERE / "out" / "audit_llm.json"
    path.write_text(json.dumps({"pairs": res, "engine": eng}, indent=1), encoding="utf-8")

    keys = [k for k in res[0] if "|" in k]
    print("\nmost false verdicts in any pair, of", STREAMS)
    for k in keys:
        w = max(res, key=lambda r: r[k]["false"])
        print(f"  {k:<24}{w[k]['false']:>4}  {w['prod']} -> {w['cand']} ({w['delta']:+.3f})")
    for eps in (0.02, 0.05):
        print(f"\none pass over the logs, eps={eps}: correct/false/none, labels, (labels w/ corrections), records")
        for r in sorted(res, key=lambda r: r["delta"]):
            h, c = r[f"human|once|{eps}"], r[f"corrections|once|{eps}"]
            print(f"  {r['prod']:<16}-> {r['cand']:<16}{r['delta']:+.3f} rho={r['rho']:.2f}  "
                  f"{h['correct']:>3}/{h['false']}/{h['none']:<3} {h['human_median']:>5} "
                  f"({c['human_median']:>5}) {h['records_median']:>6}")
    print("\ncurrent engine, eps=0.02:")
    for k, v in eng.items():
        print(f"  {k:<40}{v}")


if __name__ == "__main__":
    main()
