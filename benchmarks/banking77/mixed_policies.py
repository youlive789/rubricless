"""Propensity correction on logs where three models were mixed at random (banking77, saved Qwen3 answers).

Production is 1.7B, 4B or 8B with probability 0.5, 0.3 and 0.2; `propensity` is the chance of the logged
output. Fixed before running: with overlap of at least 0.9 the 95% interval covers the true delta in at least 90% of
draws and the bias is at most 0.03; candidates outside the mix must show an overlap below 0.9.

    python benchmarks/banking77/mixed_policies.py
"""
import random
import statistics
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

from audit_llm import setup
from coverage import MemoKNN
from run import expected_reward, feedback

from rubricless import Candidate, Evaluator, LogRecord
from rubricless.demo import REWARD_V1

MIX = {"prod-qwen3-1.7b": 0.5, "qwen3-4b": 0.3, "qwen3-8b": 0.2}
REPS = 60


def work(seeds):
    pool, preds = setup()
    texts = [x for x, _ in pool]
    where = {x: i for i, x in enumerate(texts)}
    ev = Evaluator(sorted({y for _, y in pool}), MemoKNN(texts))
    cands = [Candidate(n, predict_fn=lambda x, n=n: preds[n][where[x]]) for n in preds]
    out = []
    for seed in seeds:
        rng, logs, exp = random.Random(seed), [], []
        for i, (x, y) in enumerate(pool):
            o = preds[rng.choices(list(MIX), list(MIX.values()))[0]][i]
            p = sum(w for n, w in MIX.items() if preds[n][i] == o)
            sig = feedback(o == y, y, rng)
            logs.append(LogRecord(id=str(i), input=x, output=o, policy_version="mix", signals=sig, propensity=min(1.0, p),
                                  signal_status="final" if sig else "none", timestamp=datetime(2026, 1, 1)))
            exp.append(sum(w * expected_reward(REWARD_V1, preds[n][i] == y) for n, w in MIX.items()))
        res = ev.run(cands, logs, REWARD_V1, n_sample=1000, seed=seed)["results"]
        for c in cands:
            bad = "__invalid__"
            true = statistics.fmean((REWARD_V1.failure if o == bad else expected_reward(REWARD_V1, o == y)) - e
                                    for o, (_, y), e in zip(preds[c.name], pool, exp))
            r = res[c.name]
            out.append((c.name, true, r["delta"], r["delta_ci95"], r["dr"]))
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(5) as ex:
        rows = [r for part in ex.map(work, [range(w, REPS, 5) for w in range(5)]) for r in part]
    print(f"{'candidate':<17}{'true':>7}{'overlap':>9}  bias raw | corrected   covers raw | corrected   width raw | corrected")
    for name in dict.fromkeys(r[0] for r in rows):
        g = [r for r in rows if r[0] == name]
        t = g[0][1]
        cov = lambda ci: ci[0] <= t <= ci[1]
        print(f"{name:<17}{t:>+7.3f}{statistics.fmean(r[4]['overlap'] for r in g):>9.2f}  "
              f"{statistics.fmean(r[2] - t for r in g):+.3f} | {statistics.fmean(r[4]['delta'] - t for r in g):+.3f}       "
              f"{sum(cov(r[3]) for r in g) / len(g):>5.0%} | {sum(cov(r[4]['ci95']) for r in g) / len(g):>5.0%}          "
              f"{statistics.fmean(r[3][1] - r[3][0] for r in g):.2f} | {statistics.fmean(r[4]['ci95'][1] - r[4]['ci95'][0] for r in g):.2f}")
