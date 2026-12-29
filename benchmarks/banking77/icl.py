"""LLMInContextEstimator with real models: does it tell a rewarded output from an unrewarded one better than KNN?

Records where Qwen3 8B disagrees with production (1.7B) and no correction exists, i.e. where the engine has to
estimate. Pass condition, fixed before running: the chance that a right output gets a higher estimate than a
wrong one (AUC) is at least 0.05 above KNN's on the same records.

Second run, fixed before it: records the first run did not use (third argument: how many it used), the same condition,
and a two-tier estimator that asks the LLM only when fewer than 3 of KNN's 15 neighbours logged the same output. It
passes when its AUC is at most 0.02 below the LLM's with at most half of the calls.

    python benchmarks/banking77/icl.py ollama:qwen3:4b-instruct 200
    python benchmarks/banking77/icl.py claude-code:claude-haiku-5-5 100
    python benchmarks/banking77/icl.py claude-code:claude-haiku-5-5 150 100
"""
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from statistics import fmean

import audit_replay as ar
from audit_llm import setup

from rubricless import KNNEstimator, LLMInContextEstimator
from rubricless.clients import make_client
from rubricless.demo import REWARD_V1
from rubricless.utils import jaccard, tokens

spec, n = sys.argv[1], int(sys.argv[2])
pool, preds = setup()
logs = ar.make_logs(pool, preds["prod-qwen3-1.7b"], seed=1, rubber=0.0)
rewards = [REWARD_V1.score(r.signals) for r in logs]
cand = preds["qwen3-8b"]
todo = [i for i, r in enumerate(logs) if cand[i] not in (r.output, "__invalid__") and r.gold is None]
if len(sys.argv) > 3:
    used = set(random.Random(0).sample(todo, int(sys.argv[3])))
    todo = [i for i in todo if i not in used]
todo = random.Random(0).sample(todo, min(n, len(todo)))


llm, knn = LLMInContextEstimator(make_client(spec)), KNNEstimator()


def one(i):
    ctx, rw = logs[:i] + logs[i + 1:], rewards[:i] + rewards[i + 1:]
    x = tokens(logs[i].input)
    near = sorted(ctx, key=lambda r: jaccard(x, tokens(r.input)), reverse=True)[:knn.k]
    a, b = llm.predict(logs[i].input, cand[i], ctx, rw), knn.predict(logs[i].input, cand[i], ctx, rw)
    ask = sum(r.output == cand[i] for r in near) < 3
    return a, b, cand[i] == pool[i][1], a if ask else b, ask


with ThreadPoolExecutor(4) as ex:
    rows = list(ex.map(one, todo))


def auc(k, rs):
    good, bad = [r[k] for r in rs if r[2]], [r[k] for r in rs if not r[2]]
    return fmean((g > b) + (g == b) / 2 for g in good for b in bad)


rng = random.Random(1)
boots = sorted(auc(0, b) - auc(1, b) for b in (rng.choices(rows, k=len(rows)) for _ in range(300)))
print(f"{spec}: {len(rows)} records, {fmean(r[2] for r in rows):.0%} right, unreadable replies {llm.fell_back}")
print(f"  AUC  LLM {auc(0, rows):.3f}  KNN {auc(1, rows):.3f}  difference {auc(0, rows) - auc(1, rows):+.3f} [{boots[7]:+.3f}, {boots[292]:+.3f}]")
print(f"  two-tier AUC {auc(3, rows):.3f} with {fmean(r[4] for r in rows):.0%} of the calls")
for k, name in ((0, "LLM"), (1, "KNN")):
    print(f"  {name}: mean estimate for right outputs {fmean(r[k] for r in rows if r[2]):+.2f}, wrong {fmean(r[k] for r in rows if not r[2]):+.2f}")
