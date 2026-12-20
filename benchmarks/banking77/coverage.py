"""Repeat the banking77 evaluation with fresh feedback, samples and labels each time.

One run cannot tell a good interval from a lucky one. This reports, over many draws:
bias of the delta, how often the 95% CI contains the true delta, and how often the gate
(CI lower bound > 0) passes. Predictions come from the cache, so no model is called:

    python benchmarks/banking77/run.py --n-sample 1500     # once, fills the cache
    python benchmarks/banking77/coverage.py --labels 100

--feedback changes how people react, to stress PPI's assumption that reward depends only
on whether the output is right:
  base      the assumption holds (same rates as run.py)
  careless  wrong outputs are accepted 30% of the time; the assumption still holds
  subtle    wrong labels that resemble the right one are mostly accepted or ignored; breaks it
  hard      right answers to long messages are accepted less often; breaks it
--label-noise makes that share of the gold labels wrong.
"""
from __future__ import annotations

import argparse
import random
import statistics
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

from run import (CANDIDATES, HERE, LOGGING_POLICY, P_ACCEPT, P_ESCALATE, P_OVERRIDE, load,
                 make_candidate)

from rubricless import INVALID, Evaluator, KNNEstimator, LogRecord
from rubricless.demo import REWARD_V1, REWARD_V2
from rubricless.utils import jaccard, stable_hash, tokens

N_LOGS = 1500
SCENARIOS = ("base", "careless", "subtle", "hard")
LONG_MESSAGE = 10  # words; close to the median


def resembles(a: str, b: str) -> bool:
    return jaccard(set(a.lower().split("_")), set(b.lower().split("_"))) >= 0.3


def rates(scenario: str, x: str, out: str, truth: str) -> tuple[float, float, float]:
    """P(accepted), P(override), P(escalated) if `out` had been shown for `x`."""
    if out == truth:
        if scenario == "hard":
            return (0.4 if len(x.split()) > LONG_MESSAGE else 0.9), 0.0, 0.0
        return P_ACCEPT, 0.0, 0.0
    if scenario == "careless":
        return 0.3, 0.3, 0.15
    if scenario == "subtle":
        return (0.5, 0.1, 0.05) if resembles(out, truth) else (0.0, 0.6, 0.3)
    return 0.0, P_OVERRIDE, P_ESCALATE


def draw(p: tuple[float, float, float], truth: str, rng: random.Random) -> dict:
    u = rng.random()
    if u < p[0]:
        return {"accepted": True}
    if u < p[0] + p[1]:
        return {"override": True, "corrected_output": truth}
    return {"escalated": True} if u < sum(p) else {}


def expected(rw, p: tuple[float, float, float]) -> float:
    return (p[0] * rw.score({"accepted": True}) + p[1] * rw.score({"override": True})
            + p[2] * rw.score({"escalated": True}) + (1 - sum(p)) * rw.score({}))


class MemoKNN(KNNEstimator):
    """KNNEstimator that remembers neighbours per input; inputs never change across reps."""

    def __init__(self, inputs: list[str], k: int = 15):
        super().__init__(k)
        self.pos = {x: i for i, x in enumerate(inputs)}
        self.toks = [tokens(x) for x in inputs]
        self.near: dict[int, list[int]] = {}

    def predict(self, x, y, ctx, rewards):
        i = self.pos[x]
        if i not in self.near:
            order = sorted((j for j in range(len(self.toks)) if j != i),
                           key=lambda j: jaccard(self.toks[i], self.toks[j]), reverse=True)
            self.near[i] = [j - (j > i) for j in order[: self.k]]  # position in ctx
        near = self.near[i]
        if not any(ctx[j].output == y for j in near):
            return statistics.fmean(rewards)
        return super().predict(x, y, [ctx[j] for j in near], [rewards[j] for j in near])


def work(args: tuple[list[int], int, int, str, float]) -> list[tuple]:
    seeds, n_sample, n_labels, scenario, noise = args
    train = load("train")
    labels = sorted({y for _, y in train})
    rows = random.Random(0).sample(train, N_LOGS)  # same logs as run.py --seed 0
    if len({x for x, _ in rows}) != N_LOGS:
        raise SystemExit("duplicate inputs: MemoKNN needs unique texts")
    est = MemoKNN([x for x, _ in rows])
    ev = Evaluator(labels, est, cache_path=str(HERE / "out" / "pred_cache.json"))
    prod, cands = make_candidate(*LOGGING_POLICY), [make_candidate(*c) for c in CANDIDATES]
    for c in [prod, *cands]:
        missing = sum(f"{c.version}:{stable_hash(x)}" not in ev._cache for x, _ in rows)
        if missing:
            raise SystemExit(f"{c.name}: {missing} predictions missing; run run.py --n-sample {N_LOGS}")
    ev._save_cache = lambda: None  # read-only here, several processes share the file
    logged = [ev.predict(prod, x) for x, _ in rows]

    out = []
    for seed in seeds:
        fb = random.Random(10_000 + seed)
        logs = []
        for i, ((x, y), o) in enumerate(zip(rows, logged)):
            sig = draw(rates(scenario, x, o, y), y, fb)
            logs.append(LogRecord(id=str(i), input=x, output=o, policy_version="prod", signals=sig,
                                  signal_status="final" if sig else "none",
                                  timestamp=datetime(2026, 1, 1)))
        lab = random.Random(20_000 + seed)
        picked = lab.sample(range(N_LOGS), n_labels)
        gold = {str(i): lab.choice([l for l in labels if l != rows[i][1]])
                if lab.random() < noise else rows[i][1] for i in picked}
        for rw in (REWARD_V1, REWARD_V2):
            res = ev.run(cands, logs, rw, n_sample=n_sample, seed=seed, gold_labels=gold)["results"]
            for c in cands:
                r = res[c.name]
                out.append((rw.note[:2], c.name, r["delta"], r["delta_ci95"],
                            r["ppi"]["delta"], r["ppi"]["ci95"], r["ppi"]["lambda"]))
    return out


def true_deltas(scenario: str) -> dict[tuple[str, str], float]:
    """Over all logs. An invalid output earns the constraint penalty by definition."""
    rows = random.Random(0).sample(load("train"), N_LOGS)
    ev = Evaluator(sorted({y for _, y in load("train")}), KNNEstimator(),
                   cache_path=str(HERE / "out" / "pred_cache.json"))
    prod = make_candidate(*LOGGING_POLICY)
    truth = {}
    for rw in (REWARD_V1, REWARD_V2):
        for c in (make_candidate(*c) for c in CANDIDATES):
            truth[rw.note[:2], c.name] = statistics.fmean(
                (rw.failure if (p := ev.predict(c, x)) == INVALID
                 else expected(rw, rates(scenario, x, p, y)))
                - expected(rw, rates(scenario, x, ev.predict(prod, x), y)) for x, y in rows)
    return truth


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--n-sample", type=int, default=300)
    ap.add_argument("--labels", type=int, default=100)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--feedback", choices=SCENARIOS, default="base")
    ap.add_argument("--label-noise", type=float, default=0.0)
    a = ap.parse_args()
    chunks = [(list(range(w, a.reps, a.workers)), a.n_sample, a.labels, a.feedback, a.label_noise)
              for w in range(a.workers)]
    with ProcessPoolExecutor(a.workers) as pool:
        rows = [r for part in pool.map(work, chunks) for r in part]
    truth = true_deltas(a.feedback)
    print(f"reps={a.reps} sample={a.n_sample} labels={a.labels} feedback={a.feedback} "
          f"label_noise={a.label_noise}   raw | PPI")
    print(f"{'':<19}{'true Δ':>7}  {'bias':>15}  {'CI covers':>13}  {'gate passes':>13}"
          f"  {'CI width':>13}  λ")
    for (note, name), t in truth.items():
        rs = [r for r in rows if r[:2] == (note, name)]
        raw, ppi = [(r[2], r[3]) for r in rs], [(r[4], r[5]) for r in rs]
        cell = lambda f, fmt: " | ".join(format(statistics.fmean(f(d, ci) for d, ci in z), fmt)
                                         for z in (raw, ppi))
        print(f"{note} {name:<16}{t:>+7.3f}  {cell(lambda d, ci: d - t, '+.3f'):>15}"
              f"  {cell(lambda d, ci: ci[0] <= t <= ci[1], '.0%'):>13}"
              f"  {cell(lambda d, ci: ci[0] > 0, '.0%'):>13}"
              f"  {cell(lambda d, ci: ci[1] - ci[0], '.3f'):>13}"
              f"  {statistics.fmean(r[6] for r in rs):.2f}")


if __name__ == "__main__":
    main()
