"""Can two models and a little human checking make a golden set? Plan: docs/experiments/golden-set-banking77.md

    python benchmarks/banking77/golden.py           # needs run.py's prediction cache, Ollama and Claude Code
"""
from __future__ import annotations

import importlib.util
import itertools
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from math import sqrt
from statistics import fmean

from rubricless import Candidate, Evaluator, KNNEstimator
from rubricless.candidate import INVALID, parse_label
from run import CANDIDATES, HERE, LOGGING_POLICY, load, make_candidate

spec = importlib.util.spec_from_file_location("helpsteer2_run", HERE.parent / "helpsteer2" / "run.py")
helpsteer2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helpsteer2)  # for its `claude -p` client with usage limits and a resumable cache

HAIKU = "claude-haiku-5-5"
N, N_AUDIT, PER_LABEL, BATCH = 500, 30, 4, 11
WRITER = "You write realistic test data. Output only what is asked."
WRITE = """An agent classifies messages that customers type into a bank app's support chat.
Its labels: {all}

For each of the labels below, write {k} messages a real customer might type whose correct label is that one.
Vary length, tone and wording; some short, some with typos or extra detail. Do not repeat the label's own words where a customer would not.
Labels: {some}

Output only a JSON object: label -> list of {k} strings."""


def wilson(k: int, n: int) -> tuple[float, float]:
    z, p = 1.96, k / n
    d, c, h = 1 + z * z / n, p + z * z / 2 / n, z * sqrt(p * (1 - p) / n + z * z / 4 / n / n)
    return (c - h) / d, (c + h) / d


def many(f, jobs) -> list:
    pool = ThreadPoolExecutor(4)
    try:
        return list(pool.map(f, jobs))
    finally:
        pool.shutdown(cancel_futures=True)  # a stop or an error must not send the rest


def main() -> None:
    train, test = load("train"), load("test")
    labels = sorted({y for _, y in train})
    rng = random.Random(0)
    known = rng.sample(train, 1500) + rng.sample(test, 150)  # the inputs run.py already predicted
    ev = Evaluator(labels, KNNEstimator(), cache_path=str(HERE / "out" / "pred_cache.json"))
    haiku = helpsteer2.Model(HAIKU, HERE / "out" / f"cache_{HAIKU}.jsonl")
    cands = [make_candidate(*c) for c in (CANDIDATES[0], LOGGING_POLICY, *CANDIDATES[1:])]
    four = next(c for c in cands if c.name == "qwen3-4b")
    asker = Candidate("haiku", system_prompt=four.system_prompt, client=type("C", (), {"name": HAIKU, "complete": staticmethod(haiku)}))
    ask = lambda x: parse_label(asker.raw_predict(x, labels), labels)
    before = len(ev._cache)

    # -- A: label drafts, people look at disagreements and an audit sample --
    rows = random.Random(1).sample(known, N)
    first, second = many(ask, [x for x, _ in rows]), [ev.predict(four, x) for x, _ in rows]
    agree = [i for i in range(N) if first[i] == second[i] != INVALID]
    audit = set(random.Random(2).sample(agree, N_AUDIT))
    seen = N - len(agree) + N_AUDIT
    gold = [first[i] if i in set(agree) - audit else rows[i][1] for i in range(N)]
    ok = [g == y for g, (_, y) in zip(gold, rows)]
    wrong_audit = sum(first[i] != rows[i][1] for i in audit)
    acc = lambda guess: fmean(g == y for g, (_, y) in zip(guess, rows))
    print(f"A. {N} messages. Alone: Haiku {acc(first):.3f}, Qwen3 4B {acc(second):.3f}")
    print(f"   agree on {len(agree)}, a person looks at {seen} = {seen / N:.0%}")
    print(f"   golden set right: {fmean(ok):.3f} [{wilson(sum(ok), N)[0]:.3f}, {wilson(sum(ok), N)[1]:.3f}]"
          f"   audit: {wrong_audit} of {N_AUDIT} agreed labels wrong")
    print(f"   {'candidate':<17}{'true':>7}{'measured':>10}{'error':>8}   expected error: draft / {seen} by hand")
    errors, draft_rmse, hand_rmse = [], [], []
    for c in cands:
        if c.name == "qwen3-1.7b-alt":
            continue
        guess = [ev.predict(c, x) for x, _ in rows]
        true, measured = acc(guess), fmean(g == y for g, y in zip(guess, gold))
        p = fmean(ev.predict(c, x) == y for x, y in known)
        errors.append(measured - true)
        draft_rmse.append(sqrt(errors[-1] ** 2 + p * (1 - p) / N))
        hand_rmse.append(sqrt(p * (1 - p) / seen))
        print(f"   {c.name:<17}{true:>7.3f}{measured:>10.3f}{100 * errors[-1]:>+8.1f}   {100 * draft_rmse[-1]:.1f} / {100 * hand_rmse[-1]:.1f}")
    checks = {"looked at <= 40%": seen / N <= 0.40, "right >= 95%, lower >= 93%": fmean(ok) >= 0.95 and wilson(sum(ok), N)[0] >= 0.93,
              "every error within 3 points": max(map(abs, errors)) <= 0.03, "beats the same work by hand": fmean(draft_rmse) < fmean(hand_rmse)}
    print("   " + ", ".join(f"{k}: {'yes' if v else 'NO'}" for k, v in checks.items()), flush=True)

    # -- B: messages written from the label names alone --
    some = [labels[i:i + BATCH] for i in range(0, len(labels), BATCH)]
    written = {}
    for raw in many(lambda s: haiku(WRITER, WRITE.format(all=", ".join(labels), some=", ".join(s), k=PER_LABEL)), some):
        written.update(json.loads(raw[raw.index("{"):raw.rindex("}") + 1]))
    made = [(x, y) for y in labels for x in dict.fromkeys(written.get(y, []))]
    first, second = many(ask, [x for x, _ in made]), [ev.predict(four, x) for x, _ in made]
    doubt = sum(not a == b == y for a, b, (_, y) in zip(first, second, made))
    print(f"\nB. {len(made)} messages written from label names; Haiku, Qwen3 4B and the intended label differ on {doubt}")
    real = {c.name: fmean(ev.predict(c, x) == y for x, y in known) for c in cands}
    fake = {c.name: fmean(ev.predict(c, x) == y for x, y in made) for c in cands}
    ev._save_cache()
    for name in real:
        print(f"   {name:<17} real {real[name]:.3f}   written {fake[name]:.3f}")
    pairs = [(a, b) for a, b in itertools.combinations(real, 2) if abs(real[a] - real[b]) >= 0.05]
    bad = [p for p in pairs if (real[p[0]] - real[p[1]]) * (fake[p[0]] - fake[p[1]]) <= 0]
    print(f"   {len(pairs)} pairs differ by 5 points or more in reality; order wrong for {len(bad)} {bad}")
    for y in random.Random(3).sample(labels, 6):
        print(f"   e.g. {y}: {written.get(y, ['-'])[0]}")
    print(f"\n{haiku.calls} Haiku calls, {len(ev._cache) - before} local calls, plan usage {haiku.client.used}")


if __name__ == "__main__":
    sys.exit(main())
