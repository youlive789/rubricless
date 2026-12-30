"""Checks A to G of docs/experiments/few-labels.md, where the pass conditions were fixed before running.

    python benchmarks/fewlabels/data.py                         # Ollama answers both sets, once
    python benchmarks/fewlabels/run.py audit massive            # A
    python benchmarks/fewlabels/run.py audit mixsnips
    python benchmarks/fewlabels/run.py ppi massive              # B
    python benchmarks/fewlabels/run.py generated massive        # C; writes the set with Haiku when it is missing
    python benchmarks/fewlabels/run.py generated mixsnips
    python benchmarks/fewlabels/run.py estimator massive        # D and E; about 110 Haiku calls
    python benchmarks/fewlabels/run.py mistakes banking77       # F; needs the predictions of banking77/run.py
    python benchmarks/fewlabels/run.py mistakes massive
    python benchmarks/fewlabels/run.py drift banking77          # G
    python benchmarks/fewlabels/run.py drift massive
"""
import itertools
import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
from statistics import fmean

import data

sys.path.insert(0, str(Path(__file__).parents[1] / "banking77"))
import run as b77  # noqa: E402  the feedback model
from coverage import MemoKNN  # noqa: E402

from rubricless import Candidate, Evaluator, KNNEstimator, LLMInContextEstimator, LogRecord  # noqa: E402
from rubricless.agent import AgentSpec  # noqa: E402
from rubricless.audit import DisagreementAudit, label_from_signals  # noqa: E402
from rubricless.candidate import INVALID  # noqa: E402
from rubricless.clients import make_client  # noqa: E402
from rubricless.demo import REWARD_V1  # noqa: E402
from rubricless.drift import watch  # noqa: E402
from rubricless.generate import generate  # noqa: E402
from rubricless.utils import jaccard, tokens  # noqa: E402

HAIKU = "claude-code:claude-haiku-5-5"
STREAMS = 200
WORKERS = 4


@lru_cache(None)
def load(name):
    """rows [(text, right answer)], {candidate: answers}, name of the production model"""
    if name == "banking77":
        from audit_llm import setup
        rows, preds = setup()
        return rows, preds, "prod-qwen3-1.7b"
    rows = data.load(name)
    return rows, data.answers(name), data.PROD


def make_logs(rows, answers, seed, start=datetime(2026, 1, 1)):
    rng = random.Random(seed)
    out = []
    for i, ((x, y), a) in enumerate(zip(rows, answers)):
        sig = b77.feedback(a == y, y, rng)
        out.append(LogRecord(id=str(i), input=x, output=a, policy_version="prod", signals=sig, signal_status="final" if sig else "none",
                             timestamp=start + timedelta(minutes=i)))
    return out


# A and F ------------------------------------------------------------------------------------------------------------
def said(kind, share, right, new, old, rng):
    """What the person says about a record where the two answers differ."""
    if rng.random() >= share:
        return right
    return {"random": old if right == new else new, "for production": old, "for candidate": new}[kind]


def audit_pair(args):
    name, prod, cand, eps, kind, share, free = args
    rows, preds, _ = load(name)
    delta = fmean((c != y) - (p != y) for c, p, (_, y) in zip(preds[cand], preds[prod], rows))
    logs = make_logs(rows, preds[prod], 1) if free else None
    false = right = 0
    labels = []
    for s in range(STREAMS):
        rng = random.Random(f"{s}{kind}{share}")
        audit = DisagreementAudit(eps, 0.05)
        for i in rng.sample(range(len(rows)), len(rows)):
            new, old, y, source = preds[cand][i], preds[prod][i], rows[i][1], "human"
            if new != old:
                got = label_from_signals(logs[i]) if free else None
                if got:
                    source = "correction"
                elif kind == "two people":  # each is wrong in `share`; when they differ a third look settles it
                    a, b = (said("random", share, y, new, old, rng) for _ in range(2))
                    y = a if a == b else y
                else:
                    y = said(kind, share, y, new, old, rng)
            audit.observe(new, old, label=y, source=source)
            if audit.verdict:
                break
        wrong = {"safe": delta >= eps, "regression": delta <= 0, None: False}[audit.verdict]
        false += wrong
        right += audit.verdict is not None and not wrong
        labels.append(audit.labels.get("human", 0))
    return {"prod": prod, "cand": cand, "eps": eps, "kind": kind, "share": share, "free": free, "delta": round(delta, 4),
            "differ": round(fmean(a != b for a, b in zip(preds[cand], preds[prod])), 3), "false": false, "right": right,
            "labels": sorted(labels)[STREAMS // 2]}


def all_pairs(name, settings):
    preds = load(name)[1]
    plan = [(name, p, c, eps, *s) for s in settings for eps in (0.02, 0.05) for p, c in itertools.permutations(preds, 2)]
    with ProcessPoolExecutor(WORKERS) as pool:
        return list(pool.map(audit_pair, plan, chunksize=4))


def audit(name):
    res = all_pairs(name, [("random", 0, False), ("random", 0, True)])
    for free in (False, True):
        for eps in (0.02, 0.05):
            part = [r for r in res if (r["free"], r["eps"]) == (free, eps)]
            print(f"corrections={free} eps={eps}: most false {max(r['false'] for r in part)}/{STREAMS}, verdict in {fmean(r['right'] for r in part) / STREAMS:.0%}")
    print("without corrections, eps 0.05: difference, share that differ, right verdicts, false, median labels")
    for r in sorted((r for r in res if not r["free"] and r["eps"] == 0.05), key=lambda r: r["delta"]):
        print(f"  {r['prod'][7:]:<16}-> {r['cand'][7:]:<16}{r['delta']:+.3f} {r['differ']:.2f} {r['right']:>4} {r['false']:>3} {r['labels']:>5}")


def mistakes(name):
    kinds = [(k, s, False) for k in ("random", "for production", "for candidate") for s in (0.05, 0.1, 0.2)] + [("two people", 0.1, False), ("two people", 0.2, False)]
    res = all_pairs(name, [("random", 0, False), *kinds])
    for k, s, _ in [("random", 0, False), *kinds]:
        for eps in (0.02, 0.05):
            part = [r for r in res if (r["kind"], r["share"], r["eps"]) == (k, s, eps)]
            worst = max(part, key=lambda r: r["false"])
            print(f"{k:<15} {s:.0%} wrong, eps {eps}: most false {worst['false']:>3}/{STREAMS} ({worst['prod'].split(':', 1)[-1]} -> {worst['cand'].split(':', 1)[-1]}, "
                  f"{worst['delta']:+.3f}), pairs over 5%: {sum(r['false'] > 0.05 * STREAMS for r in part)} of {len(part)}, right verdicts {fmean(r['right'] for r in part) / STREAMS:.0%}", flush=True)


# B ------------------------------------------------------------------------------------------------------------------
def true_delta(rows, preds, prod, cand):
    r = lambda a, y: REWARD_V1.failure if a == INVALID else b77.expected_reward(REWARD_V1, a == y)
    return fmean(r(c, y) - b77.expected_reward(REWARD_V1, p == y) for c, p, (_, y) in zip(preds[cand], preds[prod], rows))


def ppi_part(args):
    name, seeds = args
    rows, preds, prod = load(name)
    at = {x: i for i, (x, _) in enumerate(rows)}
    knn = MemoKNN([x for x, _ in rows])
    ev = Evaluator(list(data.SPECS[name].labels), knn)
    cands = []
    for c in preds:
        if c != prod:
            f = lambda x, c=c: preds[c][at[x]]
            f.__name__ = c
            cands.append(Candidate(c, predict_fn=f))
    out = []
    for seed in seeds:
        logs = make_logs(rows, preds[prod], 10_000 + seed)
        gold = {str(i): rows[i][1] for i in random.Random(20_000 + seed).sample(range(len(rows)), 100)}
        res = ev.run(cands, logs, REWARD_V1, n_sample=300, seed=seed, gold_labels=gold)["results"]
        out += [(c, r["delta"], r["ppi"]["delta"], *r["ppi"]["ci95"], r["decision"]) for c, r in res.items()]
    return out


def ppi(name, reps=100):
    rows, preds, prod = load(name)
    with ProcessPoolExecutor(WORKERS) as pool:
        res = [r for part in pool.map(ppi_part, [(name, range(w, reps, WORKERS)) for w in range(WORKERS)]) for r in part]
    print("candidate: true difference, raw bias, PPI bias, coverage, width, decisions pass/fail/undecided")
    for c in preds:
        if c != prod:
            t, rs = true_delta(rows, preds, prod, c), [r for r in res if r[0] == c]
            print(f"  {c[7:]:<18}{t:+.3f}  {fmean(r[1] for r in rs) - t:+.3f}  {fmean(r[2] for r in rs) - t:+.3f}  {fmean(r[3] <= t <= r[4] for r in rs):.0%}  "
                  f"{fmean(r[4] - r[3] for r in rs):.3f}  " + "/".join(str(sum(r[5] == d for r in rs)) for d in ("pass", "fail", "undecided")))


# C ------------------------------------------------------------------------------------------------------------------
def generated(name):
    file = data.OUT / f"gen-{name}.json"
    if not file.exists():
        file.write_text(json.dumps(generate(data.SPECS[name], make_client(HAIKU, max_tokens=8000)), ensure_ascii=False, indent=1), encoding="utf-8")
    made = [(r["input"], r["expected"]) for r in json.loads(file.read_text(encoding="utf-8"))]
    rows, preds, _ = load(name)
    acc = lambda a, rs: fmean(x == y for x, (_, y) in zip(a, rs))
    real, gen = {c: acc(a, rows) for c, a in preds.items()}, {c: acc(a, made) for c, a in data.answers(name, made, "generated").items()}
    pairs = [p for p in itertools.combinations(real, 2) if abs(real[p[0]] - real[p[1]]) >= .05]
    wrong = [p for p in pairs if (real[p[0]] - real[p[1]]) * (gen[p[0]] - gen[p[1]]) <= 0]
    print(f"{len(made)} messages, order wrong in {len(wrong)} of {len(pairs)} pairs: {wrong}")
    for c in real:
        print(f"  {c[7:]:<18} real {real[c]:.1%}  generated {gen[c]:.1%}  unreadable {preds[c].count(INVALID) / len(rows):.1%}")


# D and E --------------------------------------------------------------------------------------------------------------
def auc(rs, k):
    good, bad = [r[k] for r in rs if r["right"]], [r[k] for r in rs if not r["right"]]
    return fmean((g > b) + (g == b) / 2 for g in good for b in bad)


def estimator(name, model=HAIKU, calls=110, cand="ollama:qwen3:8b"):
    """The first records of the draw until `calls` of them need an estimate; the rest of the logs is context."""
    from rubricless.calibration import LabeledDelta, ppi_delta
    from rubricless.router import JudgmentRouter

    rows, preds, prod = load(name)
    logs = make_logs(rows, preds[prod], 1)
    rewards = [REWARD_V1.score(r.signals) for r in logs]
    need, used = [], []
    for i, r in enumerate(logs):
        if len(need) == calls:
            break
        used.append(i)
        if preds[cand][i] not in (r.output, INVALID) and r.gold is None:
            need.append(i)
    knn, client = KNNEstimator(), make_client(model)
    llm = LLMInContextEstimator(client)
    file = data.OUT / f"estimates-{name}-{model.replace(':', '-')}.json"
    kept = json.loads(file.read_text()) if file.exists() else {}

    def ask(i):
        if str(i) not in kept:
            before = llm.fell_back
            v = llm.predict(rows[i][0], preds[cand][i], logs[:i] + logs[i + 1:], rewards[:i] + rewards[i + 1:])
            if llm.fell_back == before:
                kept[str(i)] = v

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(ask, need))
    file.write_text(json.dumps(kept))
    rs = []
    for i in (i for i in need if str(i) in kept):
        ctx, rw, x = logs[:i] + logs[i + 1:], rewards[:i] + rewards[i + 1:], tokens(rows[i][0])
        near = sorted(ctx, key=lambda r: jaccard(x, tokens(r.input)), reverse=True)[:15]
        few = sum(r.output == preds[cand][i] for r in near) < 3
        k = knn.predict(rows[i][0], preds[cand][i], ctx, rw)
        rs.append({"i": i, "right": preds[cand][i] == rows[i][1], "llm": kept[str(i)], "knn": k, "two": kept[str(i)] if few else k, "asked": few})
    rng = random.Random(1)
    boots = sorted(auc(b, "llm") - auc(b, "knn") for b in (rng.choices(rs, k=len(rs)) for _ in range(500)))
    print(f"D {model}: {len(rs)} of {len(need)} estimates readable, {fmean(r['right'] for r in rs):.0%} right. AUC LLM {auc(rs, 'llm'):.3f}  KNN {auc(rs, 'knn'):.3f}  "
          f"difference [{boots[12]:+.3f}, {boots[487]:+.3f}]  two-tier {auc(rs, 'two'):.3f} with {fmean(r['asked'] for r in rs):.0%} of the calls")

    # the engine on `used`: once with each estimator, over many draws of 100 labels
    est = {"llm": {r["i"]: r["llm"] for r in rs}, "knn": {r["i"]: r["knn"] for r in rs}}
    truth = fmean(b77.expected_reward(REWARD_V1, preds[cand][i] == rows[i][1]) - b77.expected_reward(REWARD_V1, preds[prod][i] == rows[i][1]) for i in used)
    for which in ("knn", "llm"):
        class Known:
            name = which

            def predict(self, x, y, ctx, rw):
                return est[which][at] if at in est[which] and y == preds[cand][at] else knn.predict(x, y, ctx, rw)

        router, diff = JudgmentRouter(REWARD_V1, Known()), {}
        for at in used:
            j = router.judge(logs[at], preds[cand][at], logs[:at] + logs[at + 1:], rewards[:at] + rewards[at + 1:])
            diff[at] = j.reward - rewards[at]
        got = []
        for s in range(200):
            lab = set(random.Random(s).sample(used, 100))
            got.append(ppi_delta([diff[i] for i in used if i not in lab],
                                 [LabeledDelta(diff[i], rewards[i], logs[i].output == rows[i][1], preds[cand][i] == rows[i][1]) for i in sorted(lab)], 300, random.Random(s)))
        print(f"E {which}: {len(used)} records, true difference {truth:+.3f}, raw {fmean(diff.values()):+.3f}, PPI {fmean(g['delta'] for g in got):+.3f}, "
              f"width {fmean(g['ci95'][1] - g['ci95'][0] for g in got):.3f}, covers {fmean(g['ci95'][0] <= truth <= g['ci95'][1] for g in got):.0%}, lambda {fmean(g['lambda'] for g in got):.2f}")


# G ------------------------------------------------------------------------------------------------------------------
def drift_part(args):
    name, new, extra, seed = args
    rows, preds, prod = load(name)
    spec = data.SPECS[name] if name in data.SPECS else AgentSpec(agent="bank", description="d", output=sorted({y for _, y in rows}))
    rng = random.Random("second" + str(args))  # the first run used the old split of ALPHA in drift.py
    n_after = len(rows) * 3 // 10
    order = rng.sample(range(len(rows)), len(rows))
    after, before = order[:n_after], order[n_after:]
    if extra:  # replace a part of the new messages by more messages of one label
        label, share = extra
        mine, rest = [i for i in after if rows[i][1] == label], [i for i in after if rows[i][1] != label]
        k = round(n_after * share)
        after = rng.choices(mine, k=k) + rng.sample(rest, n_after - k)
    sides = [make_logs([rows[i] for i in ix], [preds[m][i] for i in ix], rng.random()) for ix, m in ((before, prod), (after, new))]
    return [k for k, r in watch(spec, *sides).items() if r["changed"]]


def drift(name):
    rows, preds, prod = load(name)
    acc = {c: fmean(a == y for a, (_, y) in zip(p, rows)) for c, p in preds.items()}
    plan = [(c, None, 500 if c == prod else 200) for c in preds]
    if name == "massive":
        plan += [(prod, (x, s), 200) for x, s in (("날씨", 0.2), ("교통", 0.2), ("목록", 0.17))]
    with ProcessPoolExecutor(WORKERS) as pool:
        for new, extra, runs in plan:
            r = list(pool.map(drift_part, [(name, new, extra, s) for s in range(runs)], chunksize=10))
            what = f"label {extra[0]} {fmean(y == extra[0] for _, y in rows):.0%} -> {extra[1]:.0%}" if extra else f"accuracy {acc[prod]:.0%} -> {acc[new]:.0%}"
            print(f"{new.split(':', 1)[-1]:<18} {what:<30} any {fmean(map(bool, r)):.1%}  score {fmean('feedback score' in x for x in r):.1%}"
                  + (f"  that label {fmean(f'label {extra[0]}' in x for x in r):.1%}" if extra else "") + f"  of {runs}", flush=True)


if __name__ == "__main__":
    {f.__name__: f for f in (audit, ppi, generated, estimator, mistakes, drift)}[sys.argv[1]](*sys.argv[2:])
