"""Disagreement audit vs the current engine on replayed banking77 logs.

Plan and pass conditions: docs/experiments/disagreement-audit-replay.md (fixed before
running). Real inputs and real model errors (small scikit-learn classifiers stand in
for LLM candidates), simulated feedback with the same shape as run.py.

    pip install scikit-learn
    python benchmarks/banking77/audit_replay.py --smoke
    python benchmarks/banking77/audit_replay.py            # tens of minutes on 2 cores
"""
from __future__ import annotations

import argparse
import functools
import json
import random
import statistics
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

from run import P_ACCEPT, P_ESCALATE, P_OVERRIDE, load  # noqa: E402

from rubricless import utils  # noqa: E402
from rubricless.audit import DisagreementAudit, label_from_signals  # noqa: E402
from rubricless.calibration import LabeledDelta, ppi_delta  # noqa: E402
from rubricless.demo import REWARD_V1  # noqa: E402
from rubricless.estimators import knn as knn_mod  # noqa: E402
from rubricless.estimators.knn import KNNEstimator  # noqa: E402
from rubricless.router import JudgmentRouter  # noqa: E402
from rubricless.schema import LogRecord  # noqa: E402

EPS = 0.02
ALPHA = 0.05
T_MAX = 20_000
BUDGETS = (50, 100, 200, 400)
RUBBER_STAMP = 0.15

# speed only: same results, tokens of each text computed once
knn_mod.tokens = functools.lru_cache(maxsize=None)(utils.tokens)


def train_models(train_rows, seed=0):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import FeatureUnion, make_pipeline

    rng = random.Random(seed)
    rows = train_rows[:]
    rng.shuffle(rows)
    prod_rows, aa_rows = rows[:2000], rows[2000:4000]

    def word(C=10.0):
        return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                             LogisticRegression(C=C, max_iter=2000))

    def word_char():
        feats = FeatureUnion([
            ("w", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True))])
        return make_pipeline(feats, LogisticRegression(C=10.0, max_iter=2000))

    spec = {
        "prod": (word(), prod_rows),
        "worse": (word(), rows[:500]),
        "aa": (word(), aa_rows),
        "near-clone": (word(C=3.0), prod_rows),
        "slightly-better": (word(), rows[:3000]),
        "better": (word_char(), rows),
    }
    models = {}
    for name, (m, data) in spec.items():
        t0 = time.time()
        m.fit([x for x, _ in data], [y for _, y in data])
        models[name] = m
        print(f"  trained {name:<16} on {len(data):>5} rows ({time.time() - t0:.0f}s)", flush=True)
    return models


def feedback(correct: bool, truth: str, rng: random.Random, rubber: float) -> dict:
    if correct:
        return {"accepted": True} if rng.random() < P_ACCEPT else {}
    u = rng.random()
    if u < P_OVERRIDE:
        return {"override": True, "corrected_output": truth}
    if u < P_OVERRIDE + P_ESCALATE:
        return {"escalated": True}
    return {"accepted": True} if u < P_OVERRIDE + P_ESCALATE + rubber else {}


def make_logs(pool, prod_pred, seed, rubber):
    rng = random.Random(seed)
    t0 = datetime(2026, 1, 1)
    logs = []
    for i, ((x, y), p) in enumerate(zip(pool, prod_pred)):
        sig = feedback(p == y, y, rng, rubber)
        logs.append(LogRecord(id=f"b77-{i}", input=x, output=p, policy_version="prod",
                              signals=sig, signal_status="final" if sig else "none",
                              timestamp=t0 + timedelta(minutes=i)))
    return logs


def audit_stream(pool, logs, cand_pred, seed, mode):
    """mode: human | corrections | accepted. Returns the audit report."""
    rng = random.Random(seed)
    audit = DisagreementAudit(epsilon=EPS, delta=ALPHA)
    n = len(pool)
    for _ in range(T_MAX):
        i = rng.randrange(n)
        c, p = cand_pred[i], logs[i].output
        if c == p:
            audit.observe(c, p)
        else:
            free = label_from_signals(logs[i], use_accepted=(mode == "accepted")) \
                if mode != "human" else None
            label, source = free if free else (pool[i][1], "human")
            audit.observe(c, p, label=label, source=source)
        if audit.verdict:
            break
    return audit.report()


def correct_verdict(verdict, true_delta):
    if verdict == "safe":
        return true_delta < EPS
    if verdict == "regression":
        return true_delta > 0
    return None


def baseline(pool, logs, preds, cand_names, seeds, g):
    """Current engine: KNN + PPI on a fixed sample, gold budgets k. Mirrors Evaluator._ppi."""
    rewards = [REWARD_V1.score(r.signals) for r in logs]
    router = JudgmentRouter(REWARD_V1, KNNEstimator(k=15))
    truth = [y for _, y in pool]
    out = {c: {k: [] for k in BUDGETS} for c in cand_names}
    for s in range(seeds):
        t0 = time.time()
        rng = random.Random(s)
        sample = rng.sample(range(len(logs)), 300)
        gold = random.Random(10_000 + s).sample(range(len(logs)), max(BUDGETS))
        need = sorted(set(sample) | set(gold))
        for c in cand_names:
            diff = {}
            for i in need:
                ctx, ctx_rw = logs[:i] + logs[i + 1:], rewards[:i] + rewards[i + 1:]
                j = router.judge(logs[i], preds[c][i], ctx, ctx_rw)
                diff[i] = (j.reward - rewards[i], preds[c][i])
            for k in BUDGETS:
                g_ids = set(gold[:k])
                unlabeled = [diff[i][0] for i in sample if i not in g_ids]
                labeled = [LabeledDelta(diff[i][0], rewards[i], logs[i].output == truth[i],
                                        diff[i][1] == truth[i]) for i in gold[:k]]
                try:
                    r = ppi_delta(unlabeled, labeled, 300, random.Random(s))
                except ValueError:
                    out[c][k].append(None)
                    continue
                lo, hi = r["ci95"]
                out[c][k].append("regression" if hi < 0 else "safe" if lo > -EPS * g else None)
        print(f"  baseline seed {s + 1}/{seeds} ({time.time() - t0:.0f}s)", flush=True)
    return out


def summarize_audit(reports, true_delta):
    verdicts = [r["verdict"] for r in reports]
    ok = [correct_verdict(v, true_delta) for v in verdicts]
    human = sorted(r["labels"].get("human", 0) for r in reports)
    decided_ok = [r["labels"].get("human", 0) for r, o in zip(reports, ok) if o]
    return {
        "false": sum(o is False for o in ok), "correct": sum(o is True for o in ok),
        "none": sum(o is None for o in ok), "streams": len(reports),
        "human_median": statistics.median(human),
        "human_median_when_correct": statistics.median(decided_ok) if decided_ok else None,
        "records_median": statistics.median(r["n"] for r in reports),
        "tier0": sum(r["verdict_tier"] == 0 for r in reports),
        "free_median": statistics.median(sum(v for k, v in r["labels"].items() if k != "human")
                                         for r in reports),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--streams", type=int, default=200)
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.streams, a.seeds = 10, 2

    train = load("train")
    rng = random.Random(0)
    rows = train[:]
    rng.shuffle(rows)
    pool, rest = rows[:3000], rows[3000:]
    print(f"pool={len(pool)} train={len(rest)}")
    models = train_models(rest)
    texts = [x for x, _ in pool]
    truth = [y for _, y in pool]
    preds = {n: list(m.predict(texts)) for n, m in models.items()}
    cands = [n for n in models if n != "prod"]
    err = {n: statistics.fmean(p != y for p, y in zip(preds[n], truth)) for n in models}
    true_delta = {c: err[c] - err["prod"] for c in cands}
    rho = {c: statistics.fmean(a != b for a, b in zip(preds[c], preds["prod"])) for c in cands}
    for n in models:
        extra = "" if n == "prod" else f"  true Δ={true_delta[n]:+.4f}  ρ={rho[n]:.3f}"
        print(f"  {n:<16} error={err[n]:.4f}{extra}")

    logs = make_logs(pool, preds["prod"], seed=1, rubber=0.0)
    logs_rs = make_logs(pool, preds["prod"], seed=1, rubber=RUBBER_STAMP)

    results = {"setup": {"err": err, "true_delta": true_delta, "rho": rho,
                         "eps": EPS, "alpha": ALPHA, "t_max": T_MAX,
                         "streams": a.streams, "seeds": a.seeds}, "audit": {}, "baseline": {}}
    variants = [("A_human", logs, "human"), ("B_corrections", logs, "corrections"),
                ("C_accepted_r0", logs, "accepted"),
                (f"C_accepted_r{int(RUBBER_STAMP * 100)}", logs_rs, "accepted")]
    for vname, lg, mode in variants:
        results["audit"][vname] = {}
        for c in cands:
            t0 = time.time()
            reps = [audit_stream(pool, lg, preds[c], 1000 + s, mode) for s in range(a.streams)]
            summ = summarize_audit(reps, true_delta[c])
            results["audit"][vname][c] = summ
            print(f"  {vname:<16} {c:<16} false={summ['false']:>3} correct={summ['correct']:>3} "
                  f"none={summ['none']:>3} human_med={summ['human_median']:>6} "
                  f"records_med={summ['records_median']:>7} ({time.time() - t0:.0f}s)", flush=True)

    g = (P_ACCEPT * 1 + (1 - P_ACCEPT) * 0) - (P_OVERRIDE * -1 + P_ESCALATE * -2)
    base = baseline(pool, logs, preds, cands, a.seeds, g)
    for c in cands:
        results["baseline"][c] = {}
        for k in BUDGETS:
            ok = [correct_verdict(v, true_delta[c]) for v in base[c][k]]
            results["baseline"][c][k] = {"false": sum(o is False for o in ok),
                                         "correct": sum(o is True for o in ok),
                                         "none": sum(o is None for o in ok), "seeds": len(ok)}
            print(f"  baseline k={k:<4} {c:<16} {results['baseline'][c][k]}", flush=True)

    out = HERE / "out"
    out.mkdir(exist_ok=True)
    path = out / ("audit_replay_smoke.json" if a.smoke else "audit_replay.json")
    path.write_text(json.dumps(results, indent=1, ensure_ascii=False))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
