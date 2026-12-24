"""banking77 semi-synthetic benchmark: real inputs and real model errors, simulated feedback.

A logging policy (a local Qwen3 model) labels customer messages from the banking77 train
split. Feedback is simulated from the true label at known rates, so the true difference
between each candidate and the logging policy can be computed and compared with what
rubricless estimates:

- bias     : estimated delta - true delta
- coverage : does delta_ci95 contain the true delta
- ranking  : Kendall tau between estimated values and gold-set accuracy

What this cannot show: whether real human signals carry the criteria. The feedback model
here is our assumption; only real logs answer that (design.md §9, phase 1 gate).

Needs Ollama with the models below. Data: PolyAI banking77 (CC-BY-4.0), downloaded on
first run into data/ (not committed).

    python benchmarks/banking77/run.py --smoke      # minutes, checks the pipeline
    python benchmarks/banking77/run.py              # hours on a small GPU; resumable
"""
from __future__ import annotations

import argparse
import csv
import random
import statistics
import time
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

from rubricless import Candidate, Evaluator, KNNEstimator, LogRecord, RunRegistry
from rubricless.clients import OllamaClient
from rubricless.demo import REWARD_V1, REWARD_V2

HERE = Path(__file__).parent
DATA_URL = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/{}"

BASE = "Classify the banking customer message into its intent."
ALT = ("You are a support-ticket router for a bank. Read the customer's message and pick "
       "the single intent label that best describes what they need.")

# Use non-thinking models: the plain "qwen3:4b" tag is thinking-only and ignores think=False.
LOGGING_POLICY = ("prod-qwen3-1.7b", "qwen3:1.7b", BASE)
CANDIDATES = [  # name, ollama model, system prompt
    ("qwen3-0.6b", "qwen3:0.6b", BASE),
    ("qwen3-1.7b-alt", "qwen3:1.7b", ALT),  # production's model, other prompt: near A/A
    ("qwen3-4b", "qwen3:4b-instruct", BASE),
    ("qwen3-8b", "qwen3:8b", BASE),
    ("qwen3-8b-alt", "qwen3:8b", ALT),
]

# Simulated feedback, same shape as the demo: correct -> accepted 70%, else no signal;
# wrong -> override with correction 50%, escalated 25%, silent 25%.
P_ACCEPT, P_OVERRIDE, P_ESCALATE = 0.7, 0.5, 0.25


def load(split: str) -> list[tuple[str, str]]:
    path = HERE / "data" / f"{split}.csv"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(DATA_URL.format(f"{split}.csv"), path)
    with path.open(encoding="utf-8") as f:
        return [(r["text"], r["category"]) for r in csv.DictReader(f)]


def feedback(correct: bool, truth: str, rng: random.Random) -> dict:
    if correct:
        return {"accepted": True} if rng.random() < P_ACCEPT else {}
    u = rng.random()
    if u < P_OVERRIDE:
        return {"override": True, "corrected_output": truth}
    if u < P_OVERRIDE + P_ESCALATE:
        return {"escalated": True}
    return {}


def expected_reward(rw, correct: bool) -> float:
    if correct:
        return P_ACCEPT * rw.score({"accepted": True}) + (1 - P_ACCEPT) * rw.score({})
    p_silent = 1 - P_OVERRIDE - P_ESCALATE
    return (P_OVERRIDE * rw.score({"override": True, "corrected_output": "x"})
            + P_ESCALATE * rw.score({"escalated": True}) + p_silent * rw.score({}))


def make_candidate(name: str, model: str, prompt: str) -> Candidate:
    return Candidate(name, system_prompt=prompt, client=OllamaClient(model))


def warm(ev: Evaluator, cand: Candidate, texts: list[str]) -> None:
    """Fill the prediction cache with progress and periodic saves, so a crash loses little."""
    t0 = time.time()
    for i, x in enumerate(texts, 1):
        ev.predict(cand, x)
        if i % 25 == 0 or i == len(texts):
            ev._save_cache()
            rate = (time.time() - t0) / i
            print(f"  {cand.name}: {i}/{len(texts)}  ({rate:.1f}s/call, "
                  f"~{rate * (len(texts) - i) / 60:.0f} min left)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-logs", type=int, default=1500)
    ap.add_argument("--n-sample", type=int, default=300)
    ap.add_argument("--n-gold", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="tiny sizes to check the pipeline")
    a = ap.parse_args()
    if a.smoke:
        a.n_logs, a.n_sample, a.n_gold = 60, 20, 15

    out = HERE / "out"
    out.mkdir(exist_ok=True)
    train, test = load("train"), load("test")
    labels = sorted({y for _, y in train})
    rng = random.Random(a.seed)
    log_rows = rng.sample(train, a.n_logs)
    gold_set = rng.sample(test, a.n_gold)
    truth = dict(log_rows)

    ev = Evaluator(labels, KNNEstimator(k=15), cache_path=str(out / "pred_cache.json"),
                   registry=RunRegistry(out / "runs"))
    prod = make_candidate(*LOGGING_POLICY)
    cands = [make_candidate(*c) for c in CANDIDATES]

    print(f"logging policy on {a.n_logs} logs")
    warm(ev, prod, [x for x, _ in log_rows])
    fb_rng = random.Random(a.seed + 1)
    t0 = datetime(2026, 1, 1)
    logs = []
    for i, (x, y) in enumerate(log_rows):
        out_y = ev.predict(prod, x)
        sig = feedback(out_y == y, y, fb_rng)
        logs.append(LogRecord(id=f"b77-{i}", input=x, output=out_y, policy_version=prod.version,
                              signals=sig, signal_status="final" if sig else "none",
                              timestamp=t0 + timedelta(minutes=i)))

    # Same draw as Evaluator.run (first call on Random(seed)); true delta is over this sample.
    # ponytail: couples to Evaluator's sampling; expose the sample ids if that ever changes
    sample = random.Random(a.seed).sample(logs, min(a.n_sample, len(logs)))
    for c in cands:
        print(f"candidate {c.name}")
        warm(ev, c, [r.input for r in sample] + [x for x, _ in gold_set])

    for rw in (REWARD_V1, REWARD_V2):
        m = ev.run(cands, logs, rw, n_sample=a.n_sample, seed=a.seed, gold_set=gold_set)
        prod_acc = statistics.fmean(r.output == truth[r.input] for r in sample)
        print(f"\n=== {m['run_id']}  {rw.note}  logs={len(logs)} sample={len(sample)} "
              f"gold={len(gold_set)}  prod acc on sample={prod_acc:.3f}")
        print(f"{'candidate':<16}{'gold acc':>9}{'est Δ':>9}  {'Δ 95% CI':<18}{'true Δ':>8}"
              f"{'bias':>8}  covered  exact/gold/est")
        biases = []
        for c in cands:
            r = m["results"][c.name]
            true_delta = statistics.fmean(
                expected_reward(rw, ev.predict(c, s.input) == truth[s.input])
                - expected_reward(rw, s.output == truth[s.input]) for s in sample)
            lo, hi = r["delta_ci95"]
            biases.append(r["delta"] - true_delta)
            k = r["kinds"]
            print(f"{c.name:<16}{m['calibration']['gold_accuracy'][c.name]:>9.3f}"
                  f"{r['delta']:>+9.3f}  [{lo:+.3f}, {hi:+.3f}]  {true_delta:>+8.3f}"
                  f"{biases[-1]:>+8.3f}  {'yes' if lo <= true_delta <= hi else 'NO ':<7}"
                  f"  {k['exact']}/{k['gold']}/{k['estimated']}")
        cal = m["calibration"]
        print(f"mean bias {statistics.fmean(biases):+.3f}   tau={cal['rank_agreement_kendall_tau']}"
              f"  trusted={cal['trusted']}")


if __name__ == "__main__":
    main()
