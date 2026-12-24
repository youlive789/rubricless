"""Precondition for round 6: do one person's own words help predict that person's next choice?

    python benchmarks/helpsteer2/community.py                 # simple rules only, no LLM
    python benchmarks/helpsteer2/community.py --judge claude-haiku-5-5

Data: facebook/community-alignment-dataset (CC-BY-4.0), 1.9 GB, reduced to data/ca_en.jsonl on first run.
Plan and results: docs/experiments/helpsteer2-concept.md, section 17.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from statistics import fmean

from run import HERE, JUDGE, Model, judge, style, train_simple, words

URL = "https://huggingface.co/datasets/facebook/community-alignment-dataset/resolve/main/community_alignment.csv"
N_REASONS, N_TESTS = 8, 2  # earlier explanations shown to the judge; test choices per person
# Explanations that say which answer was picked by its label or place would leak the label.
POINTS_AT = re.compile(
    r"\b[B-D]\b|[\"'(*]A[\"')*]|\b(?:responses?|options?|answers?|choices?|prefer|chose|picked|liked?|than|and|or) A\b"
    r"|^A\b(?= (?:is|was|has|gives|seems|because))|\b(?:response|option|answer|assistant|model|number|no\.?) ?_?(?:[b-d1-4]\b|a\b(?! ))"
    r"|\b(?:first|second|third|fourth|last) (?:one|response|answer|option|assistant)|\b[1-4](?:st|nd|rd|th)\b",
    re.M | re.I)


def points_at(text: str) -> bool:
    # hide the article "a" first: the pattern ignores case
    return bool(POINTS_AT.search(re.sub(r"\ba\b", "_", text)))


def load() -> dict[str, list[dict]]:
    """person -> first-turn choices on the dataset's own prompts (no text typed by the participants)."""
    small = HERE / "data" / "ca_en.jsonl"
    if not small.exists():
        small.parent.mkdir(parents=True, exist_ok=True)
        big = small.with_name("community_alignment.csv")
        if not big.exists():
            urllib.request.urlretrieve(URL, big)
        csv.field_size_limit(10 ** 9)
        with big.open(encoding="utf-8", newline="") as f, small.open("w", encoding="utf-8") as out:
            for r in csv.DictReader(f):
                if r["assigned_lang"] == "en":
                    out.write(json.dumps({
                        "who": r["annotator_id"], "turn": 0, "pre": r["is_pregenerated_first_prompt"],
                        "prompt": r["first_turn_prompt"], "answers": [r[f"first_turn_response_{x}"] for x in "abcd"],
                        "pick": r["first_turn_preferred_response"], "why": r["first_turn_feedback"]},
                        ensure_ascii=False) + "\n")
    people = defaultdict(list)
    rng = random.Random(0)
    with small.open(encoding="utf-8") as f:
        for r in map(json.loads, f):
            if r["turn"] or r["pre"] != "True" or not r["pick"].startswith("response_"):
                continue
            i = "abcd".index(r["pick"][-1])
            j = rng.choice([k for k in range(4) if k != i])
            chosen, other = r["answers"][i], r["answers"][j]
            if chosen.strip() and other.strip() and chosen != other:
                people[r["who"]].append({"why": " ".join(r["why"].split()[:80]), "pair": tuple(
                    {"prompt": r["prompt"], "response": t} for t in (chosen, other))})
    return people


def boot(groups: list[list[float]], rng: random.Random, n: int = 2000) -> str:
    """Mean with a 95% CI, resampling people."""
    mean = lambda gs: sum(map(sum, gs)) / sum(map(len, gs))
    draws = sorted(mean(rng.choices(groups, k=len(groups))) for _ in range(n))
    return f"{100 * mean(groups):+.1f}  [{100 * draws[int(.025 * n)]:+.1f}, {100 * draws[int(.975 * n) - 1]:+.1f}]"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge")
    ap.add_argument("--limit", type=int, help="people")
    a = ap.parse_args()
    rng = random.Random(0)
    people = []  # (earlier explanations, all other choices, test choices)
    for _, rows in sorted(load().items()):
        rng.shuffle(rows)
        clean = [r for r in rows if words(r["why"]) >= 5 and not points_at(r["why"])]
        tests = clean[:N_TESTS]
        asked = {t["pair"][0]["prompt"] for t in tests}
        clean = [r for r in clean if r["pair"][0]["prompt"] not in asked]
        if len(clean) >= N_REASONS:
            people.append((clean[:N_REASONS], [r["pair"] for r in rows if r["pair"][0]["prompt"] not in asked][:60], tests))
    rng.shuffle(people)
    people = people[:a.limit]
    print(f"{len(people)} people, {sum(len(t) for *_, t in people)} test choices")

    said = lambda rs: "\n".join(f"- {r['why']}" for r in rs)
    past = "\n\nThe person you decide for explained earlier choices, on other requests, like this:\n{}\n"
    arms = {
        "generic": lambda i, t: "",
        "this reason": lambda i, t: f"\n\nThe person you decide for explained this choice like this:\n- {t['why']}\n",
        "own": lambda i, t: past.format(said(people[i][0])),
        "other's": lambda i, t: past.format(said(people[i - 1][0])),
    }
    rules = [train_simple(train, style) for _, train, _ in people]
    right = lambda d: 0.5 if d == 0 else float(d > 0)
    score = {"rule:style": [[right(rules[i](t["pair"])) for t in ts] for i, (*_, ts) in enumerate(people)],
             "rule:longer": [[right(words(t["pair"][0]["response"]) - words(t["pair"][1]["response"])) for t in ts]
                             for *_, ts in people]}
    dropped = set()
    if a.judge:
        model = Model(a.judge, HERE / "out" / f"cache_{a.judge}.jsonl")
        jobs = [(i, k, t) for i, (*_, ts) in enumerate(people) for k, t in enumerate(ts)]
        for arm, text in arms.items():
            def one(job):
                i, _, t = job
                # the chosen answer is pair[0]; judge() asks in both orders, so its place carries nothing
                return judge(model, JUDGE.format(criteria=text(i, t).replace("{", "(").replace("}", ")")), t["pair"], 1)
            pool = ThreadPoolExecutor(4)
            try:
                got = list(pool.map(one, jobs))
            finally:
                pool.shutdown(cancel_futures=True)  # a stop or an error must not send the rest
            score[arm] = [[] for _ in people]
            for (i, _, _), x in zip(jobs, got):
                score[arm][i].append(x)
            print(f"{arm}: {fmean(got):.3f}  order ties {got.count(0.5)}/{len(got)}  {model.calls} new calls, "
                  f"plan usage {getattr(model.client, 'used', {})}", flush=True)
            if arm == "this reason":
                gain = fmean(got) - fmean(x for g in score["generic"] for x in g)
                if gain < 0.10:
                    print(f"precondition failed: this reason - generic {100 * gain:+.1f} < +10")
                    break
        dropped = {(i, k) for i, k, t in jobs if f"Request:\n{t['pair'][0]['prompt']}" in model.blocked}
        print(f"{len(dropped)} choices refused by the safety filter, dropped from every arm")
    score = {n: [g for i, p in enumerate(s) if (g := [x for k, x in enumerate(p) if (i, k) not in dropped])]
             for n, s in score.items()}
    print("\naccuracy (%) and differences (points) [95% CI, resampling people]")
    for n, s in score.items():
        print(f"{n:>24}  {boot(s, rng)}")
    for x, y in (("this reason", "generic"), ("own", "generic"), ("own", "other's"), ("own", "rule:style")):
        if x in score and y in score:
            print(f"{x + ' - ' + y:>24}  {boot([[p - q for p, q in zip(g, h)] for g, h in zip(score[x], score[y])], rng)}")


if __name__ == "__main__":
    for leak in ("Response A is best", "I prefer B because", "Assistant 3 is clear", "the second one", "I chose A.",
                 "option d was", '"A" was good'):
        assert points_at(leak), leak
    for fine in ("It is a clear answer", "gives an option and a plan", "It lists 3 places"):
        assert not points_at(fine), fine
    sys.exit(main())
