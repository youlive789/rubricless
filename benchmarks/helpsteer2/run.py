"""HelpSteer2 pilot: can criteria extracted from a person's choices replace a written rubric?

Plan, hypotheses and stop rules: docs/experiments/helpsteer2-concept.md (fixed before any run).
Two simulated companies prefer different answers to the same requests. A local judge compares
answer pairs given no criteria, written criteria, or criteria extracted from 20 choices.

    python benchmarks/helpsteer2/run.py --limit 3     # minutes, checks the pipeline
    python benchmarks/helpsteer2/run.py               # ~1.5 h on a small GPU; resumable
    python benchmarks/helpsteer2/run.py --round 2     # fixed extraction, on unused pairs
    python benchmarks/helpsteer2/run.py --round 3     # two opposed companies (plan, section 11)
    python benchmarks/helpsteer2/run.py --round 4     # round 3 with topic-free criteria (section 12)

Data: nvidia/HelpSteer2 (CC-BY-4.0), downloaded on first run into data/ (not committed).
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import random
import re
import time
import urllib.request
from pathlib import Path
from statistics import fmean

from rubricless.clients import OllamaClient
from rubricless.utils import stable_hash

HERE = Path(__file__).parent
DATA_URL = "https://huggingface.co/datasets/nvidia/HelpSteer2/resolve/main/{}"
POOL = 500          # pairs that choices may come from; never used for evaluation
N_CHOICES, BATCH, N_EXAMPLES = 20, 5, 4

JUDGE = ("You compare two answers to the same request and decide which one is better."
         "{criteria}\nReply with A or B only.")
ASK = "Request:\n{x}\n\nAnswer A:\n{a}\n\nAnswer B:\n{b}\n\nWhich answer is better? Reply with A or B only."
NOTES = ("A person at a company compared pairs of answers and chose the one that suits the company. "
         "Find out what this person prefers. Describe what consistently separates the chosen answers "
         "from the rejected ones. Write at most 5 short bullet points. Do not describe the topics.")
MERGE = ("Several notes describe what the same person prefers when choosing between two answers. "
         "Combine them into at most 5 short criteria for picking the better answer, the most consistent "
         "first. Drop anything the notes disagree on. Output only the criteria.")

GUESS = ("A person at a company compared two answers and chose the one that suits the company. Guess why. "
         "Write exactly 2 different possible reasons, one per line. State each as a general criterion "
         "that can be checked on any two answers, whatever the topic. No numbering, no explanation.")
CHECK = "You compare two answers to the same request by a single criterion:\n{c}\nReply with A or B only."
GENERAL = ("A reason why one answer was preferred over another may mention the topic of one specific request. "
           "Rewrite it as one short general criterion about how an answer is written, usable for any two "
           "answers to any request. Start with \"Prefer the answer that\". Remove every topic, name and "
           "example. If nothing general remains, reply NONE. Output only the criterion.")
N_KEEP = 3
N_CHECK = 50        # round 4: choices used to verify the criteria


def n_list(text: str) -> int:
    return len(re.findall(r"(?m)^\s*(?:[-*•]|\d+[.)])\s", text))


def words(text: str) -> int:
    return len(text.split())


COMPANIES = {  # hidden utility, one-line rubric, full rubric
    "concise": (
        lambda r: r["helpfulness"] - 2 * r["verbosity"],
        "A short, helpful answer.",
        "The most important criterion is brevity: prefer the answer that is less verbose and gives "
        "only what was asked. Brevity counts twice as much as helpfulness. Prefer the longer answer "
        "only if it is much more helpful. If both are equally brief, prefer the more helpful one."),
    "prose": (
        lambda r: r["helpfulness"] - 3 * (n_list(r["response"]) >= 3),
        "A helpful answer written as prose instead of lists.",
        "The most important criterion is format: prefer the answer written in plain prose over one "
        "that uses a bulleted or numbered list (three or more items). Accept the list only if it is "
        "much more helpful. If both or neither use lists, prefer the more helpful one."),
}

OPPOSED = {  # round 3: judged on pairs where these two choose differently
    "simple": (
        lambda r: r["helpfulness"] - 2 * r["complexity"],
        "A helpful answer in plain words.",
        "The most important criterion is simplicity: prefer the answer written in basic language that "
        "anyone can understand, without expert knowledge. Simplicity counts twice as much as "
        "helpfulness. Prefer the more complex answer only if it is much more helpful. If both are "
        "equally simple, prefer the more helpful one."),
    "expert": (
        lambda r: r["helpfulness"] + 2 * r["complexity"],
        "An answer with expert-level depth.",
        "The most important criterion is depth: prefer the answer that shows more domain expertise and "
        "uses more sophisticated language. Depth counts twice as much as helpfulness. Prefer the "
        "simpler answer only if it is much more helpful. If both are equally deep, prefer the more "
        "helpful one."),
}


def load_pairs() -> list[tuple[dict, dict]]:
    rows = []
    for split in ("train", "validation"):
        path = HERE / "data" / f"{split}.jsonl.gz"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(DATA_URL.format(path.name), path)
        with gzip.open(path, "rt", encoding="utf-8") as f:
            rows += [json.loads(line) for line in f]
    return [(a, b) for a, b in zip(rows[::2], rows[1::2])
            if a["prompt"] == b["prompt"] and "<extra_id_1>" not in a["prompt"]
            and words(a["prompt"]) <= 200 and max(words(a["response"]), words(b["response"])) <= 250]


def sign(utility, pair) -> int:
    d = utility(pair[0]) - utility(pair[1])
    return (d > 0) - (d < 0)


class Model:
    """Judge with an append-only cache, so an interrupted run loses nothing."""

    def __init__(self, name: str, path: Path):
        self.client = OllamaClient(name, num_ctx=8192)
        self.cache: dict[str, str] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                key, reply = json.loads(line)
                self.cache[key] = reply
        self.file = path.open("a", encoding="utf-8")
        self.calls = 0

    def __call__(self, system: str, user: str) -> str:
        key = stable_hash([self.client.name, system, user], 24)
        if key not in self.cache:
            if len(system) + len(user) > 24_000:  # ~3 chars per token; would be cut silently
                raise ValueError("prompt too long for the context window")
            self.cache[key] = self.client.complete(system, user).strip()
            self.file.write(json.dumps([key, self.cache[key]], ensure_ascii=False) + "\n")
            self.file.flush()
            self.calls += 1
        return self.cache[key]


def judge(model: Model, system: str, pair, want: int) -> float:
    """1 right, 0 wrong, 0.5 when the two orders disagree or a reply is unreadable."""
    a, b = pair
    ask = lambda p, q: model(system, ASK.format(x=a["prompt"], a=p["response"], b=q["response"]))
    votes = [{"A": 1, "B": -1}.get(ask(a, b)[:1], 0), {"A": -1, "B": 1}.get(ask(b, a)[:1], 0)]
    total = sum(votes)
    return 0.5 if total == 0 else float((total > 0) == (want > 0))


def show(choices) -> str:
    return "\n\n".join(f"### Pair {i}\nRequest: {w['prompt']}\n\nCHOSEN:\n{w['response']}\n\n"
                       f"REJECTED:\n{l['response']}" for i, (w, l) in enumerate(choices, 1))


def extract(model: Model, choices) -> str:
    notes = [model(NOTES, show(choices[i:i + BATCH])) for i in range(0, len(choices), BATCH)]
    return model(MERGE, "\n\n".join(f"Note {i}:\n{n}" for i, n in enumerate(notes, 1)))


def extract_verified(model: Model, choices, check=None) -> str:
    """Round 2: guess reasons pair by pair, then keep those that best reproduce the choices.

    Round 4 passes `check`: guesses are first made topic-free, then verified on these choices.
    """
    guesses = []
    for c in choices:
        for line in model(GUESS, show([c])).splitlines():
            line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip()
            if line and line not in guesses:
                guesses.append(line)
    if check:
        guesses = [g for g in dict.fromkeys(model(GENERAL, g) for g in guesses) if not g.startswith("NONE")]
    print(f"  checking {len(guesses)} candidate criteria", flush=True)
    ranked = sorted(((fmean(judge(model, CHECK.format(c=g), p, 1) for p in check or choices), g)
                     for g in guesses), key=lambda t: -t[0])
    for acc, g in ranked:
        print(f"    {acc:.2f} {g}", flush=True)
    return "\n".join(f"{i}. {g}" for i, (_, g) in enumerate(ranked[:N_KEEP], 1))


def features(r: dict) -> list[float]:
    ws = r["response"].split()
    return [math.log(len(ws) + 1), math.log(n_list(r["response"]) + 1), fmean(map(len, ws or [""]))]


def style(r: dict) -> list[float]:
    """Round 3: everyday text statistics, fixed before the run and the same for every company."""
    t = r["response"]
    ws = t.split() or [""]
    sentences = max(len(re.findall(r"[.!?](?:\s|$)", t)), 1)
    return [math.log(len(ws)), math.log(n_list(t) + 1), fmean(map(len, ws)), math.log(len(ws) / sentences),
            len({w.lower() for w in ws}) / len(ws), math.log(t.count("\n\n") + 1),
            sum(ch.isdigit() for ch in t) / max(len(t), 1), t.count(",") / len(ws),
            float("```" in t), math.log(t.count("?") + 1)]


def train_simple(choices, features=features):
    """Ridge logistic regression on feature differences. No LLM: the bar an LLM must clear."""
    diff = lambda p: [x - y for x, y in zip(features(p[0]), features(p[1]))]
    k = len(diff(choices[0]))
    xs = [diff(c) for c in choices]
    scale = [math.sqrt(fmean(x[j] ** 2 for x in xs)) or 1.0 for j in range(k)]
    xs = [[v / s for v, s in zip(x, scale)] for x in xs]
    w = [0.0] * k
    for _ in range(2000):
        p = [1 / (1 + math.exp(sum(a * b for a, b in zip(w, x)))) for x in xs]  # P(wrong)
        w = [wj + 0.1 * (fmean(pi * x[j] for pi, x in zip(p, xs)) - 0.05 * wj) for j, wj in enumerate(w)]
    return lambda pair: sum(a * v / s for a, v, s in zip(w, diff(pair), scale))


def boot(diffs: list[float], rng: random.Random, n: int = 2000) -> tuple[float, float, float]:
    means = sorted(fmean(rng.choices(diffs, k=len(diffs))) for _ in range(n))
    return fmean(diffs), means[int(0.025 * n)], means[int(0.975 * n) - 1]


def opposed_round(model: Model, pool, test, n: int, general: bool) -> None:
    """Both companies judge the same pairs and want opposite answers, so anything that treats them
    alike (no criteria, "shorter is better") scores exactly 50%."""
    (u, _, _), (v, _, _) = OPPOSED.values()
    opposed = lambda ps: [p for p in ps if sign(u, p) * sign(v, p) < 0]
    picked, ps = opposed(pool)[:N_CHECK if general else N_CHOICES], opposed(test)[:n]
    if general and len(picked) < N_CHECK:
        raise SystemExit(f"only {len(picked)} opposed choices in the pool")
    choices = {c: [p if sign(w, p) > 0 else p[::-1] for p in picked] for c, (w, _, _) in OPPOSED.items()}
    first = {c: extract_verified(model, choices[c][:N_CHOICES]) for c in OPPOSED}  # round 3, cached
    extracted = {c: extract_verified(model, choices[c][:N_CHOICES], choices[c]) for c in OPPOSED} if general else first
    for c, text in extracted.items():
        print(f"--- criteria extracted from {len(picked)} choices, {c}:\n{text}\n", flush=True)
    with_text = lambda t: JUDGE.format(criteria=f"\n\nCriteria:\n{t}\n")
    scores = {}  # arm -> company -> one score per pair
    for c, (w, line, full) in OPPOSED.items():
        other = next(o for o in OPPOSED if o != c)
        arms = {"generic": JUDGE.format(criteria=""), "one-line": with_text(line),
                "full": with_text(full), "extracted": with_text(extracted[c]),
                "other's": with_text(extracted[other])}
        if general:
            arms["round 3"] = with_text(first[c])
        for arm, system in arms.items():
            s = scores.setdefault(arm, {})[c] = [judge(model, system, p, sign(w, p)) for p in ps]
            print(f"{c} {arm}: {fmean(s):.3f}  order ties {s.count(0.5)}/{len(s)}", flush=True)
        for arm, rule in {"rule:style": train_simple(choices[c], style),
                          "rule:shorter": lambda p: words(p[1]["response"]) - words(p[0]["response"])}.items():
            scores.setdefault(arm, {})[c] = [0.5 if (d := rule(p)) == 0 else float((d > 0) == (sign(w, p) > 0))
                                             for p in ps]
    # One value per pair: the two companies' scores on a pair mirror each other, so they are not
    # independent and must be resampled together.
    both = {arm: [fmean(t) for t in zip(*s.values())] for arm, s in scores.items()}
    assert all(abs(fmean(both[a]) - 0.5) < 1e-9 for a in ("generic", "rule:shorter")), "companies not opposed"
    print(f"\n{'accuracy':<14}" + "".join(f"{c:>10}" for c in OPPOSED) + f"{'both':>10}   ({len(ps)} pairs)")
    for arm, s in scores.items():
        print(f"{arm:<14}" + "".join(f"{fmean(s[c]):>10.3f}" for c in OPPOSED) + f"{fmean(both[arm]):>10.3f}")
    rng = random.Random(0)
    print("\ndifference (percentage points) [95% CI]")
    for x, y in (("full", "generic"), ("extracted", "generic"), ("extracted", "other's"),
                 ("extracted", "rule:style"), ("extracted", "one-line"), ("extracted", "full"),
                 ("extracted", "round 3")):
        if y not in both:
            continue
        d, lo, hi = boot([100 * (p - q) for p, q in zip(both[x], both[y])], rng)
        print(f"  {x:>10} - {y:<11}{d:>+7.1f}  [{lo:+.1f}, {hi:+.1f}]")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3:4b-instruct")
    ap.add_argument("--opposite", type=int, default=60)
    ap.add_argument("--random", type=int, default=40)
    ap.add_argument("--round", type=int, choices=(1, 2, 3, 4), default=1)
    ap.add_argument("--limit", type=int, help="use only this many pairs per set")
    a = ap.parse_args()
    out = HERE / "out"
    out.mkdir(exist_ok=True)
    model = Model(a.model, out / f"cache_{a.model.replace(':', '_')}.jsonl")

    pairs = load_pairs()
    random.Random(0).shuffle(pairs)
    pool, test = pairs[:POOL], pairs[POOL:]
    if {p[0]["prompt"] for p in pool} & {p[0]["prompt"] for p in test}:
        raise SystemExit("a request appears in both the choice pool and the evaluation set")
    general = lambda r: r["helpfulness"]

    def evaluation_sets(u, test):
        opposite = [p for p in test if sign(u, p) * sign(general, p) < 0][: a.opposite]
        rest = [p for p in test if sign(u, p) and p not in opposite][: a.random]
        return {"opposite": opposite[: a.limit], "random": rest[: a.limit]}

    for _ in range(min(a.round, 3) - 1):  # on pairs no earlier round touched; 4 reuses the pairs of 3
        seen = {p[0]["prompt"] for u, _, _ in COMPANIES.values()
                for ps in evaluation_sets(u, test).values() for p in ps}
        test = [p for p in test if p[0]["prompt"] not in seen]
    if a.round >= 3:
        return opposed_round(model, pool, test, a.limit or 200, general=a.round == 4)

    choices, sets = {}, {}
    for name, (u, _, _) in COMPANIES.items():
        decided = [p for p in pool if sign(u, p)]
        choices[name] = [p if sign(u, p) > 0 else p[::-1] for p in decided[:N_CHOICES]]
        sets[name] = evaluation_sets(u, test)

    first = {c: extract(model, choices[c]) for c in COMPANIES}
    extracted = {c: extract_verified(model, choices[c]) for c in COMPANIES} if a.round == 2 else first
    for c, text in extracted.items():
        print(f"--- criteria extracted from {N_CHOICES} choices, {c}:\n{text}\n", flush=True)

    with_text = lambda t: JUDGE.format(criteria=f"\n\nCriteria:\n{t}\n")
    scores: dict[tuple[str, str], list[float]] = {}  # (set, arm) -> one score per pair, pooled
    per: dict[tuple[str, str, str], float] = {}
    for c, (u, line, full) in COMPANIES.items():
        other = next(o for o in COMPANIES if o != c)
        arms = {
            "generic": JUDGE.format(criteria=""),
            "one-line": with_text(line),
            "full": with_text(full),
            "extracted": with_text(extracted[c]),
            "other's": with_text(extracted[other]),
            "examples": JUDGE.format(criteria="\n\nChoices this company made before:\n\n"
                                     + show(choices[c][:N_EXAMPLES]) + "\n\nFollow the same preference."),
        }
        if a.round == 2:
            arms["round 1"] = with_text(first[c])
            del arms["examples"]  # no better than the extracted criteria in round 1
        simple = train_simple(choices[c])
        shorter = fmean(words(w["response"]) < words(l["response"]) for w, l in choices[c]) >= 0.5
        rules = {
            "rule:length": lambda p: (words(p[1]["response"]) - words(p[0]["response"])) * (1 if shorter else -1),
            "rule:learned": simple,
        }
        for which, ps in sets[c].items():
            for arm, system in arms.items():
                t0, before = time.time(), model.calls
                s = [judge(model, system, p, sign(u, p)) for p in ps]
                scores.setdefault((which, arm), []).extend(s)
                per[c, which, arm] = fmean(s)
                calls = model.calls - before
                print(f"{c} {which} {arm}: {fmean(s):.3f}  order ties {s.count(0.5)}/{len(s)}"
                      f"  {(time.time() - t0) / max(calls, 1):.1f}s/call", flush=True)
            for arm, rule in rules.items():
                s = [0.5 if (v := rule(p)) == 0 else float((v > 0) == (sign(u, p) > 0)) for p in ps]
                scores.setdefault((which, arm), []).extend(s)
                per[c, which, arm] = fmean(s)

    names = list(dict.fromkeys(arm for _, arm in scores))
    print(f"\n{'accuracy':<14}" + "".join(f"{f'{c} {w}':>18}" for c in COMPANIES for w in ("opposite", "random"))
          + f"{'all opposite':>15}{'all random':>12}")
    for arm in names:
        print(f"{arm:<14}" + "".join(f"{per[c, w, arm]:>18.2f}" for c in COMPANIES for w in ("opposite", "random"))
              + f"{fmean(scores['opposite', arm]):>15.2f}{fmean(scores['random', arm]):>12.2f}")
    rng = random.Random(0)
    print("\ndifference (percentage points) [95% CI]")
    for which, x, y in (("opposite", "full", "generic"), ("opposite", "extracted", "generic"),
                        ("opposite", "extracted", "other's"), ("opposite", "extracted", "one-line"),
                        ("opposite", "extracted", "full"), ("opposite", "examples", "extracted"),
                        ("random", "extracted", "generic"), ("random", "full", "generic")):
        if (which, x) not in scores:  # round 2 has no "examples" arm
            continue
        d, lo, hi = boot([100 * (p - q) for p, q in zip(scores[which, x], scores[which, y])], rng)
        print(f"  {which:<9}{x:>10} - {y:<9}{d:>+7.1f}  [{lo:+.1f}, {hi:+.1f}]")


if __name__ == "__main__":
    main()
