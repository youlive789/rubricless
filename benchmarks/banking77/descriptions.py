"""Do label descriptions make a generated set closer to real messages? (banking77)

Haiku writes one line per label after reading 6 real messages of each (not the ones used for scoring), standing in
for a person who knows the job. Then `generate` runs with and without the descriptions. Pass condition, fixed before
running: the mean gap between accuracy on the written and on the real messages shrinks by at least 3 points, and all
pairs of candidates that really differ by 5 points or more keep their order.

    python benchmarks/banking77/descriptions.py       # Haiku through Claude Code, Ollama for the candidates
"""
import itertools
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from run import CANDIDATES, HERE, LOGGING_POLICY, load, make_candidate

from rubricless import Evaluator, KNNEstimator
from rubricless.agent import AgentSpec
from rubricless.clients import make_client
from rubricless.generate import generate

HAIKU = "claude-code:claude-haiku-5-5"
train, test = load("train"), load("test")
labels = sorted({y for _, y in train})
rng = random.Random(0)
known = rng.sample(train, 1500) + rng.sample(test, 150)
seen = {x for x, _ in known}
out = HERE / "out"


def kept(path, make):
    if not path.exists():
        path.write_text(json.dumps(make(), ensure_ascii=False, indent=1), encoding="utf-8")
    return json.loads(path.read_text(encoding="utf-8"))


def describe():
    by = defaultdict(list)
    for x, y in train:
        if x not in seen and len(by[y]) < 6:
            by[y].append(x)
    result = {}
    for k in range(0, len(labels), 26):
        part = labels[k:k + 26]
        reply = make_client(HAIKU).complete(
            "You write the label descriptions of a message classifier. For each label write one line of at most 25 words: what belongs "
            "there and the border with the label it is most easily confused with. Reply with a JSON object, label -> description, only.",
            "All labels: " + ", ".join(labels) + "\n\nDescribe these:\n" + "\n".join(f"{y}: " + " | ".join(by[y]) for y in part))
        result.update(json.loads(reply[reply.index("{"):reply.rindex("}") + 1]))
    return {y: result[y] for y in labels}


text = "It classifies messages that customers type into a bank app's support chat."
sets = {"with descriptions": lambda: generate(AgentSpec(agent="bank chat routing", description=text, output=kept(out / "descriptions.json", describe)), make_client(HAIKU)),
        "names only": lambda: generate(AgentSpec(agent="bank chat routing", description=text, output=labels), make_client(HAIKU))}
files = {"with descriptions": out / "gen_desc.json", "names only": Path(sys.argv[1]) if len(sys.argv) > 1 else out / "gen_names.json"}
ev = Evaluator(labels, KNNEstimator(), cache_path=str(out / "pred_cache.json"))
cands = [make_candidate(*c) for c in (CANDIDATES[0], LOGGING_POLICY, *CANDIDATES[1:])]
real = {c.name: fmean(ev.predict(c, x) == y for x, y in known) for c in cands}
for name, make in sets.items():
    rows = kept(files[name], make)
    acc = {}
    for c in cands:
        acc[c.name] = fmean(ev.predict(c, r["input"]) == r["expected"] for r in rows)
        ev._save_cache()
    pairs = [p for p in itertools.combinations(real, 2) if abs(real[p[0]] - real[p[1]]) >= .05]
    wrong = [p for p in pairs if (real[p[0]] - real[p[1]]) * (acc[p[0]] - acc[p[1]]) <= 0]
    print(f"{name}: {len(rows)} messages, mean gap {100 * fmean(abs(acc[n] - real[n]) for n in real):.1f} points, order wrong in {len(wrong)} of {len(pairs)}")
    print("   " + "  ".join(f"{n} {acc[n]:.3f} (real {real[n]:.3f})" for n in real), flush=True)
