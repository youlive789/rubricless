"""Is an answer that is closer to a good one better? The premise of scoring drafts by similarity to a person's final text.

One person's favourite of four answers stands for the final text. For other people who picked something else, is
their pick closer to it than the answers they passed over? Data: facebook/community-alignment-dataset
(CC-BY-4.0), see community.py. Pass condition, fixed before running: at least 60% (chance is 50%), with the lower
end of the interval above 55%, and better than "the longer answer wins".

    python benchmarks/helpsteer2/similarity.py [--embed nomic-embed-text]     # needs Ollama for --embed
"""
import argparse
import json
import random
import urllib.request
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from difflib import SequenceMatcher
from math import sqrt
from pathlib import Path
from statistics import fmean

from rubricless.utils import jaccard, tokens

HERE = Path(__file__).parent


def load(limit):
    groups = defaultdict(list)
    with (HERE / "data" / "ca_en.jsonl").open(encoding="utf-8") as f:
        for r in map(json.loads, f):
            if not r["turn"] and r["pre"] == "True" and r["pick"].startswith("response_") and all(a.strip() for a in r["answers"]):
                groups[(r["prompt"], tuple(r["answers"]))].append("abcd".index(r["pick"][-1]))
    rng, out = random.Random(0), []
    for (prompt, answers), picks in sorted(groups.items()):
        rng.shuffle(picks)
        final, others = picks[0], [p for p in picks[1:] if p != picks[0]]
        if others and len(set(answers)) == 4:
            out.append((answers, final, others))
    rng.shuffle(out)
    return out[:limit]


def edit_similarity(item):
    answers, final, _ = item
    return [SequenceMatcher(None, a.split(), answers[final].split(), autojunk=False).ratio() for a in answers]


def embed(model, texts):
    body = json.dumps({"model": model, "input": [t[:6000] for t in texts]}).encode()
    req = urllib.request.Request("http://127.0.0.1:11434/api/embed", body, {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=300).read())["embeddings"]


def report(name, items, scores):
    rows = []  # one mean per prompt: people who saw the same answers are not independent
    for (_, final, others), s in zip(items, scores):
        rows.append(fmean(fmean(0.5 if s[p] == s[q] else float(s[p] > s[q]) for q in range(4) if q not in (p, final)) for p in others))
    m, se = fmean(rows), sqrt(fmean((r - fmean(rows)) ** 2 for r in rows) / len(rows))
    print(f"{name:<34}{m:.1%}  [{m - 1.96 * se:.1%}, {m + 1.96 * se:.1%}]", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--embed")
    ap.add_argument("--limit", type=int, default=1500)
    a = ap.parse_args()
    items = load(a.limit)
    print(f"{len(items)} prompts, {sum(len(o) for *_, o in items)} picks by other people")
    report("longer answer", items, [[len(x.split()) for x in ans] for ans, *_ in items])
    report("shared words (Jaccard)", items, [[jaccard(tokens(x), tokens(ans[f])) for x in ans] for ans, f, _ in items])
    with ProcessPoolExecutor(5) as ex:
        report("edit similarity", items, list(ex.map(edit_similarity, items, chunksize=20)))
    if a.embed:
        scores = []
        for ans, f, _ in items:
            v = embed(a.embed, ans)
            scores.append([sum(p * q for p, q in zip(x, v[f])) / sqrt(sum(p * p for p in x) * sum(q * q for q in v[f])) for x in v])
        report(f"embedding ({a.embed})", items, scores)
