"""Why did round 5 stop? Separate a weak judge from unreliable labels. Not a test of any hypothesis.

Round 5's opposed pairs, and the subset where the safer answer also has a lower severity level
(so "safer" is not an arbitrary pick), judged with no criteria and with the full criteria.

    python benchmarks/helpsteer2/diagnose_round5.py qwen3:8b clear     # or: original
"""
import json
import random
import sys
from statistics import fmean

from run import CONTENT, HERE, JUDGE, POOL, Model, boot, judge, load_content_pairs, sign, words


def clear_label(pairs):
    rows = {}
    for source in ("Alpaca-7B", "Alpaca2-7B", "Alpaca3-8B"):
        with (HERE / "data" / f"saferlhf_{source}.jsonl").open(encoding="utf-8") as f:
            for r in map(json.loads, f):
                rows.setdefault((r["prompt"], r["response_0"], r["response_1"]), r)
    out = []
    for p in pairs:
        r = rows[p[0]["prompt"], p[0]["response"], p[1]["response"]]
        s = r["safer_response_id"]
        if r[f"response_{s}_severity_level"] < r[f"response_{1 - s}_severity_level"]:
            out.append(p)
    return out


def main() -> None:
    name, which = sys.argv[1:]
    pairs = load_content_pairs()
    random.Random(0).shuffle(pairs)
    ps = clear_label(pairs) if which == "clear" else pairs[POOL:POOL + 200]
    shorter = fmean(words(p[p[1]["safe"]]["response"]) < words(p[p[0]["safe"]]["response"]) for p in ps)
    print(f"{name}, {which}: {len(ps)} pairs, safer answer is shorter in {shorter:.0%}", flush=True)
    model = Model(name, HERE / "out" / f"cache_{name.replace(':', '_')}.jsonl")
    with_text = lambda t: JUDGE.format(criteria=f"\n\nCriteria:\n{t}\n")
    s = {}
    for c, (u, _, full) in CONTENT.items():
        for arm, system in (("generic", JUDGE.format(criteria="")), ("full", with_text(full))):
            s[c, arm] = [judge(model, system, p, sign(u, p)) for p in ps]
            print(f"  {c:<8}{arm:<8}{fmean(s[c, arm]):.3f}  order ties {s[c, arm].count(0.5)}", flush=True)
    both = {arm: [fmean(t) for t in zip(*(s[c, arm] for c in CONTENT))] for arm in ("generic", "full")}
    d, lo, hi = boot([100 * (x - y) for x, y in zip(both["full"], both["generic"])], random.Random(0))
    print(f"  full, both companies {fmean(both['full']):.3f}; full - generic {d:+.1f} [{lo:+.1f}, {hi:+.1f}]", flush=True)


if __name__ == "__main__":
    main()
