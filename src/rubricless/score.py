"""Run candidates on a set of inputs: count right answers, or collect free text for `rubricless compare`.

Answers are kept, so a rerun asks only for what is missing. A candidate is called worse than the
best one only by an exact paired test corrected for the number of pairs; everything else is "not told apart".
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from math import comb
from pathlib import Path
from typing import Optional, Sequence

from . import __version__
from .agent import AgentSpec
from .candidate import INVALID, Candidate, label_instruction
from .clients import ProgramClient, make_client
from .sources import input_rows
from .utils import read_rows, stable_hash, wilson

WORKERS = 4
# In a row: a refused message must not block the rest, but a used-up plan or a wrong key must stop.
# ponytail: five messages that a model always refuses still block a rerun; add a skip option if that happens
MAX_FAILED = 5
LOGGED = "(logged output)"


def default_prompt(spec: AgentSpec) -> str:
    lines = [f"You are this agent: {spec.agent}. {spec.description}"]
    if spec.labels:
        lines += ["Classify the user's message." + (" Several labels may apply." if spec.multiple else "")] + [f"- {x}: {d}" for x, d in spec.labels.items() if d]
    else:
        lines += ["Reply to the user's message. Output only the reply itself: no notes, headings or comments around it."] + (["Principles:"] if spec.principles else []) + [f"- {p}" for p in spec.principles]
    return "\n".join(lines)


def make_candidate(text: str, spec: AgentSpec) -> Candidate:
    """`PROVIDER:MODEL`, or `PROVIDER:MODEL@prompt.txt` to use your own system prompt, or `run:COMMAND@VERSION` for your own agent."""
    if text.startswith("run:"):
        command, _, version = text[4:].rpartition("@")
        if not command.strip() or not re.fullmatch(r"[\w.-]+", version):
            raise ValueError(f"{text!r}: write run:COMMAND@VERSION. Answers are kept per version, so give a new one whenever "
                             "the program, its prompts or its documents change")
        return Candidate(version, client=ProgramClient(command.strip()))
    model, _, path = text.partition("@")
    prompt = Path(path).read_text(encoding="utf-8-sig").strip() if path else default_prompt(spec)
    return Candidate(model + (f"@{Path(path).stem}" if path else ""), system_prompt=prompt,
                     client=make_client(model, max_tokens=300 if spec.labels else 8000))


def answers_folder(runs_dir: str | Path, inputs: str | Path) -> Path:
    """One folder per inputs file, shared by `score` and `audit`, so neither asks again for what the other has."""
    stem = re.sub(r"[^\w.-]", "-", Path(inputs).stem)
    folder = Path(runs_dir) / f"score-{stem}-{stable_hash(str(Path(inputs).resolve()), 6)}"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def answers_file(folder: Path, cand: Candidate, spec: AgentSpec) -> Path:
    """The labels are part of the question, so other labels mean other answers."""
    asked = "-" + stable_hash([list(spec.labels), spec.multiple], 4) if spec.labels else ""
    return folder / cand.file_name.replace(".jsonl", asked + ".jsonl")


def collect(cand: Candidate, rows: dict[str, str], ask: Sequence[str], file: Path, spec: AgentSpec,
            say_kept: bool = True) -> dict[str, str]:
    """{id: raw reply} for the ids in `ask`. Label tasks keep no input texts; `compare` needs them for free text."""
    labels = list(spec.labels)
    kept = read_rows(file, "output", "hash") if file.exists() else {}
    fresh = {i: r for i, r in kept.items() if i in rows and r["hash"] == stable_hash(rows[i])}
    if len(fresh) < len(kept):  # inputs changed or left the file
        file.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in fresh.values()), encoding="utf-8")
    out = {i: r["output"] for i, r in fresh.items()}
    todo = [i for i in ask if i not in out]
    if say_kept and (kept := len(ask) - len(todo)):
        print(f"  {cand.name}: {kept} answers kept from earlier", file=sys.stderr, flush=True)
    failed = 0
    pool = ThreadPoolExecutor(WORKERS)
    try:
        jobs = {pool.submit(cand.raw_predict, rows[i], labels or None, spec.multiple): i for i in todo}
        with file.open("a", encoding="utf-8") as f:
            for done, job in enumerate(as_completed(jobs), 1):
                i = jobs[job]
                try:
                    out[i] = job.result()
                    if not isinstance(out[i], str):
                        raise ValueError("empty reply")
                except Exception as e:  # every SDK has its own error types
                    out.pop(i, None)
                    failed += 1
                    if failed >= MAX_FAILED or (done == len(todo) and not out):
                        raise RuntimeError(f"{cand.name}: {failed} calls failed in a row, stopped. Finished answers are kept; "
                                           f"run the same command to continue. Last error: {e}") from e
                    continue
                failed = 0
                f.write(json.dumps({"id": i, "hash": stable_hash(rows[i]), **({} if labels else {"input": rows[i]}),
                                    "output": out[i]}, ensure_ascii=False) + "\n")
                f.flush()
                if done % 25 == 0 or done == len(todo):
                    print(f"  {cand.name}: {done}/{len(todo)}", file=sys.stderr, flush=True)
    finally:
        pool.shutdown(cancel_futures=True)  # a stop must not send the rest
    return {i: out[i] for i in ask if i in out}


def paired_p(a: Sequence[bool], b: Sequence[bool]) -> float:
    """Exact two-sided sign test on the records where exactly one of the two is right (McNemar)."""
    only_a, only_b = sum(x and not y for x, y in zip(a, b)), sum(y and not x for x, y in zip(a, b))
    n = only_a + only_b
    return min(1.0, 2 * sum(comb(n, k) for k in range(max(only_a, only_b), n + 1)) / 2 ** n)


def score(spec: AgentSpec, inputs: str | Path, candidates: Sequence[Candidate], gold: Optional[str | Path] = None,
          runs_dir: str | Path = "runs") -> dict:
    inputs, labels = Path(inputs), list(spec.labels)
    if len({c.name for c in candidates}) < len(candidates):
        raise ValueError("two candidates have the same name; give their prompt files different names")
    data = input_rows(inputs)
    rows = {i: r["input"] for i, r in data.items()}
    if not rows:
        raise ValueError(f"{inputs}: no records")
    right: dict[str, str] = {}
    if labels:
        if gold:
            right = json.loads(Path(gold).read_text(encoding="utf-8"))
            if not isinstance(right, dict) or not right:
                raise ValueError(f"{gold}: needs a JSON object, record id -> label")
            if missing := [i for i in right if i not in rows]:
                raise ValueError(f"{len(missing)} labeled ids are not in {inputs}, e.g. {missing[0]!r}")
        else:
            right = {i: r.get("expected") for i, r in data.items()}
            if None in right.values():
                raise ValueError(f"{inputs}: no `expected` labels; make some with `rubricless label` and pass the file with --gold")
        if wrong := sorted({str(y) for y in right.values() if not spec.is_answer(y)}):
            raise ValueError(f"labels that the agent file does not have: {', '.join(wrong[:5])}")
    elif gold:
        raise ValueError("this agent writes free text, which has no gold labels")
    ask = list(right) if labels else list(rows)
    made = sum(data[i].get("source") == "generated" for i in ask)
    if labels and 0 < made < len(ask):
        raise ValueError(f"{inputs} mixes generated and real inputs; score them separately")

    folder = answers_folder(runs_dir, inputs)
    files = {c.name: answers_file(folder, c, spec) for c in candidates}
    replies = {c.name: collect(c, rows, ask, files[c.name], spec) for c in candidates}
    # the same records for everyone, or a candidate would gain from the ones it failed on
    used = [i for i in ask if all(i in r for r in replies.values())]
    if not used:
        raise RuntimeError("no record was answered by every candidate; run the same command to try again")
    writers = {data[i].get("writer") or "" for i in ask}
    result = {
        "agent": spec.agent, "version": __version__, "n": len(used), "generated": bool(made),
        "set_hash": stable_hash([[i, rows[i], right.get(i)] for i in sorted(used)]),
        "no_reply": {n: len(ask) - len(r) for n, r in replies.items() if len(r) < len(ask)},
        "wrote_the_set": [c.name for c in candidates if any(f":{getattr(c.client, 'model', None)}:" in w + ":" for w in writers)],
        "candidates": {c.name: {"version": c.version, "client": getattr(c.client, "name", None), "prompt": c.system_prompt,
                                "answers": str(files[c.name])} for c in candidates},
    }
    if labels:
        outputs = {n: {i: spec.read(r[i]) for i in used} for n, r in replies.items()}
        if gold and all(isinstance(data[i].get("output"), str) for i in used):
            outputs[LOGGED] = {i: spec.read(data[i]["output"]) for i in used}
        hits = {n: [o[i] == right[i] for i in used] for n, o in outputs.items()}
        best = max(hits, key=lambda n: sum(hits[n]))
        pairs = len(hits) * (len(hits) - 1) // 2  # the best is picked after looking, so every pair counts
        result["best"] = best
        result["scores"] = {n: {"right": sum(h), "unreadable": sum(x == INVALID for x in outputs[n].values()),
                                "unlike_best": sum(outputs[n][i] != outputs[best][i] for i in used),
                                "worse_than_best": n != best and paired_p(h, hits[best]) * pairs < 0.05} for n, h in hits.items()}
        kinds = {k: [j for j, i in enumerate(used) if data[i].get("kind") == k] for k in ("ordinary", "hard")}
        if all(kinds.values()):
            result["by_kind"] = {n: {k: [sum(h[j] for j in ix), len(ix)] for k, ix in kinds.items()} for n, h in hits.items()}
        # ids and labels only; the texts stay in the inputs file
        result["misses"] = [{"id": i, "expected": right[i], "answers": wrong} for j, i in enumerate(used)
                            if (wrong := {n: outputs[n][i] for n in hits if not hits[n][j]})]
    (folder / f"result-{stable_hash([result['set_hash'], sorted(c.version for c in candidates)])}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    if labels:  # for the screen only: a reply may repeat its input
        result["unreadable_replies"] = {n: [r[i] for i in used if spec.read(r[i]) == INVALID] for n, r in replies.items()}
        if any(not isinstance(c.client, ProgramClient) for c in candidates):
            result["added"] = " ".join(label_instruction(labels, spec.multiple).split())
    return result


def format_misses(r: dict, inputs: str | Path) -> str:
    """Every input that a candidate still in the running got wrong, those that all got wrong first."""
    running = [n for n, s in r["scores"].items() if not s["worse_than_best"]]
    rows = input_rows(inputs)
    missed = [(m, {n: x for n, x in m["answers"].items() if n in running}) for m in r["misses"]]
    missed = sorted((m for m in missed if m[1]), key=lambda m: (-len(m[1]), m[0]["expected"]))
    lines = []
    if missed:
        lines.append("missed per label:")
        lines += [f"  {y}: " + ", ".join(f"{n} {sum(m['expected'] == y and n in wrong for m, wrong in missed)}" for n in running)
                  for y in sorted({m["expected"] for m, _ in missed})]
    for m, wrong in missed:
        everyone = len(running) > 1 and len(wrong) == len(running)
        text = " ".join(rows[m["id"]]["input"].split())
        lines += ["", f"[{m['expected']}] {text[:300]}{'...' if len(text) > 300 else ''}  ({m['id']})"]
        lines += [f"    {n}: {x}" for n, x in wrong.items()]
        if everyone:
            lines.append("    everyone missed it: check the expected label and the agent file first")
    return "\n".join(lines) or "nothing was missed"


def format_result(r: dict) -> str:
    lines = [f"{r['agent']}: {r['n']} {'generated' if r['generated'] else 'real'} inputs"] if "scores" in r else []
    if "scores" in r:
        width = max(map(len, r["scores"]))
        for name, s in sorted(r["scores"].items(), key=lambda x: -x[1]["right"]):
            lo, hi = wilson(s["right"], r["n"])
            lines.append(f"  {name:<{width}}  {s['right']:>4} right" + ("" if r["generated"] else f" = {s['right'] / r['n']:.0%} [{lo:.0%}, {hi:.0%}]")
                         + (f", {s['unreadable']} unreadable" if s["unreadable"] else "")
                         + "".join(f", {k} {a}/{b}" for k, (a, b) in r.get("by_kind", {}).get(name, {}).items())
                         + (f", {s['unlike_best']} answers unlike the best" if name != r["best"] else "")
                         + ("  worse than the best" if s["worse_than_best"] else ""))
            mixed = Counter((m["expected"], m["answers"][name]) for m in r["misses"] if name in m["answers"])
            if mixed and not s["worse_than_best"]:
                lines.append(f"  {'':<{width}}  most often wrong: " + ", ".join(f"{y} -> {x} {k}" for (y, x), k in mixed.most_common(3)))
            if bad := r.get("unreadable_replies", {}).get(name):
                lines.append(f"  {'':<{width}}  unreadable (not exactly one of the labels), e.g. {' '.join(bad[0].split())[:80]!r}")
        left = [n for n, s in r["scores"].items() if not s["worse_than_best"]]
        if len(left) > 1:
            lines.append(f"not told apart: {', '.join(left)}")
        if r["generated"]:
            lines.append("Generated inputs: drop the ones marked worse; do not pick a winner or quote these counts as accuracy.")
    else:
        files = [c["answers"] for c in r["candidates"].values()]
        lines += [f"{r['n']} answers from each candidate:"] + [f"  {f}" for f in files]
        if len(files) > 1:
            lines += ["let a person choose:"] + [f'  rubricless compare "{files[0]}" "{f}"' for f in files[1:]]
    if r.get("added"):
        lines.append(f'After every prompt this was sent too, so production needs it as well: "{r["added"]}"')
    for name, k in r["no_reply"].items():
        lines.append(f"{name} gave no reply to {k} inputs; those are left out for everyone. Run again to retry them.")
    if r["wrote_the_set"]:
        lines.append(f"{', '.join(r['wrote_the_set'])} wrote this set and may look better on it than it is")
    return "\n".join(lines)
