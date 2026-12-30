"""Command line: `rubricless <command>`; see `rubricless --help`."""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

from .registry import RunRegistry


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rubricless")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_demo = sub.add_parser("demo", help="run the synthetic classification demo")
    p_demo.add_argument("--runs-dir", default="runs")
    p_demo.add_argument("--no-save", action="store_true")

    sub.add_parser("schema", help="print the log schema v1 as JSON Schema")

    p_runs = sub.add_parser("runs", help="list saved runs")
    p_runs.add_argument("--runs-dir", default="runs")

    p_diff = sub.add_parser("diff", help="what changed between two saved runs")
    p_diff.add_argument("a", help="run id, as printed by `rubricless runs`")
    p_diff.add_argument("b")
    p_diff.add_argument("--runs-dir", default="runs")

    p_gen = sub.add_parser("generate", help="write a first eval set from an agent file, before real inputs exist")
    p_gen.add_argument("agent", help="YAML or JSON file with agent, description, output")
    p_gen.add_argument("--client", required=True, metavar="PROVIDER:MODEL",
                       help="anthropic:, openai:, ollama: or claude-code: and a model; best one that is not a candidate")
    p_gen.add_argument("--n", type=int, help="messages (default: 100, or 4 per label if more; 50 for free text)")
    p_gen.add_argument("--out", help="JSONL file to write (default: <agent file>.eval.jsonl)")

    p_lab = sub.add_parser("label", help="give the right labels for a random draw of real inputs")
    p_lab.add_argument("agent", help="YAML or JSON file with agent, description, output")
    p_lab.add_argument("inputs", help="JSONL file with id, input; logs in the rubricless schema work as they are")
    p_lab.add_argument("--n", type=int, default=100, help="how many to draw; a larger number continues the same draw")
    p_lab.add_argument("--runs-dir", default="runs", help="where labels are saved (record ids only, no texts)")
    p_lab.add_argument("--by", default="", metavar="NAME", help="a second person labels the same records; shows how often the two agree")
    p_lab.add_argument("--report", action="store_true", help="only print the result so far")

    p_score = sub.add_parser("score", help="run candidates on a set: count right answers, or collect free text for compare")
    p_score.add_argument("agent", help="YAML or JSON file with agent, description, output")
    p_score.add_argument("inputs", help="JSONL file from `generate`, or real inputs together with --gold")
    p_score.add_argument("candidates", nargs="+", metavar="PROVIDER:MODEL[@PROMPT_FILE]",
                         help="e.g. ollama:qwen3:8b or anthropic:MODEL@v5.txt; without a file the agent file is the prompt. "
                              "'run:COMMAND@VERSION' runs your own agent: input on stdin, answer on stdout")
    p_score.add_argument("--gold", help="gold-*.json file written by `rubricless label` for the same inputs")
    p_score.add_argument("--misses", action="store_true", help="also print every input a remaining candidate got wrong")
    p_score.add_argument("--runs-dir", default="runs", help="where answers are kept; free-text ones include the inputs")

    p_aud = sub.add_parser("audit", help="may a candidate replace production? label only the logs where their answers differ")
    p_aud.add_argument("agent", help="YAML or JSON file with agent, description, output and, if you like, gate")
    p_aud.add_argument("logs", help="JSONL file in the rubricless schema, or package.module:name of a log source")
    p_aud.add_argument("candidates", nargs="+", metavar="PROVIDER:MODEL[@PROMPT_FILE]", help="as in `score`; name all of them at once")
    p_aud.add_argument("--n", type=int, default=500, help="most logs to run the candidates on (default 500); a larger number continues the same draw")
    p_aud.add_argument("--gold", help="gold-*.json file written by `rubricless label`; those records are not asked again")
    p_aud.add_argument("--runs-dir", default="runs", help="where labels, answers and the result are saved (no texts)")
    p_aud.add_argument("--report", action="store_true", help="ask for no labels, only print the result so far (runs candidates that have no answers yet)")
    p_aud.add_argument("--check", action="store_true", help="like --report, and exit with 1 unless every candidate passes (for CI)")

    p_ab = sub.add_parser("ab", help="two versions served side by side: whose output do people keep, edit or drop?")
    p_ab.add_argument("agent", help="YAML or JSON file with agent, description, output and, if you like, gate")
    p_ab.add_argument("logs", help="JSONL file in the rubricless schema, or package.module:name of a log source")
    p_ab.add_argument("old", help="policy_version now in production")
    p_ab.add_argument("new", help="policy_version of the candidate")
    p_ab.add_argument("--share", type=float, default=0.5, help="share of requests that went to the new one (default 0.5)")
    p_ab.add_argument("--runs-dir", default="runs")
    p_ab.add_argument("--check", action="store_true", help="exit with 1 unless the new one is better or safe to switch to")

    p_dri = sub.add_parser("drift", help="has production changed since a date? watches feedback and how often each label is given")
    p_dri.add_argument("agent", help="YAML or JSON file with agent, description, output")
    p_dri.add_argument("logs", help="JSONL file in the rubricless schema, or package.module:name of a log source")
    p_dri.add_argument("--since", type=datetime.fromisoformat, metavar="DATE", help="e.g. 2026-05-01 (default: the last 7 days of the logs)")
    p_dri.add_argument("--runs-dir", default="runs")
    p_dri.add_argument("--check", action="store_true", help="exit with 1 when something changed (for a scheduled job)")

    p_cmp = sub.add_parser("compare", help="pick the better of two candidates' answers without seeing which is which")
    p_cmp.add_argument("a", help="JSONL file with id, input, output")
    p_cmp.add_argument("b", help="the other candidate's answers to the same ids")
    p_cmp.add_argument("--runs-dir", default="runs", help="where choices are saved (record ids only, no texts)")
    p_cmp.add_argument("--report", action="store_true", help="only print the result so far")

    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):  # piped on Korean Windows it is cp949, which has no emoji: print "?" instead of stopping
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
            # Git Bash reads UTF-8. PowerShell and cmd read the code page, so there Python's own choice is right.
            if os.environ.get("MSYSTEM") and not {"PYTHONIOENCODING", "PYTHONUTF8"} & set(os.environ):
                stream.reconfigure(encoding="utf-8")
    if args.cmd == "demo":
        from .demo import run_demo

        run_demo(registry=None if args.no_save else RunRegistry(args.runs_dir))
    elif args.cmd == "schema":
        from .schema import json_schema

        json.dump(json_schema(), sys.stdout, ensure_ascii=False, indent=2)
        print()
    elif args.cmd == "runs":
        for run_id in RunRegistry(args.runs_dir).list():
            print(run_id)
    elif args.cmd == "diff":
        from .diff import format_diff

        try:
            print(format_diff(*(RunRegistry(args.runs_dir).load(x) for x in (args.a, args.b))))
        except OSError as e:
            parser.error(f"no such run: {e.filename}")
    elif args.cmd == "generate":
        from .agent import load_agent
        from .clients import make_client
        from .generate import generate, pairs

        out = Path(args.out or Path(args.agent).with_suffix(".eval.jsonl"))
        try:
            if out.exists():
                raise ValueError(f"{out} exists; choose another --out")
            if args.n is not None and args.n < 1:
                raise ValueError("--n must be at least 1")
            spec = load_agent(args.agent)
            rows = generate(spec, make_client(args.client, max_tokens=8000), args.n)
        except (OSError, ValueError, RuntimeError, ImportError) as e:
            parser.error(str(e))
        with out.open("w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        print(f"{len(rows)} messages written to {out}")
        if spec.labels and args.n and len(rows) > args.n:
            print(f"more than {args.n}, because every label gets the same number")
        if spec.multiple and (left_out := [p for p in pairs(spec) if all(r["expected"] != p for r in rows)]):
            print(f"the model wrote nothing for: {'; '.join(left_out)}. If real messages need these together, add some by hand")
        if spec.labels:
            counts = {x: sum(x in spec.split(r["expected"]) for r in rows) for x in spec.labels}
            short = [x for x, k in counts.items() if k < max(counts.values())] if not spec.multiple else [x for x, k in counts.items() if not k]
            if short:
                print(f"fewer than the others for: {', '.join(f'{x} ({counts[x]} of {max(counts.values())})' for x in short)}. Add some by hand, or generate again")
            print("Use it to drop clearly worse candidates. Its accuracy numbers are not real ones.")
    elif args.cmd == "label":
        from .agent import load_agent
        from .label import Labeling, format_result, run

        try:
            labeling = Labeling(load_agent(args.agent), args.inputs, args.n, args.runs_dir, args.by)
        except (OSError, ValueError) as e:
            parser.error(str(e))
        if not args.report:
            run(labeling)
        labeling.write_gold()
        print(format_result(labeling.result()))
    elif args.cmd == "score":
        from .agent import load_agent
        from .score import format_misses, format_result, make_candidate, score

        try:
            spec = load_agent(args.agent)
            if args.misses and not spec.labels:
                raise ValueError("--misses needs labels; free text has no wrong answers to list")
            result = score(spec, args.inputs, [make_candidate(c, spec) for c in args.candidates], args.gold, args.runs_dir)
        except (OSError, ValueError, RuntimeError, ImportError) as e:
            parser.error(str(e))
        print(format_result(result))
        if args.misses:
            print(format_misses(result, args.inputs))
    elif args.cmd == "audit":
        from .agent import load_agent
        from .gate import Audit, format_result, run, save
        from .score import make_candidate

        try:
            spec = load_agent(args.agent)
            audit = Audit(spec, args.logs, [make_candidate(c, spec) for c in args.candidates], args.n, args.gold, args.runs_dir)
            if not (args.report or args.check):
                run(audit)
            m = save(audit)
        except (OSError, ValueError, RuntimeError, ImportError, AttributeError) as e:
            parser.error(str(e))
        print(format_result(m, audit.no_reply))
        if args.check:
            return int(any(r["decision"] != "pass" for r in m["results"].values()))
    elif args.cmd == "ab":
        from .ab import compare_served, format_result
        from .agent import load_agent

        try:
            m = compare_served(load_agent(args.agent), args.logs, args.old, args.new, args.share)
        except (OSError, ValueError, ImportError, AttributeError) as e:
            parser.error(str(e))
        RunRegistry(args.runs_dir).save(m)
        print(format_result(m))
        if args.check:
            return int(m["results"]["difference"]["decision"] not in ("better", "pass"))
    elif args.cmd == "drift":
        from .agent import load_agent
        from .drift import drift, format_result

        try:
            m = drift(load_agent(args.agent), args.logs, args.since)
        except (OSError, ValueError, TypeError, ImportError, AttributeError) as e:
            parser.error(str(e))
        RunRegistry(args.runs_dir).save(m)
        print(format_result(m))
        if args.check:
            return int(any(r["changed"] for r in m["results"].values()))
    elif args.cmd == "compare":
        from .compare import Comparison, format_result, run

        try:
            comparison = Comparison(args.a, args.b, args.runs_dir)
        except (OSError, ValueError) as e:
            parser.error(str(e))
        if not args.report:
            run(comparison)
        print(format_result(comparison.result()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
