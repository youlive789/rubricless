"""Command line: `rubricless demo`, `schema`, `runs`, `compare`."""
from __future__ import annotations

import argparse
import json
import sys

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

    p_cmp = sub.add_parser("compare", help="pick the better of two candidates' answers without seeing which is which")
    p_cmp.add_argument("a", help="JSONL file with id, input, output")
    p_cmp.add_argument("b", help="the other candidate's answers to the same ids")
    p_cmp.add_argument("--runs-dir", default="runs", help="where choices are saved (record ids only, no texts)")
    p_cmp.add_argument("--report", action="store_true", help="only print the result so far")

    args = parser.parse_args(argv)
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
