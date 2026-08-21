#!/usr/bin/env python3
"""Read-only progress and completion audit for frozen Phase21 v3."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from npe_oddrin.config import CACHE_DIR, OUTPUT_DIR
from npe_oddrin.phase21_audit import (
    AuditError, audit_aggregate, audit_forecasts, audit_scores_exact,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PLAN = OUTPUT_DIR / "phase21_crosssplit_plan_v3.json"
DEFAULT_AGGREGATE = OUTPUT_DIR / "phase21_crosssplit_aggregate_v3.json"


def _arguments(command: argparse.ArgumentParser) -> None:
    command.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    command.add_argument("--root", type=Path, default=ROOT)
    command.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    command.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    command.add_argument("--aggregate", type=Path, default=DEFAULT_AGGREGATE)


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(description=__doc__)
    sub = top.add_subparsers(dest="command", required=True)
    for name in ("progress", "forecast", "aggregate"):
        command = sub.add_parser(name)
        _arguments(command)
    scores = sub.add_parser("scores")
    _arguments(scores)
    scores.add_argument("--student-bank", type=Path,
                        default=CACHE_DIR / "simbank_t")
    scores.add_argument("--allow-outcomes", action="store_true",
                        help="explicitly authorize heldout outcome loading")
    complete = sub.add_parser("complete")
    _arguments(complete)
    complete.add_argument("--student-bank", type=Path,
                          default=CACHE_DIR / "simbank_t")
    complete.add_argument("--allow-outcomes", action="store_true",
                          help="explicitly authorize heldout outcome loading")
    return top


def main() -> None:
    args = parser().parse_args()
    common = dict(plan_path=args.plan, root=args.root,
                  output_dir=args.output_dir, cache_dir=args.cache_dir,
                  aggregate_path=args.aggregate)
    try:
        if args.command in ("progress", "forecast"):
            result = audit_forecasts(stage=args.command, **common)
        elif args.command == "scores":
            result = audit_scores_exact(
                allow_outcomes=args.allow_outcomes,
                student_bank=args.student_bank, **common)
        elif args.command == "aggregate":
            result = audit_aggregate(**common)
        else:
            score = audit_scores_exact(
                allow_outcomes=args.allow_outcomes,
                student_bank=args.student_bank, **common)
            aggregate = audit_aggregate(**common)
            result = {"schema": "phase21-completion-audit-v1",
                      "mode": "complete", "score_audit": score,
                      "aggregate_audit": aggregate, "passed": True}
    except (AuditError, FileNotFoundError, ValueError) as error:
        print(json.dumps({"schema": "phase21-completion-audit-v1",
                          "mode": args.command, "passed": False,
                          "error": str(error)}, indent=2), file=sys.stderr)
        raise SystemExit(2)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
