"""Command-line interface for the ODDRIN NPE companion package."""

from __future__ import annotations

import argparse
import sys

from .models import CORE_MODELS
from .modifications import MODIFICATIONS
from .strategies import STRATEGIES


def _list_items(kind: str) -> None:
    if kind == "models":
        rows = ((key, item.scope, item.label) for key, item in CORE_MODELS.items())
    elif kind == "modifications":
        rows = ((key, item.mechanism, item.label) for key, item in MODIFICATIONS.items())
    else:
        rows = (
            (key, "robust" if item.robust_to_misspecification else "standard", item.label)
            for key, item in STRATEGIES.items()
        )
    rows = list(rows)
    width = max(len(row[0]) for row in rows)
    for item_id, group, label in rows:
        print(f"{item_id:<{width}}  {group:<14}  {label}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="oddrin-npe", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    list_parser = sub.add_parser("list", help="list public package components")
    list_parser.add_argument(
        "kind", choices=("models", "modifications", "strategies"), nargs="?", default="models"
    )
    sub.add_parser("run", help="run a registered model pipeline")
    return parser


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "run":
        from .pipelines.runner import main as run_main

        run_main(argv[1:])
        return
    args = build_parser().parse_args(argv)
    if args.command == "list":
        _list_items(args.kind)


if __name__ == "__main__":
    main()
