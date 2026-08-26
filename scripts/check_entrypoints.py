#!/usr/bin/env python3
"""Initialize every registered implementation without starting model training.

Python entry points are invoked with ``--help`` through the same deterministic
launcher used by ``oddrin-npe run``. Shell entry points are syntax checked. The
check catches stale imports, renamed modules, and malformed launchers while
remaining safe to run on a laptop and in source-only CI checkouts.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
REGISTRY = ROOT / "configs" / "models.json"
SEED = 90210


def registered_targets() -> list[Path]:
    registry = json.loads(REGISTRY.read_text())
    relative_targets: set[str] = set()
    for model in registry["models"]:
        if implementation := model.get("implementation"):
            relative_targets.add(implementation)
        for commands in model.get("commands", {}).values():
            for command in commands:
                relative_targets.update(
                    token
                    for token in command
                    if isinstance(token, str) and token.endswith((".py", ".sh", ".R"))
                )
    return [ROOT / target for target in sorted(relative_targets)]


def _check(target: Path, timeout: float) -> tuple[bool, str]:
    if not target.is_file():
        return False, "target does not exist"
    relative = target.relative_to(ROOT)
    environment = os.environ.copy()
    environment["PYTHONHASHSEED"] = str(SEED)
    if target.suffix == ".py":
        command = [
            sys.executable,
            str(ROOT / "scripts" / "execute_reproducibly.py"),
            "--seed",
            str(SEED),
            "--",
            str(relative),
            "--help",
        ]
    elif target.suffix == ".sh":
        command = ["bash", "-n", str(relative)]
    else:
        command = [
            "Rscript",
            "-e",
            f"parse(file={json.dumps(str(relative))})",
        ]
    try:
        process = subprocess.run(
            command,
            cwd=ROOT,
            env=environment,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
        )
    except FileNotFoundError as exc:
        return False, str(exc)
    except subprocess.TimeoutExpired:
        return False, f"initialization exceeded {timeout:g} seconds"
    output = process.stdout.strip()
    if process.returncode:
        return False, output[-4000:] or f"exit code {process.returncode}"
    return True, ""


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=float, default=30.0, help="seconds per target")
    args = parser.parse_args(argv)

    failures = []
    targets = registered_targets()
    for target in targets:
        ok, detail = _check(target, args.timeout)
        relative = target.relative_to(ROOT)
        print(f"{'PASS' if ok else 'FAIL'}  {relative}", flush=True)
        if not ok:
            failures.append((str(relative), detail))

    if failures:
        for target, detail in failures:
            print(f"\n--- {target} ---\n{detail}")
        raise SystemExit(
            f"entry-point initialization failed for {len(failures)}/{len(targets)} targets"
        )
    print(f"entry-point initialization passed for {len(targets)} registered targets")


if __name__ == "__main__":
    main()
