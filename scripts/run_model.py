#!/usr/bin/env python3
"""Consistent local/CUDA launcher for registered model iterations.

Examples
--------
``python scripts/run_model.py --list``
``python scripts/run_model.py student_t_npe --device cpu --stage all``
``python scripts/run_model.py multivariate_gaussian --device cuda --stage bank``
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from shared.model_registry import get_model, load_registry, model_output_dir  # noqa: E402
from shared.config import (  # noqa: E402
    ABCSMC_FILE, ARTIFACT_DIR, CACHE_DIR, DATA_DIR, OUTPUT_DIR, PROJECT_ROOT,
)


def _device(requested: str) -> tuple[str, str]:
    if requested != "auto":
        return requested, requested
    import torch

    if torch.cuda.is_available():
        return "cuda", "cuda"
    train = "mps" if torch.backends.mps.is_available() else "cpu"
    return "cpu", train


def _format_command(command: list[str], values: dict[str, object]) -> list[str]:
    return [part.format(**values) for part in command]


def _print_models() -> None:
    models = load_registry()["models"]
    widths = (
        max(len(model["id"]) for model in models),
        max(len(model["scope"]) for model in models),
        max(len(model["status"]) for model in models),
    )
    for model in models:
        runnable = ",".join(sorted(model.get("commands", {}))) or "metrics-only"
        print(
            f"{model['id']:<{widths[0]}}  {model['scope']:<{widths[1]}}  "
            f"{model['status']:<{widths[2]}}  {runnable:<18}  {model['label']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", help="stable id from configs/models.json")
    parser.add_argument("--list", action="store_true", help="list all registered models")
    parser.add_argument("--stage", default="all", help="registered stage (default: all)")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--python", default=sys.executable, help="Python executable")
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--budget", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args, extra = parser.parse_known_args()

    if args.list or args.model is None:
        _print_models()
        return

    model = get_model(args.model)
    commands = model.get("commands", {}).get(args.stage)
    if not commands:
        available = ", ".join(sorted(model.get("commands", {}))) or "none"
        raise SystemExit(
            f"{args.model!r} has no {args.stage!r} runner; registered stages: {available}. "
            "Its preserved artifacts remain available through the output catalog."
        )

    sim_device, train_device = _device(args.device)
    budget = args.budget or int(model.get("simulation_budget") or 61440)
    values = {
        "python": str(Path(args.python).expanduser()),
        "budget": budget,
        "seed": args.seed,
        "sim_device": sim_device,
        "train_device": train_device,
    }
    rendered = [_format_command(command, values) for command in commands]
    extra = list(extra)
    if extra and extra[0] == "--":
        extra = extra[1:]
    if extra:
        rendered[-1].extend(extra)

    if args.dry_run:
        print(f"model={args.model} sim_device={sim_device} train_device={train_device}")
        for command in rendered:
            print(shlex.join(command))
        return

    # Most modern scripts honor ODDRIN_OUTPUT_DIR and write into the model's
    # isolated raw directory. A small set of frozen phase-31 wrappers performs
    # explicit cross-run checks against the historical flat output directory;
    # the registry marks those runners so their provenance checks still work.
    run_root = (
        model_output_dir(args.model) / "raw"
        if model.get("isolated_output", True)
        else OUTPUT_DIR
    )
    log_root = model_output_dir(args.model) / "logs"
    run_root.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_path = log_root / f"{args.stage}_{stamp}.log"

    env = os.environ.copy()
    env.update({
        "ODDRIN_PROJECT_ROOT": str(PROJECT_ROOT),
        "ODDRIN_DATA_DIR": str(DATA_DIR),
        "ODDRIN_ARTIFACT_DIR": str(ARTIFACT_DIR),
        "ODDRIN_CACHE_DIR": str(CACHE_DIR),
        "ODDRIN_OUTPUT_DIR": str(run_root),
        "ODDRIN_ABCSMC_FILE": str(ABCSMC_FILE),
        "ODDRIN_SIM_DEVICE": sim_device,
        "ODDRIN_TRAIN_DEVICE": train_device,
        "PY": values["python"],
        "PYTHONUNBUFFERED": "1",
    })

    with log_path.open("w", encoding="utf-8") as log:
        for command in rendered:
            heading = f"$ {shlex.join(command)}\n"
            print(heading, end="")
            log.write(heading)
            log.flush()
            process = subprocess.Popen(
                command,
                cwd=ROOT,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="")
                log.write(line)
            returncode = process.wait()
            if returncode:
                raise SystemExit(
                    f"command failed with exit code {returncode}; log retained at {log_path}"
                )

    subprocess.run(
        [sys.executable, "scripts/organize_outputs.py", "--models", args.model],
        cwd=ROOT,
        check=True,
    )
    print(f"completed {args.model!r}; log: {log_path}")


if __name__ == "__main__":
    main()
