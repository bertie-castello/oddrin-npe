#!/usr/bin/env python3
"""Execute a Python entry point after initializing reproducible RNG state.

This is an internal launcher used by the model registry. Historical scripts
were written at different times and do not all initialize Python, NumPy and
Torch consistently. Running them through this small boundary makes the seed in
``run.json`` effective without duplicating seed boilerplate throughout frozen
experiment implementations.
"""

from __future__ import annotations

import argparse
import os
import random
import runpy
import sys
from pathlib import Path

import numpy as np
import torch


def seed_process(seed: int) -> None:
    """Initialize process-global RNGs and deterministic backend preferences."""
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("script", type=Path)
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)

    script = args.script.resolve()
    if not script.is_file():
        raise SystemExit(f"Python entry point does not exist: {script}")
    arguments = list(args.arguments)
    if arguments[:1] == ["--"]:
        arguments = arguments[1:]

    # PYTHONHASHSEED must be present before interpreter startup to control
    # ``hash()``. The parent runner sets it; fail closed if this boundary is
    # invoked incorrectly rather than recording a seed that was only partial.
    if os.environ.get("PYTHONHASHSEED") != str(args.seed):
        raise SystemExit(
            "PYTHONHASHSEED must equal --seed before starting the interpreter"
        )
    seed_process(args.seed)
    sys.argv = [str(script), *arguments]
    sys.path.insert(0, str(script.parent))
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
