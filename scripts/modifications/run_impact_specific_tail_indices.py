#!/usr/bin/env python3
"""Run pooled joint Student-t NPE with one tail index per impact."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.benchmark_core_models import main  # noqa: E402


if __name__ == "__main__":
    main(["--impact-specific-tails", *sys.argv[1:]])
