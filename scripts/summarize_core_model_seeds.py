#!/usr/bin/env python3
"""Aggregate completed core-model seeds and score equal-weight ensembles."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from oddrin_npe.benchmarks.multiseed import write_multiseed_summary  # noqa: E402
from oddrin_npe.core.config import OUTPUT_DIR  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seed-roots",
        nargs="+",
        type=Path,
        default=[
            OUTPUT_DIR / "benchmarks" / f"core_models_seed{seed}"
            for seed in range(3)
        ],
    )
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--no-publish", action="store_true")
    args = parser.parse_args()
    frame = write_multiseed_summary(
        args.seed_roots,
        output_root=args.output_root,
        publish=not args.no_publish,
    )
    columns = [
        "result_type",
        "model_id",
        "encoder",
        "bank_size",
        "seed_list",
        "mortality_event_crps",
        "mortality_polygon_crps",
    ]
    print(frame[columns].to_string(index=False))


if __name__ == "__main__":
    main()
