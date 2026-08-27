#!/usr/bin/env python3
"""Run the controlled core-model/encoder/bank-size benchmark.

The default seed-0 suite covers both univariate error laws and both
multivariate error laws. Multivariate encoders are compared at 61,440 and
245,760 simulations; Student-t is additionally fitted at 524,288 (>500k).
Completed run directories are skipped, so the command is safely resumable.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from oddrin_npe.benchmarks.core_models import (  # noqa: E402
    BOTTLENECK_RUNS,
    CONFIRMATORY_RUNS,
    DEFAULT_RUNS,
    IMPACT_TAIL_RUNS,
    run_benchmark,
    write_summary,
)
from oddrin_npe.core.config import OUTPUT_DIR  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--bank-root", type=Path, default=None)
    parser.add_argument("--sim-device", default="cpu")
    parser.add_argument("--train-device", default=None)
    parser.add_argument("--epochs", type=int, default=350)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--posterior-draws", type=int, default=2_000)
    parser.add_argument("--predictive-draws", type=int, default=1_000)
    parser.add_argument("--models", nargs="*", default=[])
    parser.add_argument("--encoders", nargs="*", default=[])
    parser.add_argument("--bank-sizes", nargs="*", type=int, default=[])
    profiles = parser.add_mutually_exclusive_group()
    profiles.add_argument(
        "--confirmatory",
        action="store_true",
        help="run only the four predeclared multi-seed follow-up configurations",
    )
    profiles.add_argument(
        "--bottleneck-sweep",
        action="store_true",
        help="run the seed-level pooled Gaussian context-width ablation",
    )
    profiles.add_argument(
        "--impact-specific-tails",
        action="store_true",
        help="run pooled multivariate Student-t with one tail index per impact",
    )
    parser.add_argument("--no-abc", action="store_true")
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    output_root = args.output_root or (
        OUTPUT_DIR / "benchmarks" / f"core_models_seed{args.seed}"
    )
    if args.summary_only:
        frame = write_summary(output_root)
        print(frame.to_string(index=False))
        return
    if args.confirmatory:
        candidate_runs = CONFIRMATORY_RUNS
    elif args.bottleneck_sweep:
        candidate_runs = BOTTLENECK_RUNS
    elif args.impact_specific_tails:
        candidate_runs = IMPACT_TAIL_RUNS
    else:
        candidate_runs = DEFAULT_RUNS
    runs = tuple(
        run for run in candidate_runs
        if (not args.models or run.model_id in args.models)
        and (not args.encoders or run.encoder in args.encoders)
        and (not args.bank_sizes or run.bank_size in args.bank_sizes)
    )
    if not runs:
        raise SystemExit("the requested filters select no benchmark runs")
    frame = run_benchmark(
        trial_seed=args.seed, output_root=output_root, runs=runs,
        bank_root=args.bank_root, sim_device=args.sim_device,
        train_device=args.train_device, max_epochs=args.epochs,
        patience=args.patience, batch_size=args.batch_size,
        posterior_draws=args.posterior_draws,
        predictive_draws=args.predictive_draws,
        include_abc=not args.no_abc, force=args.force,
    )
    print(frame[[
        "model_id", "encoder", "context_dim", "bank_size",
        "mortality_event_crps", "mortality_polygon_crps",
    ]].to_string(index=False))


if __name__ == "__main__":
    main()
