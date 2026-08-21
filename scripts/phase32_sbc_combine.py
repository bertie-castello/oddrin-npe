#!/usr/bin/env python3
"""Combine independent Phase-32 Gaussian SBC replications."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from npe_oddrin.config import OUTPUT_DIR, PARAM_NAMES
from npe_oddrin.priors import Prior
from npe_oddrin.sbc32 import SCHEMA, diagnostics, plot_rank_ecdfs


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(8 << 20):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path,
                        default=OUTPUT_DIR / "phase32_sbc_gaussian_clean_s31_combined")
    parser.add_argument("--prior-reference-seed", type=int, default=39_000_079)
    parser.add_argument("--prior-reference-draws", type=int, default=100_000)
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args()
    if len(args.raw) < 2:
        raise SystemExit("at least two independent raw SBC artifacts are required")

    items = []
    seen_seed_sets = set()
    checkpoint = None
    for path in args.raw:
        item = torch.load(path, weights_only=True)
        if item.get("schema") != SCHEMA:
            raise RuntimeError(f"unexpected SBC schema in {path}")
        if checkpoint is None:
            checkpoint = item["checkpoint_sha256"]
        if item["checkpoint_sha256"] != checkpoint:
            raise RuntimeError("SBC replications use different checkpoints")
        seed_key = tuple(sorted((str(key), int(value))
                                for key, value in item["seeds"].items()))
        if seed_key in seen_seed_sets:
            raise RuntimeError("duplicate SBC seed set")
        seen_seed_sets.add(seed_key)
        posterior = item["posterior"]
        truth = item["theta_true"]
        ranks = item["randomized_normalized_ranks"]
        if posterior.ndim != 3 or posterior.shape[2] != 12 \
                or truth.shape != (posterior.shape[0], 12) \
                or ranks.shape != truth.shape:
            raise RuntimeError(f"invalid SBC tensor layout in {path}")
        if not bool(torch.isfinite(posterior).all()) \
                or not bool(torch.isfinite(truth).all()) \
                or not bool(torch.isfinite(ranks).all()):
            raise RuntimeError(f"nonfinite SBC tensor in {path}")
        items.append((path, item))
    draws = {int(item["posterior"].shape[1]) for _, item in items}
    if len(draws) != 1:
        raise RuntimeError("SBC replications have unequal posterior draw counts")

    posterior = torch.cat([item["posterior"] for _, item in items], dim=0)
    truth = torch.cat([item["theta_true"] for _, item in items], dim=0)
    ranks = torch.cat(
        [item["randomized_normalized_ranks"] for _, item in items], dim=0)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(args.prior_reference_seed)
        prior_reference = Prior().sample(args.prior_reference_draws)
    result = diagnostics(ranks, posterior, truth, prior_reference,
                         PARAM_NAMES, alpha=args.alpha)
    result["calibration_gate"] = {
        "criterion": "every parameter ECDF lies inside the 95% familywise DKW band",
        "passed": result["all_parameters_inside_familywise_dkw_band"],
        "note": "finite simulation diagnostic, not proof of calibration or real-data fit",
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_paths = plot_rank_ecdfs(
        ranks, result, args.output_dir,
        stem="phase32_gaussian_sbc_combined_ecdf")
    source_rows = []
    for path, item in items:
        source_rows.append({
            "path": str(path.resolve()),
            "sha256": _sha(path),
            "n_sbc": int(item["posterior"].shape[0]),
            "n_posterior": int(item["posterior"].shape[1]),
            "seeds": item["seeds"],
        })
    rank_path = args.output_dir / "phase32_gaussian_sbc_combined_ranks.pt"
    torch.save({
        "schema": "phase32-gaussian-sbc-combined-v1",
        "checkpoint_sha256": checkpoint,
        "theta_true": truth,
        "randomized_normalized_ranks": ranks,
        "source_raw_sha256": [row["sha256"] for row in source_rows],
    }, rank_path)
    report = {
        "schema": "phase32-gaussian-sbc-combined-v1",
        "checkpoint_sha256": checkpoint,
        "sources": source_rows,
        "combined_n_sbc": int(len(truth)),
        "posterior_draws_per_observation": int(next(iter(draws))),
        "diagnostics": result,
        "combined_rank_artifact": {
            "path": str(rank_path.resolve()), "sha256": _sha(rank_path)},
        "plots": [{"path": str(path.resolve()), "sha256": _sha(path)}
                  for path in plot_paths],
        "source_hashes": {
            "scripts/phase32_sbc_combine.py": _sha(Path(__file__)),
            "npe_oddrin/sbc32.py": _sha(
                Path(__file__).resolve().parent.parent / "npe_oddrin" / "sbc32.py"),
        },
    }
    report_path = args.output_dir / "phase32_gaussian_sbc_combined_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(json.dumps({
        "report": str(report_path),
        "combined_plot": str(plot_paths[-1]),
        "n_sbc": len(truth),
        "calibration_passed": result["calibration_gate"]["passed"],
        "aggregate_coverage": result["aggregate_coverage"],
        "bonferroni_minimum_cvm_p": result["bonferroni_minimum_cvm_p"],
    }, indent=2))


if __name__ == "__main__":
    main()
