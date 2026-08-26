#!/usr/bin/env python3
"""Frozen current-split Phase17 proper-score shortlist evaluator.

Forecasts are fully loaded, hash-checked, and layout-checked before the legacy
dataset loader is imported or called.  The current split is exploratory: all
57 test events have been inspected in earlier dissertation phases.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from npe_oddrin.eval17 import (  # noqa: E402
    BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED, PPC_SEED,
    bank_chunk_manifest, build_bank_standardization, compare_scores, file_sha256,
    load_forecast_artifact, monte_carlo_gate, observations_from_events,
    paired_event_bootstrap, same_law_joint_ppc, shortlist_decision,
    validate_forecast_bank_manifest, validate_forecast_pair,
    validate_standardization_bank,
)


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n"); stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, path)


def production(args) -> dict:
    # This complete validation deliberately precedes importing the outcome
    # loader.  A malformed/stale forecast therefore cannot unlock test data.
    candidate = load_forecast_artifact(args.candidate_meta, role="candidate")
    reference = load_forecast_artifact(args.reference_meta, role="reference")
    validate_forecast_pair(candidate, reference)
    bank_manifest = bank_chunk_manifest(args.standardization_bank)
    validate_forecast_bank_manifest(bank_manifest, (candidate, reference))

    from npe_oddrin.data import load_events_cached
    events = load_events_cached()
    observations = observations_from_events(events, candidate.layout)
    standardization = build_bank_standardization(
        args.standardization_bank, candidate.layout, observations,
        manifest=bank_manifest)
    validate_standardization_bank(standardization, (candidate, reference))
    comparison = compare_scores(candidate, reference, observations,
                                standardization)
    bootstrap = paired_event_bootstrap(
        comparison, seed=BOOTSTRAP_SEED, replicates=BOOTSTRAP_REPLICATES)
    mc_gate = monte_carlo_gate(candidate, reference, observations,
                               standardization, comparison)
    candidate_ppc = same_law_joint_ppc(
        candidate, observations, standardization, seed=PPC_SEED)
    reference_ppc = same_law_joint_ppc(
        reference, observations, standardization, seed=PPC_SEED + 1)
    decision = shortlist_decision(bootstrap, mc_gate, candidate_ppc)
    root = Path(__file__).resolve().parent.parent
    sources = {
        "eval17_sha256": file_sha256(root / "npe_oddrin/eval17.py"),
        "phase17_evaluate_sha256": file_sha256(Path(__file__).resolve()),
    }
    event_score_rows = []
    metric_names = tuple(comparison["delta"])
    for local, global_index in enumerate(observations.test_event_global):
        row = {"test_event_local": local,
               "global_event_index": int(global_index),
               "event_id": int(candidate.layout["event_ids"][global_index])}
        for metric_name in metric_names:
            for root_name in ("candidate", "reference", "delta"):
                value = float(comparison[root_name][metric_name][local])
                row[f"{root_name}_{metric_name}"] = (
                    value if value == value else None)
        event_score_rows.append(row)
    report = {
        "schema": "phase17-current-split-evaluation-v1",
        "scope": "exploratory current 113/57 split; not pristine confirmation",
        "candidate": {
            "label": candidate.label, "metadata_path": str(candidate.metadata_path),
            "metadata_sha256": candidate.metadata_sha256,
            "counts_path": str(candidate.count_path),
            "counts_sha256": candidate.count_sha256},
        "reference": {
            "label": reference.label, "metadata_path": str(reference.metadata_path),
            "metadata_sha256": reference.metadata_sha256,
            "counts_path": str(reference.count_path),
            "counts_sha256": reference.count_sha256},
        "layout_sha256": candidate.layout_sha256,
        "forecasts_validated_before_test_outcomes_loaded": True,
        "raw_integer_joint_counts_used": True,
        "equal_ensemble_protocol": "2 independent replicates x 2048 draws",
        "structurally_empty_polygons_excluded": True,
        "score_definition": {
            "scale": "log(count+10)", "twcrps_threshold_count": 100,
            "C": "0.5 total CRPS + 0.5 within-event nonempty polygon mean CRPS",
            "T": "same aggregation of proper twCRPS@100",
            "Z": "same aggregation of Brier(Y=0)",
            "S": "C + T + 0.25 Z",
            "dependence": ("CRPS of within-event zero fraction and p=0.5 "
                           "equal-pair variogram on four bank-standardized summaries")},
        "standardization": standardization.provenance,
        "paired_event_bootstrap": bootstrap,
        "event_score_rows": event_score_rows,
        "monte_carlo_gate": mc_gate,
        "candidate_same_law_joint_ppc": candidate_ppc,
        "reference_same_law_joint_ppc_diagnostic": reference_ppc,
        "shortlist_decision": decision,
        "outcome_selected_tail_metrics_used_for_decision": False,
        "tail_gate": "proper twCRPS@100 over every heldout unit",
        "sources": sources,
    }
    _atomic_json(args.output, report)
    result = {"report": str(args.output.resolve()),
              "report_sha256": file_sha256(args.output),
              "shortlist_passed": decision["passed"]}
    print(json.dumps(result, indent=2))
    if not decision["passed"]:
        raise RuntimeError(
            f"Phase17 shortlist gate failed closed; inspect {args.output}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-meta", type=Path)
    parser.add_argument("--reference-meta", type=Path)
    parser.add_argument("--standardization-bank", type=Path,
                        default=Path("cache/simbank_t"))
    parser.add_argument("--output", type=Path,
                        default=Path("outputs/phase17_current_split_gate.json"))
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        import unittest
        suite = unittest.defaultTestLoader.discover(
            str(Path(__file__).resolve().parents[1] / "tests"),
            pattern="test_eval17.py")
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        raise SystemExit(0 if result.wasSuccessful() else 1)
    if args.candidate_meta is None or args.reference_meta is None:
        parser.error("--candidate-meta and --reference-meta are required")
    production(args)


if __name__ == "__main__":
    main()
