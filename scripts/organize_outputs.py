#!/usr/bin/env python3
"""Build model-centric, categorized views over preserved project artifacts.

The views use relative symbolic links: no trained model, simulation, log, or
plot is copied or deleted.  ``outputs/artifact_index.csv`` is the authoritative
map from every view entry back to its original artifact.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from oddrin_npe.core.config import (  # noqa: E402
    ARTIFACT_DIR,
    CACHE_DIR,
    MODEL_OUTPUT_DIR,
    OUTPUT_DIR,
)
from oddrin_npe.core.model_registry import load_registry, model_output_dir  # noqa: E402


CATEGORIES = (
    "plots", "logs", "metrics", "metadata", "posteriors", "predictions",
    "checkpoints", "simulations", "data", "other",
)


def category(path: Path) -> str:
    name = path.name.lower()
    suffix = path.suffix.lower()
    parts = {part.lower() for part in path.parts}
    if suffix in {".png", ".pdf", ".svg", ".jpg", ".jpeg"}:
        return "plots"
    if suffix == ".log" or name.startswith("log_") or name.endswith("_log.txt"):
        return "logs"
    if "simbank" in name or "simbank" in parts or "predictive_counts" in name:
        return "simulations"
    if "posterior" in name:
        return "posteriors"
    if "predictive" in name or "forecast" in name:
        return "predictions"
    if "cache" in parts and suffix in {".pt", ".pth", ".ckpt", ".npz"}:
        return "checkpoints"
    if any(token in name for token in (
        "metric", "score", "audit", "gate", "comparison", "summary",
        "coverage", "profile", "ppc", "sbc",
    )):
        return "metrics"
    if any(token in name for token in ("meta", "manifest", "bank", "plan", "registry")):
        return "metadata"
    if suffix in {".csv", ".json", ".parquet", ".feather", ".npy", ".npz", ".pt"}:
        return "data"
    return "other"


def source_files() -> list[Path]:
    files: list[Path] = []
    output = OUTPUT_DIR
    for path in output.rglob("*"):
        if not path.is_file() or path.is_symlink():
            continue
        rel = path.relative_to(output)
        if rel.parts and rel.parts[0] in {"models", "comparison"}:
            continue
        files.append(path)
    for cache in (CACHE_DIR, ARTIFACT_DIR / "cache" / "cuda"):
        if cache.exists():
            files.extend(path for path in cache.rglob("*") if path.is_file())
    for raw in MODEL_OUTPUT_DIR.glob("*/raw"):
        files.extend(path for path in raw.rglob("*") if path.is_file())
    for run_artifacts in MODEL_OUTPUT_DIR.glob("*/runs/*/artifacts"):
        files.extend(path for path in run_artifacts.rglob("*") if path.is_file())
    return sorted(set(files))


def matching_models(path: Path, models: list[dict]) -> list[dict]:
    name = path.name.lower()
    matches: list[tuple[int, dict]] = []
    for model in models:
        aliases = [str(value).lower() for value in model.get("artifact_aliases", [])]
        lengths = [len(alias) for alias in aliases if alias and alias in name]
        if lengths:
            matches.append((max(lengths), model))
    if not matches:
        return []
    # Prefer the most specific alias so, for example, ``npe_multi_245k`` does
    # not also land in the broader ``npe_multi`` view.
    longest = max(length for length, _ in matches)
    return [model for length, model in matches if length == longest]


def _destination(directory: Path, source: Path) -> Path:
    destination = directory / source.name
    if not destination.exists() and not destination.is_symlink():
        return destination
    if destination.is_symlink() and destination.resolve() == source.resolve():
        return destination

    # More than two sources can legitimately share a basename (for example a
    # local run, a CUDA run, and archived copies of each).  ``local``/``cuda``
    # alone therefore is not unique.  Derive a readable parent-path tag and
    # fall back to a stable path digest if even that candidate is occupied.
    try:
        relative = source.relative_to(ROOT)
    except ValueError:
        relative = source
    parent_parts = relative.parent.parts[-2:] or ("source",)
    source_tag = "__".join(
        "".join(character if character.isalnum() else "_" for character in part)
        for part in parent_parts
    )
    destination = directory / f"{source.stem}__{source_tag}{source.suffix}"
    if not destination.exists() and not destination.is_symlink():
        return destination
    if destination.is_symlink() and destination.resolve() == source.resolve():
        return destination
    digest = hashlib.sha256(relative.as_posix().encode()).hexdigest()[:10]
    return directory / f"{source.stem}__{source_tag}__{digest}{source.suffix}"


def _source_label(source: Path) -> str:
    for base, prefix in (
        (ROOT, Path()),
        (OUTPUT_DIR, Path("outputs")),
        (ARTIFACT_DIR, Path("artifacts")),
    ):
        try:
            return str(prefix / source.relative_to(base))
        except ValueError:
            continue
    return str(source)


def _write_model_readme(model: dict, counts: dict[str, int]) -> None:
    directory = model_output_dir(model["id"])
    lines = [
        f"# {model['label']}", "",
        f"- Stable id: `{model['id']}`",
        f"- Scope: `{model['scope']}`",
        f"- Family: `{model['family']}`",
        f"- Scientific status: `{model['status']}`",
        f"- Parameters: `{model.get('n_parameters', 'not recorded')}`",
        f"- Simulation budget: `{model.get('simulation_budget', 'not recorded')}`",
        "",
        "This directory is a categorized view over preserved artifacts. Files in",
        "the category folders are relative symlinks; original files are not copied",
        "or removed. New runs write to `runs/<run-id>/artifacts/` and are",
        "catalogued here afterwards with a sibling `run.json` manifest.",
        "",
        "## Standardized results", "",
        "- `metadata/provenance.json`: reproduction recipe, implementation hash,",
        "  and checksum-backed inventory of every preserved artifact for this model.",
        "- `metrics/standardized_metrics.csv`: common comparison row.",
        "- `plots/standardized/scorecard.png`: common score/coverage summary.",
        "- `plots/standardized/predictive_check.png`: available when a compatible",
        "  predictive ensemble is preserved.",
        "- `plots/standardized/pit_histograms.png`: available when a compatible",
        "  predictive ensemble is preserved.",
        "",
        "## Artifact counts", "",
    ]
    lines.extend(f"- {name}: {counts.get(name, 0)}" for name in CATEGORIES)
    if model.get("notes"):
        lines.extend(["", "## Notes", "", str(model["notes"])])
    (directory / "README.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="*", default=[], help="model ids; default: all")
    args = parser.parse_args()
    registry = load_registry()
    selected = registry["models"]
    if args.models:
        requested = set(args.models)
        unknown = requested - set(registry["by_id"])
        if unknown:
            raise SystemExit(f"unknown models: {', '.join(sorted(unknown))}")
        selected = [model for model in selected if model["id"] in requested]

    for model in selected:
        directory = model_output_dir(model["id"])
        directory.mkdir(parents=True, exist_ok=True)
        for name in CATEGORIES:
            (directory / name).mkdir(exist_ok=True)
            for existing in (directory / name).iterdir():
                if existing.is_symlink():
                    existing.unlink()

    rows = []
    counts = {model["id"]: {name: 0 for name in CATEGORIES} for model in selected}
    for source in source_files():
        for model in matching_models(source, selected):
            kind = category(source)
            destination = _destination(model_output_dir(model["id"]) / kind, source)
            if not destination.exists() and not destination.is_symlink():
                target = os.path.relpath(source, destination.parent)
                destination.symlink_to(target)
            counts[model["id"]][kind] += 1
            rows.append({
                "model_id": model["id"],
                "category": kind,
                "view_path": str(destination.relative_to(OUTPUT_DIR.parent)),
                "source_path": _source_label(source),
                "bytes": source.stat().st_size,
            })

    for model in selected:
        _write_model_readme(model, counts[model["id"]])

    index_path = OUTPUT_DIR / "artifact_index.csv"
    existing_rows = []
    if index_path.exists() and args.models:
        with index_path.open(newline="") as stream:
            existing_rows = [
                row for row in csv.DictReader(stream)
                if row["model_id"] not in set(args.models)
            ]
    all_rows = sorted(existing_rows + rows, key=lambda row: (
        row["model_id"], row["category"], row["view_path"]))
    with index_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=(
            "model_id", "category", "view_path", "source_path", "bytes"),
            lineterminator="\n")
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"catalogued {len(rows)} model-artifact links; index: {index_path}")


if __name__ == "__main__":
    main()
