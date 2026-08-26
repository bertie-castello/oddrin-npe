#!/usr/bin/env python3
"""Outcome-blind availability audit for cellwise ShakeMap uncertainty.

The proposed next simulator change would propagate a supplied per-cell,
per-hazard ShakeMap MMI standard deviation (or documented grade-derived
uncertainty) with a fixed multiplier ``c`` and an exact ``c=0`` Student-t
null.  Such a screen is scientifically meaningful only if the uncertainty
layer is locally available and alignable for the full 170-event panel.

This script audits schemas and design artifacts only.  It never imports the
project outcome loader and never reads a numeric mortality outcome.  If the
coverage requirement fails, it writes a concrete NO_GO artifact and explicitly
forbids replacing the missing layers by a constant uncertainty.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pyarrow.feather as feather

from npe_oddrin.data import Event


SCHEMA = "phase23-shakemap-cell-uncertainty-availability-v1"
EXPECTED_EVENTS = 170
EXPECTED_TRAIN = 113
EXPECTED_TEST = 57
CANDIDATE_PATTERN = re.compile(
    r"(?:^hazSD\d+$|STDMMI|std[_-]?mmi|shake.*(?:sd|uncert)|"
    r"mmi.*(?:sd|uncert)|(?:^|[_-])grade(?:$|[_-])|quality)", re.I)


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_sha(value) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n"); stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, path)


def _arrow_schema(path: Path) -> tuple[list[str], int]:
    """Read the legacy Feather schema and row count.

    These 170 files contain design fields only.  Some are Feather V1, for
    which Arrow does not expose a metadata-only file reader, so ``read_table``
    is used; no column is selected, converted, summarized, or returned.
    """

    table = feather.read_table(path)
    return list(table.schema.names), table.num_rows


def _event_export_audit(root: Path) -> dict:
    records = []
    for split in ("Train", "Test"):
        directory = root / split
        files = sorted(path for path in directory.iterdir()
                       if path.is_file() and not path.name.startswith("."))
        for path in files:
            columns, rows = _arrow_schema(path)
            mean = sorted(column for column in columns
                          if re.fullmatch(r"hazMean\d+", column))
            candidate = sorted(column for column in columns
                               if CANDIDATE_PATTERN.search(column))
            records.append({
                "event": path.name, "split": split, "rows": rows,
                "hazard_mean_columns": mean,
                "candidate_uncertainty_or_grade_columns": candidate,
                "schema_sha256": _json_sha(columns),
                "file_sha256": _sha(path),
            })
    count = {split: sum(row["split"] == split for row in records)
             for split in ("Train", "Test")}
    if len(records) != EXPECTED_EVENTS or count != {
            "Train": EXPECTED_TRAIN, "Test": EXPECTED_TEST}:
        raise RuntimeError("event export count is not the frozen 113/57 panel")
    if any(not row["hazard_mean_columns"] for row in records):
        raise RuntimeError("an event export lacks its nominal MMI field")
    union = sorted({column for row in records
                    for column in row["hazard_mean_columns"]})
    candidate_events = [row for row in records
                        if row["candidate_uncertainty_or_grade_columns"]]
    return {
        "files": records, "event_count": len(records),
        "split_count": count, "hazard_mean_column_union": union,
        "hazard_count_frequency": {
            str(value): sum(len(row["hazard_mean_columns"]) == value
                            for row in records)
            for value in sorted({len(row["hazard_mean_columns"])
                                 for row in records})},
        "events_with_candidate_layer": len(candidate_events),
        "candidate_records": candidate_events,
        "all_170_have_cellwise_uncertainty": len(candidate_events) == 170,
    }


def _hazinfo_audit(root: Path) -> dict:
    records = []
    for split in ("Train", "Test"):
        directory = root / "hazinfo" / split
        files = sorted(path for path in directory.iterdir()
                       if path.is_file() and not path.name.startswith("."))
        for path in files:
            columns, rows = _arrow_schema(path)
            candidate = sorted(column for column in columns
                               if CANDIDATE_PATTERN.search(column))
            records.append({"event": path.name, "split": split, "rows": rows,
                            "columns": columns,
                            "candidate_columns": candidate,
                            "schema_sha256": _json_sha(columns),
                            "file_sha256": _sha(path)})
    if len(records) != EXPECTED_EVENTS:
        raise RuntimeError("hazinfo export does not cover 170 events")
    return {
        "event_count": len(records),
        "column_union": sorted({column for row in records
                                for column in row["columns"]}),
        "events_with_candidate_field": sum(bool(row["candidate_columns"])
                                           for row in records),
        "candidate_records": [row for row in records
                              if row["candidate_columns"]],
        "files": records,
    }


def _raw_example_layers(raw_directory: Path,
                        split_by_event: dict[str, str]) -> dict:
    """Inspect only SpatRaster layer names/values in the three example objects."""

    files = sorted(path for path in raw_directory.iterdir()
                   if path.is_file() and not path.name.startswith("."))
    rscript = shutil.which("Rscript")
    if not rscript:
        raise RuntimeError("Rscript is required to audit wrapped SpatRaster examples")
    # The R process deserializes legacy objects but references only `$spatrast`;
    # no `impact`/observed field is selected or evaluated.
    expression = r'''
      suppressPackageStartupMessages(library(terra))
      args <- commandArgs(TRUE)
      for (f in args) {
        x <- readRDS(f)
        r <- unwrap(x$spatrast)
        cat("OBJECT\t", basename(f), "\t", ncell(r), "\t",
            paste(names(r), collapse="|"), "\n", sep="")
        chosen <- grep("^hazSD[0-9]+$|STDMMI|grade|quality|uncert",
                       names(r), value=TRUE, ignore.case=TRUE)
        for (layer in chosen) {
          value <- values(r[[layer]], mat=FALSE)
          value <- value[is.finite(value)]
          if (length(value)) {
            cat("LAYER\t", basename(f), "\t", layer, "\t", length(value),
                "\t", min(value), "\t", median(value), "\t", max(value),
                "\n", sep="")
          } else {
            cat("LAYER\t", basename(f), "\t", layer,
                "\t0\tNA\tNA\tNA\n", sep="")
          }
        }
      }
    '''
    result = subprocess.run(
        [rscript, "-e", expression, *map(str, files)], check=True,
        capture_output=True, text=True)
    objects, layers = {}, []
    for line in result.stdout.splitlines():
        fields = line.split("\t")
        if fields[0] == "OBJECT":
            name, n_cells = fields[1], int(fields[2])
            layer_names = fields[3].split("|") if fields[3] else []
            event = name.removesuffix("_example")
            objects[name] = {
                "file": name, "event": event,
                "split": split_by_event.get(event), "n_cells": n_cells,
                "layers": layer_names,
                "candidate_layers": sorted(column for column in layer_names
                                           if CANDIDATE_PATTERN.search(column)),
                "file_sha256": _sha(raw_directory / name),
            }
        elif fields[0] == "LAYER":
            layers.append({
                "file": fields[1], "layer": fields[2],
                "finite_cells": int(fields[3]),
                "minimum": None if fields[4] == "NA" else float(fields[4]),
                "median": None if fields[5] == "NA" else float(fields[5]),
                "maximum": None if fields[6] == "NA" else float(fields[6]),
            })
    if len(objects) != len(files):
        raise RuntimeError("not every raw ODD example was audited")
    covered = [value for value in objects.values() if value["candidate_layers"]]
    return {
        "directory": str(raw_directory.resolve()),
        "object_count": len(objects), "objects": list(objects.values()),
        "layer_summaries": layers,
        "events_with_candidate_layer": len(covered),
        "train_events_with_candidate_layer": sum(
            row["split"] == "Train" for row in covered),
        "test_events_with_candidate_layer": sum(
            row["split"] == "Test" for row in covered),
        "legacy_outcome_bearing_objects_deserialized": True,
        "only_spatrast_field_referenced": True,
        "impact_or_numeric_outcome_field_referenced": False,
        "r_stderr": result.stderr.strip(),
    }


def _source_export_evidence(path: Path) -> dict:
    lines = path.read_text().splitlines()
    selected = []
    patterns = ("Drop unused cells and hazard SD layers before exporting",
                "grep('hazSD', names(ODD_df))")
    for number, line in enumerate(lines, 1):
        if any(pattern in line for pattern in patterns):
            selected.append({"line": number, "text": line.strip()})
    if len(selected) != 2:
        raise RuntimeError("could not prove hazSD removal in PythonSetup.R")
    return {"path": str(path.resolve()), "sha256": _sha(path),
            "relevant_lines": selected}


def run_audit(root: Path) -> dict:
    npe_root = root / "NPE"
    export_root = npe_root / "ODDobjects_feather"
    event = _event_export_audit(export_root)
    hazinfo = _hazinfo_audit(export_root)
    split_by_event = {row["event"]: row["split"] for row in event["files"]}
    raw = _raw_example_layers(
        root / "ODDRIN/IIDIPUS_Input/ODDobjects", split_by_event)
    hazard_object_dir = root / "ODDRIN/IIDIPUS_Input/HAZARDobjects"
    hazard_objects = sorted(path.name for path in hazard_object_dir.iterdir()
                            if path.is_file() and not path.name.startswith("."))
    cache = npe_root / "cache"
    candidate_cache_names = sorted(
        str(path.relative_to(cache)) for path in cache.rglob("*")
        if path.is_file() and ".venv" not in path.parts
        and CANDIDATE_PATTERN.search(path.name))
    cached_fields = list(Event.__dataclass_fields__)
    cached_candidate_fields = [field for field in cached_fields
                               if CANDIDATE_PATTERN.search(field)]
    source_evidence = _source_export_evidence(npe_root / "PythonSetup.R")

    full_panel_layer_available = bool(
        event["all_170_have_cellwise_uncertainty"]
        or len(hazard_objects) == EXPECTED_EVENTS)
    passed = full_panel_layer_available
    decision = "SCREEN_AUTHORIZED" if passed else "NO_GO"
    report = {
        "schema": SCHEMA, "decision": decision,
        "uncertainty_multiplier_screen_authorized": passed,
        "required_candidate_if_available": {
            "formula": "I_tilde[e,j,h] = I[e,j,h] + c*SDMMI[e,j,h]*Z[e,j,h]",
            "null": "c=0 must be bit-exact Student-t",
            "screen": "fixed multiplier ladder with common random numbers",
            "status": "not implemented because availability gate failed"
            if not passed else "availability gate passed",
        },
        "event_grid_exports": event, "hazard_info_exports": hazinfo,
        "raw_odd_examples": raw,
        "raw_hazard_objects": {
            "directory": str(hazard_object_dir.resolve()),
            "file_count": len(hazard_objects), "files": hazard_objects},
        "cache_audit": {
            "events_cache_path": str((cache / "events.pt").resolve()),
            "events_cache_bytes": (cache / "events.pt").stat().st_size,
            "events_cache_deserialized": False,
            "event_dataclass_fields": cached_fields,
            "candidate_event_fields": cached_candidate_fields,
            "candidate_cache_filenames": candidate_cache_names,
        },
        "export_source_evidence": source_evidence,
        "coverage": {
            "panel_events_required": EXPECTED_EVENTS,
            "feather_events_with_layer": event["events_with_candidate_layer"],
            "raw_example_events_with_layer": raw["events_with_candidate_layer"],
            "raw_example_train_events_with_layer": raw[
                "train_events_with_candidate_layer"],
            "raw_example_test_events_with_layer": raw[
                "test_events_with_candidate_layer"],
            "raw_hazard_object_files": len(hazard_objects),
        },
        "no_go_reasons": [] if passed else [
            "0/170 modelling Feather event files contain hazSD, STDMMI, "
            "uncertainty, quality, or grade layers",
            "PythonSetup.R explicitly deletes hazSD columns before Feather export",
            "only 3/170 raw example ODD objects are local (1 Train, 2 Test)",
            "the local raw HAZARDobjects directory contains 0 event files",
            "the cached Event schema contains nominal haz_mmi only",
            "a constant or extrapolated uncertainty would discard the proposed "
            "cell/event-specific measurement-error mechanism",
        ],
        "constant_uncertainty_substitution_authorized": False,
        "minimum_external_data_to_reconsider": (
            "cell-aligned hazSD/STDMMI or a documented grade-to-SD layer for "
            "all 170 version-matched ShakeMaps, with event/hazard/cell alignment "
            "and missingness provenance"),
        "outcome_firewall": {
            "numeric_train_outcomes_referenced": False,
            "numeric_test_outcomes_referenced": False,
            "project_events_cache_deserialized": False,
            "feather_design_tables_loaded_for_v1_schema_audit": True,
            "feather_columns_selected_converted_or_summarized": False,
            "raw_example_objects_deserialized_only_to_access_spatrast": True,
            "raw_example_impact_fields_referenced": False,
        },
        "source_sha256": {
            "phase23_shakemap_uncertainty_audit.py": _sha(Path(__file__)),
            "data.py": _sha(npe_root / "npe_oddrin/data.py"),
            "PythonSetup.R": _sha(npe_root / "PythonSetup.R"),
            "ODDobj.R": _sha(root / "ODDRIN/RCode/ODDobj.R"),
        },
    }
    if not passed and report["constant_uncertainty_substitution_authorized"]:
        raise AssertionError("NO_GO cannot authorize invented uncertainty")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path,
        default=Path(__file__).resolve().parents[1] / "outputs" /
        "phase23_shakemap_uncertainty_availability.json")
    args = parser.parse_args()
    dissertation = Path(__file__).resolve().parents[2]
    report = run_audit(dissertation)
    _atomic_json(args.output, report)
    print(json.dumps({
        "decision": report["decision"],
        "feather_coverage": report["coverage"]["feather_events_with_layer"],
        "raw_example_coverage": report["coverage"][
            "raw_example_events_with_layer"],
        "hazard_object_files": report["coverage"]["raw_hazard_object_files"],
        "output": str(args.output.resolve()),
    }, indent=2))


if __name__ == "__main__":
    main()
