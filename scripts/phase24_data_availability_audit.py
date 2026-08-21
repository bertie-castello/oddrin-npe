#!/usr/bin/env python3
"""Corrected outcome-blind audit of remaining spatial alternatives.

This supersedes the incomplete Phase-23 ShakeMap audit, which searched the
three-example ``IIDIPUS_Input`` tree but missed the full 170-object
``IIDIPUS_Input_Alternatives/Sept25`` tree used to create the modelling
exports.  R deserializes those legacy objects but references only ``spatrast``;
no ``impact`` slot or numeric train/test outcome is selected.

The audit also records the already-exported joint-impact design and checks for
a genuinely new frozen regional vulnerability score.  It performs no model
fit and authorizes no outcome access.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import torch


SCHEMA = "phase24-corrected-spatial-alternatives-availability-v1"
ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
RAW_ROOT = WORKSPACE / "ODDRIN/IIDIPUS_Input_Alternatives/Sept25/ODDobjects"
FEATHER_ROOT = ROOT / "ODDobjects_feather"
OUTPUT = ROOT / "outputs/phase24_spatial_alternatives_availability.json"
OLD_AUDIT = ROOT / "outputs/phase23_shakemap_uncertainty_availability.json"
REDACTED_DESIGN = ROOT / "outputs/phase21_crosssplit_redacted_design_v2.pt"


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _raw_shakemap_audit() -> dict:
    rscript = shutil.which("Rscript")
    if rscript is None:
        raise RuntimeError("Rscript is required for the wrapped-raster audit")
    expression = r'''
      suppressPackageStartupMessages({library(terra); library(feather)})
      args <- commandArgs(TRUE); rawroot <- args[1]; feroot <- args[2]
      rels <- c(paste0("Train/", sort(list.files(file.path(rawroot,"Train")))),
                paste0("Test/", sort(list.files(file.path(rawroot,"Test")))))
      for (rel in rels) {
        x <- readRDS(file.path(rawroot, rel))
        r <- unwrap(x$spatrast)
        names(r)[names(r)=="VALUE"] <- "ISO3C"
        d <- as.data.frame(r, na.rm=FALSE)
        f <- read_feather(file.path(feroot, rel))
        hm <- grep("^hazMean[0-9]+$", names(d), value=TRUE)
        hs <- grep("^hazSD[0-9]+$", names(d), value=TRUE)
        fm <- grep("^hazMean[0-9]+$", names(f), value=TRUE)
        exposed <- rowSums(!is.na(d[,hm,drop=FALSE])) > 0
        keep <- which(!is.na(d$Population) & !is.na(d$ISO3C) &
                      !is.na(d$SHDI) & !is.na(d$EQFreq) & exposed)
        paired <- identical(sub("Mean", "SD", hm), hs)
        dims <- length(keep)==nrow(f) && length(hm)==length(fm) && paired
        popdiff <- meandiff <- NA_real_
        if (dims) {
          popdiff <- max(abs(d$Population[keep]-f$Population), na.rm=TRUE)
          meandiff <- max(abs(as.matrix(d[keep,hm,drop=FALSE])-
                              as.matrix(f[,fm,drop=FALSE])), na.rm=TRUE)
        }
        aligned <- dims && popdiff < 1e-6 && meandiff < 1e-6
        meanmat <- as.matrix(d[keep,hm,drop=FALSE])
        sdmat <- as.matrix(d[keep,hs,drop=FALSE])
        relevant <- !is.na(meanmat)
        sdok <- paired && all(is.finite(sdmat[relevant])) &&
                all(sdmat[relevant] >= 0)
        v <- sdmat[relevant]
        cat("EVENT\t", dirname(rel), "\t", basename(rel), "\t",
            nrow(d), "\t", length(keep), "\t", nrow(f), "\t",
            length(hm), "\t", length(fm), "\t", length(hs), "\t",
            paired, "\t", aligned, "\t", popdiff, "\t", meandiff, "\t",
            sdok, "\t", if(length(v)) min(v) else NA_real_, "\t",
            if(length(v)) median(v) else NA_real_, "\t",
            if(length(v)) max(v) else NA_real_, "\t",
            paste(names(r), collapse="|"), "\n", sep="")
      }
    '''
    result = subprocess.run(
        [rscript, "-e", expression, str(RAW_ROOT), str(FEATHER_ROOT)],
        capture_output=True, text=True, check=True)
    records = []
    for line in result.stdout.splitlines():
        fields = line.split("\t")
        if not fields or fields[0] != "EVENT" or len(fields) != 18:
            continue
        def number(value):
            return None if value == "NA" else float(value)
        records.append({
            "split": fields[1], "event": fields[2],
            "raw_cells": int(fields[3]), "kept_raw_cells": int(fields[4]),
            "feather_cells": int(fields[5]),
            "raw_hazard_means": int(fields[6]),
            "feather_hazard_means": int(fields[7]),
            "raw_hazard_sd_layers": int(fields[8]),
            "mean_sd_names_paired": fields[9] == "TRUE",
            "bit_aligned_to_feather_design": fields[10] == "TRUE",
            "maximum_population_difference": number(fields[11]),
            "maximum_hazard_mean_difference": number(fields[12]),
            "sd_finite_nonnegative_where_mean_present": fields[13] == "TRUE",
            "sd_minimum": number(fields[14]), "sd_median": number(fields[15]),
            "sd_maximum": number(fields[16]),
            "raw_layer_names": fields[17].split("|") if fields[17] else [],
            "raw_file_sha256": _sha(RAW_ROOT / fields[1] / fields[2]),
            "feather_file_sha256": _sha(FEATHER_ROOT / fields[1] / fields[2]),
        })
    if len(records) != 170:
        raise RuntimeError(f"raw ShakeMap audit covered {len(records)}, not 170")
    splits = {split: sum(row["split"] == split for row in records)
              for split in ("Train", "Test")}
    if splits != {"Train": 113, "Test": 57}:
        raise RuntimeError("raw ShakeMap audit split is not 113/57")
    paired = [row for row in records if row["mean_sd_names_paired"]]
    aligned = [row for row in records if row["bit_aligned_to_feather_design"]]
    invalid_sd = [row for row in records
                  if not row["sd_finite_nonnegative_where_mean_present"]]
    return {
        "raw_tree": str(RAW_ROOT.resolve()), "raw_object_count": len(records),
        "split_count": splits, "events_with_paired_hazMean_hazSD": len(paired),
        "events_bit_aligned_to_frozen_feather": len(aligned),
        "events_not_aligned": [row["event"] for row in records
                               if not row["bit_aligned_to_feather_design"]],
        "events_with_invalid_relevant_sd": [row["event"] for row in invalid_sd],
        "records": records, "r_stderr": result.stderr.strip(),
        "legacy_outcome_bearing_objects_deserialized": True,
        "only_spatrast_field_referenced": True,
        "impact_slot_or_numeric_outcome_referenced": False,
    }


def _joint_impact_design() -> dict:
    meta = pd.read_feather(EVENT_META := FEATHER_ROOT / "event_meta_mv.feather")
    if len(meta) != 170 or dict(meta["flag"].value_counts()) != {
            "Train": 113, "Test": 57}:
        raise RuntimeError("joint-impact metadata is not the 170-event panel")
    totals = pd.read_feather(
        FEATHER_ROOT / "impact_totals_mv.feather", columns=["event_i", "impact"])
    impacts_raw = (FEATHER_ROOT / "impactsMV.json").read_bytes()
    # Count labels and observed keys as raw syntax; no observed numeric token is
    # decoded.  Availability comes from labels and the outcome-free event meta.
    label_counts = {impact: len(re.findall(
        rb'"impact"\s*:\s*"' + impact.encode() + rb'"', impacts_raw))
                    for impact in ("mortality", "displacement", "buildDam")}
    observed_keys = impacts_raw.count(b'"observed"')
    train = meta[meta["flag"] == "Train"]
    return {
        "event_meta": {"path": str(EVENT_META.resolve()), "sha256": _sha(EVENT_META),
                       "events": int(len(meta)),
                       "aligned_events": int(meta["aligned"].sum())},
        "polygon_record_counts": label_counts,
        "observed_key_count_not_value_decoded": observed_keys,
        "total_design_counts": {
            impact: int((totals["impact"] == impact).sum())
            for impact in ("mortality", "displacement", "buildDam")},
        "train_design": {
            "events": int(len(train)),
            "multi_hazard_events": int((train["n_haz"] >= 2).sum()),
            "has_building_exposure_events": int(train["has_nBuildings"].sum()),
            "polygon_counts": {
                "mortality": int(train["n_poly_mort"].sum()),
                "displacement": int(train["n_poly_disp"].sum()),
                "buildDam": int(train["n_poly_bd"].sum()),
            },
        },
        "screen_feasible": True,
        "reason": ("The exported joint design supplies additional high-count "
                   "displacement/building channels while the baseline simulator "
                   "shares local scale and cross-impact correlation."),
    }


def _external_score_audit(raw_records: list[dict]) -> dict:
    raw_union = sorted({name for row in raw_records for name in row["raw_layer_names"]})
    regional_names = sorted(name for name in raw_union if re.search(
        r"SHDI|GNI|INFORM|vulner|coping|govern|score|index|Life|Sch", name, re.I))
    kummu = WORKSPACE / "ODDRIN/Demography_Data/SocioEconomic/KUMMU"
    inform_files = [path for path in (WORKSPACE / "ODDRIN").rglob("*")
                    if path.is_file() and "inform" in path.name.lower()]
    non_gdl = pd.read_csv(
        WORKSPACE / "ODDRIN/Demography_Data/SocioEconomic/"
        "NonGlobalDataLab/DemographyDat_nonGDL")
    wdi = pd.read_csv(WORKSPACE / "ODDRIN/IIDIPUS_Input/"
                      "REDUCED_WB-WorldDevelopment_Indicators.csv", nrows=0)
    return {
        "decision": "NO_GO_NEW_EXTERNAL_SCORE",
        "raw_regional_or_vulnerability_layers": regional_names,
        "already_in_student_baseline": ["SHDI", "GNIc"],
        "new_panel_score_layers": [name for name in regional_names
                                   if name not in {"SHDI", "GNIc"}],
        "inform_named_files": [str(path.relative_to(WORKSPACE))
                               for path in inform_files],
        "inform_data_file_present": any(path.suffix.lower()
                                        not in {".r", ".py", ".md"}
                                        for path in inform_files),
        "kummu_file_count": sum(path.is_file() for path in kummu.rglob("*")),
        "non_global_data_lab_rows": int(len(non_gdl)),
        "reduced_wdi_columns": list(wdi.columns),
        "reduced_wdi_is_indicator_catalog_not_regional_values": True,
        "reason": ("The only panel-wide external vulnerability covariates are "
                   "SHDI/GNIc, already in the Student-t model; no additional "
                   "frozen score is locally available."),
    }


def main() -> None:
    raw = _raw_shakemap_audit()
    joint = _joint_impact_design()
    external = _external_score_audit(raw["records"])
    if raw["events_with_paired_hazMean_hazSD"] != 170 \
            or raw["events_bit_aligned_to_frozen_feather"] != 169 \
            or raw["events_not_aligned"] != ["EQ20130409IRN_6"]:
        raise RuntimeError("corrected ShakeMap availability fingerprint changed")
    source = Path(__file__).resolve()
    report = {
        "schema": SCHEMA,
        "decision": {
            "shakemap_uncertainty": "SCREEN_FEASIBLE_WITH_ONE_MASKED_STALE_EVENT",
            "joint_impact_nugget": "SCREEN_FEASIBLE",
            "new_external_regional_score": "NO_GO",
        },
        "shakemap_uncertainty": raw,
        "joint_impact_identification": joint,
        "external_regional_vulnerability": external,
        "supersedes": {
            "artifact": str(OLD_AUDIT.resolve()),
            "sha256": _sha(OLD_AUDIT) if OLD_AUDIT.exists() else None,
            "prior_decision": "NO_GO",
            "reason": ("the prior search omitted the full Sept25 Alternatives "
                       "ODDobjects tree used by the modelling export"),
        },
        "recommended_order": [
            "corrected ShakeMap SD multiplier screen on the 169 aligned events, "
            "with EQ20130409IRN_6 fixed at its exact nominal path",
            "joint-impact variance-preserving nugget recovery screen",
            "do not create an externally anchored score without a new frozen source",
        ],
        "outcome_firewall": {
            "numeric_train_outcomes_referenced": False,
            "numeric_test_outcomes_referenced": False,
            "legacy_raw_objects_deserialized": True,
            "raw_objects_only_spatrast_referenced": True,
            "impact_total_feather_columns_loaded": ["event_i", "impact"],
            "impact_total_observed_column_loaded": False,
            "impacts_json_numeric_observed_values_decoded": False,
            "redacted_design_hash": _sha(REDACTED_DESIGN),
        },
        "source_sha256": {
            source.name: _sha(source),
            "PythonSetup.R": _sha(ROOT / "PythonSetup.R"),
            "event_meta_mv.feather": _sha(FEATHER_ROOT / "event_meta_mv.feather"),
            "impactsMV.json": _sha(FEATHER_ROOT / "impactsMV.json"),
        },
    }
    _atomic_json(OUTPUT, report)
    print(json.dumps({"decision": report["decision"],
                      "raw_hazSD_coverage": raw[
                          "events_with_paired_hazMean_hazSD"],
                      "bit_aligned_coverage": raw[
                          "events_bit_aligned_to_frozen_feather"],
                      "stale_event": raw["events_not_aligned"],
                      "output": str(OUTPUT.resolve())}, indent=2))


if __name__ == "__main__":
    main()
