#!/usr/bin/env python3
"""Outcome-blind export of aligned archived ``hazSD`` values.

R must deserialize the legacy ODD objects, which contain impact slots, but the
R expression references only ``x$spatrast``.  It aligns the raw raster rows to
the frozen Feather design using population and every hazard mean before any SD
is accepted.  EQ20130409IRN_6 is stale and EQ20160824ITA_43 has non-finite
relevant SD; neither event contributes an uncertainty value.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
import pandas as pd


SCHEMA = "phase25-hazsd-aligned-design-v1"
ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
RAW_ROOT = WORKSPACE / "ODDRIN/IIDIPUS_Input_Alternatives/Sept25/ODDobjects"
FEATHER_ROOT = ROOT / "ODDobjects_feather"
DEFAULT_OUTPUT = ROOT / "outputs/phase25_hazsd_aligned.feather"
ALIGNMENT_AUDIT = ROOT / "outputs/phase24_spatial_alternatives_availability.json"
EXPECTED_UNAVAILABLE = {"EQ20130409IRN_6", "EQ20160824ITA_43"}


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


R_EXPRESSION = r'''
  suppressPackageStartupMessages({library(terra); library(feather)})
  args <- commandArgs(TRUE)
  rawroot <- args[1]; feroot <- args[2]; valuesout <- args[3]; eventsout <- args[4]
  rels <- c(paste0("Train/", sort(list.files(file.path(rawroot,"Train")))),
            paste0("Test/", sort(list.files(file.path(rawroot,"Test")))))
  values <- list(); status <- list(); k <- 1; q <- 1
  for (rel in rels) {
    x <- readRDS(file.path(rawroot, rel))
    # The only legacy-object member referenced anywhere in this process.
    d <- as.data.frame(unwrap(x$spatrast), na.rm=FALSE)
    names(d)[names(d)=="VALUE"] <- "ISO3C"
    f <- read_feather(file.path(feroot, rel))
    hm <- grep("^hazMean[0-9]+$", names(d), value=TRUE)
    hs <- grep("^hazSD[0-9]+$", names(d), value=TRUE)
    fm <- grep("^hazMean[0-9]+$", names(f), value=TRUE)
    exposed <- rowSums(!is.na(d[,hm,drop=FALSE])) > 0
    keep <- which(!is.na(d$Population) & !is.na(d$ISO3C) &
                  !is.na(d$SHDI) & !is.na(d$EQFreq) & exposed)
    paired <- identical(sub("Mean", "SD", hm), hs)
    dimensions <- length(keep)==nrow(f) && length(hm)==length(fm) && paired
    popdiff <- meandiff <- Inf
    if (dimensions) {
      popdiff <- max(abs(d$Population[keep]-f$Population), na.rm=TRUE)
      meandiff <- max(abs(as.matrix(d[keep,hm,drop=FALSE])-
                          as.matrix(f[,fm,drop=FALSE])), na.rm=TRUE)
    }
    aligned <- dimensions && is.finite(popdiff) && is.finite(meandiff) &&
               popdiff < 1e-6 && meandiff < 1e-6
    finite_sd <- FALSE
    if (aligned) {
      meanmat <- as.matrix(d[keep,hm,drop=FALSE])
      sdmat <- as.matrix(d[keep,hs,drop=FALSE])
      relevant <- !is.na(meanmat)
      finite_sd <- all(is.finite(sdmat[relevant])) && all(sdmat[relevant] >= 0)
    }
    usable <- aligned && finite_sd
    event <- basename(rel); event_id <- as.integer(sub(".*_", "", event))
    status[[q]] <- data.frame(
      event=event, event_id=event_id, split=dirname(rel),
      feather_cells=nrow(f), hazards=length(fm), aligned=aligned,
      relevant_sd_finite_nonnegative=finite_sd, usable=usable,
      stringsAsFactors=FALSE)
    q <- q + 1
    if (usable) {
      for (h in seq_along(hm)) {
        relevant <- !is.na(meanmat[,h])
        sdvalue <- sdmat[,h]
        sdvalue[!relevant] <- 0
        values[[k]] <- data.frame(
          event=event, event_id=event_id,
          cell_index=seq_len(nrow(f))-1L, hazard_index=h-1L,
          hazard_mean_finite=relevant, haz_sd=sdvalue,
          stringsAsFactors=FALSE)
        k <- k + 1
      }
    }
  }
  write_feather(do.call(rbind, values), valuesout)
  write_feather(do.call(rbind, status), eventsout)
'''


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    metadata_path = args.output.with_suffix(args.output.suffix + ".json")
    rscript = shutil.which("Rscript")
    if rscript is None:
        raise RuntimeError("Rscript is required to deserialize wrapped rasters")

    with tempfile.TemporaryDirectory(prefix="phase25-hazsd-") as directory:
        temporary = Path(directory)
        values_path = temporary / "values.feather"
        events_path = temporary / "events.feather"
        result = subprocess.run(
            [rscript, "-e", R_EXPRESSION, str(RAW_ROOT), str(FEATHER_ROOT),
             str(values_path), str(events_path)], capture_output=True,
            text=True, check=True)
        values = pd.read_feather(values_path)
        events = pd.read_feather(events_path)

    if len(events) != 170 or dict(events["split"].value_counts()) != {
            "Train": 113, "Test": 57}:
        raise RuntimeError("hazSD export does not cover the frozen 170 events")
    unavailable = set(events.loc[~events["usable"], "event"])
    if unavailable != EXPECTED_UNAVAILABLE:
        raise RuntimeError(f"unexpected unusable hazSD events: {unavailable}")
    if len(values) == 0 or not np.isfinite(values["haz_sd"]).all() \
            or bool((values["haz_sd"] < 0).any()):
        raise RuntimeError("exported hazSD values are invalid")
    expected_rows = int((events.loc[events["usable"], "feather_cells"]
                         * events.loc[events["usable"], "hazards"]).sum())
    if len(values) != expected_rows:
        raise RuntimeError("hazSD long table has an unexpected row count")
    counts = values.groupby(["event", "hazard_index"])["cell_index"].agg(
        ["size", "min", "max", "nunique"])
    if not ((counts["min"] == 0).all()
            and (counts["size"] == counts["nunique"]).all()
            and (counts["max"] + 1 == counts["size"]).all()):
        raise RuntimeError("hazSD cell indices are not complete and unique")

    temporary_output = args.output.with_suffix(args.output.suffix + ".tmp")
    values.to_feather(temporary_output)
    os.replace(temporary_output, args.output)
    audit = json.loads(ALIGNMENT_AUDIT.read_text())
    audit_records = audit["shakemap_uncertainty"]["records"]
    raw_hashes = {row["event"]: row["raw_file_sha256"]
                  for row in audit_records}
    report = {
        "schema": SCHEMA,
        "decision": "USABLE_FOR_OUTCOME_BLIND_RECOVERY_SCREEN_ONLY",
        "output": {"path": str(args.output.resolve()),
                   "sha256": _sha(args.output), "rows": int(len(values)),
                   "columns": list(values.columns)},
        "event_count": 170,
        "usable_event_count": int(events["usable"].sum()),
        "unusable_events_exact_nominal_path": sorted(unavailable),
        "event_status": events.to_dict(orient="records"),
        "provenance": {
            "raw_root": str(RAW_ROOT.resolve()),
            "raw_file_sha256": raw_hashes,
            "frozen_feather_root": str(FEATHER_ROOT.resolve()),
            "phase24_alignment_audit": {
                "path": str(ALIGNMENT_AUDIT.resolve()),
                "sha256": _sha(ALIGNMENT_AUDIT)},
            "export_source_sha256": _sha(Path(__file__).resolve()),
            "legacy_outcome_bearing_objects_deserialized": True,
            "only_legacy_object_member_referenced": "spatrast",
            "impact_slot_or_numeric_outcome_referenced": False,
            "numeric_train_outcomes_referenced": False,
            "numeric_test_outcomes_referenced": False,
        },
        "r_stderr": result.stderr.strip(),
    }
    _atomic_json(metadata_path, report)
    print(json.dumps({"decision": report["decision"],
                      "usable_events": report["usable_event_count"],
                      "unavailable": report[
                          "unusable_events_exact_nominal_path"],
                      "values_sha256": report["output"]["sha256"],
                      "metadata": str(metadata_path.resolve())}, indent=2))


if __name__ == "__main__":
    main()
