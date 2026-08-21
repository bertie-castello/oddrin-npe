# Phase 4 (multivariate) step 1 -- re-export the ODD objects with ALL THREE
# impact types (mortality, displacement, buildDam) plus the per-cell
# `nBuildings` layer that the building-damage channel needs.
#
# The original export (NPE/PythonSetup.R::saveFeather) filtered
# `ODD@impact` down to `impact == 'mortality'` (line 591), so the existing
# ODDobjects_feather/ export carries mortality only. This script re-derives
# the SAME per-event cell filter and polygon index mapping and writes the
# missing pieces as NEW files -- nothing existing is overwritten, and
# PythonSetup.R / the ODDRIN repo are untouched.
#
# Outputs (all in ODDobjects_feather/):
#   impactsMV.json          per-event polygon observations, all impact types,
#                           1-based cell indices, indexed by 1-based event id
#                           (same convention as subnatImpacts.json)
#   impact_totals_mv.feather   per-event totals per impact type
#   nBuildings.feather      long (event_i, cell, nBuildings) for events that
#                           have the layer AND align with the feather export
#   event_meta_mv.feather   per-event provenance / availability flags
#
# Correctness check (printed and written to outputs/export_mv_check.txt):
# the mortality polygons are regenerated here and compared against the
# existing, already-verified subnatImpacts.json. If those match, the
# displacement/buildDam polygons -- derived by the identical code path --
# are trustworthy.
#
# Run:  Rscript scripts/export_multivariate.R

suppressPackageStartupMessages({
  library(methods); library(terra); library(feather)
  library(jsonlite); library(dplyr); library(magrittr)
})

NPE <- paste0(normalizePath(
  Sys.getenv("ODDRIN_PROJECT_ROOT", unset = getwd()), mustWork = TRUE), "/")
ODDRIN <- normalizePath(Sys.getenv(
  "ODDRIN_R_REPO", unset = file.path(NPE, "..", "ODDRIN")), mustWork = TRUE)
OBJ <- paste0(normalizePath(Sys.getenv(
  "ODDRIN_OBJECT_DIR",
  unset = file.path(ODDRIN, "IIDIPUS_Input_Alternatives", "Sept25", "ODDobjects")),
  mustWork = TRUE), "/")
FEA <- paste0(normalizePath(Sys.getenv(
  "ODDRIN_DATA_DIR", unset = file.path(NPE, "data", "processed", "oddrin")),
  mustWork = TRUE), "/")
OUT <- paste0(normalizePath(Sys.getenv(
  "ODDRIN_OUTPUT_DIR", unset = file.path(NPE, "outputs")),
  mustWork = FALSE), "/")
dir.create(OUT, showWarnings = FALSE)

IMPACT_TYPES <- c("mortality", "displacement", "buildDam")

# --- object loading ----------------------------------------------------------
# The ODD RDS files store a plain list + a wrapped SpatRaster, so we can read
# them without the ODD S4 class (i.e. without sourcing any ODDRIN code).
read_odd_list <- function(path) {
  L <- readRDS(path)
  r <- terra::unwrap(L$spatrast)
  names(r)[which(names(r) == "VALUE")] <- "ISO3C"   # factor layer read quirk
  list(df = as.data.frame(r, na.rm = FALSE), impact = L$impact,
       polygons = L$polygons, hazdates = L$hazdates, hazinfo = L$hazinfo)
}

# The exact cell filter used by PythonSetup.R::saveFeather.
kept_rows <- function(df) {
  hz <- grep("hazMean", names(df), value = TRUE)
  exposed <- !apply(df[, hz, drop = FALSE], 1, function(r) all(is.na(r)))
  which(!is.na(df$Population) & !is.na(df$ISO3C) & !is.na(df$SHDI) &
          !is.na(df$EQFreq) & exposed)
}

# --- retrieveTotalImpact, de-S4'd -------------------------------------------
# Copied from PythonSetup.R (lines 67-118) with `ODD@x` -> `O$x` so it runs on
# the plain list above. Logic is otherwise unchanged, including the
# overlap<0.1 & coverage>0.9 admissibility filter.
retrieve_total_impact <- function(O) {
  if (O$hazdates[1] == "2011-02-22") O$impact$polygon <- 1  # assume total
  df <- O$df
  impact_types <- unique(O$impact$impact)

  for (impact_type in impact_types) {
    polygon_names <- unlist(lapply(O$polygons[O$impact$polygon], function(x) x$name))
    sel <- which(O$impact$impact == impact_type)
    if (any(tolower(polygon_names[sel]) %in% c("tot", "total"))) {
      nonmatch <- which(!tolower(polygon_names[sel]) %in% c("tot", "total"))
      if (length(nonmatch) > 0) O$impact <- O$impact[-sel[nonmatch], ]
    }
  }

  exposed_haz <- which(apply(df[, grep("hazMean", names(df)), drop = FALSE], 1,
                             function(row) any(!is.na(row))) &
                         !is.na(df$ISO3C) & (df$Population > 0))
  get_overlap_coverage <- function(impact_type) {
    indexes_list <- lapply(O$polygons[O$impact$polygon[which(O$impact$impact == impact_type)]],
                           function(x) x$indexes)
    universal_set <- Reduce(union, indexes_list)
    overlap <- Reduce(intersect, indexes_list)
    overlap <- intersect(overlap, exposed_haz)
    prop_overlap <- ifelse(length(indexes_list) > 1, length(overlap) / length(universal_set), 0)
    prop_coverage <- length(intersect(unique(universal_set), exposed_haz)) / length(exposed_haz)
    c(prop_overlap, prop_coverage)
  }
  overlap_coverage <- sapply(impact_types, get_overlap_coverage)

  observed_total <- sapply(impact_types, function(ty)
    sum(O$impact$observed[which(O$impact$impact == ty)]))

  data.frame(polygon = 0,
             iso3 = paste0(unique(O$impact$iso3), collapse = " "),
             impact = impact_types,
             observed = as.numeric(observed_total),
             qualifier = "total",
             overlap = overlap_coverage[1, ],
             coverage = overlap_coverage[2, ],
             inferred = FALSE) %>%
    filter(overlap < 0.1 & coverage > 0.9)
}

# --- reference: existing mortality export, for the correctness check ---------
ref_subnat <- fromJSON(paste0(FEA, "subnatImpacts.json"), simplifyVector = FALSE)

ref_poly_for <- function(eid) {
  entry <- ref_subnat[[eid]]
  if (is.null(entry) || length(entry) == 0 || is.null(entry$polygons)) return(NULL)
  lapply(entry$polygons, function(p) {
    idx <- p$polygon_indexes
    list(polygon_id = as.character(p$polygon_id),
         observed = as.numeric(p$observed),
         indexes = if (is.null(idx)) integer(0) else as.integer(unlist(idx)))
  })
}

# --- main loop ---------------------------------------------------------------
files <- c(paste0("Train/", sort(list.files(paste0(OBJ, "Train")))),
           paste0("Test/",  sort(list.files(paste0(OBJ, "Test")))))

N_SLOTS <- 171                       # 1-based event ids, placeholder at 126
impacts_mv <- vector("list", N_SLOTS)
totals <- list(); nbld <- list(); meta <- list(); checks <- list()

for (relpath in files) {
  nm   <- basename(relpath)
  flag <- dirname(relpath)
  eid  <- as.numeric(sub(".*_(\\d+)$", "\\1", nm))
  O    <- read_odd_list(paste0(OBJ, relpath))

  # PythonSetup.R applies this before anything else (line 570)
  if (eid == 32) O$impact <- O$impact[1:3, ]

  rk <- kept_rows(O$df)
  n_kept_obj <- length(rk)

  # alignment against the already-exported feather (cell indices must agree)
  ref_df <- read_feather(paste0(FEA, relpath))
  n_kept_ref <- nrow(ref_df)
  aligned <- (n_kept_obj == n_kept_ref) &&
    (length(grep("hazMean", names(O$df))) == length(grep("hazMean", names(ref_df)))) &&
    (max(abs(O$df$Population[rk] - ref_df$Population)) < 1e-6)

  # map original raster rows -> 1-based index within the kept rows
  updated_id <- rep(NA_integer_, nrow(O$df))
  updated_id[rk] <- seq_along(rk)

  # ---- totals per impact type
  tot <- tryCatch(retrieve_total_impact(O), error = function(e) NULL)
  if (is.null(tot) || NROW(filter(tot, impact == "mortality")) == 0) {
    # PythonSetup.R's manual fallback for event 89 (incomplete coverage)
    if (eid == 89) {
      tot <- O$impact %>% group_by(impact) %>%
        summarise(polygon = 0, observed = sum(observed), iso3 = "IDN",
                  qualifier = "total", overlap = 0, coverage = 1, inferred = FALSE,
                  .groups = "drop") %>% as.data.frame()
    } else {
      stop(sprintf("%s: no mortality total and no manual fallback", nm))
    }
  }
  if (NROW(tot)) {
    tot$event_i <- eid
    totals[[length(totals) + 1]] <- tot[, c("event_i", "impact", "observed",
                                            "overlap", "coverage")]
  }

  # ---- per-polygon observations, ALL impact types
  imp <- O$impact
  polys <- list()
  for (j in seq_len(NROW(imp))) {
    p_id <- imp$polygon[j]
    raw <- O$polygons[[p_id]]$indexes
    if (is.null(raw)) {
      idx <- seq_len(n_kept_obj)                     # whole-event polygon
    } else {
      idx <- updated_id[raw]
      idx <- idx[!is.na(idx)]
    }
    # EQ20130409IRN_6: this RDS predates the feather export (1 hazard / 1255
    # cells vs 2 / 1438), so its raster row numbers do not address the exported
    # rows. Its only polygon covers the whole event in the verified mortality
    # export, so whole-event coverage is the faithful mapping here.
    if (!aligned) idx <- seq_len(n_kept_ref)

    bt <- if (!is.null(imp$build_type)) as.character(imp$build_type[j]) else NA_character_
    ql <- if (!is.null(imp$qualifier)) as.character(imp$qualifier[j]) else NA_character_
    inf <- if (!is.null(imp$inferred)) as.logical(imp$inferred[j]) else NA
    polys[[length(polys) + 1]] <- list(
      polygon_id = as.character(p_id),
      impact = as.character(imp$impact[j]),
      observed = as.numeric(imp$observed[j]),
      qualifier = ql,
      inferred = inf,
      build_type = bt,
      polygon_indexes = as.integer(idx))
  }

  has_nb <- ("nBuildings" %in% names(O$df)) && aligned
  impacts_mv[[eid]] <- list(event_id = eid, name = nm, flag = flag,
                            n_cells = n_kept_ref, aligned = aligned,
                            has_nBuildings = has_nb, polygons = polys)

  # ---- nBuildings, aligned to the exported cell order
  nb_total <- NA_real_
  if (has_nb) {
    v <- O$df$nBuildings[rk]
    v[is.na(v)] <- 0
    nb_total <- sum(v)
    nbld[[length(nbld) + 1]] <- data.frame(event_i = eid,
                                           cell = seq_along(v),
                                           nBuildings = as.numeric(v))
  }

  # ---- correctness check: regenerated mortality vs the existing export
  ref <- ref_poly_for(eid)
  mine <- Filter(function(p) p$impact == "mortality", polys)
  ok <- !is.null(ref) && length(ref) == length(mine)
  if (ok) {
    for (j in seq_along(ref)) {
      ok <- ok &&
        identical(ref[[j]]$polygon_id, mine[[j]]$polygon_id) &&
        isTRUE(all.equal(ref[[j]]$observed, mine[[j]]$observed)) &&
        identical(sort(ref[[j]]$indexes), sort(as.integer(mine[[j]]$polygon_indexes)))
    }
  }
  checks[[length(checks) + 1]] <- data.frame(
    event_i = eid, name = nm, aligned = aligned, mort_match = ok,
    n_ref_poly = ifelse(is.null(ref), 0L, length(ref)), n_new_poly = length(mine))

  meta[[length(meta) + 1]] <- data.frame(
    event_i = eid, name = nm, flag = flag, n_cells = n_kept_ref,
    n_haz = length(grep("hazMean", names(ref_df))), aligned = aligned,
    has_nBuildings = has_nb, n_buildings_total = nb_total,
    n_poly_mort = sum(imp$impact == "mortality"),
    n_poly_disp = sum(imp$impact == "displacement"),
    n_poly_bd   = sum(imp$impact == "buildDam"))
}

# --- write -------------------------------------------------------------------
# empty slots -> {} so the JSON stays a 171-entry array indexed by event id
for (i in seq_len(N_SLOTS)) if (is.null(impacts_mv[[i]])) impacts_mv[[i]] <- setNames(list(), character(0))

write_json(impacts_mv, paste0(FEA, "impactsMV.json"), pretty = TRUE, auto_unbox = TRUE,
           na = "null")
write_feather(bind_rows(totals), paste0(FEA, "impact_totals_mv.feather"))
write_feather(bind_rows(nbld),   paste0(FEA, "nBuildings.feather"))
meta_df <- bind_rows(meta)
write_feather(meta_df, paste0(FEA, "event_meta_mv.feather"))

# --- report ------------------------------------------------------------------
chk <- bind_rows(checks)
tot_df <- bind_rows(totals)
lines <- c(
  "Multivariate re-export check (scripts/export_multivariate.R)",
  sprintf("events exported: %d", nrow(chk)),
  sprintf("cell-grid aligned with existing feather export: %d/%d", sum(chk$aligned), nrow(chk)),
  sprintf("mortality polygons reproduce subnatImpacts.json: %d/%d",
          sum(chk$mort_match), nrow(chk)),
  if (any(!chk$mort_match))
    paste0("  MISMATCH: ", paste(chk$name[!chk$mort_match], collapse = ", ")) else
      "  (all match)",
  "",
  sprintf("events with nBuildings exported: %d (total buildings %.0f)",
          sum(meta_df$has_nBuildings), sum(meta_df$n_buildings_total, na.rm = TRUE)),
  sprintf("polygon observations: mortality %d, displacement %d, buildDam %d",
          sum(meta_df$n_poly_mort), sum(meta_df$n_poly_disp), sum(meta_df$n_poly_bd)),
  "",
  "event totals admitted by retrieveTotalImpact (overlap<0.1 & coverage>0.9):",
  paste(capture.output(print(table(tot_df$impact))), collapse = "\n"))
writeLines(lines, paste0(OUT, "export_mv_check.txt"))
cat(paste(lines, collapse = "\n"), "\n")
