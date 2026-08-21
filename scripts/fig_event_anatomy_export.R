# Export one ODD event's raster stack + polygon index sets for the
# "anatomy of an event" dissertation figure (scripts/fig_event_anatomy.py).
#
# The ODD RDS stores a plain list + a wrapped SpatRaster, so this reads it
# without the ODD S4 class (no ODDRIN code is sourced).  Nothing is written
# outside NPE/cache/fig_event/.
#
# Run:  Rscript scripts/fig_event_anatomy_export.R [EVENT_NAME]

suppressPackageStartupMessages({library(terra); library(jsonlite)})

args  <- commandArgs(TRUE)
EVENT <- if (length(args) >= 1) args[1] else "EQ20191029PHL_125"
NPE <- paste0(normalizePath(
  Sys.getenv("ODDRIN_PROJECT_ROOT", unset = getwd()), mustWork = TRUE), "/")
ODDRIN <- normalizePath(Sys.getenv(
  "ODDRIN_R_REPO", unset = file.path(NPE, "..", "ODDRIN")), mustWork = TRUE)
OBJ <- paste0(normalizePath(Sys.getenv(
  "ODDRIN_OBJECT_DIR",
  unset = file.path(ODDRIN, "IIDIPUS_Input_Alternatives", "Sept25", "ODDobjects")),
  mustWork = TRUE), "/")
CACHE <- normalizePath(Sys.getenv(
  "ODDRIN_CACHE_DIR", unset = file.path(NPE, "artifacts", "cache", "local")),
  mustWork = FALSE)
OUT <- paste0(CACHE, "/fig_event/")
dir.create(OUT, showWarnings = FALSE, recursive = TRUE)

path <- Filter(file.exists, paste0(OBJ, c("Train/", "Test/"), EVENT))
if (length(path) == 0) stop("event not found: ", EVENT)

L <- readRDS(path[1])
r <- terra::unwrap(L$spatrast)
names(r)[which(names(r) == "VALUE")] <- "ISO3C"   # factor layer read quirk

# cell 1 is top-left; terra numbers cells row-major, so a plain reshape to
# (nrow, ncol) with origin='upper' reproduces the map.
df <- as.data.frame(r, na.rm = FALSE)
xy <- terra::xyFromCell(r, 1:ncell(r))
df$lon <- xy[, 1]; df$lat <- xy[, 2]; df$cell <- 1:ncell(r)
write.csv(df, paste0(OUT, "cells.csv"), row.names = FALSE)

# polygon$indexes are 1-based indices into the FULL nrow*ncol raster
polys <- lapply(seq_along(L$polygons), function(i) {
  p <- L$polygons[[i]]
  list(i = i, name = as.character(p$name), n = length(p$indexes),
       indexes = as.integer(p$indexes))
})
write(toJSON(polys, auto_unbox = TRUE), paste0(OUT, "polygons.json"))
write(toJSON(L$impact,  auto_unbox = TRUE), paste0(OUT, "impact.json"))
write(toJSON(L$hazinfo, auto_unbox = TRUE), paste0(OUT, "hazinfo.json"))
write(toJSON(list(event = EVENT, nrow = nrow(r), ncol = ncol(r),
                  ext = as.vector(ext(r)), layers = names(r),
                  hazdates = as.character(L$hazdates), I0 = L$I0),
             auto_unbox = TRUE), paste0(OUT, "meta.json"))

cat("wrote", OUT, "for", EVENT, "-", nrow(r), "x", ncol(r), "cells,",
    length(L$polygons), "polygons\n")
