# Phase 0 (deferred) -- run the ORIGINAL ODDRIN R simulator (DispX) at
# theta_ref on a representative event subset and save per-simulation mortality
# totals, for comparison against the fixed Python simulator at the same theta.
#
# Sources ODDobj.R fully (ODD class + DispX + readODD) and only the *function
# definitions* from Model.R (its other top-level statements need the full
# ODDRIN environment). ODDRIN repo itself is untouched.
#
# Run:  Rscript scripts/phase0_r_crossval.R

suppressPackageStartupMessages({
  library(methods); library(terra); library(gstat); library(sp)
  library(mvtnorm); library(magrittr); library(abind); library(dplyr)
})

NPE <- paste0(normalizePath(
  Sys.getenv("ODDRIN_PROJECT_ROOT", unset = getwd()), mustWork = TRUE), "/")
ODDRIN <- paste0(normalizePath(Sys.getenv(
  "ODDRIN_R_REPO", unset = file.path(NPE, "..", "ODDRIN")),
  mustWork = TRUE), "/")
OBJDIR <- paste0(normalizePath(Sys.getenv(
  "ODDRIN_OBJECT_DIR",
  unset = file.path(NPE, "data", "raw", "event_objects", "ODDobjects")),
  mustWork = TRUE), "/")
OUT <- paste0(normalizePath(Sys.getenv(
  "ODDRIN_OUTPUT_DIR", unset = file.path(NPE, "outputs")),
  mustWork = FALSE), "/r_crossval/")
dir.create(OUT, showWarnings = FALSE)

# --- Model globals needed by DispX/GetLP ------------------------------------
Model <- list(I0 = 4.3,
              center = readRDS(paste0(ODDRIN, "IIDIPUS_Input/centerings")))

# --- source only function definitions from Model.R --------------------------
source_functions_only <- function(path, env = globalenv()) {
  exprs <- parse(file = path)
  for (e in exprs) {
    if (is.call(e) && as.character(e[[1]]) %in% c("<-", "=") &&
        is.call(e[[3]]) && as.character(e[[3]][[1]]) == "function") {
      eval(e, envir = env)
    }
  }
}
source_functions_only(paste0(ODDRIN, "RCode/Model.R"))

# ODDobj.R: class definition, readODD, FormParams, DispX
source(paste0(ODDRIN, "RCode/ODDobj.R"))

# --- Omega at theta_ref (mortality params exactly as the Python run) --------
# non-mortality channels at ABC-SMC weighted means (affect mortality only
# through the joint multinomial depletion)
Omega <- list(
  Lambda1 = list(nu = 8.572, kappa = 1.385),        # mort+disp curve
  Lambda2 = list(nu = 10.8597, kappa = 1.25648),    # mortality  (theta_ref)
  Lambda3 = list(nu = 8.230, kappa = 1.515),        # buildings
  eps = list(local = 0.332503,                      # tau        (theta_ref)
             hazard_mort = 0.56174574,              # sigma      (theta_ref)
             hazard_disp = 1.096, hazard_bd = 0.939, hazard_cor = 0.644),
  vuln_coeff = list(PDens = 0.05457294, SHDI = -0.24191315, GNIc = 0.0,
                    Vs30 = 0.98835730, EQFreq = -0.63251714,
                    FirstHaz = 0.19910907, Night = 0.20626769,
                    FirstHaz.Night = 0.0)
)
Omega <- addTransfParams(Omega)

events <- c("Train/EQ20181226ITA_102", "Train/EQ20181222MOZ_101",
            "Train/EQ20181216CHN_100", "Test/EQ20200128CUB_140",
            "Train/EQ20110222NZL_2",   "Train/EQ20130924PAK_14",
            "Train/EQ20151026AFG_170", "Test/EQ20230206TUR_169")

NP <- 200
set.seed(42)
for (ev in events) {
  cat("== ", ev, "\n")
  t0 <- Sys.time()
  ODDy <- readODD(paste0(OBJDIR, ev))
  Dam <- tryCatch(
    DispX(ODD = ODDy, Omega = Omega, center = Model$center,
          Method = list(Np = NP, cores = 1, NestedCores = 1),
          output = "SampledFull"),
    error = function(e) { cat("ERROR:", conditionMessage(e), "\n"); NULL })
  if (is.null(Dam)) next
  mort_tot <- colSums(Dam[, , 2], na.rm = TRUE)   # (Np,) total deaths per sim
  disp_tot <- colSums(Dam[, , 1], na.rm = TRUE)
  write.csv(data.frame(mort = mort_tot, disp = disp_tot),
            paste0(OUT, gsub("/", "_", ev), ".csv"), row.names = FALSE)
  cat(sprintf("   %.1fs | mort total: median %.0f, mean %.0f, q90 %.0f\n",
              as.numeric(difftime(Sys.time(), t0, units = "secs")),
              median(mort_tot), mean(mort_tot), quantile(mort_tot, .9)))
}
cat("R cross-validation samples written to", OUT, "\n")
