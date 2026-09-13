# Validation record

Validated on 12 September 2026 using a standalone copy in a temporary directory,
a newly installed Python 3.13.3 environment and PyTorch 2.14.0 on macOS/ARM64.
The original source, data and caches had already been moved into the local
legacy archive. The copy rebuilt its own event cache and imported the package
from its own source tree.

## Follow-up verification: 13 September 2026

A fresh extraction of the sharing archive passed all 23 original execution
checks, including all 12 model fits and reconstruction of the 22 report PDFs
and 10 numerical tables after removing the bundled outputs. The tested Python
dependency environment was reused; the extracted project rebuilt its own cache
and imported only its own source files.

The additional audit found and fixed calibration of checkpoints trained on a
reduced event design, and restoration of the polygon conditioning cohort for
multivariate checkpoints trained on a different split. Two regression tests
cover these cases. The updated suite passed **43 tests** both in the standalone
project and from the parent repository, whose configuration now excludes the
legacy test tree. Actual univariate and multivariate calibration commands also
completed on newly fitted, five-event checkpoints.

`make smoke` passed for all **12 model variants** after the changes and uses
temporary output directories so it can be repeated. CI now runs this command
and removes the declared report outputs before reconstructing them. The Linux
TeX installation includes `lmodern`, `cm-super` and `dvipng`.

Commands and results are recorded in [recheck-2026-09-13.json](recheck-2026-09-13.json).

## Executed checks: 12 September 2026

- All **455** input/result/checkpoint assets matched their recorded sizes and SHA-256 hashes.
- **41 tests passed**, including actual fitting, posterior sampling and scoring for all four core models; RNPE marginal-density fitting and HMC; simulator invariants; and repeated-split aggregation.
- All **12 trainable model variants** completed real-data CPU smoke runs: 64 simulations, two epochs, a small training/test event subset, posterior draws, predictive draws and scores. This includes the eight reported alterations.
- The repeated-split command trained both the Student-t reference and nonlinear-MMI candidate, persisted their forecasts, then scored the held-out events.
- All **19 supplied NPE checkpoints** loaded and produced finite posterior draws. Fresh Gaussian NPE and GBI predictions were also generated across the full 170-event design.
- The Rosenbrock training command fitted all five affine/spline configurations at three seeds in its reduced execution check.
- Fresh simulation-based calibration and predictive-recovery data were generated with two synthetic observations and four posterior/predictive draws.
- The output figures and tables were removed from the isolated copy, then rebuilt: **21 numbered report figures (22 single-page PDFs)** and **10 numerical report tables**, plus their supporting data tables.
- All 22 regenerated PDF files were rendered and visually checked for clipped labels, overlap and missing content.
- The 18 original nonlinear-MMI fit-level score reports reproduce the archived aggregate differences and bootstrap confidence intervals to floating-point precision.

The complete command list and durations are in [validation.json](validation.json).
`requirements-tested.txt` records the tested Python dependency versions. GitHub
Actions verifies the data, runs the test suite and rebuilds the tables and
figures on Linux after pushes.

## Interpretation

These checks establish that the isolated code executes, the supplied fitted
models can be used, and report outputs can be reconstructed. The short fits
are execution checks; they do not establish convergence or reproduce full-budget
predictive accuracy. The entire production GPU training campaign was **not**
repeated. Full-budget commands and the distinctions between archived and newly
fitted results are documented in [MODELS.md](MODELS.md) and [REPORT_GUIDE.md](REPORT_GUIDE.md).

RNPE's failed-mixing result remains a failed-mixing result. The original
three-channel RNPE trial runner was not identified; its public implementation
is explicitly documented as a reconstruction. The report's small rounding
error and bootstrap-cohort differences are described in [DATA.md](DATA.md).
